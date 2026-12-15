# Copyright (c) 2025 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Forward observer calibration for static ``TensorQuantizer`` ``amax`` statistics."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from .tensor_quantizer import TensorQuantizer

# Sibling linear projections merged into a single GEMM (and single static tensor scale) by vLLM:
#   - ("q_proj", "k_proj", "v_proj") -> QKVParallelLinear (qkv_proj)
#   - ("in_proj_qkv", "in_proj_z")   -> Qwen3.5/3.8 GatedDeltaNet (in_proj_qkvz; BF16 in_proj_ba stays separate)
#   - ("in_proj_b", "in_proj_a")     -> GatedDeltaNet beta/alpha pair (only if both are static-quantized)
#   - ("gate_proj", "up_proj")       -> MergedColumnParallelLinear (gate_up_proj; no-op for dynamic MXFP4/MXFP8)
#   - ("w1", "w3")                   -> MoE / Mixtral / DeepSeek gate-up pair
DEFAULT_VLLM_FUSED_PROJECTION_GROUPS: tuple[tuple[str, ...], ...] = (
    ("q_proj", "k_proj", "v_proj"),
    ("in_proj_qkv", "in_proj_z"),
    ("in_proj_b", "in_proj_a"),
    ("gate_proj", "up_proj"),
    ("w1", "w3"),
)


def _iter_named_quantizers(model: nn.Module) -> list[tuple[str, TensorQuantizer]]:
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, TensorQuantizer)]


def _infer_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        if p.device.type == "meta":
            continue
        mesh = getattr(p, "device_mesh", None)
        if mesh is not None and getattr(mesh, "device_type", None) == "cuda" and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if p.device.type != "cpu":
            return p.device
    for b in model.buffers():
        if b.device.type not in ("meta", "cpu"):
            return b.device
    return torch.device("cpu")


def _observe_static_weights(
    model: nn.Module,
    *,
    only_uncalibrated: bool = False,
    device: Optional[torch.device] = None,
) -> None:
    """Directly observe static weight quantizers so unrouted MoE experts still receive weight amax."""
    slot_pairs = (
        ("weight_quantizer", "weight", "effective_weight"),
        ("gate_up_weight_quantizer", "gate_up_proj", "effective_gate_up_weight"),
        ("gate_up_weight_quantizer", "up_proj", "effective_gate_up_weight"),
        ("down_weight_quantizer", "down_proj", "effective_down_weight"),
    )
    for mod in model.modules():
        for q_attr, w_attr, eff_fn_name in slot_pairs:
            wq = getattr(mod, q_attr, None)
            if not (isinstance(wq, TensorQuantizer) and wq.is_enabled and not wq.is_dynamic):
                continue
            if only_uncalibrated and wq.has_calibrated_amax:
                continue
            weight = getattr(mod, w_attr, None)
            if not isinstance(weight, torch.Tensor):
                continue
            is_sharded = hasattr(weight, "to_local")
            eff_fn = getattr(mod, eff_fn_name, None)
            if not is_sharded and callable(eff_fn):
                weight = eff_fn()
            wq.observe(weight)
            if (
                device is not None
                and device.type != "meta"
                and wq.amax is not None
                and not isinstance(wq.amax, nn.Parameter)
                and wq.amax.device != device
            ):
                wq.amax = wq.amax.to(device=device, dtype=torch.float32)


def _forward_batch(model: nn.Module, batch: Any, *, device: Optional[torch.device] = None) -> None:
    target_device = device if device is not None else _infer_model_device(model)
    excluded_keys = ("labels", "loss_mask", "teacher_topk_values", "teacher_topk_indices")
    if isinstance(batch, Mapping):
        kwargs = {
            k: (v.to(target_device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
            if k not in excluded_keys
        }
        # Also calibrate attached Native MTP module if present on the model.
        from neural_compressor.torch.distillation.trainer import (
            _core_pretrained_model,
            _identity_lm_head,
            _locate_lm_head,
        )

        core = _core_pretrained_model(model)
        mtp_mod = getattr(core, "mtp", None)
        input_ids = kwargs.get("input_ids")
        if isinstance(mtp_mod, nn.Module) and isinstance(input_ids, torch.Tensor) and input_ids.shape[1] >= 2:
            lm_head = _locate_lm_head(model)
            if lm_head is not None:
                with _identity_lm_head(lm_head):
                    outputs = model(**kwargs)
                hidden = (
                    outputs.logits
                    if hasattr(outputs, "logits")
                    else (outputs[0] if isinstance(outputs, tuple) else outputs)
                )
            else:
                outputs = model(**kwargs, output_hidden_states=True)
                hidden = outputs.hidden_states[-1]
            from neural_compressor.torch.qad.mtp import run_mtp_step

            attn = kwargs.get("attention_mask")
            attn_slice = attn[:, 1:] if isinstance(attn, torch.Tensor) and attn.shape[1] == input_ids.shape[1] else None
            run_mtp_step(model, hidden[:, :-1], input_ids[:, 1:], attention_mask=attn_slice)
        else:
            model(**kwargs)
    elif isinstance(batch, (tuple, list)):
        args = [v.to(target_device) if isinstance(v, torch.Tensor) else v for v in batch]
        model(*args)
    elif isinstance(batch, torch.Tensor):
        model(batch.to(target_device))
    else:
        raise TypeError(f"Unsupported calibration batch type {type(batch).__name__}")


def _read_static_quantizer_amax_fp32(q: TensorQuantizer) -> Optional[torch.Tensor]:
    if not (q.is_enabled and not q.is_dynamic and q.has_calibrated_amax and q.amax is not None):
        return None
    if q._calib_running_amax is not None:
        return q._calib_running_amax.detach().to(torch.float32).reshape(()).cpu()
    raw = q.amax.detach()
    if hasattr(raw, "full_tensor"):
        raw = raw.full_tensor()
    return raw.to(torch.float32).reshape(()).cpu()


def _write_static_quantizer_amax_fp32(q: TensorQuantizer, value_cpu_fp32: torch.Tensor) -> None:
    val = value_cpu_fp32.detach().to(torch.float32).reshape(())
    if q._calib_running_amax is not None:
        q._calib_running_amax = (
            val.to(device=q._calib_running_amax.device, dtype=torch.float32).reshape_as(q._calib_running_amax).clone()
        )
    if isinstance(q.amax, nn.Parameter):
        raw_param = q.amax.detach()
        dst = raw_param.to_local() if hasattr(raw_param, "to_local") else q.amax.data
        if dst.numel() > 0:
            dst.copy_(val.to(device=dst.device, dtype=dst.dtype).reshape_as(dst))
    elif q.amax is not None:
        q.amax = val.to(device=q.amax.device, dtype=torch.float32).reshape_as(q.amax).clone()
    else:
        q.amax = val.clone()
    q._amax_calibrated = True


def sync_fused_quantizer_amax(
    model: nn.Module,
    *,
    fused_groups: Sequence[Sequence[str]] = DEFAULT_VLLM_FUSED_PROJECTION_GROUPS,
) -> dict[str, float]:
    """Synchronize static ``amax`` buffers across sibling projections fused by vLLM at load time.

    When vLLM loads per-tensor static FP8 / NVFP4 checkpoints, sibling projections such as
    ``(q_proj, k_proj, v_proj)`` and GatedDeltaNet ``(in_proj_qkv, in_proj_z)`` are concatenated
    into a single linear kernel sharing ``max(weight_scale)`` and ``max(input_scale)`` (triggering
    lossy FP8->FP8 re-quantization if sibling scales differ). Taking the exact group ``max`` over
    enabled static quantizers of the same format eliminates train-to-inference scale mismatch while
    leaving dynamic block-scaled quantizers (e.g. ``mxfp4``) and unquantized BF16 layers
    (e.g. ``in_proj_a``, ``in_proj_b``) untouched.
    """
    synced: dict[str, float] = {}
    for mod_name, parent in model.named_modules():
        for group in fused_groups:
            children = [
                (attr, getattr(parent, attr, None))
                for attr in group
                if isinstance(getattr(parent, attr, None), nn.Module)
            ]
            if len(children) < 2:
                continue
            for slot in ("weight_quantizer", "input_quantizer"):
                by_format: dict[str, list[tuple[str, TensorQuantizer, torch.Tensor]]] = {}
                for attr, child in children:
                    q = getattr(child, slot, None)
                    if not isinstance(q, TensorQuantizer):
                        continue
                    val = _read_static_quantizer_amax_fp32(q)
                    if val is None:
                        continue
                    q_name = f"{mod_name}.{attr}.{slot}" if mod_name else f"{attr}.{slot}"
                    by_format.setdefault(q.format.name, []).append((q_name, q, val))
                for bucket in by_format.values():
                    if len(bucket) < 2:
                        continue
                    group_max = torch.stack([item[2] for item in bucket]).amax()
                    max_float = float(group_max.item())
                    for q_name, q, _ in bucket:
                        _write_static_quantizer_amax_fp32(q, group_max)
                        synced[q_name] = max_float
    return synced


def calibrate_static_amax(
    model: nn.Module,
    calib_fn: Optional[Callable[[nn.Module], Any]] = None,
    *,
    dataloader: Optional[Iterable[Any]] = None,
    num_batches: Optional[int] = None,
    distributed_sync: bool = True,
    sync_fused_amax: bool = True,
    device: Optional[torch.device] = None,
) -> dict[str, float]:
    """Calibrate all enabled static :class:`TensorQuantizer` modules in ``model``.

    Provide either ``calib_fn(model)`` or ``dataloader`` (optionally bounded by ``num_batches``).
    Enabled dynamic quantizers are temporarily bypassed during the calibration forward pass
    (matching ModelOpt ``enable_stats_collection``) so static activation quantizers observe clean
    reference activations, then re-enabled upon completion. Static weight quantizers are also
    observed directly so MoE experts unvisited by small calibration sets still acquire valid
    weight ``amax`` buffers. When ``sync_fused_amax=True`` (default), sibling static quantizers
    packed together by vLLM (e.g. ``q/k/v_proj``, ``in_proj_qkv/z``) share their group max ``amax``.
    """
    if (calib_fn is None) == (dataloader is None):
        raise ValueError("Provide exactly one of `calib_fn` or `dataloader` to calibrate_static_amax().")

    all_quantizers = _iter_named_quantizers(model)
    named_static = [(name, q) for name, q in all_quantizers if q.is_enabled and not q.is_dynamic]
    enabled_dynamic = [q for _, q in all_quantizers if q.is_enabled and q.is_dynamic]
    was_training = model.training
    cfg_objs: list[tuple[Any, Any]] = []
    seen_cfgs: set[int] = set()
    for sub in model.modules():
        cfg = getattr(sub, "config", None)
        if cfg is not None and id(cfg) not in seen_cfgs and hasattr(cfg, "use_cache"):
            seen_cfgs.add(id(cfg))
            cfg_objs.append((cfg, getattr(cfg, "use_cache")))
            cfg.use_cache = False
    for _, q in named_static:
        q.reset_amax()
        q.enable_calib()
    for q in enabled_dynamic:
        q.disable_quant()

    resolved_device = device if device is not None else _infer_model_device(model)
    try:
        model.eval()
        with torch.no_grad():
            if calib_fn is not None:
                calib_fn(model)
            else:
                assert dataloader is not None
                for step, batch in enumerate(dataloader):
                    if num_batches is not None and step >= num_batches:
                        break
                    _forward_batch(model, batch, device=resolved_device)
            _observe_static_weights(model, only_uncalibrated=True, device=resolved_device)
    finally:
        for _, q in named_static:
            q.disable_calib()
        for q in enabled_dynamic:
            q.enable_quant()
        for cfg, prev_use_cache in cfg_objs:
            cfg.use_cache = prev_use_cache
        if was_training:
            model.train()

    if distributed_sync:
        for _, q in named_static:
            q.sync_amax_across_distributed()

    if sync_fused_amax:
        sync_fused_quantizer_amax(model)

    summary: dict[str, float] = {}
    for name, q in named_static:
        if q.has_calibrated_amax and q.amax is not None:
            if q._calib_running_amax is not None:
                summary[name] = float(q._calib_running_amax.detach().reshape(()).cpu())
            else:
                raw_t = q.amax.detach().full_tensor() if hasattr(q.amax, "full_tensor") else q.amax.detach()
                summary[name] = float(raw_t.reshape(()).cpu())
    return summary


def calibrate(
    model: nn.Module,
    run_fn: Callable[..., Any],
    run_args: tuple[Any, ...] = (),
    *,
    distributed: bool = True,
    sync_fused_amax: bool = True,
) -> dict[str, float]:
    """INC ``quantize(..., run_fn=..., run_args=...)`` compatible calibration entry point."""
    args = run_args if isinstance(run_args, tuple) else (run_args,)
    return calibrate_static_amax(
        model,
        calib_fn=lambda m: run_fn(m, *args),
        distributed_sync=distributed,
        sync_fused_amax=sync_fused_amax,
    )


__all__ = [
    "DEFAULT_VLLM_FUSED_PROJECTION_GROUPS",
    "calibrate",
    "calibrate_static_amax",
    "sync_fused_quantizer_amax",
]
