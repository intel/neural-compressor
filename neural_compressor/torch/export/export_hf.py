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
"""Unified HuggingFace checkpoint exporter (``compressed-tensors`` & ``bf16`` + VLM utilities)."""

from __future__ import annotations

import copy
import json
import tempfile
import warnings
from pathlib import Path
from typing import Any, Literal, Optional, Union

import torch
import torch.nn as nn

from neural_compressor.torch.algorithms.fake_quant import (
    QUANTIZER_BUFFER_MARKERS,
    FakeQuantConfig,
    QuantFusedMoEExperts,
    QuantLinear,
    QuantLoraLinear,
    TensorQuantizer,
    apply_amax_map_to_module_config,
    apply_lwc_map_to_module_config,
    canonicalize_module_name,
    canonicalize_quantizer_key,
    load_amax_map_from_state,
    load_lwc_map_from_state,
    load_quantizer_state,
)
from neural_compressor.torch.algorithms.fake_quant import match_quant_config_from_info as compile_plan_from_info
from neural_compressor.torch.algorithms.fake_quant import (
    merge_lora_into_quant_linear,
    save_quantizer_state,
)
from neural_compressor.torch.utils import logger

from .compressed_tensors import (
    LayerSchemeSpec,
    build_compressed_tensors_config,
    pack_linear_tensors,
    pack_model_to_compressed_tensors,
)
from .hf_vlm_utils import (
    StreamingSafetensorsWriter,
    copy_auxiliary_hf_files,
    is_vlm_checkpoint,
    is_vlm_text_key,
    iter_safetensor_shards,
    iter_safetensors_tensors,
    normalize_text_config_dict,
    remap_text_key_to_vlm,
    remap_vlm_key_to_text,
    stream_non_text_tensors_from_vlm,
)

ExportFormat = Literal["compressed_tensors", "bf16"]

_EMBEDDING_SUFFIXES = (
    "embed_tokens",
    "wte",
    "wpe",
    "word_embeddings",
    "position_embeddings",
    "token_embd",
)


def _is_embedding_module_name(mod_name: str) -> bool:
    leaf = mod_name.rsplit(".", 1)[-1] if "." in mod_name else mod_name
    return leaf in _EMBEDDING_SUFFIXES


def _merge_any_lora(model: nn.Module) -> nn.Module:
    model = merge_lora_into_quant_linear(model)
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    inner = getattr(model, "peft_model", None)
    if inner is not None and hasattr(inner, "merge_and_unload"):
        model = inner.merge_and_unload()
    return model


def _gather_dense_state_dict(model: nn.Module, dtype: Optional[torch.dtype] = None) -> dict[str, torch.Tensor]:
    try:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        raw = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True, broadcast_from_rank0=False),
        )
    except Exception:
        raw = model.state_dict()
    clean: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if any(m in f".{k}" for m in QUANTIZER_BUFFER_MARKERS):
            continue
        t = v.detach()
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype=dtype)
        clean[k] = t.cpu().contiguous()
    return clean


def _clean_checkpoint_wrapper_key(name: str) -> str:
    out = name.replace("._checkpoint_wrapped_module.", ".")
    while out.startswith("_checkpoint_wrapped_module."):
        out = out[len("_checkpoint_wrapped_module.") :]
    return out


def _merge_gathered_lora_in_state_dict(
    model: nn.Module,
    raw_state: dict[str, torch.Tensor],
    *,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Merge 2D PEFT/QuantLoraLinear and 3D QuantFusedMoEExperts LoRA adapters in a gathered CPU state dict."""
    state = {_clean_checkpoint_wrapper_key(k): v for k, v in raw_state.items()}
    lora_wrapper_prefixes: set[str] = set()

    for raw_mod_name, mod in model.named_modules():
        if hasattr(mod, "_checkpoint_wrapped_module"):
            continue
        mod_name = _clean_checkpoint_wrapper_key(raw_mod_name)
        is_2d_lora = isinstance(mod, QuantLoraLinear) or (
            hasattr(mod, "base_layer")
            and isinstance(getattr(mod, "base_layer", None), nn.Linear)
            and hasattr(mod, "lora_A")
            and hasattr(mod, "lora_B")
        )
        if is_2d_lora:
            lora_wrapper_prefixes.add(mod_name)
            w_key = f"{mod_name}.base_layer.weight"
            b_key = f"{mod_name}.base_layer.bias"
            if w_key in state:
                weight = state.pop(w_key).detach().to(device="cpu")
                active = getattr(mod, "active_adapters", list(mod.lora_A.keys()))
                for adp in active:
                    a_key = f"{mod_name}.lora_A.{adp}.weight"
                    lb_key = f"{mod_name}.lora_B.{adp}.weight"
                    if a_key in state and lb_key in state:
                        la = state.pop(a_key).to(device="cpu", dtype=torch.float32)
                        lb = state.pop(lb_key).to(device="cpu", dtype=torch.float32)
                        weight = weight + ((float(mod.scaling[adp]) * lb) @ la).to(dtype=weight.dtype)
                for adp in list(mod.lora_A.keys()):
                    state.pop(f"{mod_name}.lora_A.{adp}.weight", None)
                    state.pop(f"{mod_name}.lora_B.{adp}.weight", None)
                state[f"{mod_name}.weight"] = weight.to(dtype=dtype).cpu().contiguous()
            if b_key in state:
                state[f"{mod_name}.bias"] = state.pop(b_key).to(dtype=dtype).cpu().contiguous()
        elif isinstance(mod, QuantFusedMoEExperts) and mod.has_lora:
            up_key = f"{mod_name}.gate_up_proj" if mod.has_gate else f"{mod_name}.up_proj"
            dn_key = f"{mod_name}.down_proj"
            gua_k, gub_k = f"{mod_name}.lora_gate_up_A", f"{mod_name}.lora_gate_up_B"
            dna_k, dnb_k = f"{mod_name}.lora_down_A", f"{mod_name}.lora_down_B"
            if up_key in state and gua_k in state and gub_k in state:
                gu_a = state.pop(gua_k).to(device="cpu", dtype=torch.float32)
                gu_b = state.pop(gub_k).to(device="cpu", dtype=torch.float32)
                gu_delta = torch.bmm(float(mod.lora_scaling) * gu_b, gu_a)
                if mod.is_transposed:
                    gu_delta = gu_delta.transpose(1, 2)
                base_gu = state[up_key].to(device="cpu")
                state[up_key] = (base_gu + gu_delta.to(dtype=base_gu.dtype)).to(dtype=dtype).cpu().contiguous()
            if dn_key in state and dna_k in state and dnb_k in state:
                dn_a = state.pop(dna_k).to(device="cpu", dtype=torch.float32)
                dn_b = state.pop(dnb_k).to(device="cpu", dtype=torch.float32)
                dn_delta = torch.bmm(float(mod.lora_scaling) * dn_b, dn_a)
                if mod.is_transposed:
                    dn_delta = dn_delta.transpose(1, 2)
                base_dn = state[dn_key].to(device="cpu")
                state[dn_key] = (base_dn + dn_delta.to(dtype=base_dn.dtype)).to(dtype=dtype).cpu().contiguous()

    merged: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if ".lora_" in f".{k}":
            continue
        t = v.to(dtype=dtype) if v.is_floating_point() else v
        merged[k] = t.cpu().contiguous()
    return merged


def _load_peft_lora_deltas(
    adapter_dir: Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], Path, float]:
    """Load PEFT ``(lora_A, lora_B, scaling)`` keyed by canonical CausalLM module path."""
    from safetensors import safe_open

    adapter_cfg_path = adapter_dir / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json in {adapter_dir}")
    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    r = int(adapter_cfg["r"])
    alpha = float(adapter_cfg.get("lora_alpha", r))
    use_rslora = bool(adapter_cfg.get("use_rslora", False))
    scaling = (alpha / (r**0.5)) if use_rslora else (alpha / r)

    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Expected adapter_model.safetensors in {adapter_dir}")

    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            norm = canonicalize_module_name(key)
            if norm.endswith(".lora_A.weight"):
                mod = norm[: -len(".lora_A.weight")]
                lora_a[mod] = handle.get_tensor(key)
            elif norm.endswith(".lora_A.default.weight"):
                mod = norm[: -len(".lora_A.default.weight")]
                lora_a[mod] = handle.get_tensor(key)
            elif norm.endswith(".lora_B.weight"):
                mod = norm[: -len(".lora_B.weight")]
                lora_b[mod] = handle.get_tensor(key)
            elif norm.endswith(".lora_B.default.weight"):
                mod = norm[: -len(".lora_B.default.weight")]
                lora_b[mod] = handle.get_tensor(key)

    deltas: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for mod, mat_a in lora_a.items():
        if mod in lora_b:
            deltas[mod] = (mat_a, lora_b[mod], scaling)
    return deltas, adapter_cfg_path, scaling


def _load_moe_expert_lora_deltas(
    adapter_dir: Path,
    default_scaling: float,
) -> dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, float]]]:
    """Load 3D ``QuantFusedMoEExperts`` LoRA tensors saved in ``moe_expert_lora.safetensors``."""
    moe_path = adapter_dir / "moe_expert_lora.safetensors"
    if not moe_path.is_file():
        return {}
    from safetensors import safe_open

    gu_a: dict[str, torch.Tensor] = {}
    gu_b: dict[str, torch.Tensor] = {}
    dn_a: dict[str, torch.Tensor] = {}
    dn_b: dict[str, torch.Tensor] = {}
    scalings_map: dict[str, float] = {}
    with safe_open(str(moe_path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if "moe_scalings" in meta:
            try:
                scalings_map = {
                    canonicalize_module_name(k): float(v) for k, v in json.loads(meta["moe_scalings"]).items()
                }
            except Exception:
                scalings_map = {}
        for key in handle.keys():
            norm = canonicalize_module_name(key)
            if norm.endswith(".lora_gate_up_A"):
                gu_a[norm[: -len(".lora_gate_up_A")]] = handle.get_tensor(key)
            elif norm.endswith(".lora_gate_up_B"):
                gu_b[norm[: -len(".lora_gate_up_B")]] = handle.get_tensor(key)
            elif norm.endswith(".lora_down_A"):
                dn_a[norm[: -len(".lora_down_A")]] = handle.get_tensor(key)
            elif norm.endswith(".lora_down_B"):
                dn_b[norm[: -len(".lora_down_B")]] = handle.get_tensor(key)

    out: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = {}
    all_mods = set(gu_a) | set(dn_a)
    for mod in all_mods:
        sc = float(scalings_map.get(mod, default_scaling))
        entry: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        if mod in gu_a and mod in gu_b:
            entry["gate_up"] = (gu_a[mod], gu_b[mod], sc)
        if mod in dn_a and mod in dn_b:
            entry["down"] = (dn_a[mod], dn_b[mod], sc)
        if entry:
            out[mod] = entry
    return out


def _discover_quant_config_and_amax(
    ckpt_dir: Path,
    quant_config: Optional[FakeQuantConfig],
    quant_state_path: Optional[Union[str, Path]],
) -> tuple[Optional[FakeQuantConfig], dict[str, float], dict[str, float]]:
    state_map: dict[str, float] = {}
    lwc_map: dict[str, float] = {}
    qstate_candidate = Path(quant_state_path) if quant_state_path is not None else (ckpt_dir / "quantizer_state.json")
    if qstate_candidate.is_file():
        state_map.update(load_amax_map_from_state(qstate_candidate))
        lwc_map.update(load_lwc_map_from_state(qstate_candidate))

    qcfg_json = ckpt_dir / "quant_config.json"
    if quant_config is None and qcfg_json.is_file():
        quant_config = FakeQuantConfig.from_json_file(qcfg_json)

    meta_json = ckpt_dir / "quantization_config.json"
    if meta_json.is_file():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if quant_config is None:
            if isinstance(meta.get("quant"), dict):
                quant_config = FakeQuantConfig.from_dict(meta["quant"])
            elif "config_groups" in meta and meta.get("quant_method") != "compressed-tensors":
                quant_config = FakeQuantConfig.from_dict(meta)
        hex_map = meta.get("amax_hex", {})
        for k, v in meta.get("amax", {}).items():
            val = float.fromhex(hex_map[k]) if k in hex_map else float(v)
            canon_k = canonicalize_quantizer_key(str(k))
            state_map.setdefault(str(k), val)
            state_map.setdefault(canon_k, val)
        lwc_hex_map = meta.get("lwc_alpha_hex", {})
        for k, v in meta.get("lwc_alpha", {}).items():
            val = float.fromhex(lwc_hex_map[k]) if k in lwc_hex_map else float(v)
            canon_k = canonicalize_quantizer_key(str(k))
            lwc_map.setdefault(str(k), val)
            lwc_map.setdefault(canon_k, val)

    if quant_config is not None and quant_config.quantizer_state_path is not None:
        p = Path(quant_config.quantizer_state_path)
        if p.is_file():
            if not state_map:
                state_map.update(load_amax_map_from_state(p))
            if not lwc_map:
                lwc_map.update(load_lwc_map_from_state(p))

    return quant_config, state_map, lwc_map


def _scan_text_linear_modules_from_shards(
    source_dir: Path,
    *,
    source_is_vlm: bool,
    vlm_target_prefix: str,
) -> tuple[list[tuple[str, str]], set[str], dict[str, dict[str, Any]]]:
    """Inspect safetensors headers in <5ms (zero tensor reads) to list 2D Linear and 3D MoE expert modules."""
    from safetensors import safe_open

    linear_infos: list[tuple[str, str]] = []
    bias_modules: set[str] = set()
    seen: set[str] = set()
    moe_shapes: dict[str, dict[str, tuple[int, ...]]] = {}
    moe_bias_flags: dict[str, set[str]] = {}

    for shard in iter_safetensor_shards(source_dir):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                text_key = remap_vlm_key_to_text(key, vlm_target_prefix) if source_is_vlm else key
                if text_key is None:
                    continue
                for b_suf in (".gate_up_proj_bias", ".up_proj_bias", ".down_proj_bias"):
                    if text_key.endswith(b_suf):
                        moe_bias_flags.setdefault(text_key[: -len(b_suf)], set()).add(b_suf[1:])
                        break
                if text_key.endswith(".bias"):
                    bias_modules.add(text_key[: -len(".bias")])
                    continue
                for m_suf in (".gate_up_proj", ".up_proj", ".down_proj"):
                    if text_key.endswith(m_suf):
                        shape3 = tuple(handle.get_slice(key).get_shape())
                        if len(shape3) == 3:
                            moe_shapes.setdefault(text_key[: -len(m_suf)], {})[m_suf[1:]] = shape3
                        break
                if not text_key.endswith(".weight"):
                    continue
                mod_name = text_key[: -len(".weight")]
                if _is_embedding_module_name(mod_name) or mod_name in seen:
                    continue
                shape = handle.get_slice(key).get_shape()
                if len(shape) == 2:
                    seen.add(mod_name)
                    linear_infos.append((mod_name, "Linear"))

    moe_3d_specs: dict[str, dict[str, Any]] = {}
    for exp_mod, shapes in sorted(moe_shapes.items()):
        if "down_proj" not in shapes or ("gate_up_proj" not in shapes and "up_proj" not in shapes):
            continue
        has_gate = "gate_up_proj" in shapes
        up_sh = shapes["gate_up_proj" if has_gate else "up_proj"]
        dn_sh = shapes["down_proj"]
        num_experts = int(dn_sh[0])
        # Standard [E, out, in]: gu_sh=[E, (2*)I, H], dn_sh=[E, H, I] => gu_sh[2] == dn_sh[1]
        # Transposed [E, in, out]: gu_sh=[E, H, (2*)I], dn_sh=[E, I, H] => gu_sh[1] == dn_sh[2]
        factor = 2 if has_gate else 1
        is_transposed = bool(
            up_sh[1] == dn_sh[2]
            and up_sh[2] == factor * dn_sh[1]
            and not (up_sh[2] == dn_sh[1] and up_sh[1] == factor * dn_sh[2])
        )
        moe_3d_specs[exp_mod] = {
            "num_experts": num_experts,
            "has_gate": has_gate,
            "is_transposed": is_transposed,
            "biases": moe_bias_flags.get(exp_mod, set()),
        }
        proj_names = ("gate_proj", "up_proj", "down_proj") if has_gate else ("up_proj", "down_proj")
        for e_idx in range(num_experts):
            for p_name in proj_names:
                sub_mod = f"{exp_mod}.{e_idx}.{p_name}"
                if sub_mod not in seen:
                    seen.add(sub_mod)
                    linear_infos.append((sub_mod, "Linear"))

    return linear_infos, bias_modules, moe_3d_specs


def _write_final_config_json(
    output_dir: Path,
    *,
    model: Optional[nn.Module],
    source_dir: Optional[Path],
    base_model_path: Optional[Path],
    keep_vlm: bool,
    quant_cfg_dict: Optional[dict[str, Any]],
) -> None:
    cfg_payload: Optional[dict[str, Any]] = None
    if keep_vlm and base_model_path is not None and (base_model_path / "config.json").is_file():
        cfg_payload = json.loads((base_model_path / "config.json").read_text(encoding="utf-8"))
    elif model is not None and getattr(model, "config", None) is not None and hasattr(model.config, "to_dict"):
        cfg_payload = normalize_text_config_dict(model.config.to_dict())
        if not cfg_payload.get("architectures"):
            arch_model = model.get_base_model() if hasattr(model, "get_base_model") else model
            cfg_payload["architectures"] = [type(arch_model).__name__]
    elif source_dir is not None and (source_dir / "config.json").is_file():
        raw_cfg = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
        if not keep_vlm and isinstance(raw_cfg.get("text_config"), dict):
            raw_cfg = raw_cfg["text_config"]
        cfg_payload = normalize_text_config_dict(raw_cfg)
    elif base_model_path is not None and (base_model_path / "config.json").is_file():
        raw_cfg = json.loads((base_model_path / "config.json").read_text(encoding="utf-8"))
        if not keep_vlm and isinstance(raw_cfg.get("text_config"), dict):
            raw_cfg = raw_cfg["text_config"]
        cfg_payload = normalize_text_config_dict(raw_cfg)

    if cfg_payload is None:
        return

    cfg_payload = copy.deepcopy(cfg_payload)
    if quant_cfg_dict is not None:
        cfg_payload["quantization_config"] = quant_cfg_dict
    else:
        cfg_payload.pop("quantization_config", None)

    (output_dir / "config.json").write_text(
        json.dumps(cfg_payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


@torch.no_grad()
def export_hf_checkpoint(
    model_or_checkpoint: Union[nn.Module, str, Path],
    output_dir: Union[str, Path],
    *,
    export_format: ExportFormat = "compressed_tensors",
    quant_config: Optional[FakeQuantConfig] = None,
    quant_state_path: Optional[Union[str, Path]] = None,
    base_model_path: Optional[Union[str, Path]] = None,
    tokenizer: Any = None,
    keep_vision: bool = True,
    vlm_target_prefix: str = "model.language_model.",
    max_shard_size: str = "5GB",
    dtype: torch.dtype = torch.bfloat16,
    copy_tokenizer_and_processor: bool = True,
) -> Path:
    """Export an in-memory QAT/QAD model or saved checkpoint/adapter directory to HuggingFace format.

    Supports all four workflows with bounded host memory:
    1. In-memory ``QuantLinear`` / ``QuantLoraLinear`` / ``PreTrainedModel``;
    2. Saved full QAT/QAD checkpoint directory (``model.safetensors`` + ``quantizer_state.json``);
    3. Saved PEFT LoRA adapter directory (streaming merge ``W + scaling * B @ A`` with ``base_model_path``);
    4. Multimodal VLM text-tower surgery when ``base_model_path`` is a VLM checkpoint and ``keep_vision=True``.
    """
    if export_format not in ("compressed_tensors", "bf16"):
        raise ValueError(f"export_format must be 'compressed_tensors' or 'bf16', got {export_format!r}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_path = Path(base_model_path) if base_model_path is not None else None
    keep_vlm = bool(
        keep_vision and base_path is not None and is_vlm_checkpoint(base_path, vlm_target_prefix=vlm_target_prefix)
    )
    target_prefix = vlm_target_prefix if keep_vlm else ""
    extra_ignore = ["re:.*visual.*", "re:.*mtp.*"] if keep_vlm else None

    writer = StreamingSafetensorsWriter(out, max_shard_size=max_shard_size)
    quant_cfg_dict: Optional[dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Path A: In-memory nn.Module
    # ------------------------------------------------------------------
    if isinstance(model_or_checkpoint, nn.Module):
        import torch.distributed as dist

        from neural_compressor.torch.algorithms.fake_quant.save_load import get_quantizer_state_dict

        has_dtensor = any(hasattr(p, "full_tensor") for p in model_or_checkpoint.parameters())
        is_dist = dist.is_available() and dist.is_initialized()
        is_rank0 = (not is_dist) or dist.get_rank() == 0

        model = model_or_checkpoint if has_dtensor else _merge_any_lora(model_or_checkpoint)
        if quant_state_path is not None:
            load_quantizer_state(model, quant_state_path, strict=False)

        def _strip_peft(n: str) -> str:
            n = n.replace("._checkpoint_wrapped_module.", ".")
            while n.startswith("_checkpoint_wrapped_module."):
                n = n[len("_checkpoint_wrapped_module.") :]
            n = n.replace("._orig_mod.", ".")
            while n.startswith("_orig_mod."):
                n = n[len("_orig_mod.") :]
            while n.startswith("base_model.model."):
                n = n[len("base_model.model.") :]
            return n

        stripped_names = {_strip_peft(n) for n, _ in model.named_modules()}
        has_in_memory_mtp = any(n == "mtp" or n.startswith("mtp.") for n in stripped_names)
        has_in_memory_visual = any(
            n == "model.visual" or n.startswith("model.visual.") or n == "visual" or n.startswith("visual.")
            for n in stripped_names
        )
        if keep_vlm:
            dyn_ignore: list[str] = []
            if not has_in_memory_visual:
                dyn_ignore.append("re:.*visual.*")
            if not has_in_memory_mtp:
                dyn_ignore.append("re:.*mtp.*")
            extra_ignore = dyn_ignore or None

        if export_format == "compressed_tensors":
            if not any(isinstance(m, (QuantLinear, QuantLoraLinear, QuantFusedMoEExperts)) for m in model.modules()):
                if quant_config is None:
                    raise ValueError(
                        "Model has no fake-quantized modules; pass a fake-quantized model or provide quant_config."
                    )
                from neural_compressor.torch.quantization.quantize import prepare_qat

                prepare_qat(model, quant_config)
                if quant_state_path is not None:
                    load_quantizer_state(model, quant_state_path, strict=False)

            packed_state, quant_cfg_dict = pack_model_to_compressed_tensors(
                model,
                target_prefix=target_prefix,
                extra_ignore=extra_ignore,
                dtype=dtype,
            )
            if is_rank0:
                writer.add_tensors(packed_state)
        else:
            raw_dense = _gather_dense_state_dict(model, dtype=None if has_dtensor else dtype)
            dense_state = (
                _merge_gathered_lora_in_state_dict(model, raw_dense, dtype=dtype)
                if (has_dtensor and is_rank0)
                else raw_dense
            )
            q_state_dense = (
                get_quantizer_state_dict(model)
                if any(isinstance(m, TensorQuantizer) for m in model.modules())
                else None
            )
            if is_rank0:
                for key in sorted(dense_state):
                    s_key = _strip_peft(key)
                    mapped = remap_text_key_to_vlm(s_key, vlm_target_prefix) if keep_vlm else s_key
                    writer.add_tensor(mapped, dense_state[key])
                if q_state_dense is not None:
                    (out / "quantizer_state.json").write_text(
                        json.dumps({"schema_version": "1.0", "quantizers": q_state_dense}, indent=2, sort_keys=True)
                        + "\n",
                        encoding="utf-8",
                    )

        if not is_rank0:
            if is_dist:
                dist.barrier()
            return out

        if keep_vlm and base_path is not None:
            skip_pfx: list[str] = []
            if has_in_memory_mtp:
                skip_pfx.append("mtp.")
            if has_in_memory_visual:
                skip_pfx.append("model.visual.")
            stream_non_text_tensors_from_vlm(
                base_path,
                writer,
                vlm_target_prefix=vlm_target_prefix,
                dtype=dtype if export_format == "bf16" else None,
                skip_prefixes=tuple(skip_pfx),
            )

        writer.finalize()
        _write_final_config_json(
            out,
            model=model,
            source_dir=None,
            base_model_path=base_path,
            keep_vlm=keep_vlm,
            quant_cfg_dict=quant_cfg_dict,
        )
        if copy_tokenizer_and_processor and base_path is not None:
            copy_auxiliary_hf_files(base_path, out)
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(out)
        if is_dist:
            dist.barrier()
        logger.info(f"[export] wrote {export_format} checkpoint to {out} (keep_vlm={keep_vlm})")
        return out

    # ------------------------------------------------------------------
    # Path B: On-disk Checkpoint Directory or PEFT Adapter Directory
    # ------------------------------------------------------------------
    ckpt_path = Path(model_or_checkpoint)
    if ckpt_path.is_file():
        ckpt_dir = ckpt_path.parent
    else:
        ckpt_dir = ckpt_path

    is_adapter = (ckpt_dir / "adapter_config.json").is_file()
    if is_adapter and base_path is None:
        raise ValueError(f"PEFT adapter directory {ckpt_dir} requires base_model_path to merge base weights.")

    lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    moe_lora_deltas: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = {}
    if is_adapter:
        lora_deltas, _, default_lora_scaling = _load_peft_lora_deltas(ckpt_dir)
        moe_lora_deltas = _load_moe_expert_lora_deltas(ckpt_dir, default_lora_scaling)
        weight_source_dir = base_path
        assert weight_source_dir is not None
        source_is_vlm = is_vlm_checkpoint(weight_source_dir, vlm_target_prefix=vlm_target_prefix)
    else:
        moe_lora_deltas = _load_moe_expert_lora_deltas(ckpt_dir, 1.0)
        weight_source_dir = ckpt_path if ckpt_path.is_file() else ckpt_dir
        source_is_vlm = is_vlm_checkpoint(ckpt_dir, vlm_target_prefix=vlm_target_prefix)

    quant_config, state_map, lwc_map = _discover_quant_config_and_amax(ckpt_dir, quant_config, quant_state_path)

    plan_dir = base_path if is_adapter else ckpt_dir
    assert plan_dir is not None
    linear_infos, bias_modules, moe_3d_specs = _scan_text_linear_modules_from_shards(
        weight_source_dir,
        source_is_vlm=source_is_vlm,
        vlm_target_prefix=vlm_target_prefix,
    )
    linear_names = {name for name, _ in linear_infos}

    resolved_plan = {}
    if export_format == "compressed_tensors":
        if quant_config is None:
            raise ValueError(
                f"Cannot export {ckpt_dir} to compressed_tensors without FakeQuantConfig "
                "(pass quant_config=... or include quant_config.json in the checkpoint directory)."
            )
        cfg_no_file = copy.deepcopy(quant_config)
        cfg_no_file.quantizer_state_path = None
        report = compile_plan_from_info(linear_infos, cfg_no_file)
        for mod_name, mod_cfg in report.plan.items():
            if state_map:
                apply_amax_map_to_module_config(mod_name, mod_cfg, state_map)
            if lwc_map:
                apply_lwc_map_to_module_config(mod_name, mod_cfg, lwc_map)
        resolved_plan = report.plan

    quantized_moe_mods = {
        exp_mod
        for exp_mod in moe_3d_specs
        if any(f"{exp_mod}.0.{p}" in resolved_plan for p in ("gate_proj", "up_proj", "down_proj"))
    }

    # Pre-collect lightweight biases for quantized 2D linear and 3D MoE expert layers
    pending_biases: dict[str, torch.Tensor] = {}
    pending_moe_biases: dict[tuple[str, str], torch.Tensor] = {}
    if export_format == "compressed_tensors" and (bias_modules or any(s["biases"] for s in moe_3d_specs.values())):
        for raw_key, tensor in iter_safetensors_tensors(weight_source_dir):
            text_key = remap_vlm_key_to_text(raw_key, vlm_target_prefix) if source_is_vlm else raw_key
            if text_key is None:
                continue
            if text_key.endswith(".bias"):
                mod_name = text_key[: -len(".bias")]
                if mod_name in resolved_plan:
                    pending_biases[mod_name] = tensor
            else:
                for b_suf in (".gate_up_proj_bias", ".up_proj_bias", ".down_proj_bias"):
                    if text_key.endswith(b_suf):
                        exp_mod = text_key[: -len(b_suf)]
                        if exp_mod in quantized_moe_mods:
                            pending_moe_biases[(exp_mod, b_suf[1:])] = tensor
                        break

    layer_schemes: dict[str, LayerSchemeSpec] = {}
    ignore_targets: list[str] = []
    for raw_key, tensor in iter_safetensors_tensors(weight_source_dir):
        if any(m in f".{raw_key}" for m in QUANTIZER_BUFFER_MARKERS):
            continue

        if source_is_vlm and not is_vlm_text_key(raw_key, vlm_target_prefix=vlm_target_prefix):
            if keep_vlm:
                t_out = tensor.to(dtype=dtype) if (export_format == "bf16" and tensor.is_floating_point()) else tensor
                writer.add_tensor(raw_key, t_out)
            continue

        text_key = remap_vlm_key_to_text(raw_key, vlm_target_prefix) if source_is_vlm else raw_key
        assert text_key is not None
        out_key = remap_text_key_to_vlm(text_key, vlm_target_prefix) if keep_vlm else text_key

        # Skip biases already bundled into quantized linear / 3D MoE packing
        if export_format == "compressed_tensors":
            if text_key.endswith(".bias") and text_key[: -len(".bias")] in resolved_plan:
                continue
            if any(
                text_key.endswith(b_suf) and text_key[: -len(b_suf)] in quantized_moe_mods
                for b_suf in (".gate_up_proj_bias", ".up_proj_bias", ".down_proj_bias")
            ):
                continue

        moe_hit: Optional[tuple[str, str]] = None
        if tensor.ndim == 3:
            for m_suf in (".gate_up_proj", ".up_proj", ".down_proj"):
                if text_key.endswith(m_suf):
                    moe_hit = (text_key[: -len(m_suf)], m_suf[1:])
                    break

        if moe_hit is not None:
            exp_mod, m_kind = moe_hit
            lora_slot = "down" if m_kind == "down_proj" else "gate_up"
            if exp_mod in moe_lora_deltas and lora_slot in moe_lora_deltas[exp_mod]:
                la, lb, sc = moe_lora_deltas[exp_mod][lora_slot]
                raw_delta = torch.bmm(
                    sc * lb.to(device=tensor.device, dtype=torch.float32),
                    la.to(device=tensor.device, dtype=torch.float32),
                )
                if tensor.shape[1:] != raw_delta.shape[1:] and tensor.shape[1:] == (
                    raw_delta.size(2),
                    raw_delta.size(1),
                ):
                    raw_delta = raw_delta.transpose(1, 2)
                target_dtype = tensor.dtype if tensor.is_floating_point() else dtype
                tensor = tensor.to(dtype=target_dtype) + raw_delta.to(dtype=target_dtype)

            if export_format == "compressed_tensors" and exp_mod in quantized_moe_mods:
                spec_info = moe_3d_specs[exp_mod]
                w_3d = tensor.transpose(1, 2).contiguous() if spec_info["is_transposed"] else tensor.contiguous()
                mapped_exp = remap_text_key_to_vlm(exp_mod, vlm_target_prefix) if keep_vlm else exp_mod
                if m_kind == "gate_up_proj":
                    g_3d, u_3d = w_3d.chunk(2, dim=1)
                    gu_b = pending_moe_biases.pop((exp_mod, "gate_up_proj_bias"), None)
                    gb, ub = gu_b.chunk(2, dim=-1) if gu_b is not None else (None, None)
                    sub_items = [("gate_proj", g_3d.contiguous(), gb), ("up_proj", u_3d.contiguous(), ub)]
                elif m_kind == "up_proj":
                    ub = pending_moe_biases.pop((exp_mod, "up_proj_bias"), None)
                    sub_items = [("up_proj", w_3d, ub)]
                else:
                    db = pending_moe_biases.pop((exp_mod, "down_proj_bias"), None)
                    sub_items = [("down_proj", w_3d, db)]
                for p_suf, p_3d, p_b2d in sub_items:
                    for e_idx in range(int(spec_info["num_experts"])):
                        sub_mod = f"{exp_mod}.{e_idx}.{p_suf}"
                        mapped_sub = f"{mapped_exp}.{e_idx}.{p_suf}"
                        if sub_mod in resolved_plan:
                            mod_cfg = resolved_plan[sub_mod]
                            wq = TensorQuantizer(mod_cfg.weights)
                            iq = TensorQuantizer(mod_cfg.input_activations)
                            pk_t, pk_spec = pack_linear_tensors(
                                sub_mod,
                                p_3d[e_idx],
                                p_b2d[e_idx] if p_b2d is not None else None,
                                wq,
                                iq,
                                tensor_prefix=mapped_sub,
                                dtype=dtype,
                                promote_to_cuda=True,
                            )
                            writer.add_tensors(pk_t)
                            if pk_spec is not None:
                                layer_schemes[mapped_sub] = pk_spec
                            else:
                                ignore_targets.append(mapped_sub)
                        else:
                            writer.add_tensor(f"{mapped_sub}.weight", p_3d[e_idx].to(dtype=dtype).cpu().contiguous())
                            if p_b2d is not None:
                                writer.add_tensor(f"{mapped_sub}.bias", p_b2d[e_idx].to(dtype=dtype).cpu().contiguous())
                            ignore_targets.append(mapped_sub)
                continue

        if text_key.endswith(".weight"):
            mod_name = text_key[: -len(".weight")]
            if mod_name in lora_deltas:
                mat_a, mat_b, scaling = lora_deltas[mod_name]
                mat_b_dev = mat_b.to(device=tensor.device, dtype=torch.float32)
                mat_a_dev = mat_a.to(device=tensor.device, dtype=torch.float32)
                delta = (scaling * mat_b_dev) @ mat_a_dev
                target_dtype = tensor.dtype if tensor.is_floating_point() else dtype
                tensor = tensor.to(dtype=target_dtype) + delta.to(dtype=target_dtype)

            if export_format == "compressed_tensors" and mod_name in linear_names:
                mapped_mod = remap_text_key_to_vlm(mod_name, vlm_target_prefix) if keep_vlm else mod_name
                if mod_name in resolved_plan:
                    mod_cfg = resolved_plan[mod_name]
                    wq = TensorQuantizer(mod_cfg.weights)
                    iq = TensorQuantizer(mod_cfg.input_activations)
                    packed_tensors, spec = pack_linear_tensors(
                        mod_name,
                        tensor,
                        pending_biases.pop(mod_name, None),
                        wq,
                        iq,
                        tensor_prefix=mapped_mod,
                        dtype=dtype,
                        promote_to_cuda=True,
                    )
                    writer.add_tensors(packed_tensors)
                    if spec is not None:
                        layer_schemes[mapped_mod] = spec
                    else:
                        ignore_targets.append(mapped_mod)
                    continue
                else:
                    ignore_targets.append(mapped_mod)

        t_out = tensor.to(dtype=dtype) if tensor.is_floating_point() else tensor
        writer.add_tensor(out_key, t_out)

    # When exporting a standalone text checkpoint into a VLM, stream visual/mtp shards from base_path
    if keep_vlm and not source_is_vlm and base_path is not None:
        stream_non_text_tensors_from_vlm(
            base_path,
            writer,
            vlm_target_prefix=vlm_target_prefix,
            dtype=dtype if export_format == "bf16" else None,
        )

    if export_format == "compressed_tensors":
        if extra_ignore:
            ignore_targets.extend(extra_ignore)
        quant_cfg_dict = build_compressed_tensors_config(layer_schemes, ignore_targets=ignore_targets)
    elif state_map or lwc_map:
        all_q_keys = sorted(set(state_map) | set(lwc_map))
        q_entries: dict[str, dict[str, Any]] = {}
        for k in all_q_keys:
            entry_k: dict[str, Any] = {}
            if k in state_map:
                entry_k["amax"] = state_map[k]
                entry_k["amax_hex"] = float(state_map[k]).hex()
            if k in lwc_map:
                entry_k["lwc_alpha"] = lwc_map[k]
                entry_k["lwc_alpha_hex"] = float(lwc_map[k]).hex()
            q_entries[k] = entry_k
        payload = {
            "schema": "neural_compressor.quantizer_state/v1",
            "quantizers": q_entries,
        }
        (out / "quantizer_state.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    writer.finalize()
    _write_final_config_json(
        out,
        model=None,
        source_dir=ckpt_dir,
        base_model_path=base_path,
        keep_vlm=keep_vlm,
        quant_cfg_dict=quant_cfg_dict,
    )
    if copy_tokenizer_and_processor:
        if base_path is not None:
            copy_auxiliary_hf_files(base_path, out)
        copy_auxiliary_hf_files(ckpt_dir, out)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out)

    logger.info(f"[export] streamed {export_format} checkpoint from {ckpt_path} -> {out} (keep_vlm={keep_vlm})")
    return out


def export_compressed_tensors(
    model_or_checkpoint: Union[nn.Module, str, Path],
    output_dir: Union[str, Path],
    *,
    tokenizer: Any = None,
    base_model: Optional[Union[str, Path]] = None,
    quant_config: Optional[FakeQuantConfig] = None,
    quant_state_path: Optional[Union[str, Path]] = None,
    keep_vision: bool = True,
    max_shard_size: str = "5GB",
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Convenience wrapper around :func:`export_hf_checkpoint` for ``compressed_tensors`` export."""
    return export_hf_checkpoint(
        model_or_checkpoint,
        output_dir,
        export_format="compressed_tensors",
        quant_config=quant_config,
        quant_state_path=quant_state_path,
        base_model_path=base_model,
        tokenizer=tokenizer,
        keep_vision=keep_vision,
        max_shard_size=max_shard_size,
        dtype=dtype,
    )


def _export_hf_checkpoint(model: nn.Module, scheme: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exports the torch model to the packed checkpoint with original HF naming.

    Args:
        model: the torch model.
        scheme: the quantization scheme the checkpoint is being exported for, if any.

    Returns:
        post_state_dict: Dict containing quantized weights
        quant_config: config information to export hf_quant_cfg.json
    """
    del scheme
    return pack_model_to_compressed_tensors(model)


def export_hf2compressored_model(
    model: nn.Module,
    export_dir: Path | str = tempfile.gettempdir(),
    scheme: str | None = None,
) -> Path:
    """Backward-compatible alias exporting ``model`` to a ``compressed-tensors`` directory."""
    del scheme
    try:
        return export_hf_checkpoint(model, export_dir, export_format="compressed_tensors")
    except Exception as exc:
        warnings.warn("Cannot export model and config, the state can be saved with torch.save for further inspection.")
        raise exc


__all__ = [
    "ExportFormat",
    "export_compressed_tensors",
    "export_hf2compressored_model",
    "export_hf_checkpoint",
]
