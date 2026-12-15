# Copyright (c) 2026 Intel Corporation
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
"""Pack fake-quantized linear layers into ``compressed-tensors`` / ``vLLM`` layout.

This module bridges :mod:`neural_compressor.torch.algorithms.fake_quant` and
``compressed-tensors`` (>= 0.9) / ``vLLM`` (>= 0.8) without requiring either
inference package to be installed in the training environment:

* ``mxfp4`` -> ``mxfp4-pack-quantized``:
  ``weight_packed`` (``uint8 [out, in // 2]``) + ``weight_scale`` (``uint8 [out, in // 32]`` E8M0).
* ``nvfp4`` -> ``nvfp4-pack-quantized``:
  ``weight_packed`` (``uint8 [out, in // 2]``) + ``weight_scale`` (``float8_e4m3fn [out, in // 16]``)
  + ``weight_global_scale`` (``float32 [1]`` divisor ``1 / global_scale``)
  + optional ``input_global_scale`` (``float32 [1]`` divisor ``(6 * 448) / input_amax``).
* ``mxfp8`` -> ``mxfp8-quantized``:
  ``weight`` (``float8_e4m3fn [out, in]``) + ``weight_scale`` (``uint8 [out, in // 32]`` E8M0).
* ``fp8_e4m3`` -> ``float-quantized``:
  ``weight`` (``float8_e4m3fn [out, in]``) + ``weight_scale`` (``float32 [1]``)
  + optional static ``input_scale`` (``float32 [1]``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn

from neural_compressor.torch.algorithms.fake_quant.formats import E2M1_MAX, E4M3_MAX, get_format
from neural_compressor.torch.algorithms.fake_quant.pack import (
    PackedWeightTensor,
    dequantize_packed_weight,
    pack_weight,
)
from neural_compressor.torch.algorithms.fake_quant.plugins.moe import QuantFusedMoEExperts
from neural_compressor.torch.algorithms.fake_quant.quant_linear import QuantLinear
from neural_compressor.torch.algorithms.fake_quant.save_load import QUANTIZER_BUFFER_MARKERS
from neural_compressor.torch.algorithms.fake_quant.tensor_quantizer import TensorQuantizer
from neural_compressor.torch.utils import logger


@dataclass(frozen=True)
class LayerSchemeSpec:
    """Canonical ``compressed-tensors`` scheme descriptor for a single Linear module."""

    format: str
    weights: dict[str, Any]
    input_activations: Optional[dict[str, Any]]

    def group_key(self) -> str:
        """Stable JSON key for grouping layers that share identical quantization args."""
        return json.dumps(
            {
                "format": self.format,
                "weights": self.weights,
                "input_activations": self.input_activations,
            },
            sort_keys=True,
        )


def _quant_args_dict(
    *,
    num_bits: int,
    qtype: str = "float",
    symmetric: bool = True,
    strategy: str,
    group_size: Optional[int] = None,
    dynamic: bool | str = False,
    scale_dtype: Optional[str] = None,
    observer: Optional[str] = "memoryless_minmax",
) -> dict[str, Any]:
    return {
        "num_bits": num_bits,
        "type": qtype,
        "symmetric": symmetric,
        "group_size": group_size,
        "strategy": strategy,
        "block_structure": None,
        "dynamic": dynamic,
        "actorder": None,
        "scale_dtype": scale_dtype,
        "zp_dtype": None,
        "observer": observer,
        "observer_kwargs": {},
    }


def _extract_amax_tensor(
    quantizer: Optional[TensorQuantizer], *, role: str, module_name: str
) -> Optional[torch.Tensor]:
    if quantizer is None or not quantizer.is_enabled:
        return None
    amax = quantizer.amax if quantizer.has_calibrated_amax else None
    if amax is None:
        if not quantizer.is_dynamic:
            raise RuntimeError(
                f"Static {quantizer.format.name} {role}_quantizer on '{module_name}' has no calibrated amax. "
                "Run calibrate_static_amax() or load_quantizer_state() before exporting to compressed-tensors."
            )
        return None
    if hasattr(amax, "full_tensor"):
        amax = amax.full_tensor()
    return amax.detach().to(dtype=torch.float32).cpu().reshape(())


def _fp8_static_scale_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """Compute exact 1-element FP32 multiplier ``1 / (448 / amax)`` matching training QDQ."""
    amax_f32 = amax.to(dtype=torch.float32).reshape(())
    safe_amax = torch.where(amax_f32 <= 2.0**-24, torch.ones_like(amax_f32), amax_f32)
    qscale = torch.full_like(safe_amax, E4M3_MAX) / safe_amax
    inv_scale = torch.full_like(qscale, 1.0) / qscale
    return inv_scale.reshape(1).cpu().contiguous()


def _resolve_export_compute_device(fallback: torch.device) -> torch.device:
    """Select CUDA device for fast vectorized bit-packing when available."""
    if fallback.type == "cuda":
        return fallback
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return fallback


@torch.no_grad()
def pack_linear_tensors(
    module_name: str,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    weight_quantizer: TensorQuantizer,
    input_quantizer: Optional[TensorQuantizer] = None,
    *,
    tensor_prefix: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
    promote_to_cuda: bool = False,
) -> tuple[dict[str, torch.Tensor], Optional[LayerSchemeSpec]]:
    """Pack a single linear module's weight/bias/scales into ``compressed-tensors`` keys.

    Args:
        module_name: Logical module path inside the model (used for diagnostics).
        weight: Dense weight tensor ``[out_features, in_features]`` (already LoRA-merged if needed).
        bias: Optional dense bias tensor ``[out_features]``.
        weight_quantizer: Module's ``weight_quantizer``.
        input_quantizer: Optional module's ``input_quantizer``.
        tensor_prefix: Optional target key prefix (defaults to ``module_name``).
        dtype: Dense fallback dtype for unquantized/bias tensors.

    Returns:
        ``(tensors_dict, scheme_spec)`` where ``scheme_spec`` is ``None`` when the
        layer is unquantized (e.g. ``bf16`` or disabled ``weight_quantizer``).
    """
    prefix = tensor_prefix if tensor_prefix is not None else module_name
    out: dict[str, torch.Tensor] = {}

    if weight_quantizer is None or not weight_quantizer.is_enabled or weight_quantizer.format.name == "bf16":
        out[f"{prefix}.weight"] = weight.detach().to(dtype=dtype).cpu().contiguous()
        if bias is not None:
            out[f"{prefix}.bias"] = bias.detach().to(dtype=dtype).cpu().contiguous()
        return out, None

    w_had = int(weight_quantizer.hadamard_block_size or 0)
    i_had = (
        int(input_quantizer.hadamard_block_size or 0)
        if (input_quantizer is not None and input_quantizer.is_enabled)
        else 0
    )
    if w_had > 1 or i_had > 1:
        raise NotImplementedError(
            f"compressed_tensors export for {module_name!r} is not supported when hadamard_block_size > 1 "
            f"(got weight={w_had}, input={i_had}): compressed-tensors does not emit runtime activation "
            "Hadamard transforms, so rotating weights alone would violate x @ W^T = (x R) @ (W R)^T. "
            "Export with export_format='bf16' or train without hadamard_block_size for compressed_tensors."
        )

    fmt = weight_quantizer.format.name
    w_amax = _extract_amax_tensor(weight_quantizer, role="weight", module_name=module_name)
    in_enabled = input_quantizer is not None and input_quantizer.is_enabled and input_quantizer.format.name != "bf16"
    in_amax = _extract_amax_tensor(input_quantizer, role="input", module_name=module_name) if in_enabled else None

    w_in = weight.detach()
    if promote_to_cuda:
        compute_dev = _resolve_export_compute_device(w_in.device)
        if w_in.device != compute_dev:
            w_in = w_in.to(device=compute_dev)
    w_for_pack = weight_quantizer.preprocess_weight_for_export(w_in)
    pk = pack_weight(w_for_pack, fmt, amax=w_amax)

    if fmt == "mxfp4":
        assert pk.scale is not None
        out[f"{prefix}.weight_packed"] = pk.data.cpu().contiguous()
        out[f"{prefix}.weight_scale"] = pk.scale.cpu().contiguous()
        w_args = _quant_args_dict(
            num_bits=4,
            strategy="group",
            group_size=32,
            dynamic=False,
            scale_dtype="torch.uint8",
        )
        in_args = (
            _quant_args_dict(
                num_bits=4,
                strategy="group",
                group_size=32,
                dynamic=True,
                scale_dtype="torch.uint8",
                observer=None,
            )
            if in_enabled
            else None
        )
        spec = LayerSchemeSpec(format="mxfp4-pack-quantized", weights=w_args, input_activations=in_args)

    elif fmt == "nvfp4":
        assert pk.scale is not None and pk.global_scale is not None
        out[f"{prefix}.weight_packed"] = pk.data.cpu().contiguous()
        out[f"{prefix}.weight_scale"] = pk.scale.cpu().contiguous()
        # compressed-tensors & vLLM store NVFP4 global scales as DIVISORS: scale_eff = block_scale / global_scale
        w_global_divisor = (1.0 / pk.global_scale.to(torch.float32)).reshape(1).cpu().contiguous()
        out[f"{prefix}.weight_global_scale"] = w_global_divisor

        w_args = _quant_args_dict(
            num_bits=4,
            strategy="tensor_group",
            group_size=16,
            dynamic=False,
            scale_dtype="torch.float8_e4m3fn",
        )
        if in_enabled and in_amax is not None:
            raw_in_global = in_amax.to(torch.float32) / (E2M1_MAX * E4M3_MAX)
            safe_in_global = torch.where(raw_in_global > 0, raw_in_global, torch.ones_like(raw_in_global))
            out[f"{prefix}.input_global_scale"] = (1.0 / safe_in_global).reshape(1).cpu().contiguous()
            in_args = _quant_args_dict(
                num_bits=4,
                strategy="tensor_group",
                group_size=16,
                dynamic="local",
                scale_dtype="torch.float8_e4m3fn",
                observer="static_minmax",
            )
        else:
            if in_enabled and in_amax is None:
                logger.info(
                    f"[export] '{module_name}' uses dynamic NVFP4 input without static global amax; "
                    "exporting weight-only NVFP4A16 scheme for safe vLLM execution."
                )
            in_args = None
        spec = LayerSchemeSpec(format="nvfp4-pack-quantized", weights=w_args, input_activations=in_args)

    elif fmt == "mxfp8":
        assert pk.scale is not None
        out[f"{prefix}.weight"] = pk.data.cpu().contiguous()
        out[f"{prefix}.weight_scale"] = pk.scale.cpu().contiguous()
        w_args = _quant_args_dict(
            num_bits=8,
            strategy="group",
            group_size=32,
            dynamic=False,
            scale_dtype="torch.uint8",
        )
        in_args = (
            _quant_args_dict(
                num_bits=8,
                strategy="group",
                group_size=32,
                dynamic=True,
                scale_dtype="torch.uint8",
                observer=None,
            )
            if in_enabled
            else None
        )
        spec = LayerSchemeSpec(format="mxfp8-quantized", weights=w_args, input_activations=in_args)

    elif fmt == "fp8_e4m3":
        assert pk.scale is not None
        out[f"{prefix}.weight"] = pk.data.cpu().contiguous()
        out[f"{prefix}.weight_scale"] = pk.scale.to(torch.float32).reshape(1).cpu().contiguous()
        w_args = _quant_args_dict(
            num_bits=8,
            strategy="tensor",
            dynamic=False,
        )
        if in_enabled:
            assert input_quantizer is not None
            if not input_quantizer.is_dynamic:
                assert in_amax is not None
                out[f"{prefix}.input_scale"] = _fp8_static_scale_from_amax(in_amax)
                in_args = _quant_args_dict(
                    num_bits=8,
                    strategy="tensor",
                    dynamic=False,
                    observer="static_minmax",
                )
            else:
                in_args = _quant_args_dict(
                    num_bits=8,
                    strategy="token",
                    dynamic=True,
                    observer=None,
                )
        else:
            in_args = None
        spec = LayerSchemeSpec(format="float-quantized", weights=w_args, input_activations=in_args)

    else:
        raise ValueError(f"Unsupported weight quantizer format {fmt!r} on '{module_name}'")

    if bias is not None:
        out[f"{prefix}.bias"] = bias.detach().to(dtype=dtype).cpu().contiguous()

    return out, spec


def build_compressed_tensors_config(
    layer_schemes: dict[str, LayerSchemeSpec],
    *,
    ignore_targets: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Assemble ``config.json['quantization_config']`` in ``compressed-tensors`` schema.

    ``targets`` in each ``config_group`` are always expanded to sorted concrete module
    paths (never broad regexes such as ``re:.*mlp.*``) so vision-tower MLPs or GDN
    auxiliary projections in hybrid/multimodal architectures are never accidentally matched.
    """
    if not layer_schemes:
        raise ValueError("Cannot build compressed-tensors quantization_config: 0 quantized layers found.")

    grouped_targets: dict[str, list[str]] = {}
    key_to_spec: dict[str, LayerSchemeSpec] = {}
    for target_name in sorted(layer_schemes):
        spec = layer_schemes[target_name]
        gkey = spec.group_key()
        grouped_targets.setdefault(gkey, []).append(target_name)
        key_to_spec[gkey] = spec

    # Deterministic ordering: sort groups by (format, first target name)
    ordered_keys = sorted(grouped_targets, key=lambda k: (key_to_spec[k].format, grouped_targets[k][0]))
    config_groups: dict[str, dict[str, Any]] = {}
    formats_seen: set[str] = set()

    for idx, gkey in enumerate(ordered_keys):
        spec = key_to_spec[gkey]
        formats_seen.add(spec.format)
        config_groups[f"group_{idx}"] = {
            "targets": sorted(grouped_targets[gkey]),
            "weights": spec.weights,
            "input_activations": spec.input_activations,
            "output_activations": None,
            "format": spec.format,
        }

    top_format = next(iter(formats_seen)) if len(formats_seen) == 1 else "mixed-precision"
    dedup_ignore = list(dict.fromkeys(ignore_targets or []))

    quant_cfg: dict[str, Any] = {
        "config_groups": config_groups,
        "format": top_format,
        "global_compression_ratio": None,
        "ignore": dedup_ignore,
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }

    # Optional zero-dependency validation hook if compressed_tensors is installed
    try:
        from compressed_tensors.quantization import QuantizationConfig as CTQuantizationConfig

        CTQuantizationConfig.model_validate(quant_cfg)
    except ImportError:
        pass

    return quant_cfg


@torch.no_grad()
def dequantize_compressed_tensors_layer(
    prefix: str,
    tensors: dict[str, torch.Tensor],
    scheme_format: str,
    *,
    original_shape: Optional[tuple[int, int]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize an exported ``compressed-tensors`` layer back to dense floating-point."""
    if scheme_format == "mxfp4-pack-quantized":
        w_packed = tensors[f"{prefix}.weight_packed"]
        w_scale = tensors[f"{prefix}.weight_scale"]
        shape = original_shape or (w_packed.shape[0], w_packed.shape[1] * 2)
        pk = PackedWeightTensor(
            data=w_packed,
            scale=w_scale,
            global_scale=None,
            original_shape=shape,
            format=get_format("mxfp4"),
        )
        return dequantize_packed_weight(pk, dtype=dtype)

    if scheme_format == "nvfp4-pack-quantized":
        w_packed = tensors[f"{prefix}.weight_packed"]
        w_scale = tensors[f"{prefix}.weight_scale"]
        w_global_divisor = tensors[f"{prefix}.weight_global_scale"]
        shape = original_shape or (w_packed.shape[0], w_packed.shape[1] * 2)
        pk = PackedWeightTensor(
            data=w_packed,
            scale=w_scale,
            global_scale=(1.0 / w_global_divisor.to(torch.float32)).reshape(1),
            original_shape=shape,
            format=get_format("nvfp4"),
        )
        return dequantize_packed_weight(pk, dtype=dtype)

    if scheme_format == "mxfp8-quantized":
        w_q = tensors[f"{prefix}.weight"]
        w_scale = tensors[f"{prefix}.weight_scale"]
        shape = original_shape or (w_q.shape[0], w_q.shape[1])
        pk = PackedWeightTensor(
            data=w_q,
            scale=w_scale,
            global_scale=None,
            original_shape=shape,
            format=get_format("mxfp8"),
        )
        return dequantize_packed_weight(pk, dtype=dtype)

    if scheme_format == "float-quantized":
        w_q = tensors[f"{prefix}.weight"]
        w_scale = tensors[f"{prefix}.weight_scale"]
        shape = original_shape or (w_q.shape[0], w_q.shape[1])
        pk = PackedWeightTensor(
            data=w_q,
            scale=w_scale,
            global_scale=None,
            original_shape=shape,
            format=get_format("fp8_e4m3"),
        )
        return dequantize_packed_weight(pk, dtype=dtype)

    raise ValueError(f"Unsupported compressed-tensors scheme format {scheme_format!r}")


def _cpu_quantizer_for_export(
    quantizer: Optional[TensorQuantizer],
    raw_state: dict[str, torch.Tensor],
    q_prefix: str,
) -> Optional[TensorQuantizer]:
    """Build a standalone CPU :class:`TensorQuantizer` populated from gathered ``raw_state`` (DTensor-free)."""
    if quantizer is None:
        return None
    q_cpu = TensorQuantizer(quantizer.config)
    amax_key = f"{q_prefix}.amax" if q_prefix else "amax"
    lwc_key = f"{q_prefix}.lwc_alpha" if q_prefix else "lwc_alpha"
    if amax_key in raw_state:
        val = raw_state[amax_key].detach().to(device="cpu", dtype=torch.float32)
        if val.numel() > 0:
            q_cpu.set_amax(val)
    elif quantizer._calib_running_amax is not None:
        q_cpu.set_amax(quantizer._calib_running_amax.detach().cpu())
    elif quantizer.has_calibrated_amax and quantizer.amax is not None and not hasattr(quantizer.amax, "full_tensor"):
        q_cpu.set_amax(quantizer.amax.detach().cpu())

    if q_cpu.lwc and lwc_key in raw_state:
        alpha_val = raw_state[lwc_key].detach().to(device="cpu", dtype=torch.float32)
        if alpha_val.numel() > 0 and q_cpu.lwc_alpha is not None:
            with torch.no_grad():
                q_cpu.lwc_alpha.copy_(alpha_val.reshape_as(q_cpu.lwc_alpha))
    return q_cpu


def _clean_wrapper_segments(name: str) -> str:
    """Strip FSDP2 activation-checkpointing and ``torch.compile`` wrapper segments."""
    name = name.replace("._checkpoint_wrapped_module.", ".")
    while name.startswith("_checkpoint_wrapped_module."):
        name = name[len("_checkpoint_wrapped_module.") :]
    if name.endswith("._checkpoint_wrapped_module"):
        name = name[: -len("._checkpoint_wrapped_module")]
    name = name.replace("._orig_mod.", ".")
    while name.startswith("_orig_mod."):
        name = name[len("_orig_mod.") :]
    if name.endswith("._orig_mod"):
        name = name[: -len("._orig_mod")]
    return name


def _strip_peft_prefix(name: str) -> str:
    name = _clean_wrapper_segments(name)
    while name.startswith("base_model.model."):
        name = name[len("base_model.model.") :]
    return name


@torch.no_grad()
def pack_model_to_compressed_tensors(
    model: nn.Module,
    *,
    target_prefix: str = "",
    extra_ignore: Optional[list[str]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Pack an in-memory ``QuantLinear`` model into ``(compressed_state_dict, quantization_config)``.

    Supports both unsharded single-process models and multi-GPU FSDP2-sharded ``PeftModel`` /
    ``QuantFusedMoEExperts`` models (gathering state dicts collectively across all ranks while
    performing CPU tensor packing only on rank 0).
    """
    import torch.distributed as dist

    from neural_compressor.torch.algorithms.fake_quant import QuantLoraLinear, merge_lora_into_quant_linear
    from neural_compressor.torch.algorithms.fake_quant.save_load import get_quantizer_state_dict

    has_dtensor = any(hasattr(p, "full_tensor") for p in model.parameters())
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0

    if not has_dtensor:
        model = merge_lora_into_quant_linear(model)

    # Gather quantizer state + full model state dict collectively across all ranks if FSDP2 sharded
    q_state = get_quantizer_state_dict(model) if has_dtensor else {}
    raw_state: dict[str, torch.Tensor]
    try:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        raw_state = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True, broadcast_from_rank0=False),
        )
    except Exception:
        raw_state = model.state_dict()

    if is_dist and rank != 0:
        return {}, {}

    raw_state = {_clean_wrapper_segments(k): v for k, v in raw_state.items()}
    q_state = {_clean_wrapper_segments(k): v for k, v in q_state.items()}

    # Fold gathered quantizer_state_dict entries (e.g. calibrated static buffers) into raw_state
    for k, entry in q_state.items():
        if "amax" in entry and f"{k}.amax" not in raw_state:
            val = float.fromhex(entry["amax_hex"]) if "amax_hex" in entry else float(entry["amax"])
            raw_state[f"{k}.amax"] = torch.tensor(val, dtype=torch.float32)
        if "lwc_alpha" in entry and f"{k}.lwc_alpha" not in raw_state:
            val = float.fromhex(entry["lwc_alpha_hex"]) if "lwc_alpha_hex" in entry else float(entry["lwc_alpha"])
            raw_state[f"{k}.lwc_alpha"] = torch.tensor([val], dtype=torch.float32)

    def _map_module_name(name: str) -> str:
        name = _strip_peft_prefix(name)
        if not target_prefix:
            return name
        if (
            name == "lm_head"
            or name.startswith("lm_head.")
            or name == "mtp"
            or name.startswith("mtp.")
            or name == "model.visual"
            or name.startswith("model.visual.")
            or name.startswith(target_prefix)
        ):
            return name
        if name.startswith("model."):
            return target_prefix + name[len("model.") :]
        return target_prefix + name

    def _map_tensor_key(key: str) -> str:
        key = _strip_peft_prefix(key)
        if not target_prefix:
            return key
        if (
            key == "lm_head.weight"
            or key.startswith("lm_head.")
            or key.startswith("mtp.")
            or key.startswith("model.visual.")
            or key.startswith(target_prefix)
        ):
            return key
        if key.startswith("model."):
            return target_prefix + key[len("model.") :]
        return target_prefix + key

    packed_state: dict[str, torch.Tensor] = {}
    layer_schemes: dict[str, LayerSchemeSpec] = {}
    ignore_targets: list[str] = []
    handled_module_prefixes: set[str] = set()
    lora_wrapper_prefixes: set[str] = set()
    compute_dev = _resolve_export_compute_device(torch.device("cpu"))

    for raw_mod_name, mod in model.named_modules():
        if hasattr(mod, "_checkpoint_wrapped_module"):
            continue
        mod_name = _clean_wrapper_segments(raw_mod_name)
        if isinstance(mod, QuantLoraLinear):
            lora_wrapper_prefixes.add(mod_name)
            handled_module_prefixes.add(mod_name)
            handled_module_prefixes.add(f"{mod_name}.base_layer")
            for adp in mod.lora_A.keys():
                handled_module_prefixes.add(f"{mod_name}.lora_A.{adp}")
                handled_module_prefixes.add(f"{mod_name}.lora_B.{adp}")
            mapped_mod = _map_module_name(mod_name)
            w_key = f"{mod_name}.base_layer.weight"
            b_key = f"{mod_name}.base_layer.bias"
            w_raw = raw_state.pop(w_key).detach().to(device="cpu")
            for adp in mod.active_adapters:
                a_key = f"{mod_name}.lora_A.{adp}.weight"
                lb_key = f"{mod_name}.lora_B.{adp}.weight"
                if a_key in raw_state and lb_key in raw_state:
                    la = raw_state.pop(a_key).to(device="cpu", dtype=torch.float32)
                    lb = raw_state.pop(lb_key).to(device="cpu", dtype=torch.float32)
                    w_raw = w_raw + ((float(mod.scaling[adp]) * lb) @ la).to(dtype=w_raw.dtype)
            weight = w_raw.to(device=compute_dev)
            del w_raw
            bias = raw_state.pop(b_key, None) if mod.base_layer.bias is not None else None
            wq_pfx = (
                f"{mod_name}.weight_quantizer"
                if (
                    f"{mod_name}.weight_quantizer.amax" in raw_state
                    or f"{mod_name}.weight_quantizer.lwc_alpha" in raw_state
                    or f"{mod_name}.base_layer.weight_quantizer.amax" not in raw_state
                )
                else f"{mod_name}.base_layer.weight_quantizer"
            )
            iq_pfx = (
                f"{mod_name}.input_quantizer"
                if (
                    f"{mod_name}.input_quantizer.amax" in raw_state
                    or f"{mod_name}.input_quantizer.lwc_alpha" in raw_state
                    or f"{mod_name}.base_layer.input_quantizer.amax" not in raw_state
                )
                else f"{mod_name}.base_layer.input_quantizer"
            )
            wq = _cpu_quantizer_for_export(mod.weight_quantizer, raw_state, wq_pfx)
            iq = _cpu_quantizer_for_export(mod.input_quantizer, raw_state, iq_pfx)
            assert wq is not None
            tensors, spec = pack_linear_tensors(
                _strip_peft_prefix(mod_name),
                weight,
                bias,
                wq,
                iq,
                tensor_prefix=mapped_mod,
                dtype=dtype,
                promote_to_cuda=True,
            )
            del weight
            packed_state.update(tensors)
            if spec is not None:
                layer_schemes[mapped_mod] = spec
            else:
                ignore_targets.append(mapped_mod)
        elif (
            hasattr(mod, "base_layer")
            and isinstance(getattr(mod, "base_layer", None), nn.Linear)
            and hasattr(mod, "lora_A")
            and hasattr(mod, "lora_B")
        ):
            lora_wrapper_prefixes.add(mod_name)
            handled_module_prefixes.add(mod_name)
            handled_module_prefixes.add(f"{mod_name}.base_layer")
            for adp in mod.lora_A.keys():
                handled_module_prefixes.add(f"{mod_name}.lora_A.{adp}")
                handled_module_prefixes.add(f"{mod_name}.lora_B.{adp}")
            mapped_mod = _map_module_name(mod_name)
            w_key = f"{mod_name}.base_layer.weight"
            b_key = f"{mod_name}.base_layer.bias"
            w_raw = raw_state.pop(w_key).detach().to(device="cpu")
            for adp in getattr(mod, "active_adapters", list(mod.lora_A.keys())):
                a_key = f"{mod_name}.lora_A.{adp}.weight"
                lb_key = f"{mod_name}.lora_B.{adp}.weight"
                if a_key in raw_state and lb_key in raw_state:
                    la = raw_state.pop(a_key).to(device="cpu", dtype=torch.float32)
                    lb = raw_state.pop(lb_key).to(device="cpu", dtype=torch.float32)
                    w_raw = w_raw + ((float(mod.scaling[adp]) * lb) @ la).to(dtype=w_raw.dtype)
            weight = w_raw.to(device=compute_dev)
            del w_raw
            packed_state[f"{mapped_mod}.weight"] = weight.to(dtype=dtype).cpu().contiguous()
            del weight
            if mod.base_layer.bias is not None and b_key in raw_state:
                packed_state[f"{mapped_mod}.bias"] = raw_state.pop(b_key).detach().to(dtype=dtype).cpu().contiguous()
            ignore_targets.append(mapped_mod)

    for raw_mod_name, mod in model.named_modules():
        if hasattr(mod, "_checkpoint_wrapped_module"):
            continue
        mod_name = _clean_wrapper_segments(raw_mod_name)
        if any(mod_name == p or mod_name.startswith(f"{p}.") for p in lora_wrapper_prefixes):
            continue
        if isinstance(mod, QuantLinear):
            mapped_mod = _map_module_name(mod_name)
            w_key = f"{mod_name}.weight" if mod_name else "weight"
            b_key = f"{mod_name}.bias" if mod_name else "bias"
            weight = raw_state.pop(w_key, mod.weight)
            bias = raw_state.pop(b_key, mod.bias) if mod.bias is not None else None
            wq = (
                _cpu_quantizer_for_export(mod.weight_quantizer, raw_state, f"{mod_name}.weight_quantizer")
                if has_dtensor
                else mod.weight_quantizer
            )
            iq = (
                _cpu_quantizer_for_export(mod.input_quantizer, raw_state, f"{mod_name}.input_quantizer")
                if has_dtensor
                else mod.input_quantizer
            )
            assert wq is not None
            tensors, spec = pack_linear_tensors(
                _strip_peft_prefix(mod_name),
                weight,
                bias,
                wq,
                iq,
                tensor_prefix=mapped_mod,
                dtype=dtype,
                promote_to_cuda=True,
            )
            packed_state.update(tensors)
            handled_module_prefixes.add(mod_name)
            if spec is not None:
                layer_schemes[mapped_mod] = spec
            else:
                ignore_targets.append(mapped_mod)
        elif isinstance(mod, QuantFusedMoEExperts):
            mapped_mod = _map_module_name(mod_name)
            up_key = f"{mod_name}.gate_up_proj" if mod.has_gate else f"{mod_name}.up_proj"
            dn_key = f"{mod_name}.down_proj"
            gu_raw = raw_state.pop(up_key).detach() if up_key in raw_state else mod.effective_gate_up_weight().detach()
            dn_raw = raw_state.pop(dn_key).detach() if dn_key in raw_state else mod.effective_down_weight().detach()
            if mod.has_lora:
                gua_k, gub_k = f"{mod_name}.lora_gate_up_A", f"{mod_name}.lora_gate_up_B"
                dna_k, dnb_k = f"{mod_name}.lora_down_A", f"{mod_name}.lora_down_B"
                if gua_k in raw_state and gub_k in raw_state:
                    gu_a = raw_state.pop(gua_k).to(device="cpu", dtype=torch.float32)
                    gu_b = raw_state.pop(gub_k).to(device="cpu", dtype=torch.float32)
                    gu_delta = torch.bmm(float(mod.lora_scaling) * gu_b, gu_a)
                    if mod.is_transposed:
                        gu_delta = gu_delta.transpose(1, 2)
                    gu_raw = gu_raw.to(device="cpu") + gu_delta.to(dtype=gu_raw.dtype)
                    del gu_a, gu_b, gu_delta
                if dna_k in raw_state and dnb_k in raw_state:
                    dn_a = raw_state.pop(dna_k).to(device="cpu", dtype=torch.float32)
                    dn_b = raw_state.pop(dnb_k).to(device="cpu", dtype=torch.float32)
                    dn_delta = torch.bmm(float(mod.lora_scaling) * dn_b, dn_a)
                    if mod.is_transposed:
                        dn_delta = dn_delta.transpose(1, 2)
                    dn_raw = dn_raw.to(device="cpu") + dn_delta.to(dtype=dn_raw.dtype)
                    del dn_a, dn_b, dn_delta
            gu_w = gu_raw.to(device=compute_dev)
            dn_w = dn_raw.to(device=compute_dev)
            del gu_raw, dn_raw
            gu_wq = (
                _cpu_quantizer_for_export(
                    mod.gate_up_weight_quantizer, raw_state, f"{mod_name}.gate_up_weight_quantizer"
                )
                if has_dtensor
                else mod.gate_up_weight_quantizer
            )
            gu_iq = (
                _cpu_quantizer_for_export(mod.gate_up_input_quantizer, raw_state, f"{mod_name}.gate_up_input_quantizer")
                if has_dtensor
                else mod.gate_up_input_quantizer
            )
            dn_wq = (
                _cpu_quantizer_for_export(mod.down_weight_quantizer, raw_state, f"{mod_name}.down_weight_quantizer")
                if has_dtensor
                else mod.down_weight_quantizer
            )
            dn_iq = (
                _cpu_quantizer_for_export(mod.down_input_quantizer, raw_state, f"{mod_name}.down_input_quantizer")
                if has_dtensor
                else mod.down_input_quantizer
            )
            assert gu_wq is not None and dn_wq is not None
            handled_module_prefixes.add(mod_name)
            if mod.is_transposed:
                gu_w = gu_w.transpose(1, 2).contiguous()
                dn_w = dn_w.transpose(1, 2).contiguous()

            up_b_key = f"{mod_name}.gate_up_proj_bias" if mod.has_gate else f"{mod_name}.up_proj_bias"
            dn_b_key = f"{mod_name}.down_proj_bias"
            gu_bias_raw: Optional[torch.Tensor] = None
            dn_bias_raw: Optional[torch.Tensor] = None
            if mod.has_bias:
                gu_bias_attr = getattr(mod, "gate_up_proj_bias" if mod.has_gate else "up_proj_bias", None)
                dn_bias_attr = getattr(mod, "down_proj_bias", None)
                gu_bias_raw = raw_state.pop(up_b_key, gu_bias_attr)
                dn_bias_raw = raw_state.pop(dn_b_key, dn_bias_attr)

            def _batch_pack_moe_3d(
                w_3d: torch.Tensor,
                b_2d: Optional[torch.Tensor],
                proj_suffix: str,
                wq_i: TensorQuantizer,
                iq_i: Optional[TensorQuantizer],
            ) -> bool:
                if not wq_i.is_enabled or wq_i.format.name not in ("mxfp4", "mxfp8"):
                    return False
                w_had_i = int(wq_i.hadamard_block_size or 0)
                i_had_i = int(iq_i.hadamard_block_size or 0) if (iq_i is not None and iq_i.is_enabled) else 0
                if w_had_i > 1 or i_had_i > 1:
                    raise NotImplementedError(
                        f"compressed_tensors export for {mod_name!r} is not supported when hadamard_block_size > 1 "
                        f"(got weight={w_had_i}, input={i_had_i})."
                    )
                fmt_i = wq_i.format.name
                pk_3d = pack_weight(wq_i.preprocess_weight_for_export(w_3d), fmt_i)
                assert pk_3d.scale is not None
                data_cpu = pk_3d.data.cpu().contiguous()
                scale_cpu = pk_3d.scale.cpu().contiguous()
                in_en = iq_i is not None and iq_i.is_enabled and iq_i.format.name != "bf16"
                ref_prefix = f"{mapped_mod}.0.{proj_suffix}"
                ref_tensors, ref_spec = pack_linear_tensors(
                    f"{_strip_peft_prefix(mod_name)}.0.{proj_suffix}",
                    w_3d[0],
                    None,
                    wq_i,
                    iq_i if in_en else None,
                    tensor_prefix=ref_prefix,
                    dtype=dtype,
                    promote_to_cuda=True,
                )
                assert ref_spec is not None
                data_suffix = "weight_packed" if fmt_i == "mxfp4" else "weight"
                extra_suffixes = {
                    k[len(ref_prefix) + 1 :]: v.cpu().contiguous()
                    for k, v in ref_tensors.items()
                    if k not in (f"{ref_prefix}.{data_suffix}", f"{ref_prefix}.weight_scale")
                }
                for e_idx in range(mod.num_experts):
                    proj_mod = f"{mapped_mod}.{e_idx}.{proj_suffix}"
                    packed_state[f"{proj_mod}.{data_suffix}"] = data_cpu[e_idx].contiguous()
                    packed_state[f"{proj_mod}.weight_scale"] = scale_cpu[e_idx].contiguous()
                    if b_2d is not None:
                        packed_state[f"{proj_mod}.bias"] = b_2d[e_idx].detach().to(dtype=dtype).cpu().contiguous()
                    for extra_k, extra_v in extra_suffixes.items():
                        packed_state[f"{proj_mod}.{extra_k}"] = extra_v.clone()
                    layer_schemes[proj_mod] = ref_spec
                return True

            if mod.has_gate:
                gate_3d, up_3d = gu_w.chunk(2, dim=1)
                if gu_bias_raw is not None:
                    gate_b, up_b = gu_bias_raw.detach().chunk(2, dim=-1)
                else:
                    gate_b, up_b = None, None
                up_3d_list: list[tuple[str, torch.Tensor, Optional[torch.Tensor]]] = [
                    ("gate_proj", gate_3d.contiguous(), gate_b),
                    ("up_proj", up_3d.contiguous(), up_b),
                ]
            else:
                up_3d_list = [("up_proj", gu_w, gu_bias_raw.detach() if gu_bias_raw is not None else None)]

            for proj_suffix, proj_3d, proj_b in up_3d_list:
                if not _batch_pack_moe_3d(proj_3d, proj_b, proj_suffix, gu_wq, gu_iq):
                    for e_idx in range(mod.num_experts):
                        proj_mod = f"{mapped_mod}.{e_idx}.{proj_suffix}"
                        tensors, spec = pack_linear_tensors(
                            f"{_strip_peft_prefix(mod_name)}.{e_idx}.{proj_suffix}",
                            proj_3d[e_idx],
                            proj_b[e_idx] if proj_b is not None else None,
                            gu_wq,
                            gu_iq,
                            tensor_prefix=proj_mod,
                            dtype=dtype,
                            promote_to_cuda=True,
                        )
                        packed_state.update(tensors)
                        if spec is not None:
                            layer_schemes[proj_mod] = spec
                        else:
                            ignore_targets.append(proj_mod)

            dn_b_2d = dn_bias_raw.detach() if dn_bias_raw is not None else None
            if not _batch_pack_moe_3d(dn_w, dn_b_2d, "down_proj", dn_wq, dn_iq):
                for e_idx in range(mod.num_experts):
                    dn_mod = f"{mapped_mod}.{e_idx}.down_proj"
                    tensors_dn, spec_dn = pack_linear_tensors(
                        f"{_strip_peft_prefix(mod_name)}.{e_idx}.down_proj",
                        dn_w[e_idx],
                        dn_b_2d[e_idx] if dn_b_2d is not None else None,
                        dn_wq,
                        dn_iq,
                        tensor_prefix=dn_mod,
                        dtype=dtype,
                        promote_to_cuda=True,
                    )
                    packed_state.update(tensors_dn)
                    if spec_dn is not None:
                        layer_schemes[dn_mod] = spec_dn
                    else:
                        ignore_targets.append(dn_mod)
            del gu_w, dn_w
        elif isinstance(mod, nn.Linear):
            mapped_mod = _map_module_name(mod_name)
            ignore_targets.append(mapped_mod)

    # Copy all remaining non-quantizer parameters/buffers (embeddings, norms, unquantized linears, etc.)
    for key, val in raw_state.items():
        if any(m in f".{key}" for m in QUANTIZER_BUFFER_MARKERS) or ".moe_" in f".{key}" or ".lora_" in f".{key}":
            continue
        mod_prefix = key.rsplit(".", 1)[0] if "." in key else ""
        if mod_prefix in handled_module_prefixes:
            continue
        mapped_key = _map_tensor_key(key)
        tensor = val.detach()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        packed_state[mapped_key] = tensor.cpu().contiguous()

    if extra_ignore:
        ignore_targets.extend(extra_ignore)

    quant_cfg = build_compressed_tensors_config(layer_schemes, ignore_targets=ignore_targets)
    return packed_state, quant_cfg


__all__ = [
    "LayerSchemeSpec",
    "build_compressed_tensors_config",
    "dequantize_compressed_tensors_layer",
    "pack_linear_tensors",
    "pack_model_to_compressed_tensors",
]
