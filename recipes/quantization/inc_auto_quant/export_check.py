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
"""Deterministic post-export checkpoint repair, fake-quantization guard, and scale spot-check."""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

_SCALE_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_global_scale",
    ".scales",
    ".input_scale",
    ".act_scale",
)
_QUANT_TENSOR_SUFFIXES = (
    ".qweight",
    ".weight_packed",
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_global_scale",
    ".scales",
    ".qzeros",
    ".weight_zero_point",
)
_LOW_BIT_DTYPES = frozenset({"F8_E4M3", "F8_E5M2", "F4", "I8", "U8", "I32", "U32", "I4", "U4"})
_FLOAT_DTYPE_SPECS: dict[str, tuple[int, str]] = {
    "F32": (4, "f32"),
    "F16": (2, "f16"),
    "BF16": (2, "bf16"),
    "F64": (8, "f64"),
}
_FUSED_GROUPS: tuple[tuple[str, ...], ...] = (
    ("q_proj", "k_proj", "v_proj"),
    ("gate_proj", "up_proj"),
)
_EXPORT_OWNED_CONFIG_KEYS = frozenset({"quantization_config", "torch_dtype", "dtype", "_name_or_path"})
_LAYER_PROJ_RE = re.compile(r"^(.*\b(?:layers|blocks|h)\.\d+\.[^.]+)\.(q_proj|k_proj|v_proj|gate_proj|up_proj)\.(.+)$")
_MXFP_GROUP_FORMATS = frozenset({"mxfp4-pack-quantized", "mxfp8-quantized"})


def _mxfp_group_formats(qcfg: Mapping[str, Any]) -> set[str]:
    formats: set[str] = set()
    raw_groups = qcfg.get("config_groups")
    if isinstance(raw_groups, Mapping):
        for group in raw_groups.values():
            if isinstance(group, Mapping) and isinstance(group.get("format"), str) and group["format"]:
                formats.add(group["format"])
    top = qcfg.get("format")
    if isinstance(top, str) and top and top != "mixed-precision":
        formats.add(top)
    return formats


def _check_mxfp_scale_layout(
    tensor_meta: Mapping[str, tuple[str, tuple[int, ...]]], formats: set[str]
) -> list[dict[str, str]]:
    """Check that MXFP weight/scale dtypes and group shapes match the declared format.

    Mirrors the real-world failure where a block-FP8 source was passed through
    unchanged while the exported config claimed ``mxfp8-quantized`` (scale stayed
    F32 block-128 instead of U8 group-32).
    """

    issues: list[dict[str, str]] = []
    if "mxfp8-quantized" in formats:
        for name, (dtype, shape) in sorted(tensor_meta.items()):
            if not name.endswith(".weight_scale"):
                continue
            module = name[: -len(".weight_scale")]
            weight = tensor_meta.get(module + ".weight")
            if weight is None:
                continue
            weight_dtype, weight_shape = weight
            problem = None
            if dtype != "U8":
                problem = f"mxfp8 weight_scale dtype is {dtype}, expected U8 (E8M0)"
            elif weight_dtype != "F8_E4M3":
                problem = f"mxfp8 weight dtype is {weight_dtype}, expected F8_E4M3"
            elif len(shape) == 2 and len(weight_shape) == 2:
                expected_cols = (weight_shape[-1] + 31) // 32
                if shape[0] != weight_shape[0] or shape[-1] != expected_cols:
                    problem = (
                        f"mxfp8 weight_scale shape {list(shape)} does not match weight {list(weight_shape)} "
                        f"(expected [out, ceil(in/32)] = [{weight_shape[0]}, {expected_cols}])"
                    )
            if problem:
                issues.append({"kind": "scale_layout_mismatch", "detail": f"{module}: {problem}"})
    if "mxfp4-pack-quantized" in formats:
        for name, (dtype, shape) in sorted(tensor_meta.items()):
            if not name.endswith(".weight_packed"):
                continue
            module = name[: -len(".weight_packed")]
            scale = tensor_meta.get(module + ".weight_scale")
            problem = None
            if dtype != "U8":
                problem = f"mxfp4 weight_packed dtype is {dtype}, expected U8"
            elif scale is None:
                problem = "mxfp4 module is missing weight_scale"
            else:
                scale_dtype, scale_shape = scale
                if scale_dtype != "U8":
                    problem = f"mxfp4 weight_scale dtype is {scale_dtype}, expected U8 (E8M0)"
                elif len(shape) == 2 and len(scale_shape) == 2:
                    expected_cols = (shape[-1] + 15) // 16
                    if scale_shape[0] != shape[0] or scale_shape[-1] != expected_cols:
                        problem = (
                            f"mxfp4 weight_scale shape {list(scale_shape)} does not match packed weight "
                            f"{list(shape)} (expected [{shape[0]}, {expected_cols}])"
                        )
            if problem:
                issues.append({"kind": "scale_layout_mismatch", "detail": f"{module}: {problem}"})
    return issues


def _read_safetensors_raw_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"truncated safetensors prefix: {path}")
        (header_size,) = struct.unpack("<Q", prefix)
        raw = stream.read(header_size)
        if len(raw) != header_size:
            raise ValueError(f"truncated safetensors header: {path}")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError(f"safetensors header is not an object: {path}")
    return header, 8 + header_size


def decode_float_elements(raw_bytes: bytes, dtype: str, *, max_elements: int = 4096) -> list[float]:
    """Decode up to *max_elements* float values from raw little-endian safetensors bytes."""
    spec = _FLOAT_DTYPE_SPECS.get(dtype)
    if spec is None:
        return []
    elem_bytes, kind = spec
    total_elems = len(raw_bytes) // elem_bytes
    if total_elems <= 0:
        return []
    count = min(total_elems, max_elements)
    clipped = raw_bytes[: count * elem_bytes]
    if kind == "f32":
        return list(struct.unpack(f"<{count}f", clipped))
    if kind == "f64":
        return list(struct.unpack(f"<{count}d", clipped))
    if kind == "f16":
        return list(struct.unpack(f"<{count}e", clipped))
    # bf16: shift 16-bit pattern into upper half of IEEE-754 binary32.
    u16_values = struct.unpack(f"<{count}H", clipped)
    f32_packed = struct.pack(f"<{count}I", *(val << 16 for val in u16_values))
    return list(struct.unpack(f"<{count}f", f32_packed))


def spot_check_scale_tensors(
    checkpoint: str | Path,
    *,
    max_tensors: int = 64,
    max_elements: int = 4096,
) -> list[dict[str, str]]:
    """Pure-Python numerical spot-check for NaN/Inf or all-zero quantization scale tensors."""
    root = Path(checkpoint).expanduser()
    if not root.is_dir():
        return []
    issues: list[dict[str, str]] = []
    checked = 0
    for shard in sorted(root.glob("*.safetensors")):
        if checked >= max_tensors:
            break
        try:
            header, data_base = _read_safetensors_raw_header(shard)
        except (OSError, ValueError, struct.error):
            continue
        scale_items = [
            (name, entry)
            for name, entry in sorted(header.items())
            if name != "__metadata__"
            and isinstance(entry, Mapping)
            and name.endswith(_SCALE_SUFFIXES)
            and str(entry.get("dtype")) in _FLOAT_DTYPE_SPECS
        ]
        if not scale_items:
            continue
        try:
            with shard.open("rb") as stream:
                for name, entry in scale_items:
                    if checked >= max_tensors:
                        break
                    offsets = entry.get("data_offsets")
                    dtype = str(entry.get("dtype"))
                    shape = entry.get("shape")
                    if (
                        not isinstance(offsets, list)
                        or len(offsets) != 2
                        or not isinstance(shape, list)
                        or math.prod(int(d) for d in shape) == 0
                    ):
                        continue
                    start, end = int(offsets[0]), int(offsets[1])
                    if end <= start:
                        continue
                    elem_bytes = _FLOAT_DTYPE_SPECS[dtype][0]
                    read_len = min(end - start, max_elements * elem_bytes)
                    stream.seek(data_base + start)
                    chunk = stream.read(read_len)
                    values = decode_float_elements(chunk, dtype, max_elements=max_elements)
                    if not values:
                        continue
                    checked += 1
                    if any(math.isnan(val) or math.isinf(val) for val in values):
                        issues.append(
                            {
                                "kind": "invalid_scale_tensor",
                                "detail": f"{name} in {shard.name} contains NaN or Inf scale values",
                            }
                        )
                    elif end - start <= max_elements * elem_bytes and all(val == 0.0 for val in values):
                        issues.append(
                            {
                                "kind": "invalid_scale_tensor",
                                "detail": f"{name} in {shard.name} is all-zero",
                            }
                        )
        except OSError:
            continue
    return issues


def _is_ignored_scheme_entry(entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    bits = entry.get("bits")
    data_type = str(entry.get("data_type") or "").lower()
    if isinstance(bits, (int, float)) and bits >= 16:
        return True
    return data_type in {"fp16", "bf16", "fp32", "float16", "bfloat16", "float32"}


def check_quantized_export_semantics(checkpoint: str | Path) -> list[dict[str, str]]:
    """Audit quantized checkpoint semantics: fake-quantization guard and vLLM fused-group consistency."""
    root = Path(checkpoint).expanduser()
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return []
    try:
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(config, Mapping):
        return []

    qcfg = config.get("quantization_config")
    if not isinstance(qcfg, Mapping) or not qcfg:
        return []

    issues: list[dict[str, str]] = []
    tensor_dtypes: dict[str, str] = {}
    tensor_meta: dict[str, tuple[str, tuple[int, ...]]] = {}
    for shard in sorted(root.glob("*.safetensors")):
        try:
            header, _ = _read_safetensors_raw_header(shard)
        except (OSError, ValueError, struct.error):
            continue
        for name, entry in header.items():
            if name != "__metadata__" and isinstance(entry, Mapping) and isinstance(entry.get("dtype"), str):
                tensor_dtypes[name] = entry["dtype"]
                raw_shape = entry.get("shape")
                shape = tuple(int(dim) for dim in raw_shape) if isinstance(raw_shape, list) else ()
                tensor_meta[name] = (entry["dtype"], shape)

    if tensor_dtypes:
        has_quant_tensor = any(
            name.endswith(_QUANT_TENSOR_SUFFIXES) or (name.endswith(".weight") and dtype in _LOW_BIT_DTYPES)
            for name, dtype in tensor_dtypes.items()
        )
        if not has_quant_tensor:
            issues.append(
                {
                    "kind": "zero_packed_layers",
                    "detail": (
                        "config.json declares quantization_config, but safetensors shards contain "
                        "0 packed/scaled/low-bit quantized tensors"
                    ),
                }
            )

    extra_cfg = qcfg.get("extra_config")
    if isinstance(extra_cfg, Mapping) and extra_cfg:
        by_parent: dict[str, dict[str, Any]] = {}
        for key, entry in extra_cfg.items():
            if not isinstance(key, str) or "." not in key:
                continue
            parent, leaf = key.rsplit(".", 1)
            by_parent.setdefault(parent, {})[leaf] = entry
        for parent, members in sorted(by_parent.items()):
            for group in _FUSED_GROUPS:
                present = [proj for proj in group if proj in members]
                if len(present) < 2:
                    continue
                ignored_flags = {proj: _is_ignored_scheme_entry(members[proj]) for proj in present}
                scheme_sigs = {
                    proj: (
                        json.dumps(dict(members[proj]), sort_keys=True, separators=(",", ":"))
                        if isinstance(members[proj], Mapping)
                        else str(members[proj])
                    )
                    for proj in present
                }
                if len(set(ignored_flags.values())) > 1 or len(set(scheme_sigs.values())) > 1:
                    issues.append(
                        {
                            "kind": "fused_projection_mismatch",
                            "detail": (
                                f"{parent}.{{{','.join(present)}}} has incompatible fused projection schemes "
                                f"in extra_config: {scheme_sigs}"
                            ),
                        }
                    )

    # Physical safetensors fused-sibling layout check (catches mismatched suffixes/dtypes even if extra_config is absent).
    physical_groups: dict[str, dict[str, dict[str, str]]] = {}
    for name, dtype in tensor_dtypes.items():
        match = _LAYER_PROJ_RE.match(name)
        if not match:
            continue
        prefix, proj, suffix = match.groups()
        physical_groups.setdefault(prefix, {}).setdefault(proj, {})[suffix] = dtype

    for prefix, projs in sorted(physical_groups.items()):
        for group in _FUSED_GROUPS:
            present = [proj for proj in group if proj in projs]
            if len(present) < 2:
                continue
            signatures = {
                proj: tuple(sorted((suffix, dtype) for suffix, dtype in projs[proj].items() if suffix != "bias"))
                for proj in present
            }
            if len(set(signatures.values())) > 1:
                issues.append(
                    {
                        "kind": "fused_projection_mismatch",
                        "detail": (
                            f"{prefix}.{{{','.join(present)}}} has mismatched physical tensor layouts "
                            f"across fused projections: { {k: list(v) for k, v in signatures.items()} }"
                        ),
                    }
                )
                break

    formats = _mxfp_group_formats(qcfg)
    if formats and formats <= _MXFP_GROUP_FORMATS:
        issues.extend(_check_mxfp_scale_layout(tensor_meta, formats))

    return issues


def _restore_structural_fields(source_cfg: Mapping[str, Any], export_cfg: dict[str, Any]) -> list[str]:
    restored: list[str] = []
    for key, src_val in source_cfg.items():
        if key in _EXPORT_OWNED_CONFIG_KEYS:
            continue
        if key not in export_cfg:
            export_cfg[key] = copy.deepcopy(src_val)
            restored.append(key)
        elif isinstance(src_val, Mapping) and isinstance(export_cfg.get(key), dict):
            sub_export = export_cfg[key]
            for sub_key, sub_val in src_val.items():
                if sub_key in _EXPORT_OWNED_CONFIG_KEYS:
                    continue
                if sub_key not in sub_export or (
                    sub_key in {"layer_types", "rope_scaling", "auto_map"} and sub_export.get(sub_key) != sub_val
                ):
                    sub_export[sub_key] = copy.deepcopy(sub_val)
                    restored.append(f"{key}.{sub_key}")
        elif key in {"auto_map", "architectures", "model_type", "rope_scaling"} and export_cfg.get(key) != src_val:
            export_cfg[key] = copy.deepcopy(src_val)
            restored.append(key)
    return restored


def _fill_fused_gate_up_gaps(export_cfg: dict[str, Any]) -> list[str]:
    qcfg = export_cfg.get("quantization_config")
    if not isinstance(qcfg, dict):
        return []
    extra = qcfg.get("extra_config")
    if not isinstance(extra, dict):
        return []
    added: list[str] = []
    for key in list(extra.keys()):
        if not key.endswith(".gate_proj"):
            continue
        prefix = key[: -len(".gate_proj")]
        up_key = f"{prefix}.up_proj"
        fused_key = f"{prefix}.gate_up_proj"
        if up_key in extra and fused_key not in extra and extra[key] == extra[up_key]:
            extra[fused_key] = copy.deepcopy(extra[key])
            added.append(fused_key)
    return sorted(added)


def _retarget_lm_head_for_vllm(qcfg: Any) -> bool:
    """Rewrite an exact ``lm_head`` compressed-tensors target to ``re:.*lm_head.*``.

    vLLM registers the LM head under a ``language_model.`` prefix for multimodal
    wrappers (e.g. Qwen3.5 VL: ``language_model.lm_head``), so an exact-name
    target matches nothing: the head stays unquantized and weight loading fails
    with ``There is no module or parameter named 'lm_head.weight_packed'``. The
    regex matches both the plain and the prefixed runtime names.
    """
    if not isinstance(qcfg, dict):
        return False
    changed = False
    groups = qcfg.get("config_groups")
    if not isinstance(groups, dict):
        return False
    for group in groups.values():
        if not isinstance(group, dict):
            continue
        targets = group.get("targets")
        if not isinstance(targets, list):
            continue
        for idx, target in enumerate(targets):
            if target == "lm_head":
                targets[idx] = "re:.*lm_head.*"
                changed = True
    return changed


@dataclass(frozen=True)
class ExportRepairReceipt:
    repaired: bool
    checkpoint: str
    actions: tuple[str, ...] = ()
    action_details: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "repaired": self.repaired,
            "checkpoint": self.checkpoint,
            "actions": list(self.actions),
            "action_details": [copy.deepcopy(item) for item in self.action_details],
        }


def repair_exported_checkpoint(
    source_model: str | Path | None,
    export_dir: str | Path,
    *,
    receipt_path: Path | None = None,
) -> ExportRepairReceipt:
    """Deterministically repair benign AutoRound export quirks before checkpoint audit.

    Repairs applied (when safe and verifiable):
    1. Restore structural ``config.json`` fields stripped by AutoRound while keeping ``quantization_config``.
    2. Fill ``*.gate_up_proj`` in ``quantization_config.extra_config`` when ``gate_proj`` and ``up_proj`` match.
    3. Rewrite an exact ``lm_head`` compressed-tensors target to ``re:.*lm_head.*`` so vLLM
       binds the quantized head under its runtime name (multimodal wrappers register
       ``language_model.lm_head``).
    4. Normalize ``model.safetensors.index.json`` ``metadata.total_size`` to exact integer shard payload bytes.
    5. Copy missing ``chat_template.jinja`` from local *source_model* so vLLM/Thinking detection stays consistent.
    """
    root = Path(export_dir).expanduser().resolve()
    actions: list[dict[str, Any]] = []
    if not root.is_dir():
        return ExportRepairReceipt(repaired=False, checkpoint=str(root))

    src_root = Path(str(source_model)).expanduser() if source_model else None
    src_is_local = bool(src_root and src_root.is_dir())

    cfg_path = root / "config.json"
    if cfg_path.is_file():
        try:
            export_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            export_cfg = None
        if isinstance(export_cfg, dict) and isinstance(export_cfg.get("quantization_config"), dict):
            original_bytes = cfg_path.read_bytes()
            restored_keys: list[str] = []
            if src_is_local and src_root is not None and (src_root / "config.json").is_file():
                try:
                    source_cfg = json.loads((src_root / "config.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    source_cfg = None
                if isinstance(source_cfg, Mapping):
                    restored_keys = _restore_structural_fields(source_cfg, export_cfg)
            added_fused = _fill_fused_gate_up_gaps(export_cfg)
            retargeted_lm_head = _retarget_lm_head_for_vllm(export_cfg.get("quantization_config"))
            if restored_keys or added_fused or retargeted_lm_head:
                if receipt_path is not None:
                    receipt_path.parent.mkdir(parents=True, exist_ok=True)
                    (receipt_path.parent / "config.json.autoround.bak").write_bytes(original_bytes)
                cfg_path.write_text(json.dumps(export_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                if restored_keys:
                    actions.append({"kind": "restore_config_structure", "keys": restored_keys})
                if added_fused:
                    actions.append({"kind": "fill_fused_gate_up_extra_config", "count": len(added_fused)})
                if retargeted_lm_head:
                    actions.append({"kind": "retarget_lm_head_for_vllm", "target": "re:.*lm_head.*"})

    # Keep a standalone quantization_config.json (if the exporter wrote one)
    # consistent with the retargeted config.json.
    standalone_qc_path = root / "quantization_config.json"
    if standalone_qc_path.is_file():
        try:
            standalone_qc = json.loads(standalone_qc_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            standalone_qc = None
        if isinstance(standalone_qc, dict) and _retarget_lm_head_for_vllm(standalone_qc):
            standalone_qc_path.write_text(
                json.dumps(standalone_qc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            actions.append({"kind": "retarget_lm_head_for_vllm", "file": "quantization_config.json"})

    index_path = root / "model.safetensors.index.json"
    shards = sorted(root.glob("*.safetensors"))
    if index_path.is_file() and shards:
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            index_data = None
        if isinstance(index_data, dict) and isinstance(index_data.get("weight_map"), dict):
            referenced = {
                shard_name
                for shard_name in index_data["weight_map"].values()
                if isinstance(shard_name, str) and (root / shard_name).is_file()
            }
            if referenced and len(referenced) == len(set(index_data["weight_map"].values())):
                payload_sum = 0
                ok = True
                for shard_name in sorted(referenced):
                    shard_file = root / shard_name
                    try:
                        _, data_base = _read_safetensors_raw_header(shard_file)
                        payload_sum += shard_file.stat().st_size - data_base
                    except (OSError, ValueError, struct.error):
                        ok = False
                        break
                if ok:
                    meta = index_data.get("metadata")
                    if not isinstance(meta, dict):
                        meta = {}
                        index_data["metadata"] = meta
                    old_total = meta.get("total_size")
                    if old_total is None or type(old_total) is not int or old_total != payload_sum:
                        meta["total_size"] = payload_sum
                        index_path.write_text(json.dumps(index_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                        actions.append(
                            {
                                "kind": "repair_index_total_size",
                                "old_total_size": old_total,
                                "new_total_size": payload_sum,
                            }
                        )

    if src_is_local and src_root is not None:
        src_jinja = src_root / "chat_template.jinja"
        dst_jinja = root / "chat_template.jinja"
        if src_jinja.is_file() and not dst_jinja.is_file():
            shutil.copy2(src_jinja, dst_jinja)
            actions.append({"kind": "copy_chat_template_jinja", "file": "chat_template.jinja"})

    receipt = ExportRepairReceipt(
        repaired=bool(actions),
        checkpoint=str(root),
        actions=tuple(str(item["kind"]) for item in actions),
        action_details=tuple(actions),
    )
    if actions and receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt
