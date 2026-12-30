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

import copy
import hashlib
import json
import math
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from inc_auto_quant.contracts import config_sha256, sha256_bytes

MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_JSON_BYTES = 16 * 1024 * 1024
_DTYPE_BITS = {
    **dict.fromkeys(("BOOL", "I8", "U8", "F8_E4M3", "F8_E5M2", "F8_E8M0", "F8_E4M3FN"), 8),
    **dict.fromkeys(("I16", "U16", "F16", "BF16"), 16),
    **dict.fromkeys(("I32", "U32", "F32"), 32),
    **dict.fromkeys(("I64", "U64", "F64"), 64),
    "F4": 4,
    "F4_E2M1": 4,
}
_FAMILY_ORDER = (
    "routed_experts",
    "shared_expert",
    "dense_mlp",
    "attention",
    "router",
    "embedding",
    "lm_head",
    "vision",
    "mtp",
    "ple",
    "hyper_connection",
    "indexer",
    "engram",
    "compressor",
    "norms",
    "other",
)
_MOE_KEYS = ("num_experts_per_tok", "n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts")
_NUMERIC = re.compile(r"\.\d+\.")
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
#: Default number of remote safetensors headers to read via HTTP Range. Large
#: checkpoints (DeepSeek/GLM/Hy4) commonly have 48-245 shards; header-only
#: inspection is cheap per shard, while stopping early leaves the inspection
#: ``needs_review`` (``remote_header_coverage_partial``).
DEFAULT_MAX_REMOTE_HEADERS = 512


class InspectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "dtype": self.dtype, "shape": list(self.shape)}


@dataclass(frozen=True)
class ModuleFamily:
    name: str
    tensor_count: int
    parameter_count: int
    dtypes: tuple[str, ...]
    example_shapes: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tensor_count": self.tensor_count,
            "parameter_count": self.parameter_count,
            "dtypes": list(self.dtypes),
            "example_shapes": [list(shape) for shape in self.example_shapes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModuleFamily":
        return cls(
            name=data["name"],
            tensor_count=data["tensor_count"],
            parameter_count=data["parameter_count"],
            dtypes=tuple(data["dtypes"]),
            example_shapes=tuple(tuple(shape) for shape in data["example_shapes"]),
        )


@dataclass(frozen=True)
class AnalysisContext:
    model: str
    revision: str
    config: dict[str, Any]
    tensors: tuple[TensorInfo, ...]
    source_fingerprint: str


@dataclass(frozen=True)
class AnalysisContribution:
    module_families: tuple[ModuleFamily, ...] = ()
    capabilities: Mapping[str, str] = field(default_factory=dict)
    unknowns: tuple[str, ...] = ()
    needs_review: bool | None = None


class AnalysisProvider(Protocol):
    def analyze(self, context: AnalysisContext) -> AnalysisContribution: ...


@dataclass(frozen=True)
class ModelInspection:
    revision: str
    source_fingerprint: str
    status: str
    unknowns: tuple[str, ...]
    module_families: tuple[ModuleFamily, ...]
    capabilities: dict[str, str]
    advisor: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "revision": self.revision,
            "source_fingerprint": self.source_fingerprint,
            "status": self.status,
            "unknowns": list(self.unknowns),
            "module_families": [family.to_dict() for family in self.module_families],
            "capabilities": dict(sorted(self.capabilities.items())),
        }
        if self.advisor is not None:
            result["advisor"] = self.advisor
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelInspection":
        return cls(
            revision=data["revision"],
            source_fingerprint=data["source_fingerprint"],
            status=data["status"],
            unknowns=tuple(data["unknowns"]),
            module_families=tuple(ModuleFamily.from_dict(item) for item in data["module_families"]),
            capabilities=dict(data["capabilities"]),
            advisor=copy.deepcopy(data.get("advisor")) if data.get("advisor") is not None else None,
        )


@dataclass(frozen=True)
class CheckpointReport:
    status: str
    checkpoint: str
    payload_bytes: int
    disk_bytes: int
    shards: int
    tensor_count: int
    issues: tuple[dict[str, Any], ...] = ()
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "schema_version": 1,
            "status": self.status,
            "checkpoint": self.checkpoint,
            "payload_bytes": self.payload_bytes,
            "disk_bytes": self.disk_bytes,
            "shards": self.shards,
            "tensor_count": self.tensor_count,
            "issues": list(self.issues),
        }
        if self.reason is not None:
            result["reason"] = self.reason
        return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) > MAX_JSON_BYTES:
        raise InspectionError(f"JSON exceeds size limit: {path}")
    payload = json.loads(data, object_pairs_hook=_unique_object)
    if not isinstance(payload, dict):
        raise InspectionError(f"expected JSON object: {path}")
    return payload, data


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], bytes]:
    with Path(path).open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise InspectionError(f"truncated safetensors prefix: {path}")
        (size,) = struct.unpack("<Q", prefix)
        if not size or size > MAX_HEADER_BYTES:
            raise InspectionError(f"invalid safetensors header size: {size}")
        raw = stream.read(size)
    if len(raw) != size:
        raise InspectionError(f"truncated safetensors header: {path}")
    try:
        header = json.loads(raw, object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise InspectionError(f"invalid safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise InspectionError(f"safetensors header is not an object: {path}")
    return header, raw


def _header_tensors(header: dict[str, Any], allowed: set[str] | None = None) -> list[TensorInfo]:
    tensors = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise InspectionError(f"invalid tensor entry: {name}")
        if allowed is not None and name not in allowed:
            continue
        shape = entry.get("shape")
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise InspectionError(f"invalid shape for tensor {name}")
        dtype = entry.get("dtype")
        if not isinstance(dtype, str) or not dtype:
            raise InspectionError(f"invalid dtype for tensor {name}")
        tensors.append(TensorInfo(name=name, dtype=dtype, shape=tuple(shape)))
    return sorted(tensors, key=lambda item: item.name)


def _load_local(model: str, read_headers: bool) -> tuple[dict[str, Any], list[TensorInfo], bytes, bytes | None]:
    root = Path(model).expanduser()
    config, config_raw = _read_json(root / "config.json")
    index_path = root / "model.safetensors.index.json"
    index_raw = None
    allowed = None
    shards = []
    if index_path.is_file():
        index, index_raw = _read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise InspectionError(f"index has no weight_map: {index_path}")
        allowed = set(weight_map)
        shards = sorted(
            root / name
            for name in set(weight_map.values())
            if isinstance(name, str) and Path(name).name == name and name.endswith(".safetensors")
        )
        if len(shards) != len(set(weight_map.values())):
            raise InspectionError("index contains unsafe or non-safetensors shard names")
    else:
        shards = sorted(root.glob("*.safetensors"))
    tensors = []
    if read_headers:
        for shard in shards:
            header, _ = read_safetensors_header(shard)
            tensors.extend(_header_tensors(header, allowed))
    return config, tensors, config_raw, index_raw


class _AuthStrippingRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(req.full_url).netloc != urllib.parse.urlsplit(newurl).netloc:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def _hf_url(model: str, revision: str, filename: str) -> str:
    return (
        f"https://huggingface.co/{model}/resolve/{urllib.parse.quote(revision, safe='')}/"
        f"{urllib.parse.quote(filename)}"
    )


def _open_url(url: str, *, token: str | None, headers: dict[str, str] | None = None):
    request_headers = {"Accept-Encoding": "identity", **(headers or {})}
    if token:
        request_headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=request_headers)
    return urllib.request.build_opener(_AuthStrippingRedirect()).open(request, timeout=30)


def _read_remote_json(
    model: str, revision: str, filename: str, token: str | None
) -> tuple[dict[str, Any], bytes] | None:
    try:
        with _open_url(_hf_url(model, revision, filename), token=token) as response:
            data = response.read(MAX_JSON_BYTES + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise InspectionError(f"remote JSON read failed for {filename}: {exc}") from exc
    except urllib.error.URLError as exc:
        raise InspectionError(f"remote JSON read failed for {filename}: {exc}") from exc
    if len(data) > MAX_JSON_BYTES:
        raise InspectionError(f"remote JSON exceeds size limit: {filename}")
    try:
        payload = json.loads(data, object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise InspectionError(f"remote JSON is invalid: {filename}: {exc}") from exc
    if not isinstance(payload, dict):
        raise InspectionError(f"remote JSON is not an object: {filename}")
    return payload, data


def _range_bytes(url: str, start: int, end: int, token: str | None) -> bytes:
    try:
        with _open_url(url, token=token, headers={"Range": f"bytes={start}-{end}"}) as response:
            if response.status != 206:
                raise InspectionError("server did not honor HTTP Range; refusing to download weights")
            data = response.read(end - start + 2)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise
        raise InspectionError(f"remote safetensors header read failed: {exc}") from exc
    except urllib.error.URLError as exc:
        raise InspectionError(f"remote safetensors header read failed: {exc}") from exc
    expected = end - start + 1
    if len(data) != expected:
        raise InspectionError(f"incomplete header range: got {len(data)} of {expected} bytes")
    return data


def _remote_header(model: str, revision: str, filename: str, token: str | None) -> tuple[dict[str, Any], bytes] | None:
    url = _hf_url(model, revision, filename)
    try:
        prefix = _range_bytes(url, 0, 7, token)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    (size,) = struct.unpack("<Q", prefix)
    if not size or size > MAX_HEADER_BYTES:
        raise InspectionError(f"invalid remote safetensors header size: {size}")
    raw = _range_bytes(url, 8, 8 + size - 1, token)
    try:
        header = json.loads(raw, object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise InspectionError(f"invalid remote safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise InspectionError("remote safetensors header is not an object")
    return header, raw


def _load_remote(
    model: str,
    revision: str,
    token: str | None,
    read_headers: bool,
    max_headers: int,
) -> tuple[dict[str, Any], list[TensorInfo], dict[str, Any]]:
    config_result = _read_remote_json(model, revision, "config.json", token)
    if config_result is None:
        raise InspectionError("remote config.json is unavailable")
    config, config_raw = config_result
    index_result = _read_remote_json(model, revision, "model.safetensors.index.json", token)
    identity: dict[str, Any] = {
        "kind": "hub",
        "model": model,
        "revision": revision,
        "config_sha256": sha256_bytes(config_raw),
        "index_sha256": sha256_bytes(index_result[1]) if index_result else None,
        "headers": {},
    }
    allowed = None
    shards = []
    if index_result is not None:
        index = index_result[0]
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise InspectionError("remote index has no weight_map")
        allowed = set(weight_map)
        shards = sorted(
            name
            for name in set(weight_map.values())
            if isinstance(name, str) and Path(name).name == name and name.endswith(".safetensors")
        )
        if len(shards) != len(set(weight_map.values())):
            raise InspectionError("remote index contains unsafe shard names")
    elif read_headers:
        shards = ["model.safetensors"]
    tensors = []
    if not read_headers:
        identity["header_coverage"] = "skipped"
    else:
        read = 0
        for shard in shards[:max_headers]:
            result = _remote_header(model, revision, shard, token)
            if result is None:
                if shard == "model.safetensors":
                    continue
                raise InspectionError(f"remote shard is missing: {shard}")
            header, raw = result
            identity["headers"][shard] = sha256_bytes(raw)
            tensors.extend(_header_tensors(header, allowed))
            read += 1
        if not shards or read == 0:
            identity["header_coverage"] = "unavailable"
        elif read == len(shards):
            identity["header_coverage"] = "complete"
        else:
            identity["header_coverage"] = "partial"
    return config, tensors, identity


def _normalize(name: str) -> str:
    return _NUMERIC.sub(".N.", name)


def _config_field(config: Mapping[str, Any] | None, name: str) -> int | None:
    if not isinstance(config, Mapping):
        return None
    sources = [config]
    text_config = config.get("text_config")
    if isinstance(text_config, Mapping):
        sources.append(text_config)
    for source in sources:
        value = source.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _mtp_layer_ids_from_config(config: Mapping[str, Any] | None) -> frozenset[int]:
    """Layer ids that belong to the MTP/nextn tail.

    Architectures such as GLM-5.3-Flash / GLM-5.3 keep MTP layers at
    ``layers.<num_hidden_layers>...`` instead of naming them ``mtp.*``. The
    tail layer ids are ``num_hidden_layers`` .. ``num_hidden_layers +
    num_nextn_predict_layers - 1`` (read from the top level or ``text_config``).
    """

    num_layers = _config_field(config, "num_hidden_layers")
    nextn = _config_field(config, "num_nextn_predict_layers") or 0
    if num_layers is None or nextn <= 0:
        return frozenset()
    return frozenset(range(num_layers, num_layers + nextn))


def classify_tensor(name: str, *, mtp_layer_ids: Sequence[int] | frozenset[int] = ()) -> str:
    low = name.lower()
    if mtp_layer_ids:
        match = _LAYER_INDEX.search(low)
        if match and int(match.group(1)) in mtp_layer_ids:
            return "mtp"
    if "lm_head" in low:
        return "lm_head"
    if any(key in low for key in ("embed_tokens", "word_embeddings", "wte", "wpe")):
        return "embedding"
    if "shared_expert" in low:
        return "shared_expert"
    if ".experts." in low or "experts" in low and any(key in low for key in ("gate_proj", "up_proj", "down_proj")):
        return "routed_experts"
    if ".mlp.gate." in low or ".router." in low or low.rsplit(".", 1)[-1] == "gate" and "gate_proj" not in low:
        return "router"
    if any(key in low for key in ("vision", "visual", "multi_modal", "mm_projector", ".vit.", "vit_", "vit.")):
        return "vision"
    if any(key in low for key in ("mtp", "nextn", "eh_proj", "dfly", "hidden_correction")):
        return "mtp"
    if any(key in low for key in ("per_layer_embed", "ple_embedding", "ngram_embedding")) or re.search(
        r"(^|[._])ple([._]|$)", low
    ):
        return "ple"
    if any(key in low for key in ("hyper_connection", "hc_")):
        return "hyper_connection"
    if "indexer" in low:
        return "indexer"
    if "engram" in low:
        return "engram"
    if "compressor" in low:
        return "compressor"
    if any(key in low for key in ("self_attn", ".attn.", "linear_attn", ".mixer.", "mamba.")):
        return "attention"
    if any(key in low for key in ("norm", "layernorm", ".ln_")):
        return "norms"
    if any(
        key in low for key in ("mlp.down_proj", "mlp.up_proj", "mlp.gate_proj", "mlp.fc1", "mlp.fc2", "c_fc", "c_proj")
    ):
        return "dense_mlp"
    return "other"


def _families(
    tensors: Sequence[TensorInfo], *, mtp_layer_ids: Sequence[int] | frozenset[int] = ()
) -> tuple[ModuleFamily, ...]:
    groups: dict[str, list[TensorInfo]] = {}
    for tensor in tensors:
        groups.setdefault(classify_tensor(tensor.name, mtp_layer_ids=mtp_layer_ids), []).append(tensor)
    result = []
    for family in _FAMILY_ORDER:
        items = groups.get(family)
        if not items:
            continue
        shapes = tuple(sorted({tensor.shape for tensor in items})[:3])
        result.append(
            ModuleFamily(
                name=family,
                tensor_count=len(items),
                parameter_count=sum(math.prod(tensor.shape) for tensor in items),
                dtypes=tuple(sorted({tensor.dtype for tensor in items})),
                example_shapes=shapes,
            )
        )
    return tuple(result)


def _unknowns(
    tensors: Sequence[TensorInfo], *, mtp_layer_ids: Sequence[int] | frozenset[int] = ()
) -> tuple[str, ...]:
    other = sorted(
        {
            _normalize(tensor.name)
            for tensor in tensors
            if classify_tensor(tensor.name, mtp_layer_ids=mtp_layer_ids) == "other"
        }
    )
    if not other:
        return () if tensors else ("tensor_metadata_unavailable",)
    shown = other[:50]
    suffix = [f"unclassified_truncated:{len(other) - len(shown)}"] if len(other) > len(shown) else []
    return tuple(f"unclassified:{name}" for name in shown) + tuple(suffix)


class GenericAnalysisProvider:
    def analyze(self, context: AnalysisContext) -> AnalysisContribution:
        config = context.config
        text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
        is_moe = any(
            isinstance(source.get(key), int) and source[key] > 1
            for source in (config, text_config)
            for key in _MOE_KEYS
        )
        architectures = config.get("architectures")
        if isinstance(architectures, str):
            architectures = [architectures]
        elif not isinstance(architectures, list):
            architectures = []
        architecture = " ".join(str(item) for item in architectures).lower()
        is_moe = is_moe or any(token in architecture for token in ("moe", "sparse", "mixtral"))
        has_vision = bool(config.get("vision_config") or "vision" in architecture)
        capabilities = {
            "structure.moe": "supported" if is_moe else "unsupported",
            "structure.vision": "supported" if has_vision else "unsupported",
            "structure.text_config": "supported" if text_config else "unsupported",
        }
        families = _families(context.tensors, mtp_layer_ids=_mtp_layer_ids_from_config(config))
        unknowns = _unknowns(context.tensors, mtp_layer_ids=_mtp_layer_ids_from_config(config))
        return AnalysisContribution(
            module_families=families,
            capabilities=capabilities,
            unknowns=unknowns,
            needs_review=bool(unknowns),
        )


def _merge_contributions(contributions: Sequence[AnalysisContribution]) -> AnalysisContribution:
    families: dict[str, ModuleFamily] = {}
    capabilities: dict[str, str] = {}
    unknowns = []
    needs_review = False
    for contribution in contributions:
        for family in contribution.module_families:
            families[family.name] = family
        capabilities.update(contribution.capabilities)
        unknowns.extend(contribution.unknowns)
        needs_review = needs_review or bool(contribution.needs_review) or bool(contribution.unknowns)
    extras = sorted(name for name in families if name not in _FAMILY_ORDER)
    ordered = tuple(families[name] for name in (*_FAMILY_ORDER, *extras) if name in families)
    return AnalysisContribution(
        module_families=ordered,
        capabilities=capabilities,
        unknowns=tuple(dict.fromkeys(unknowns)),
        needs_review=needs_review,
    )


def inspect_autoround_model(
    model: str,
    *,
    revision: str = "main",
    read_headers: bool = True,
    token: str | None = None,
    local_only: bool = False,
    max_remote_headers: int = DEFAULT_MAX_REMOTE_HEADERS,
    providers: Sequence[AnalysisProvider] | None = None,
    advisor=None,
    constraints=None,
    analysis_purpose: str = "candidate_generation",
    evidence_paths: Sequence[str] = (),
) -> ModelInspection:
    if max_remote_headers < 1:
        raise ValueError("max_remote_headers must be positive")
    path = Path(model).expanduser()
    effective_revision = "local" if path.is_dir() else revision
    if path.is_dir():
        config, tensors, config_raw, index_raw = _load_local(model, read_headers)
        if not read_headers:
            tensors = []
        source = {
            "kind": "local",
            "config_sha256": sha256_bytes(config_raw),
            "index_sha256": sha256_bytes(index_raw) if index_raw else None,
            "files": [],
        }
        for item in sorted(path.iterdir()):
            if item.is_file() and (
                item.suffix == ".safetensors"
                or item.name.startswith("tokenizer.")
                or item.name == "chat_template.jinja"
            ):
                entry = {"name": item.name, "bytes": item.stat().st_size}
                if item.suffix == ".safetensors":
                    header, raw = read_safetensors_header(item)
                    entry["header_sha256"] = sha256_bytes(raw)
                else:
                    entry["sha256"] = sha256_bytes(item.read_bytes())
                source["files"].append(entry)
        token_value = None
    else:
        if local_only:
            raise InspectionError("remote inspection is disabled by local_only")
        token_value = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        config, tensors, source = _load_remote(model, revision, token_value, read_headers, max_remote_headers)
    fingerprint = config_sha256(source)
    context = AnalysisContext(
        model=model,
        revision=effective_revision,
        config=config,
        tensors=tuple(tensors),
        source_fingerprint=fingerprint,
    )
    contributions = [GenericAnalysisProvider().analyze(context)]
    contributions.extend(provider.analyze(context) for provider in providers or ())
    merged = _merge_contributions(contributions)
    unknowns = list(merged.unknowns)
    if source.get("header_coverage") == "partial":
        unknowns.append("remote_header_coverage_partial")
    elif source.get("header_coverage") == "unavailable":
        unknowns.append("remote_header_coverage_unavailable")
    status = "needs_review" if merged.needs_review or unknowns else "resolved"
    inspection = ModelInspection(
        revision=effective_revision,
        source_fingerprint=fingerprint,
        status=status,
        unknowns=tuple(dict.fromkeys(unknowns)),
        module_families=merged.module_families,
        capabilities=merged.capabilities,
    )
    if advisor is not None and inspection.status == "needs_review":
        if constraints is None:
            raise ValueError("analysis advisor requires QuantizationConstraints")
        from inc_auto_quant.advice import AnalysisAdviceRequest, apply_analysis_advice

        request = AnalysisAdviceRequest.create(
            inspection,
            constraints=constraints,
            purpose=analysis_purpose,
            evidence_paths=evidence_paths,
        )
        if hasattr(advisor, "advise"):
            try:
                advice = advisor.advise(request, tensor_names=[t.name for t in tensors])
            except TypeError:
                advice = advisor.advise(request)
        else:
            advice = advisor.propose(request)
        inspection, summary = apply_analysis_advice(inspection, request, advice, tensors=tensors)
        inspection = ModelInspection(
            revision=inspection.revision,
            source_fingerprint=inspection.source_fingerprint,
            status=inspection.status,
            unknowns=inspection.unknowns,
            module_families=inspection.module_families,
            capabilities=inspection.capabilities,
            advisor=summary,
        )
    return inspection


def _template_to_layer_key(template: str) -> str:
    key = template
    if key.endswith(".weight"):
        key = key[: -len(".weight")]
    elif key.endswith(".bias"):
        key = key[: -len(".bias")]
    key = re.sub(r"^(?:model\.)?(?:language_model\.)?layers\.N\.", "", key)
    return key


def detect_alignment_risks(
    tensors: Sequence[TensorInfo],
    *,
    min_block_dim: int = 128,
    mtp_layer_ids: Sequence[int] | frozenset[int] = (),
) -> list[dict[str, Any]]:
    """Detect 2D+ weight projections with dimensions unsafe for block-scaled kernels."""
    skip_families = {"embedding", "lm_head", "norms", "router", "ple", "vision", "engram", "compressor"}
    grouped: dict[str, dict[str, Any]] = {}
    for tensor in tensors:
        if len(tensor.shape) < 2 or not tensor.name.endswith(".weight"):
            continue
        family = classify_tensor(tensor.name, mtp_layer_ids=mtp_layer_ids)
        if family in skip_families:
            continue
        rows, cols = tensor.shape[-2], tensor.shape[-1]
        min_dim = min(rows, cols)
        unaligned_32 = (rows % 32 != 0) or (cols % 32 != 0)
        if min_dim >= min_block_dim and not unaligned_32:
            continue
        template = _normalize(tensor.name)
        if template not in grouped:
            reasons = []
            if min_dim < min_block_dim:
                reasons.append(f"min_dim {min_dim} < {min_block_dim} (MXFP8/MXFP4/FP8_block kernel hazard)")
            if unaligned_32:
                reasons.append(f"shape {list(tensor.shape)} not divisible by 32")
            grouped[template] = {
                "template": template,
                "pattern": _template_to_layer_key(template),
                "family": family,
                "shape": list(tensor.shape),
                "dtype": tensor.dtype,
                "min_dim": min_dim,
                "count": 0,
                "reason": "; ".join(reasons),
            }
        grouped[template]["count"] += 1
    return [grouped[key] for key in sorted(grouped)]


def inspect_model_details(
    model: str,
    *,
    revision: str = "main",
    local_only: bool = False,
    token: str | None = None,
    max_remote_headers: int = DEFAULT_MAX_REMOTE_HEADERS,
) -> dict[str, Any]:
    """Return rich structural diagnostics (templates, alignment risks, TP/thinking hints)."""
    path = Path(model).expanduser()
    thinking_template = False
    thinking_toggle_capable = False
    if path.is_dir():
        from inc_auto_quant.thinking import detect_thinking_capable

        config, tensors, _, _ = _load_local(model, read_headers=True)
        thinking_toggle_capable = detect_thinking_capable(path)
        for candidate_file in ("chat_template.jinja", "tokenizer_config.json"):
            fp = path / candidate_file
            if fp.is_file():
                text = fp.read_text(encoding="utf-8", errors="replace")
                if "<think>" in text or "enable_thinking" in text:
                    thinking_template = True
                    break
    else:
        if local_only:
            raise InspectionError("remote inspection is disabled by local_only")
        token_value = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        config, tensors, _ = _load_remote(model, revision, token_value, True, max_remote_headers)

    architectures = config.get("architectures")
    if isinstance(architectures, str):
        arch_list = [architectures]
    elif isinstance(architectures, list):
        arch_list = [str(item) for item in architectures]
    else:
        arch_list = []

    layer_mtp_ids = _mtp_layer_ids_from_config(config)
    templates: dict[str, dict[str, Any]] = {}
    total_params = 0
    for tensor in tensors:
        total_params += math.prod(tensor.shape)
        if len(tensor.shape) >= 2:
            norm = _normalize(tensor.name)
            if norm not in templates:
                templates[norm] = {
                    "shape": list(tensor.shape),
                    "dtype": tensor.dtype,
                    "family": classify_tensor(tensor.name, mtp_layer_ids=layer_mtp_ids),
                    "count": 0,
                }
            templates[norm]["count"] += 1

    if total_params >= 60_000_000_000:
        rec_tp = 4
    elif total_params >= 25_000_000_000:
        rec_tp = 2
    else:
        rec_tp = 1

    return {
        "architectures": arch_list,
        "model_type": config.get("model_type"),
        "requires_remote_code": bool(config.get("auto_map")),
        "thinking_template": thinking_template,
        "thinking_toggle_capable": thinking_toggle_capable,
        "tensor_count": len(tensors),
        "parameter_count": total_params,
        "recommended_tp_size": rec_tp,
        "module_templates": {key: templates[key] for key in sorted(templates)},
        "alignment_risks": detect_alignment_risks(tensors, mtp_layer_ids=layer_mtp_ids),
        "tensor_names": [tensor.name for tensor in tensors],
    }


def _extent(name: str, entry: Any) -> tuple[int, int]:
    if not isinstance(entry, dict):
        raise InspectionError(f"invalid tensor entry: {name}")
    shape, offsets, dtype = entry.get("shape"), entry.get("data_offsets"), entry.get("dtype")
    if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
        raise InspectionError(f"invalid shape for {name}")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or any(type(value) is not int or value < 0 for value in offsets)
    ):
        raise InspectionError(f"invalid data_offsets for {name}")
    start, end = offsets
    if end < start:
        raise InspectionError(f"invalid data interval for {name}")
    bits = _DTYPE_BITS.get(str(dtype))
    if bits is not None and end - start != (math.prod(shape) * bits + 7) // 8:
        raise InspectionError(f"dtype/shape/offset mismatch for {name}")
    return start, end


def audit_autoround_export(checkpoint: str | Path) -> CheckpointReport:
    root = Path(checkpoint).expanduser().resolve()
    if not root.is_dir():
        return CheckpointReport(
            "failed", str(root), 0, 0, 0, 0, ({"kind": "missing_checkpoint", "detail": "not a directory"},)
        )
    weight_files = sorted(root.glob("*.safetensors"))
    if not weight_files:
        if any(root.glob("*.gguf")) or any(root.glob("*.bin")):
            return CheckpointReport("not_applicable", str(root), 0, 0, 0, 0, reason="non-safetensors export")
        return CheckpointReport(
            "failed", str(root), 0, 0, 0, 0, ({"kind": "missing_weight", "detail": "no safetensors weights"},)
        )
    issues: list[dict[str, Any]] = []
    if not (root / "config.json").is_file():
        issues.append({"kind": "missing_config", "detail": "config.json is missing"})
    index_path = root / "model.safetensors.index.json"
    index = None
    index_ok = False
    by_shard: dict[str, set[str]] = {}
    if index_path.is_file():
        try:
            index, _ = _read_json(index_path)
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise InspectionError("index has no weight_map")
            for name, shard in weight_map.items():
                if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
                    raise InspectionError(f"invalid shard path for {name}")
                by_shard.setdefault(shard, set()).add(name)
            index_ok = True
            actual = {path.name for path in weight_files}
            if missing := sorted(by_shard.keys() - actual):
                issues.append({"kind": "index_missing_shard", "detail": f"missing indexed shards: {missing[:5]}"})
            if extra := sorted(actual - by_shard.keys()):
                issues.append({"kind": "unreferenced_shard", "detail": f"unindexed shards: {extra[:5]}"})
        except (InspectionError, OSError, ValueError) as exc:
            issues.append({"kind": "invalid_index", "detail": str(exc)})
            index = None
            by_shard = {}
    elif len(weight_files) > 1:
        issues.append({"kind": "invalid_index", "detail": "multiple shards without index"})
    validated: dict[str, set[str]] = {}
    payload_by_shard: dict[str, int] = {}
    payload_bytes = 0
    tensor_count = 0
    for shard in weight_files:
        try:
            header, raw = read_safetensors_header(shard)
            entries = {key: value for key, value in header.items() if key != "__metadata__"}
            if not entries:
                raise InspectionError("shard has no tensor entries")
            extents = sorted(_extent(name, entry) for name, entry in entries.items())
            payload = shard.stat().st_size - 8 - len(raw)
            end = 0
            for start, stop in extents:
                if start != end or stop > payload:
                    raise InspectionError("tensor data_offsets overlap, have holes, or exceed payload")
                end = stop
            if end != payload:
                raise InspectionError("tensor data_offsets do not cover shard payload")
            if index_ok and shard.name in by_shard and set(entries) != by_shard[shard.name]:
                raise InspectionError(f"{shard.name}: tensor keys do not match index")
            validated[shard.name] = set(entries)
            payload_by_shard[shard.name] = payload
            payload_bytes += payload
            tensor_count += len(entries)
        except (InspectionError, OSError, ValueError) as exc:
            issues.append({"kind": "invalid_safetensors", "detail": str(exc)})
    if index_ok and set(by_shard) <= set(validated) and isinstance(index.get("metadata"), dict):
        indexed_payload = sum(payload_by_shard[name] for name in by_shard)
        total = index["metadata"].get("total_size")
        integral = type(total) is int or (type(total) is float and total.is_integer())
        if total is not None and (not integral or total != indexed_payload):
            issues.append(
                {
                    "kind": "index_total_size_mismatch",
                    "detail": f"total_size={total!r}, payload={indexed_payload}",
                }
            )
    if not any(item["kind"] == "invalid_safetensors" for item in issues):
        from inc_auto_quant.export_check import check_quantized_export_semantics, spot_check_scale_tensors

        issues.extend(check_quantized_export_semantics(root))
        issues.extend(spot_check_scale_tensors(root))
    status = "failed" if issues else "passed"
    return CheckpointReport(
        status=status,
        checkpoint=str(root),
        payload_bytes=payload_bytes,
        disk_bytes=sum(path.stat().st_size for path in weight_files),
        shards=len(weight_files),
        tensor_count=tensor_count,
        issues=tuple(issues),
    )


_IMMUTABLE_REVISION = re.compile(r"[0-9a-f]{40}")


def source_identity(model: str, *, revision: str = "main", token: str | None = None) -> dict[str, Any]:
    inspection = inspect_autoround_model(model, revision=revision, token=token)
    local = Path(model).expanduser().is_dir()
    return {
        "kind": "local" if local else "hub",
        "reference": str(Path(model).expanduser().resolve()) if local else model,
        "revision": "local" if local else revision,
        "fingerprint": inspection.source_fingerprint,
        "resumable": local or bool(_IMMUTABLE_REVISION.fullmatch(revision)),
        "payload_hashed": False,
    }
