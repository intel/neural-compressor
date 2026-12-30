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
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from inc_auto_quant._compat import renamed_attributes
from inc_auto_quant.capabilities import (
    CapabilityDecision,
    CapabilityProbe,
    PipelineFacts,
    default_capability_probe,
)
from inc_auto_quant.contracts import candidate_id, config_sha256

_CANDIDATE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

# Module-name patterns are passed to auto-round as layer_config keys or
# ignore_layers entries. The trailing ``$`` in router patterns prevents
# "mlp.gate" from also matching "mlp.gate_proj".
FAMILY_IGNORE_PATTERNS: dict[str, tuple[str, ...]] = {
    "router": ("mlp.gate$", "shared_expert_gate$"),
    "embedding": ("embed_tokens",),
    "lm_head": ("lm_head",),
    "vision": ("visual", "vision"),
    "mtp": ("mtp",),
    "ple": ("ple",),
    "hyper_connection": ("hyper_connection",),
    "indexer": ("indexer",),
    "engram": ("engram",),
    "compressor": ("compressor",),
    "attention": ("self_attn", "linear_attn"),
    "shared_expert": ("shared_expert",),
    "norms": ("norm",),
}
FAMILY_QUANT_PATTERNS: dict[str, tuple[str, ...]] = {
    "routed_experts": ("mlp.experts",),
    "shared_expert": ("shared_expert",),
    "dense_mlp": ("mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"),
    "attention": (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.qkv_proj",
        "self_attn.q_a_proj",
        "self_attn.q_b_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.kv_b_proj",
        "linear_attn.in_proj",
        "linear_attn.out_proj",
        "mixer.in_proj",
        "mixer.out_proj",
    ),
    "vision": ("visual",),
    "mtp": ("mtp",),
}
_SCHEME_OWNED_KEYS = {
    "scheme",
    "layer_config",
    "ignore_layers",
    "quant_lm_head",
    "quant_nontext_module",
    "target_bits",
    "options",
    "shared_layers",
    "ignore_scale_zp_bits",
    "auto_scheme_method",
    "auto_scheme_batch_size",
    "auto_scheme_device_map",
}
_ALGORITHM_OWNED_KEYS = {
    "recipe",
    "alg_configs",
    "iters",
    "lr",
    "minmax_lr",
    "nsamples",
    "seqlen",
    "batch_size",
    "dataset",
    "seed",
    "gradient_accumulate_steps",
    "enable_adam",
    "disable_opt_rtn",
    "enable_alg_ext",
    "lr_scheduler",
    "momentum",
    "nblocks",
    "lora_rank",
    "lora_alpha",
}
_RUNTIME_KEYS = {
    "device_map",
    "model_free",
    "reloading",
    "export_format",
    "trust_remote_code",
    "low_cpu_mem_usage",
    "num_gpus",
    "amp",
    "model_dtype",
    "static_kv_dtype",
    "static_attention_dtype",
}
_RECIPE_ALGORITHMS = {
    "rtn": ("rtn",),
    "opt-rtn": ("opt-rtn",),
    "awq": ("awq", "rtn"),
    "auto-round": ("auto_round",),
    "auto-round-light": ("auto_round",),
    "auto-round-best": ("auto_round",),
}
_BASE_PROTECTED = (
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
)


class CandidateError(ValueError):
    pass


class CandidateConflictError(CandidateError):
    pass


class CandidateBudgetError(CandidateError):
    pass


@dataclass(frozen=True)
class CalibrationPolicy:
    dataset: str | None = None
    nsamples: int | None = None
    seqlen: int | None = None
    batch_size: int | None = None
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        values = {
            "dataset": self.dataset,
            "nsamples": self.nsamples,
            "seqlen": self.seqlen,
            "batch_size": self.batch_size,
            "seed": self.seed,
        }
        return {key: value for key, value in values.items() if value is not None}


@dataclass(frozen=True)
class SchemePreset:
    name: str
    scheme: str
    layer_schemes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    protect_families: tuple[str, ...] = _BASE_PROTECTED
    required_families: tuple[str, ...] = ()
    auto_scheme: Mapping[str, Any] | None = None
    quant_lm_head: bool | None = None
    eval_args: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class AlgorithmPreset:
    name: str
    recipe: str | Mapping[str, Any] | None = None
    alg_configs: tuple[str, ...] = ()
    iters: int | None = None
    calibration: Mapping[str, Any] = field(default_factory=dict)
    eval_args: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class Candidate:
    name: str
    config: dict[str, Any]
    rationale: str = ""
    eval_args: dict[str, Any] = field(default_factory=dict)
    origin: dict[str, Any] | None = None
    proxy_of: str | None = None
    requested_config_sha256: str = ""

    def __post_init__(self):
        if not _CANDIDATE_NAME.fullmatch(self.name):
            raise CandidateError(f"unsafe candidate name: {self.name!r}")
        expected = config_sha256(self.config)
        if self.requested_config_sha256 and self.requested_config_sha256 != expected:
            raise CandidateError("requested_config_sha256 does not match the candidate config")
        object.__setattr__(self, "requested_config_sha256", expected)

    @property
    def candidate_id(self) -> str:
        return candidate_id(self.name, self.config)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "config": copy.deepcopy(self.config),
            "rationale": self.rationale,
            "eval_args": copy.deepcopy(self.eval_args),
            "origin": copy.deepcopy(self.origin),
            "proxy_of": self.proxy_of,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Candidate":
        return cls(
            name=data["name"],
            config=copy.deepcopy(data["config"]),
            rationale=data.get("rationale", ""),
            eval_args=copy.deepcopy(data.get("eval_args", {})),
            origin=copy.deepcopy(data.get("origin")),
            proxy_of=data.get("proxy_of"),
        )


@dataclass
class CandidateBuildReport:
    skipped: list[dict[str, str]] = field(default_factory=list)

    def skip(self, kind: str, name: str, reason: str) -> None:
        self.skipped.append({"kind": kind, "name": name, "reason": reason})


def _policy(name: str, scheme: str, **kwargs: Any) -> SchemePreset:
    return SchemePreset(name=name, scheme=scheme, **kwargs)


BUILTIN_SCHEME_PRESETS: dict[str, SchemePreset] = {
    "conservative": _policy(
        "conservative",
        "W8A16",
        protect_families=_BASE_PROTECTED + ("attention", "shared_expert"),
        description="8-bit weights; protect attention, shared experts, routing and non-text modules.",
    ),
    "aggressive": _policy(
        "aggressive",
        "W4A16",
        description="4-bit weights for every eligible linear layer except routing and non-text modules.",
    ),
    "mxfp8": _policy("mxfp8", "MXFP8"),
    "mxfp4": _policy("mxfp4", "MXFP4"),
    "w8a16": _policy("w8a16", "W8A16"),
    "w4a16": _policy("w4a16", "W4A16"),
    "nvfp4": _policy("nvfp4", "NVFP4"),
    "fp8-block": _policy("fp8-block", "FP8_BLOCK"),
    "mixed-mxfp4-experts": _policy(
        "mixed-mxfp4-experts",
        "MXFP8",
        layer_schemes={"routed_experts": {"bits": 4, "data_type": "mx_fp"}},
        description="MXFP8 elsewhere; routed experts use MXFP4.",
    ),
    "mixed-mxfp8-attention": _policy(
        "mixed-mxfp8-attention",
        "MXFP4",
        layer_schemes={"attention": {"bits": 8, "data_type": "mx_fp"}},
        description="MXFP4 body; attention projections use MXFP8.",
    ),
    "mixed-int4-experts": _policy(
        "mixed-int4-experts",
        "W8A16",
        layer_schemes={"routed_experts": {"bits": 4, "data_type": "int"}},
        description="W8A16 body; routed experts use W4A16.",
    ),
    "autoscheme-4bit": _policy(
        "autoscheme-4bit",
        "AutoScheme",
        auto_scheme={"target_bits": 4.0, "options": ["W4A16", "W8A16"]},
        description="Let AutoScheme choose per-layer 4/8-bit integer schemes at an average of 4 bits.",
    ),
    "autoscheme-3bit": _policy(
        "autoscheme-3bit",
        "AutoScheme",
        auto_scheme={"target_bits": 3.0, "options": ["W2A16", "W4A16"]},
        description="Let AutoScheme choose per-layer 2/4-bit integer schemes at an average of 3 bits.",
    ),
}

BUILTIN_ALGORITHM_PRESETS: dict[str, AlgorithmPreset] = {
    "rtn": AlgorithmPreset("rtn", recipe="rtn", calibration={"nsamples": 1}, description="Plain round-to-nearest."),
    "opt-rtn": AlgorithmPreset("opt-rtn", recipe="opt-rtn", description="Optimized round-to-nearest."),
    "awq-rtn": AlgorithmPreset(
        "awq-rtn", alg_configs=("awq", "rtn"), description="AWQ smoothing followed by plain RTN."
    ),
    "hmt-awq-rtn": AlgorithmPreset(
        "hmt-awq-rtn",
        alg_configs=("hadamard", "awq", "rtn"),
        description="Hadamard rotation, AWQ smoothing, plain RTN.",
    ),
    "hmt-awq-opt-rtn": AlgorithmPreset(
        "hmt-awq-opt-rtn",
        alg_configs=("hadamard", "awq", "opt-rtn"),
        description="Hadamard rotation, AWQ smoothing, optimized RTN.",
    ),
    "auto-round-light": AlgorithmPreset(
        "auto-round-light", recipe="auto-round-light", description="Lower-cost SignRound tuning."
    ),
    "auto-round": AlgorithmPreset("auto-round", recipe="auto-round", description="SignRound tuning."),
    "auto-round-v2": AlgorithmPreset(
        "auto-round-v2",
        alg_configs=("auto_round_v2",),
        iters=200,
        description="SignRound v2 tuning.",
    ),
    "hmt-awq-ar2": AlgorithmPreset(
        "hmt-awq-ar2",
        alg_configs=("hadamard", "awq", "auto_round_v2"),
        iters=200,
        description="Hadamard rotation, AWQ smoothing, SignRound v2 tuning.",
    ),
    "quarot-rtn": AlgorithmPreset(
        "quarot-rtn", alg_configs=("quarot", "rtn"), description="QuaRot fixed rotation followed by plain RTN."
    ),
}
DEFAULT_SCHEME_PRESETS = (
    "conservative",
    "aggressive",
    "mxfp8",
    "mxfp4",
    "w8a16",
    "w4a16",
    "nvfp4",
    "fp8-block",
    "mixed-mxfp4-experts",
    "mixed-mxfp8-attention",
    "mixed-int4-experts",
    "autoscheme-4bit",
    "autoscheme-3bit",
)
DEFAULT_ALGORITHM_PRESETS = (
    "rtn",
    "opt-rtn",
    "awq-rtn",
    "hmt-awq-rtn",
    "hmt-awq-opt-rtn",
    "auto-round-light",
    "auto-round",
    "auto-round-v2",
    "hmt-awq-ar2",
)


def _resolve_policies(policies: Sequence[str | SchemePreset | AlgorithmPreset], builtin: Mapping[str, Any]):
    result = []
    for policy in policies:
        if isinstance(policy, (SchemePreset, AlgorithmPreset)):
            result.append(policy)
        elif isinstance(policy, str):
            if policy not in builtin:
                raise CandidateError(f"unknown built-in policy: {policy!r}")
            result.append(builtin[policy])
        else:
            raise TypeError(f"unsupported policy type: {type(policy).__name__}")
    return result


def _family_set(analysis: Any) -> set[str]:
    if not hasattr(analysis, "module_families") or not hasattr(analysis, "status"):
        raise TypeError("analysis must be a ModelInspection")
    if analysis.status != "resolved" or getattr(analysis, "unknowns", ()):
        raise CandidateError("analysis must be resolved before candidate generation")
    families = {family.name for family in analysis.module_families}
    if not families:
        raise CandidateError("analysis contains no module families")
    return families


def _advisor_pattern_to_layer_key(pattern: str) -> str:
    key = pattern.strip()
    anchored_end = key.endswith("$")
    if anchored_end:
        key = key[:-1]
    if key.endswith(".weight"):
        key = key[: -len(".weight")]
    elif key.endswith(".bias"):
        key = key[: -len(".bias")]
    key = re.sub(r"^(?:\^)?(?:model\\?\.|language_model\\?\.)*layers\\?\.(?:\\d\+|\.\*|\*|N)\\?\.", "", key)
    key = key.replace(r"\.", ".")
    if anchored_end:
        key = f"{key}$"
    return key


_ADVISOR_SCHEME_LAYER_OVERRIDES: dict[str, dict[str, Any]] = {
    "MXFP8": {"bits": 8, "data_type": "mx_fp"},
    "MXFP4": {"bits": 4, "data_type": "mx_fp"},
    "W8A16": {"bits": 8, "data_type": "int"},
    "W4A16": {"bits": 4, "data_type": "int"},
    "NVFP4": {"bits": 4, "data_type": "nv_fp"},
    "FP8_BLOCK": {"bits": 8, "data_type": "fp", "act_bits": 8, "act_data_type": "fp"},
}


def _scheme_to_layer_override(rule: Mapping[str, Any]) -> dict[str, Any] | None:
    if "bits" in rule and "data_type" in rule:
        override = {"bits": rule["bits"], "data_type": rule["data_type"]}
        for extra_key in ("act_bits", "act_data_type", "group_size", "sym"):
            if extra_key in rule:
                override[extra_key] = rule[extra_key]
        return override
    scheme_name = str(rule.get("scheme") or "").strip().upper()
    if scheme_name in _ADVISOR_SCHEME_LAYER_OVERRIDES:
        return copy.deepcopy(_ADVISOR_SCHEME_LAYER_OVERRIDES[scheme_name])
    return None


def _extract_advisor_family_patterns(analysis: Any) -> dict[str, list[str]]:
    advisor = getattr(analysis, "advisor", None)
    if not isinstance(advisor, Mapping):
        return {}
    by_family: dict[str, list[str]] = {}
    for entry in advisor.get("module_mappings") or ():
        if not isinstance(entry, Mapping):
            continue
        fam = str(entry.get("family") or "").strip()
        pat = str(entry.get("pattern") or "").strip()
        if fam and pat:
            key = _advisor_pattern_to_layer_key(pat)
            if key:
                by_family.setdefault(fam, []).append(key)
    return {fam: list(dict.fromkeys(items)) for fam, items in by_family.items()}


def _scheme_ignore_patterns(
    policy: SchemePreset,
    present: set[str],
    advisor_patterns: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    patterns: list[str] = []
    for family in policy.protect_families:
        if family not in present:
            continue
        patterns.extend(FAMILY_IGNORE_PATTERNS.get(family, ()))
        if advisor_patterns and family in advisor_patterns:
            patterns.extend(advisor_patterns[family])
    return list(dict.fromkeys(patterns))


def _scheme_layer_config(
    policy: SchemePreset,
    present: set[str],
    advisor_patterns: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    layer_config = {}
    for family, entry in policy.layer_schemes.items():
        if family not in present:
            continue
        for pattern in FAMILY_QUANT_PATTERNS.get(family, ()):
            layer_config[pattern] = copy.deepcopy(dict(entry))
        if advisor_patterns and family in advisor_patterns:
            for pattern in advisor_patterns[family]:
                layer_config[pattern] = copy.deepcopy(dict(entry))
    return layer_config


def _apply_advisor_scheme_policies(
    analysis: Any,
    *,
    policy_scheme: str,
    auto_scheme: Mapping[str, Any] | None,
    layer_config: dict[str, dict[str, Any]],
    ignore: list[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    advisor = getattr(analysis, "advisor", None)
    if not isinstance(advisor, Mapping):
        return layer_config, ignore
    updated_layers = dict(layer_config)
    updated_ignore = list(ignore)
    for rule in advisor.get("scheme_policies") or ():
        if not isinstance(rule, Mapping):
            continue
        raw_pat = str(rule.get("pattern") or "").strip()
        if not raw_pat:
            continue
        target_schemes = rule.get("schemes")
        if isinstance(target_schemes, (list, tuple)) and target_schemes:
            upper_targets = {str(s).upper() for s in target_schemes}
            if policy_scheme.upper() not in upper_targets:
                continue
        layer_key = _advisor_pattern_to_layer_key(raw_pat)
        if not layer_key:
            continue
        action = str(rule.get("action") or "").lower()
        rule_scheme = str(rule.get("scheme") or "").upper()
        if action == "ignore" or rule_scheme in {"IGNORE", "BF16", "FP16"}:
            if layer_key not in updated_ignore:
                updated_ignore.append(layer_key)
            updated_layers.pop(layer_key, None)
            continue
        if auto_scheme is None and layer_key not in updated_ignore and rule_scheme != policy_scheme.upper():
            override = _scheme_to_layer_override(rule)
            if override is not None:
                updated_layers[layer_key] = override
    return updated_layers, list(dict.fromkeys(updated_ignore))


def build_scheme_candidates(
    analysis: Any,
    base_config: Mapping[str, Any] | None = None,
    *,
    policies: Sequence[str | SchemePreset] = DEFAULT_SCHEME_PRESETS,
    probe: CapabilityProbe | None = None,
    report: CandidateBuildReport | None = None,
) -> list[Candidate]:
    families = _family_set(analysis)
    advisor_patterns = _extract_advisor_family_patterns(analysis)
    probe = probe or default_capability_probe()
    report = report or CandidateBuildReport()
    base = dict(base_config or {})
    candidates = []
    for policy in _resolve_policies(policies, BUILTIN_SCHEME_PRESETS):
        unknown = set(policy.layer_schemes) - set(FAMILY_QUANT_PATTERNS)
        if unknown:
            raise CandidateError(f"scheme policy {policy.name!r} has unknown layer families: {sorted(unknown)}")
        unknown = set(policy.protect_families) - set(FAMILY_IGNORE_PATTERNS)
        if unknown:
            raise CandidateError(f"scheme policy {policy.name!r} has unknown protected families: {sorted(unknown)}")
        if policy.required_families and not set(policy.required_families) <= families:
            report.skip("scheme", policy.name, "required module families are absent")
            continue
        decision = probe.scheme(policy.scheme)
        if not decision.supported:
            report.skip("scheme", policy.name, decision.reason)
            continue
        config: dict[str, Any] = {"scheme": policy.scheme}
        if policy.auto_scheme:
            config.update(copy.deepcopy(dict(policy.auto_scheme)))
        layer_config = _scheme_layer_config(policy, families, advisor_patterns)
        ignore = _scheme_ignore_patterns(policy, families, advisor_patterns)
        layer_config, ignore = _apply_advisor_scheme_policies(
            analysis,
            policy_scheme=policy.scheme,
            auto_scheme=policy.auto_scheme,
            layer_config=layer_config,
            ignore=ignore,
        )
        if layer_config:
            config["layer_config"] = layer_config
        if ignore:
            config["ignore_layers"] = ",".join(ignore)
        if policy.quant_lm_head is not None:
            config["quant_lm_head"] = policy.quant_lm_head
        elif "quant_lm_head" in base:
            config["quant_lm_head"] = copy.deepcopy(base["quant_lm_head"])
        candidates.append(
            Candidate(
                name=policy.name,
                config=config,
                rationale=policy.description,
                eval_args=copy.deepcopy(dict(policy.eval_args)),
            )
        )
    return candidates


def _algorithm_config(policy: AlgorithmPreset, calibration: CalibrationPolicy) -> dict[str, Any]:
    if policy.recipe is None and not policy.alg_configs:
        raise CandidateError(f"algorithm policy {policy.name!r} has no recipe or alg_configs")
    if policy.recipe is not None and policy.alg_configs:
        raise CandidateError(f"algorithm policy {policy.name!r} cannot set both recipe and alg_configs")
    config: dict[str, Any] = {}
    if policy.recipe is not None:
        config["recipe"] = copy.deepcopy(policy.recipe) if isinstance(policy.recipe, Mapping) else policy.recipe
    else:
        config["alg_configs"] = list(policy.alg_configs)
    if policy.iters is not None:
        config["iters"] = policy.iters
    values = calibration.to_dict()
    values.update(copy.deepcopy(dict(policy.calibration)))
    config.update(values)
    return config


def build_algorithm_candidates(
    base_config: Mapping[str, Any] | None = None,
    *,
    recipes: Sequence[str | AlgorithmPreset] = DEFAULT_ALGORITHM_PRESETS,
    calibration: CalibrationPolicy | None = None,
    probe: CapabilityProbe | None = None,
    report: CandidateBuildReport | None = None,
) -> list[Candidate]:
    del base_config
    probe = probe or default_capability_probe()
    report = report or CandidateBuildReport()
    calibration = calibration or CalibrationPolicy()
    candidates = []
    for policy in _resolve_policies(recipes, BUILTIN_ALGORITHM_PRESETS):
        decision: CapabilityDecision
        if isinstance(policy.recipe, str):
            decision = probe.recipe(policy.recipe)
            facts = None
        elif policy.alg_configs:
            decision, facts = probe.pipeline(policy.alg_configs)
        else:
            decision = CapabilityDecision(False, "algorithm policy has no executable recipe", "declared")
            facts = None
        if not decision.supported:
            report.skip("algorithm", policy.name, decision.reason)
            continue
        config = _algorithm_config(policy, calibration)
        if facts is not None and facts.needs_calibration and config.get("nsamples") == 0:
            report.skip("algorithm", policy.name, "calibration requires a positive nsamples")
            continue
        candidates.append(
            Candidate(
                name=policy.name,
                config=config,
                rationale=policy.description,
                eval_args=copy.deepcopy(dict(policy.eval_args)),
            )
        )
    return candidates


def _merge_eval_args(scheme: Candidate, algorithm: Candidate) -> dict[str, Any]:
    merged = copy.deepcopy(dict(scheme.eval_args))
    for key, value in algorithm.eval_args.items():
        if key in merged and merged[key] != value:
            raise CandidateConflictError(f"conflicting eval_args for {key!r}")
        merged[key] = copy.deepcopy(value)
    return merged


def _model_free_decision(probe: CapabilityProbe, scheme: str, algorithm: Candidate) -> CapabilityDecision:
    if algorithm.config.get("alg_configs"):
        decision, facts = probe.pipeline(algorithm.config["alg_configs"])
    elif isinstance(algorithm.config.get("recipe"), str):
        names = _RECIPE_ALGORITHMS.get(algorithm.config["recipe"])
        if names is None:
            return CapabilityDecision(False, "unknown recipe cannot be validated for model-free", "declared")
        decision, facts = probe.pipeline(names)
    elif algorithm.config.get("recipe") is not None:
        return CapabilityDecision(False, "recipe objects cannot be validated for model-free", "declared")
    else:
        decision, facts = probe.pipeline(("rtn",))
    if not decision.supported or facts is None:
        return decision
    return probe.model_free(scheme, facts)


def compose_candidates(
    scheme_candidates: Sequence[Candidate],
    algorithm_candidates: Sequence[Candidate],
    *,
    runtime_config: Mapping[str, Any],
    mode: str = "product",
    max_candidates: int | None = None,
    probe: CapabilityProbe | None = None,
    report: CandidateBuildReport | None = None,
) -> list[Candidate]:
    if mode not in {"product", "zip"}:
        raise CandidateError(f"unsupported composition mode: {mode!r}")
    if not scheme_candidates or not algorithm_candidates:
        return []
    probe = probe or default_capability_probe()
    report = report or CandidateBuildReport()
    runtime = copy.deepcopy(dict(runtime_config))
    scheme_keys = set(_SCHEME_OWNED_KEYS)
    algorithm_keys = set(_ALGORITHM_OWNED_KEYS)
    for candidate in scheme_candidates:
        scheme_keys.update(candidate.config)
    for candidate in algorithm_candidates:
        algorithm_keys.update(candidate.config)
    overlap = scheme_keys & algorithm_keys
    if overlap:
        raise CandidateConflictError(f"scheme and algorithm policies own the same fields: {sorted(overlap)}")
    runtime_owned = set(runtime) & (scheme_keys | algorithm_keys)
    if runtime_owned - _RUNTIME_KEYS:
        raise CandidateConflictError(
            f"runtime config carries policy-owned fields: {sorted(runtime_owned - _RUNTIME_KEYS)}"
        )

    pairs = (
        [(scheme, algorithm) for scheme in scheme_candidates for algorithm in algorithm_candidates]
        if mode == "product"
        else list(zip(scheme_candidates, algorithm_candidates))
    )
    if max_candidates is not None and len(pairs) > max_candidates:
        raise CandidateBudgetError(f"composition would create {len(pairs)} candidates, limit is {max_candidates}")

    candidates = []
    seen_configs: dict[str, str] = {}
    seen_names: dict[str, str] = {}
    for scheme, algorithm in pairs:
        if runtime.get("model_free"):
            decision = _model_free_decision(probe, scheme.config["scheme"], algorithm)
            if not decision.supported:
                report.skip("compose", f"{scheme.name}--{algorithm.name}", decision.reason)
                continue
        config = copy.deepcopy(runtime)
        for key in scheme_keys | algorithm_keys:
            config.pop(key, None)
        config.update(copy.deepcopy(scheme.config))
        config.update(copy.deepcopy(algorithm.config))
        origin = scheme.origin or algorithm.origin
        if scheme.origin and algorithm.origin and scheme.origin != algorithm.origin:
            raise CandidateConflictError("scheme and algorithm candidates have different origins")
        candidate = Candidate(
            name=f"{scheme.name}--{algorithm.name}",
            config=config,
            rationale="; ".join(part for part in (scheme.rationale, algorithm.rationale) if part),
            eval_args=_merge_eval_args(scheme, algorithm),
            origin=copy.deepcopy(origin),
        )
        if candidate.requested_config_sha256 in seen_configs:
            report.skip(
                "compose",
                candidate.name,
                f"duplicate config of {seen_configs[candidate.requested_config_sha256]}",
            )
            continue
        if candidate.name in seen_names and seen_names[candidate.name] != candidate.requested_config_sha256:
            raise CandidateConflictError(f"candidate name {candidate.name!r} maps to different configs")
        seen_configs[candidate.requested_config_sha256] = candidate.name
        seen_names[candidate.name] = candidate.requested_config_sha256
        candidates.append(candidate)
    return candidates


def candidates_to_dicts(candidates: Sequence[Candidate]) -> list[dict[str, Any]]:
    return [candidate.to_dict() for candidate in candidates]


__getattr__ = renamed_attributes(
    __name__,
    {
        "AutoRoundCandidate": "Candidate",
        "SchemePolicy": "SchemePreset",
        "AlgorithmPolicy": "AlgorithmPreset",
        "BUILTIN_SCHEME_POLICIES": "BUILTIN_SCHEME_PRESETS",
        "BUILTIN_ALGORITHM_POLICIES": "BUILTIN_ALGORITHM_PRESETS",
        "DEFAULT_SCHEME_POLICIES": "DEFAULT_SCHEME_PRESETS",
        "DEFAULT_ALGORITHM_POLICIES": "DEFAULT_ALGORITHM_PRESETS",
    },
    globals(),
)
