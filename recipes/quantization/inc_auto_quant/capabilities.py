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

"""Capability probes for candidate generation.

The default probe uses the installed auto-round public API. When auto-round is
not installed, a declared probe keeps candidate generation usable for planning
and contract tests while marking every decision as declared rather than verified.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

DECLARED_SCHEMES = frozenset(
    {
        "W2A16",
        "W2A16G32",
        "W2A16G64",
        "W3A16",
        "W3A16G32",
        "W3A16G64",
        "W4A16",
        "W4A16G32",
        "W4A16G64",
        "W5A16",
        "W6A16",
        "W7A16",
        "W8A16",
        "W8A16G32",
        "W8A16G64",
        "MXFP4",
        "MXFP6",
        "MXFP8",
        "MXFP4_RCEIL",
        "MXFP8_RCEIL",
        "MXINT4",
        "NVFP4",
        "NVFP4_E5M3",
        "NVFP4_E5M3_GS",
        "FPW8A16",
        "FP8_BLOCK",
        "FP8_STATIC",
        "INT4",
        "INT8",
        "INT8_W8A8",
        "BF16",
        "AutoScheme",
    }
)
DECLARED_RECIPES = frozenset({"auto-round", "auto-round-light", "auto-round-best", "rtn", "opt-rtn", "awq"})
DECLARED_ALGORITHMS = frozenset(
    {
        "auto_round",
        "auto_round_v2",
        "rtn",
        "opt-rtn",
        "awq",
        "hadamard",
        "quarot",
        "spinquant",
        "teq",
        "svdquant",
        "qad",
        "qat",
        "rrq",
    }
)
DECLARED_QUANTIZERS = frozenset({"rtn", "opt-rtn", "auto_round", "auto_round_v2", "qad", "qat", "rrq"})
DECLARED_PREPROCESSORS = frozenset({"awq", "teq", "svdquant"})
DECLARED_ROTATIONS = frozenset({"hadamard", "quarot", "spinquant"})
DECLARED_CALIBRATING = frozenset(
    {"opt-rtn", "auto_round", "auto_round_v2", "qad", "qat", "awq", "teq", "svdquant", "spinquant"}
)
DECLARED_MODEL_FREE_SCHEMES = frozenset(
    {
        "W2A16",
        "W2A16G32",
        "W2A16G64",
        "W4A16",
        "W4A16G32",
        "W4A16G64",
        "W8A16",
        "W8A16G32",
        "W8A16G64",
        "MXFP4",
        "MXFP8",
        "NVFP4_E5M3",
        "NVFP4_E5M3_GS",
    }
)
_ALIASES = {
    "autoround": "auto_round",
    "sign_round": "auto_round",
    "signround": "auto_round",
    "auto_roundv2": "auto_round_v2",
    "sign_round_v2": "auto_round_v2",
    "signroundv2": "auto_round_v2",
    "opt_rtn": "opt-rtn",
    "optimized_rtn": "opt-rtn",
    "optimized-rtn": "opt-rtn",
    "random_hadamard": "hadamard",
    "quarot_hadamard": "hadamard",
    "rrq_rtn": "rrq",
}


class CapabilityError(ValueError):
    pass


@dataclass(frozen=True)
class CapabilityDecision:
    supported: bool
    reason: str = ""
    evidence: str = "declared"

    def require(self, capability: str) -> None:
        if not self.supported:
            raise CapabilityError(f"{capability} is not supported: {self.reason}")


@dataclass(frozen=True)
class PipelineFacts:
    algorithms: tuple[str, ...]
    quantizers: tuple[str, ...]
    preprocessors: tuple[str, ...]
    rotations: tuple[str, ...]
    needs_calibration: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithms": list(self.algorithms),
            "quantizers": list(self.quantizers),
            "preprocessors": list(self.preprocessors),
            "rotations": list(self.rotations),
            "needs_calibration": self.needs_calibration,
        }


class CapabilityProbe(Protocol):
    def scheme(self, name: str) -> CapabilityDecision: ...

    def recipe(self, name: str) -> CapabilityDecision: ...

    def pipeline(self, algorithms: Sequence[str]) -> tuple[CapabilityDecision, PipelineFacts | None]: ...

    def model_free(self, scheme: str, facts: PipelineFacts) -> CapabilityDecision: ...


def _canonical(name: str) -> str:
    key = name.strip().lower()
    return _ALIASES.get(key, key)


class DeclaredCapabilityProbe:
    """Static probe used when auto-round is unavailable or in contract tests."""

    def __init__(
        self,
        *,
        schemes: Sequence[str] | None = None,
        recipes: Sequence[str] | None = None,
        algorithms: Sequence[str] | None = None,
        quantizers: Sequence[str] | None = None,
        preprocessors: Sequence[str] | None = None,
        rotations: Sequence[str] | None = None,
        calibrating: Sequence[str] | None = None,
        model_free_schemes: Sequence[str] | None = None,
    ):
        self.schemes = {name.upper() for name in (schemes or DECLARED_SCHEMES)}
        self.model_free_schemes = {name.upper() for name in (model_free_schemes or DECLARED_MODEL_FREE_SCHEMES)}
        self.recipes = {name.lower() for name in (recipes or DECLARED_RECIPES)}
        self.algorithms = {_canonical(name) for name in (algorithms or DECLARED_ALGORITHMS)}
        self.quantizers = {_canonical(name) for name in (quantizers or DECLARED_QUANTIZERS)}
        self.preprocessors = {_canonical(name) for name in (preprocessors or DECLARED_PREPROCESSORS)}
        self.rotations = {_canonical(name) for name in (rotations or DECLARED_ROTATIONS)}
        self.calibrating = {_canonical(name) for name in (calibrating or DECLARED_CALIBRATING)}

    def scheme(self, name: str) -> CapabilityDecision:
        if name.upper() in self.schemes:
            return CapabilityDecision(True)
        return CapabilityDecision(False, f"scheme {name!r} is not declared", "declared")

    def recipe(self, name: str) -> CapabilityDecision:
        if name.lower() in self.recipes:
            return CapabilityDecision(True)
        return CapabilityDecision(False, f"recipe {name!r} is not declared", "declared")

    def pipeline(self, algorithms: Sequence[str]) -> tuple[CapabilityDecision, PipelineFacts | None]:
        resolved_names = tuple(_canonical(name) for name in algorithms)
        if len(set(resolved_names)) != len(resolved_names):
            return CapabilityDecision(False, "pipeline contains duplicate algorithm stages", "declared"), None
        canonical = tuple(dict.fromkeys(resolved_names))
        unknown = [name for name in canonical if name not in self.algorithms]
        if unknown:
            return CapabilityDecision(False, f"unknown algorithms: {unknown}", "declared"), None
        quantizers = tuple(name for name in canonical if name in self.quantizers)
        preprocessors = tuple(name for name in canonical if name in self.preprocessors)
        rotations = tuple(name for name in canonical if name in self.rotations)
        if len(quantizers) != 1:
            return (
                CapabilityDecision(
                    False, f"pipeline must contain exactly one quantizer, got {list(quantizers)}", "declared"
                ),
                None,
            )
        facts = PipelineFacts(
            algorithms=canonical,
            quantizers=quantizers,
            preprocessors=preprocessors,
            rotations=rotations,
            needs_calibration=any(name in self.calibrating for name in canonical),
        )
        return CapabilityDecision(True), facts

    def model_free(self, scheme: str, facts: PipelineFacts) -> CapabilityDecision:
        if not self.scheme(scheme).supported:
            return CapabilityDecision(False, f"scheme {scheme!r} is not declared", "declared")
        if scheme.upper() not in self.model_free_schemes:
            return CapabilityDecision(False, f"scheme {scheme!r} is not declared model-free", "declared")
        if facts.quantizers != ("rtn",) or facts.preprocessors or facts.rotations or facts.needs_calibration:
            return CapabilityDecision(
                False, "model-free supports plain RTN only, without preprocessors or calibration", "declared"
            )
        return CapabilityDecision(True, evidence="declared")


class AutoRoundCapabilityProbe:
    """Probe the installed auto-round public API on every call."""

    def scheme(self, name: str) -> CapabilityDecision:
        if name.upper() == "AUTOSCHEME":
            try:
                from auto_round import AutoScheme  # noqa: F401
            except ImportError as exc:
                return CapabilityDecision(False, str(exc), "auto-round")
            return CapabilityDecision(True, evidence="auto-round")
        try:
            from auto_round.schemes import is_preset_scheme
        except ImportError as exc:
            return CapabilityDecision(False, str(exc), "auto-round")
        if is_preset_scheme(name):
            return CapabilityDecision(True, evidence="auto-round")
        return CapabilityDecision(False, f"scheme {name!r} is not a registered preset", "auto-round")

    def recipe(self, name: str) -> CapabilityDecision:
        try:
            from auto_round.recipes.registry import get_recipe
        except ImportError as exc:
            return CapabilityDecision(False, str(exc), "auto-round")
        try:
            get_recipe(name)
        except (KeyError, ValueError) as exc:
            return CapabilityDecision(False, str(exc), "auto-round")
        return CapabilityDecision(True, evidence="auto-round")

    def pipeline(self, algorithms: Sequence[str]) -> tuple[CapabilityDecision, PipelineFacts | None]:
        try:
            from auto_round.algorithms.config_resolver import split_quantization_configs
            from auto_round.algorithms.registry import resolve_alg_config, resolve_algorithm_alias
            from auto_round.algorithms.transforms.base import BaseRotationConfig
        except ImportError as exc:
            return CapabilityDecision(False, str(exc), "auto-round"), None
        canonical = []
        configs = []
        for name in algorithms:
            resolved = resolve_algorithm_alias(name)
            if resolved is None:
                return CapabilityDecision(False, f"unknown algorithm {name!r}", "auto-round"), None
            canonical.append(resolved)
            configs.append(resolve_alg_config(name))
        if len(set(canonical)) != len(canonical):
            return CapabilityDecision(False, "pipeline contains duplicate algorithm stages", "auto-round"), None
        preprocessors, quantizers = split_quantization_configs(configs)
        rotations = [config for config in configs if isinstance(config, BaseRotationConfig)]
        if len(quantizers) != 1:
            return (
                CapabilityDecision(
                    False, f"pipeline must contain exactly one quantizer, got {len(quantizers)}", "auto-round"
                ),
                None,
            )
        quantizer_ids = {id(config) for config in quantizers}
        preprocessor_ids = {id(config) for config in preprocessors}
        rotation_ids = {id(config) for config in rotations}
        facts = PipelineFacts(
            algorithms=tuple(canonical),
            quantizers=tuple(name for name, config in zip(canonical, configs) if id(config) in quantizer_ids),
            preprocessors=tuple(name for name, config in zip(canonical, configs) if id(config) in preprocessor_ids),
            rotations=tuple(name for name, config in zip(canonical, configs) if id(config) in rotation_ids),
            needs_calibration=any(bool(getattr(config, "need_calib", False)) for config in configs),
        )
        return CapabilityDecision(True, evidence="auto-round"), facts

    def model_free(self, scheme: str, facts: PipelineFacts) -> CapabilityDecision:
        try:
            from auto_round.utils.model_free_utils import is_model_free_supported_scheme
        except ImportError as exc:
            return CapabilityDecision(False, str(exc), "auto-round")
        try:
            supported = is_model_free_supported_scheme(scheme)
        except Exception as exc:  # auto-round guarantees no raise, but stay explicit
            return CapabilityDecision(False, str(exc), "auto-round")
        if not supported:
            return CapabilityDecision(False, f"scheme {scheme!r} is not model-free compatible", "auto-round")
        if facts.quantizers != ("rtn",) or facts.preprocessors or facts.rotations or facts.needs_calibration:
            return CapabilityDecision(
                False,
                "model-free supports plain RTN only, without preprocessors or calibration",
                "auto-round",
            )
        return CapabilityDecision(True, evidence="auto-round")


def default_capability_probe() -> CapabilityProbe:
    try:
        import auto_round  # noqa: F401
    except ImportError:
        return DeclaredCapabilityProbe()
    return AutoRoundCapabilityProbe()
