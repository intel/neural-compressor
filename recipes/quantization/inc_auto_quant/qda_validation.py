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
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from inc_auto_quant.contracts import config_sha256
from inc_auto_quant.qda import QdaPolicy, QdaReference, QdaReferenceConfig

_SHA = __import__("re").compile(r"[0-9a-f]{64}")
_METRIC_KEYS = ("winner_retention", "near_winner_retention", "protected_retention")


class QdaValidationError(ValueError):
    pass


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise QdaValidationError(f"{name} must be a 64-character lowercase hex digest")
    return value


@dataclass(frozen=True)
class QdaPolicyValidation:
    policy_sha256: str
    model: dict[str, Any]
    qda_protocol: dict[str, Any]
    scheme_families: tuple[str, ...]
    runtime: dict[str, Any]
    observed: dict[str, float]
    thresholds: dict[str, float]
    long_generation: dict[str, Any]
    costs: dict[str, float]
    evidence: tuple[dict[str, Any], ...]
    validation_id: str = ""
    schema_version: int = 1

    def __post_init__(self):
        if self.schema_version != 1:
            raise QdaValidationError("unsupported QDA validation schema version")
        _sha(self.policy_sha256, "policy_sha256")
        if len(set(self.scheme_families)) != len(self.scheme_families):
            raise QdaValidationError("scheme_families must be unique")
        for name in _METRIC_KEYS:
            if not _finite(self.observed.get(name)) or not _finite(self.thresholds.get(name)):
                raise QdaValidationError(f"{name} and its threshold must be finite")
            if not (0 <= self.observed[name] <= 1 and 0 <= self.thresholds[name] <= 1):
                raise QdaValidationError(f"{name} and its threshold must be in [0, 1]")
        if not self.long_generation.get("checked"):
            raise QdaValidationError("long_generation.checked must be true")
        if self.long_generation.get("risk") not in {"low", "medium"}:
            raise QdaValidationError("long_generation.risk must be low or medium")
        for name in ("cold_s", "warm_s"):
            if not _finite(self.costs.get(name)) or self.costs[name] < 0:
                raise QdaValidationError(f"costs.{name} must be finite and nonnegative")
        if not self.evidence:
            raise QdaValidationError("QDA validation needs formal evidence")
        for item in self.evidence:
            if not isinstance(item, dict) or set(item) != {"kind", "path", "sha256"}:
                raise QdaValidationError("each evidence entry needs kind, path and sha256")
            if not item["kind"] or not item["path"]:
                raise QdaValidationError("evidence kind and path must be nonempty")
            _sha(item["sha256"], "evidence sha256")
        expected = config_sha256(self.body(include_id=False))
        if self.validation_id and self.validation_id != expected:
            raise QdaValidationError("validation_id does not match the validation body")
        object.__setattr__(self, "validation_id", expected)

    def body(self, *, include_id: bool = True) -> dict[str, Any]:
        data = {
            "schema_version": self.schema_version,
            "policy_sha256": self.policy_sha256,
            "model": copy.deepcopy(self.model),
            "qda_protocol": copy.deepcopy(self.qda_protocol),
            "scheme_families": list(self.scheme_families),
            "runtime": copy.deepcopy(self.runtime),
            "observed": dict(self.observed),
            "thresholds": dict(self.thresholds),
            "long_generation": copy.deepcopy(self.long_generation),
            "costs": dict(self.costs),
            "evidence": [copy.deepcopy(item) for item in self.evidence],
        }
        if include_id:
            data["validation_id"] = self.validation_id
        return data

    def to_dict(self) -> dict[str, Any]:
        return self.body()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QdaPolicyValidation":
        return cls(
            policy_sha256=data["policy_sha256"],
            model=copy.deepcopy(data["model"]),
            qda_protocol=copy.deepcopy(data["qda_protocol"]),
            scheme_families=tuple(data["scheme_families"]),
            runtime=copy.deepcopy(data.get("runtime", {})),
            observed={key: float(value) for key, value in data["observed"].items()},
            thresholds={key: float(value) for key, value in data["thresholds"].items()},
            long_generation=copy.deepcopy(data["long_generation"]),
            costs={key: float(value) for key, value in data["costs"].items()},
            evidence=tuple(copy.deepcopy(data["evidence"])),
            validation_id=data.get("validation_id", ""),
            schema_version=data.get("schema_version", 1),
        )

    @classmethod
    def load(cls, path: str | Path) -> "QdaPolicyValidation":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _plan_schemes(plan: Any) -> set[str]:
    schemes = set()
    for candidate in plan.candidates:
        scheme = candidate.config.get("scheme")
        if isinstance(scheme, str):
            schemes.add(scheme)
        for entry in (candidate.config.get("layer_config") or {}).values():
            if isinstance(entry, dict):
                data_type = entry.get("data_type")
                bits = entry.get("bits")
                if isinstance(data_type, str) and bits is not None:
                    schemes.add(f"{data_type}:{bits}")
    return schemes


def validate_qda_validation(
    validation: QdaPolicyValidation,
    *,
    policy: QdaPolicy,
    reference: QdaReference,
    plan: Any,
    min_winner_retention: float = 1.0,
    min_protected_retention: float = 1.0,
    min_near_winner_retention: float = 0.8,
) -> None:
    if validation.policy_sha256 != policy.sha256:
        raise QdaValidationError("validation policy_sha256 does not match the QDA policy")
    expected_model = {
        "model": plan.model,
        "revision": plan.inspection.revision,
        "source_fingerprint": plan.inspection.source_fingerprint,
    }
    if validation.model != expected_model:
        raise QdaValidationError("validation model identity does not match the plan")
    expected_protocol = {
        "reference_content_sha256": reference.content_sha256,
        "tokenizer_sha256": reference.tokenizer_sha256,
        "qda_version": reference.qda_version,
        "vllm_version": reference.vllm_version,
        "tp": reference.tp,
        "domains": list(reference.domains),
    }
    if validation.qda_protocol != expected_protocol:
        raise QdaValidationError("validation QDA protocol does not match the reference")
    required_schemes = _plan_schemes(plan)
    if constant := required_schemes - set(validation.scheme_families):
        raise QdaValidationError(f"validation does not cover plan schemes: {sorted(constant)}")
    if validation.observed["winner_retention"] < min_winner_retention:
        raise QdaValidationError("validation winner retention is too low")
    if validation.observed["protected_retention"] < min_protected_retention:
        raise QdaValidationError("validation protected retention is too low")
    if validation.observed["near_winner_retention"] < min_near_winner_retention:
        raise QdaValidationError("validation near-winner retention is too low")
    for key in _METRIC_KEYS:
        if validation.observed[key] < validation.thresholds[key]:
            raise QdaValidationError(f"validation {key} is below its declared threshold")
    if not any(item["kind"] == "formal_eval" for item in validation.evidence):
        raise QdaValidationError("validation has no formal_eval evidence")


def validation_for(
    *,
    policy: QdaPolicy,
    reference: QdaReference,
    plan: Any,
    observed: Mapping[str, float],
    thresholds: Mapping[str, float] | None = None,
    long_generation: Mapping[str, Any] | None = None,
    costs: Mapping[str, float] | None = None,
    evidence: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
) -> QdaPolicyValidation:
    thresholds = dict(thresholds or {key: 1.0 for key in _METRIC_KEYS})
    long_generation = dict(long_generation or {"checked": True, "risk": "low"})
    costs = dict(costs or {"cold_s": 0.0, "warm_s": 0.0})
    return QdaPolicyValidation(
        policy_sha256=policy.sha256,
        model={
            "model": plan.model,
            "revision": plan.inspection.revision,
            "source_fingerprint": plan.inspection.source_fingerprint,
        },
        qda_protocol={
            "reference_content_sha256": reference.content_sha256,
            "tokenizer_sha256": reference.tokenizer_sha256,
            "qda_version": reference.qda_version,
            "vllm_version": reference.vllm_version,
            "tp": reference.tp,
            "domains": list(reference.domains),
        },
        scheme_families=tuple(sorted(_plan_schemes(plan))),
        runtime=dict(plan.config.to_dict()),
        observed={key: float(value) for key, value in observed.items()},
        thresholds={key: float(value) for key, value in thresholds.items()},
        long_generation=long_generation,
        costs={key: float(value) for key, value in costs.items()},
        evidence=tuple(copy.deepcopy(list(evidence))),
    )


def best_recipe_payload(
    report: Any,
    *,
    validation: QdaPolicyValidation | None = None,
    require_validation: bool = True,
) -> dict[str, Any] | None:
    if report.selection.status != "selected" or report.selection.best_candidate is None:
        return None
    if report.coverage == "shortlisted" and validation is None and require_validation:
        return None
    winner = next(item for item in report.candidates if item.candidate_id == report.selection.best_candidate)
    return {
        "schema_version": 1,
        "plan_id": report.plan_id,
        "coverage": report.coverage,
        "candidate_id": winner.candidate_id,
        "checkpoint_fingerprint": winner.checkpoint_fingerprint,
        "gate": winner.gate,
        "evaluation": winner.evaluation.to_dict() if winner.evaluation is not None else None,
        "qda": winner.qda.to_dict() if winner.qda is not None else None,
        "selection": report.selection.to_dict(),
        "validation_sha256": validation.validation_id if validation is not None else None,
    }
