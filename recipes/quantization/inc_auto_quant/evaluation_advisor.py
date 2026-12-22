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
from typing import Any, Mapping, Protocol

from inc_auto_quant._compat import renamed_attributes
from inc_auto_quant.benchmark_evaluator import BenchmarkEvalConfig
from inc_auto_quant.contracts import config_sha256
from inc_auto_quant.vllm_recipe import VllmRecipe

_SHA = re.compile(r"[0-9a-f]{64}")


class EvaluationAdviceError(ValueError):
    pass


@dataclass(frozen=True)
class EvaluationAdviceRequest:
    model: str
    evaluation_id: str
    config: BenchmarkEvalConfig
    hardware: dict[str, Any]
    runtime: dict[str, Any]
    constraints: dict[str, Any]
    recipe: VllmRecipe | None = None
    unmapped_recipe_args: tuple[str, ...] = ()
    evidence_paths: tuple[str, ...] = ()
    request_sha256: str = ""
    schema_version: int = 1

    @classmethod
    def create(
        cls,
        *,
        model: str,
        evaluation_id: str,
        config: BenchmarkEvalConfig,
        hardware: Mapping[str, Any],
        runtime: Mapping[str, Any],
        constraints: Mapping[str, Any],
        recipe: VllmRecipe | None = None,
        unmapped_recipe_args: tuple[str, ...] | list[str] = (),
        evidence_paths: tuple[str, ...] | list[str] = (),
    ) -> "EvaluationAdviceRequest":
        request = cls(
            model=model,
            evaluation_id=evaluation_id,
            config=config,
            hardware=dict(hardware),
            runtime=dict(runtime),
            constraints=dict(constraints),
            recipe=recipe,
            unmapped_recipe_args=tuple(unmapped_recipe_args),
            evidence_paths=tuple(evidence_paths),
        )
        return cls(**{**request.__dict__, "request_sha256": config_sha256(request.to_dict(include_sha=False))})

    def to_dict(self, *, include_sha: bool = True) -> dict[str, Any]:
        data = {
            "schema_version": self.schema_version,
            "model": self.model,
            "evaluation_id": self.evaluation_id,
            "config": self.config.to_dict(),
            "hardware": copy.deepcopy(self.hardware),
            "runtime": copy.deepcopy(self.runtime),
            "constraints": copy.deepcopy(self.constraints),
            "recipe": self.recipe.to_dict() if self.recipe is not None else None,
            "unmapped_recipe_args": list(self.unmapped_recipe_args),
            "evidence_paths": list(self.evidence_paths),
        }
        if include_sha:
            data["request_sha256"] = self.request_sha256
        return data


@dataclass(frozen=True)
class EvaluationAdvice:
    request_sha256: str
    config: BenchmarkEvalConfig
    serve_args: dict[str, Any]
    eval_args: dict[str, Any]
    warnings: tuple[str, ...]
    unsupported_args: tuple[str, ...]
    requires_review: bool
    advisor: dict[str, Any]
    evidence_refs: tuple[str, ...] = ()
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_sha256": self.request_sha256,
            "config": self.config.to_dict(),
            "serve_args": copy.deepcopy(self.serve_args),
            "eval_args": copy.deepcopy(self.eval_args),
            "warnings": list(self.warnings),
            "unsupported_args": list(self.unsupported_args),
            "requires_review": self.requires_review,
            "advisor": copy.deepcopy(self.advisor),
            "evidence_refs": list(self.evidence_refs),
        }


@dataclass(frozen=True)
class EvaluationNeedsReview:
    request_sha256: str
    reason: str
    unresolved: tuple[str, ...]
    advisor: dict[str, Any]
    evidence_refs: tuple[str, ...] = ()
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_sha256": self.request_sha256,
            "reason": self.reason,
            "unresolved": list(self.unresolved),
            "advisor": copy.deepcopy(self.advisor),
            "evidence_refs": list(self.evidence_refs),
        }


class EvaluationAdvisor(Protocol):
    """Evaluation role: propose vLLM serving and runtime arguments for a failed evaluation."""

    def propose(self, request: EvaluationAdviceRequest) -> EvaluationAdvice | EvaluationNeedsReview: ...


def _hash(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise EvaluationAdviceError(f"{name} must be a 64-character lowercase hex digest")
    return value


def _advisor_identity(advisor: Any) -> None:
    if not isinstance(advisor, dict) or set(advisor) != {"name", "version", "model", "config_sha256"}:
        raise EvaluationAdviceError("invalid evaluation advisor identity")
    if not all(isinstance(advisor[key], str) and advisor[key] for key in ("name", "version", "config_sha256")):
        raise EvaluationAdviceError("advisor name, version and config hash must be nonempty strings")
    _hash(advisor["config_sha256"], "advisor config_sha256")
    if advisor["model"] is not None and not isinstance(advisor["model"], str):
        raise EvaluationAdviceError("advisor model must be a string or null")


def validate_evaluation_advice(
    request: EvaluationAdviceRequest,
    advice: EvaluationAdvice | EvaluationNeedsReview,
) -> None:
    if request.request_sha256 != config_sha256(request.to_dict(include_sha=False)):
        raise EvaluationAdviceError("evaluation request hash is inconsistent")
    _hash(request.request_sha256, "request_sha256")
    if advice.request_sha256 != request.request_sha256:
        raise EvaluationAdviceError("evaluation advice does not match the request")
    _advisor_identity(advice.advisor)
    if isinstance(advice, EvaluationNeedsReview):
        if not advice.reason:
            raise EvaluationAdviceError("needs_review requires a reason")
        return
    if not isinstance(advice, EvaluationAdvice):
        raise EvaluationAdviceError("advisor returned an unsupported response type")
    if advice.requires_review:
        raise EvaluationAdviceError("advisor returned requires_review=true; explicit review is required")
    if advice.config.driver != request.config.driver:
        raise EvaluationAdviceError("advisor may not change the benchmark driver")
    if advice.config.tasks != request.config.tasks:
        raise EvaluationAdviceError("advisor may not change benchmark tasks")
    if advice.config.num_runs != request.config.num_runs:
        raise EvaluationAdviceError("advisor may not change num_runs")
    if advice.config.temperature != request.config.temperature:
        raise EvaluationAdviceError("advisor may not change temperature")
    if advice.config.top_p != request.config.top_p:
        raise EvaluationAdviceError("advisor may not change top_p")
    if advice.config.max_tokens != request.config.max_tokens:
        raise EvaluationAdviceError("advisor may not change max_tokens")
    if advice.config.generation_config != request.config.generation_config:
        raise EvaluationAdviceError("advisor may not change the generation config")
    if not isinstance(advice.serve_args, dict) or not isinstance(advice.eval_args, dict):
        raise EvaluationAdviceError("advisor serve_args and eval_args must be objects")
    if any(not isinstance(item, str) or not item for item in advice.unsupported_args):
        raise EvaluationAdviceError("advisor unsupported_args must be nonempty strings")
    if any(not isinstance(item, str) or not item for item in advice.evidence_refs):
        raise EvaluationAdviceError("advisor evidence_refs must be nonempty strings")
    try:
        config_sha256(advice.to_dict())
    except (TypeError, ValueError) as exc:
        raise EvaluationAdviceError(f"evaluation advice is not deterministic JSON: {exc}") from exc


__getattr__ = renamed_attributes(
    __name__,
    {
        "BenchmarkEvaluationAdvisor": "EvaluationAdvisor",
    },
    globals(),
)
