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
import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from inc_auto_quant._compat import renamed_attributes
from inc_auto_quant.artifacts import ArtifactIntegrityError, ArtifactStore
from inc_auto_quant.backends.autoround import AutoRoundAdapter, QuantizationResult
from inc_auto_quant.candidates import Candidate
from inc_auto_quant.contracts import canonical_json_bytes, config_sha256, plan_id, sha256_bytes
from inc_auto_quant.export_check import repair_exported_checkpoint
from inc_auto_quant.gc import (
    RETENTION_POLICIES,
    apply_retention_policy,
    candidate_has_weights,
    checkpoint_missing_shards,
    gc_candidate_weights,
    total_reclaimed_bytes,
)
from inc_auto_quant.inspection import (
    audit_autoround_export,
    inspect_autoround_model,
    read_safetensors_header,
    source_identity,
)
from inc_auto_quant.performance import checkpoint_bytes
from inc_auto_quant.qda import (
    QdaCostReport,
    QdaPolicy,
    QdaPolicyError,
    QdaReference,
    QdaResult,
    QdaScorer,
    unavailable_qda_result,
    validate_qda_reference,
    validate_qda_result,
)
from inc_auto_quant.recipe_catalog import RecipeCatalog
from inc_auto_quant.repair import StageRepairDirective, WorkflowPauseSignal

EvaluationFn = Callable[..., Any]
Clock = Callable[[], float]

_SELECTION_MODES = {"accuracy", "accuracy_then_throughput", "throughput", "balanced"}
_LOWER_IS_BETTER_METRICS = {
    "bits_per_byte",
    "bpb",
    "byte_perplexity",
    "cer",
    "fid",
    "kl",
    "kl_nats",
    "loss",
    "mae",
    "mse",
    "nll",
    "perplexity",
    "ppl",
    "rmse",
    "wer",
    "word_perplexity",
}


def is_lower_better_metric(metric_name: str | None) -> bool:
    if not isinstance(metric_name, str) or not metric_name:
        return False
    normalized = metric_name.strip().lower().split(",", 1)[0]
    if normalized in _LOWER_IS_BETTER_METRICS:
        return True
    return normalized.endswith(("_perplexity", "_ppl", "_loss", "_bpb", "_wer", "_cer", "_nll"))


def _evaluation_direction(evaluation: "EvaluationResult") -> str:
    if not evaluation.metrics:
        return "higher"
    directions = {
        "lower" if is_lower_better_metric(entry.get("metric")) else "higher"
        for entry in evaluation.metrics.values()
        if isinstance(entry, Mapping)
    }
    if directions == {"lower"}:
        return "lower"
    if directions == {"higher"} or not directions:
        return "higher"
    return "mixed"


def _oriented_score(evaluation: "EvaluationResult") -> float:
    direction = _evaluation_direction(evaluation)
    if direction == "lower":
        return -evaluation.score
    return evaluation.score


_TERMINAL_STATES = {"done", "failed", "deferred", "skipped_budget", "skipped_incompatible"}


class SweepError(RuntimeError):
    pass


class SweepPlanError(SweepError):
    pass


class SweepResumeError(SweepError):
    pass


class SweepCandidateError(SweepError):
    pass


# Candidate gate against the baseline: within tolerable loss, beyond it, or not comparable.
GATE_VALUES = ("PASS", "FAIL", "INCONCLUSIVE")
# 2: budget.max_trials, stop_on_first_pass, PASS/FAIL gate values.
SWEEP_SCHEMA_VERSION = 2
_LEGACY_GATES = {"GO": "PASS", "NO-GO": "FAIL"}


def _renamed_key(data: Mapping[str, Any], old: str, new: str, where: str) -> Any:
    """Value of ``new``, falling back to the pre-0.2 key ``old`` with a DeprecationWarning."""
    if old in data:
        if new in data:
            raise SweepError(f"{where}: use {new!r} only; {old!r} is its deprecated name")
        warnings.warn(f"{where} key {old!r} is deprecated; use {new!r}", DeprecationWarning, stacklevel=3)
        return data[old]
    return data.get(new)


@dataclass(frozen=True)
class SweepBudget:
    max_trials: int | None = None
    max_hours: float | None = None
    min_gain: float = 0.0
    no_gain_patience: int | None = None

    def __post_init__(self):
        if self.max_trials is not None and self.max_trials < 1:
            raise SweepError("max_trials must be positive or null")
        if self.max_hours is not None and self.max_hours <= 0:
            raise SweepError("max_hours must be positive or null")
        if self.min_gain < 0:
            raise SweepError("min_gain must be nonnegative")
        if self.no_gain_patience is not None and self.no_gain_patience < 1:
            raise SweepError("no_gain_patience must be positive or null")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_trials": self.max_trials,
            "max_hours": self.max_hours,
            "min_gain": self.min_gain,
            "no_gain_patience": self.no_gain_patience,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SweepBudget":
        return cls(
            max_trials=_renamed_key(data, "max_candidates", "max_trials", "budget"),
            max_hours=data.get("max_hours"),
            min_gain=data.get("min_gain", 0.0),
            no_gain_patience=data.get("no_gain_patience"),
        )


@dataclass(frozen=True)
class SweepConfig:
    output_dir: Path
    evaluation_id: str
    budget: SweepBudget = field(default_factory=SweepBudget)
    tolerable_loss: float | None = 0.02
    selection: str = "accuracy"
    qda: Any | None = None
    baseline_cache_dir: Path | None = None
    resume: bool = False
    retry_failed: bool = True
    checkpoint_retention: str = "best_only"
    stop_on_first_pass: bool = False

    def __post_init__(self):
        if not isinstance(self.evaluation_id, str) or not self.evaluation_id:
            raise SweepError("evaluation_id must be a nonempty string")
        if self.selection not in _SELECTION_MODES:
            raise SweepError(f"unsupported selection mode: {self.selection!r}")
        if self.tolerable_loss is not None and self.tolerable_loss < 0:
            raise SweepError("tolerable_loss must be nonnegative or null")
        if self.checkpoint_retention not in RETENTION_POLICIES:
            raise SweepError(f"unsupported checkpoint_retention: {self.checkpoint_retention!r}")
        if not isinstance(self.stop_on_first_pass, bool):
            raise SweepError("stop_on_first_pass must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        if isinstance(self.qda, QdaPolicy):
            qda = self.qda.to_dict()
        elif self.qda is None:
            qda = None
        else:
            qda = copy.deepcopy(self.qda)
        return {
            "output_dir": str(self.output_dir),
            "evaluation_id": self.evaluation_id,
            "budget": self.budget.to_dict(),
            "tolerable_loss": self.tolerable_loss,
            "selection": self.selection,
            "qda": qda,
            "baseline_cache_dir": str(self.baseline_cache_dir) if self.baseline_cache_dir is not None else None,
            "resume": self.resume,
            "retry_failed": self.retry_failed,
            "checkpoint_retention": self.checkpoint_retention,
            "stop_on_first_pass": self.stop_on_first_pass,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SweepConfig":
        return cls(
            output_dir=Path(data["output_dir"]),
            evaluation_id=data["evaluation_id"],
            budget=SweepBudget.from_dict(data.get("budget", {})),
            tolerable_loss=data.get("tolerable_loss"),
            selection=data.get("selection", "accuracy"),
            qda=copy.deepcopy(data.get("qda")),
            baseline_cache_dir=Path(data["baseline_cache_dir"]) if data.get("baseline_cache_dir") else None,
            resume=data.get("resume", False),
            retry_failed=data.get("retry_failed", True),
            checkpoint_retention=data.get("checkpoint_retention", "best_only"),
            stop_on_first_pass=bool(
                _renamed_key(data, "early_stop_on_go", "stop_on_first_pass", "sweep config") or False
            ),
        )


@dataclass(frozen=True)
class EvaluationResult:
    score: float
    metrics: dict[str, dict[str, Any]]
    throughput: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not _finite(self.score):
            raise SweepError("evaluation score must be finite")
        if not isinstance(self.metrics, dict) or not self.metrics:
            raise SweepError("evaluation metrics must be a nonempty object")
        for name, metric in self.metrics.items():
            if not isinstance(name, str) or not isinstance(metric, dict):
                raise SweepError("evaluation metrics must map names to objects")
            if not isinstance(metric.get("metric"), str) or not metric["metric"]:
                raise SweepError(f"metric {name!r} has no metric name")
            if not _finite(metric.get("score")):
                raise SweepError(f"metric {name!r} score must be finite")
            if type(metric.get("num_samples")) is not int or metric["num_samples"] < 1:
                raise SweepError(f"metric {name!r} num_samples must be a positive integer")
            fingerprint = metric.get("sample_fingerprint")
            if fingerprint is not None and not isinstance(fingerprint, str):
                raise SweepError(f"metric {name!r} sample_fingerprint must be a string or null")
        if self.throughput is not None and (not _finite(self.throughput) or self.throughput <= 0):
            raise SweepError("throughput must be finite and positive or null")
        if not isinstance(self.details, dict):
            raise SweepError("evaluation details must be an object")

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "metrics": copy.deepcopy(self.metrics),
            "throughput": self.throughput,
            "details": copy.deepcopy(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationResult":
        return cls(
            score=data["score"],
            metrics=copy.deepcopy(data["metrics"]),
            throughput=data.get("throughput"),
            details=copy.deepcopy(data.get("details", {})),
        )


@dataclass(frozen=True)
class AttemptReference:
    attempt: int
    result_path: str
    result_artifact_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "result_path": self.result_path,
            "result_artifact_sha256": self.result_artifact_sha256,
        }


@dataclass(frozen=True)
class CandidateResult:
    candidate_id: str
    state: str
    stage: str
    complete: bool
    requested_config_sha256: str
    resolved_config_sha256: str | None
    checkpoint_fingerprint: str | None
    qda: Any | None
    evaluation: EvaluationResult | None
    gate: str | None
    decision: str
    reason: str
    error: str | None
    attempt: int
    attempt_history: tuple[AttemptReference, ...] = ()

    def __post_init__(self):
        if self.state not in _TERMINAL_STATES:
            raise SweepError(f"unsupported candidate state: {self.state!r}")
        if self.gate not in {None, *GATE_VALUES}:
            raise SweepError(f"unsupported gate: {self.gate!r}")
        if self.attempt < 1:
            raise SweepError("attempt must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "state": self.state,
            "stage": self.stage,
            "complete": self.complete,
            "requested_config_sha256": self.requested_config_sha256,
            "resolved_config_sha256": self.resolved_config_sha256,
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "qda": copy.deepcopy(self.qda),
            "evaluation": self.evaluation.to_dict() if self.evaluation is not None else None,
            "gate": self.gate,
            "decision": self.decision,
            "reason": self.reason,
            "error": self.error,
            "attempt": self.attempt,
            "attempt_history": [item.to_dict() for item in self.attempt_history],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CandidateResult":
        return cls(
            candidate_id=data["candidate_id"],
            state=data["state"],
            stage=data["stage"],
            complete=data["complete"],
            requested_config_sha256=data["requested_config_sha256"],
            resolved_config_sha256=data.get("resolved_config_sha256"),
            checkpoint_fingerprint=data.get("checkpoint_fingerprint"),
            qda=copy.deepcopy(data.get("qda")),
            evaluation=EvaluationResult.from_dict(data["evaluation"]) if data.get("evaluation") else None,
            gate=_LEGACY_GATES.get(data.get("gate"), data.get("gate")),
            decision=data["decision"],
            reason=data["reason"],
            error=data.get("error"),
            attempt=data["attempt"],
            attempt_history=tuple(AttemptReference(**item) for item in data.get("attempt_history", [])),
        )


@dataclass(frozen=True)
class SelectionResult:
    status: str
    best_candidate: str | None
    reason: str
    eligible: tuple[str, ...]
    rejected: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "best_candidate": self.best_candidate,
            "reason": self.reason,
            "eligible": list(self.eligible),
            "rejected": [dict(item) for item in self.rejected],
        }


@dataclass(frozen=True)
class SweepPlan:
    plan_id: str
    model: str
    inspection: Any
    candidates: tuple[Candidate, ...]
    config: SweepConfig
    recipe_catalog_sha256: str | None
    schema_version: int = SWEEP_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "model": self.model,
            "inspection": self.inspection.to_dict(),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "config": self.config.to_dict(),
            "recipe_catalog_sha256": self.recipe_catalog_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SweepPlan":
        from inc_auto_quant.inspection import ModelInspection

        return cls(
            plan_id=data["plan_id"],
            model=data["model"],
            inspection=ModelInspection.from_dict(data["inspection"]),
            candidates=tuple(Candidate.from_dict(item) for item in data["candidates"]),
            config=SweepConfig.from_dict(data["config"]),
            recipe_catalog_sha256=data.get("recipe_catalog_sha256"),
            schema_version=data.get("schema_version", SWEEP_SCHEMA_VERSION),
        )


@dataclass(frozen=True)
class SweepReport:
    plan_id: str
    status: str
    coverage: str
    candidates: tuple[CandidateResult, ...]
    selection: SelectionResult
    schema_version: int = SWEEP_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "plan_id": self.plan_id,
            "coverage": self.coverage,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "selection": self.selection.to_dict(),
        }


class QuantizeExecutor(Protocol):
    def run(
        self,
        model: str,
        candidate: Candidate,
        *,
        candidate_dir: Path,
        plan: SweepPlan,
    ) -> QuantizationResult: ...


class AutoRoundQuantizeExecutor:
    def __init__(self, adapter: AutoRoundAdapter | None = None, num_gpus: int = 1):
        self.adapter = adapter or AutoRoundAdapter()
        self.num_gpus = num_gpus

    def run(
        self,
        model: str,
        candidate: Candidate,
        *,
        candidate_dir: Path,
        plan: SweepPlan,
    ) -> QuantizationResult:
        del plan
        return self.adapter.quantize(
            model,
            candidate.config,
            candidate_dir / "quantized",
            num_gpus=self.num_gpus,
            report_path=candidate_dir / "quantization_run.json",
        )


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def plan_sweep(
    model: str,
    candidates: Sequence[Candidate],
    *,
    config: SweepConfig,
    recipe_catalog: RecipeCatalog | None = None,
    analysis: Any | None = None,
    revision: str = "main",
) -> SweepPlan:
    if not candidates:
        raise SweepPlanError("a sweep plan needs at least one candidate")
    if analysis is None:
        analysis = inspect_autoround_model(model, revision=revision)
    else:
        if getattr(analysis, "status", None) != "resolved" or getattr(analysis, "unknowns", ()):
            raise SweepPlanError("analysis must be resolved before planning")
        identity = source_identity(model, revision=revision)
        if identity["fingerprint"] != analysis.source_fingerprint:
            raise SweepPlanError("analysis source fingerprint does not match the model")
    if analysis.status != "resolved" or analysis.unknowns:
        raise SweepPlanError("analysis must be resolved before planning")

    deduplicated = []
    seen_configs = set()
    seen_names: dict[str, str] = {}
    for candidate in candidates:
        digest = candidate.requested_config_sha256
        if digest in seen_configs:
            continue
        if candidate.name in seen_names and seen_names[candidate.name] != digest:
            raise SweepPlanError(f"candidate name {candidate.name!r} maps to different configs")
        seen_configs.add(digest)
        seen_names[candidate.name] = digest
        deduplicated.append(candidate)

    plan = SweepPlan(
        plan_id="",
        model=model,
        inspection=analysis,
        candidates=tuple(deduplicated),
        config=config,
        recipe_catalog_sha256=recipe_catalog.sha256 if recipe_catalog is not None else None,
    )
    return replace(plan, plan_id=plan_id(plan.to_dict()))


def _candidate_result_inputs(
    plan: SweepPlan,
    candidate: Candidate,
    reference: QdaReference | None = None,
) -> dict[str, Any]:
    return {
        "plan_id": plan.plan_id,
        "candidate_id": candidate.candidate_id,
        "requested_config_sha256": candidate.requested_config_sha256,
        "evaluation_id": plan.config.evaluation_id,
        "source_fingerprint": plan.inspection.source_fingerprint,
        "qda_reference_content_sha256": reference.content_sha256 if reference is not None else None,
    }


def _coerce_qda_policy(value: Any) -> QdaPolicy | None:
    if value is None:
        return None
    if isinstance(value, QdaPolicy):
        return value
    if isinstance(value, Mapping):
        try:
            return QdaPolicy.from_dict(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise QdaPolicyError(f"invalid QDA policy: {exc}") from exc
    raise SweepError(f"unsupported QDA policy type: {type(value).__name__}")


def _checkpoint_fingerprint(path: str | Path) -> str:
    root = Path(path)
    files = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        relative = item.relative_to(root).as_posix()
        if item.suffix == ".safetensors":
            _, raw = read_safetensors_header(item)
            files.append({"path": relative, "bytes": item.stat().st_size, "header_sha256": sha256_bytes(raw)})
        elif item.name in {"config.json", "model.safetensors.index.json", "quantization_config.json"}:
            data = item.read_bytes()
            files.append({"path": relative, "bytes": len(data), "sha256": sha256_bytes(data)})
    return config_sha256({"files": files})


def _comparable(baseline: EvaluationResult, candidate: EvaluationResult) -> bool:
    if set(baseline.metrics) != set(candidate.metrics):
        return False
    for name in baseline.metrics:
        left = baseline.metrics[name]
        right = candidate.metrics[name]
        if left.get("metric") != right.get("metric"):
            return False
        if left.get("num_samples") != right.get("num_samples"):
            return False
        if left.get("sample_fingerprint") != right.get("sample_fingerprint"):
            return False
    return True


def _gate_single(
    baseline: EvaluationResult,
    candidate: EvaluationResult,
    tolerable_loss: float,
) -> tuple[str, str]:
    if not _comparable(baseline, candidate):
        return "INCONCLUSIVE", "baseline and candidate evaluation are not comparable"
    direction = _evaluation_direction(candidate)
    if direction == "mixed":
        task_losses: list[float] = []
        for name, base_entry in baseline.metrics.items():
            cand_entry = candidate.metrics[name]
            base_val = base_entry.get("score")
            cand_val = cand_entry.get("score")
            if not _finite(base_val) or not _finite(cand_val) or base_val == 0:
                return "INCONCLUSIVE", f"task {name!r} baseline score is zero or non-finite"
            if is_lower_better_metric(cand_entry.get("metric")):
                task_losses.append((cand_val - base_val) / abs(base_val))
            else:
                task_losses.append((base_val - cand_val) / abs(base_val))
        loss = sum(task_losses) / len(task_losses)
    else:
        if baseline.score == 0:
            return "INCONCLUSIVE", "baseline score is zero"
        if direction == "lower":
            loss = (candidate.score - baseline.score) / abs(baseline.score)
        else:
            loss = (baseline.score - candidate.score) / abs(baseline.score)
    if loss <= tolerable_loss:
        return "PASS", f"relative loss {loss:.6f} <= {tolerable_loss}"
    return "FAIL", f"relative loss {loss:.6f} > {tolerable_loss}"


def _gate(
    baseline: EvaluationResult | None,
    candidate: EvaluationResult | None,
    tolerable_loss: float | None,
) -> tuple[str | None, str]:
    if tolerable_loss is None:
        return None, "ungated"
    if baseline is None:
        return "INCONCLUSIVE", "baseline is unavailable"
    if candidate is None:
        return "INCONCLUSIVE", "candidate evaluation is unavailable"

    base_modes_raw = baseline.details.get("thinking_modes")
    cand_modes_raw = candidate.details.get("thinking_modes")
    if base_modes_raw is not None or cand_modes_raw is not None:
        if not isinstance(base_modes_raw, Mapping) or not isinstance(cand_modes_raw, Mapping) or not base_modes_raw:
            return "INCONCLUSIVE", "thinking dual-mode evaluation missing on baseline or candidate"
        if set(base_modes_raw) != set(cand_modes_raw):
            return (
                "INCONCLUSIVE",
                f"thinking mode mismatch: baseline={sorted(base_modes_raw)}, candidate={sorted(cand_modes_raw)}",
            )
        ordered = [m for m in ("on", "off") if m in cand_modes_raw] + [
            m for m in sorted(cand_modes_raw) if m not in {"on", "off"}
        ]
        severity = {"PASS": 0, "INCONCLUSIVE": 1, "FAIL": 2}
        worst_gate = "PASS"
        reasons: list[str] = []
        try:
            for mode in ordered:
                b_res = EvaluationResult.from_dict(base_modes_raw[mode])
                c_res = EvaluationResult.from_dict(cand_modes_raw[mode])
                m_gate, m_reason = _gate_single(b_res, c_res, tolerable_loss)
                reasons.append(f"thinking={mode}: {m_reason}")
                if severity[m_gate] > severity[worst_gate]:
                    worst_gate = m_gate
        except (KeyError, TypeError, ValueError, SweepError) as exc:
            return "INCONCLUSIVE", f"invalid thinking_modes payload: {exc}"
        return worst_gate, "; ".join(reasons)

    return _gate_single(baseline, candidate, tolerable_loss)


def evaluator_protocol_id(eval_fn: Any) -> str | None:
    """The protocol identity an evaluation function declares, if any.

    Built-in evaluators (``make_benchmark_eval_fn``) set ``eval_fn.evaluation_id`` to a
    SHA-256 of the benchmark protocol, the driver script and the runtime environment.
    A custom function may set the same attribute; without it only the run-level
    ``evaluation_id`` identifies the protocol.
    """
    value = getattr(eval_fn, "evaluation_id", None)
    return value if isinstance(value, str) and value else None


def _baseline_inputs(
    plan: SweepPlan, key: str, eval_args: Mapping[str, Any], protocol_id: str | None
) -> dict[str, Any]:
    return {
        "key": key,
        "model": plan.model,
        "source_fingerprint": plan.inspection.source_fingerprint,
        "evaluation_id": plan.config.evaluation_id,
        "protocol_id": protocol_id,
        "eval_args_sha256": config_sha256(dict(eval_args)),
    }


class _BaselineCache:
    """Baseline scores keyed by model, source fingerprint, evaluation protocol and eval_args.

    The key includes the evaluator's own protocol identity, so a shared cache never
    returns a baseline measured under a different benchmark configuration, driver
    script or environment, even when the run-level ``evaluation_id`` is reused.
    """

    def __init__(self, root: Path, plan: SweepPlan, protocol_id: str | None = None):
        self.root = root
        self.plan = plan
        self.protocol_id = protocol_id
        self.store = ArtifactStore(root)

    def _key(self, eval_args: Mapping[str, Any]) -> str:
        return config_sha256(
            {
                "model": self.plan.model,
                "source_fingerprint": self.plan.inspection.source_fingerprint,
                "evaluation_id": self.plan.config.evaluation_id,
                "protocol_id": self.protocol_id,
                "eval_args": dict(eval_args),
            }
        )

    def get_or_evaluate(self, eval_args: Mapping[str, Any], eval_fn: EvaluationFn) -> EvaluationResult:
        key = self._key(eval_args)
        path = f"{key}.json"
        inputs = _baseline_inputs(self.plan, key, eval_args, self.protocol_id)
        try:
            if self.store.is_resumable(path, expected_inputs=inputs):
                payload, _ = self.store.read_json(path)
                return EvaluationResult.from_dict(payload)
        except (ArtifactIntegrityError, OSError, ValueError):
            pass
        output_dir = self.root / "runs" / key
        output_dir.mkdir(parents=True, exist_ok=True)
        result = eval_fn(self.plan.model, output_dir=output_dir, eval_args=dict(eval_args))
        if not isinstance(result, EvaluationResult):
            raise SweepError("eval_fn must return EvaluationResult")
        self.store.put_json(path, result.to_dict(), inputs=inputs)
        return result


class _BudgetTracker:
    def __init__(self, budget: SweepBudget, clock: Clock):
        self.budget = budget
        self.clock = clock
        self.start = clock()
        self.started = 0
        self.best = -math.inf
        self.no_gain = 0
        self.stop = False
        self.stop_reason = "budget exhausted"

    def before(self) -> bool:
        if self.stop:
            return False
        if self.budget.max_trials is not None and self.started >= self.budget.max_trials:
            self.stop = True
            self.stop_reason = "budget exhausted"
            return False
        if self.budget.max_hours is not None and self.clock() - self.start >= self.budget.max_hours * 3600:
            self.stop = True
            self.stop_reason = "budget exhausted"
            return False
        self.started += 1
        return True

    def observe(self, evaluation_or_score: "EvaluationResult | float | None") -> None:
        if evaluation_or_score is None:
            return
        if isinstance(evaluation_or_score, EvaluationResult):
            if not _finite(evaluation_or_score.score):
                return
            score = _oriented_score(evaluation_or_score)
        else:
            score = evaluation_or_score
        if not _finite(score):
            return
        if score > self.best + self.budget.min_gain:
            self.best = score
            self.no_gain = 0
        else:
            self.no_gain += 1
            if self.budget.no_gain_patience is not None and self.no_gain >= self.budget.no_gain_patience:
                self.stop = True
                self.stop_reason = "budget exhausted"

    def observe_result(self, result: CandidateResult, *, config: SweepConfig) -> None:
        self.observe(result.evaluation)
        if (
            config.stop_on_first_pass
            and result.state == "done"
            and result.evaluation is not None
            and (result.gate == "PASS" or (config.tolerable_loss is None and result.gate is None))
            and (config.selection != "throughput" or result.evaluation.throughput is not None)
        ):
            self.stop = True
            self.stop_reason = "stopped at the first candidate that passed the gate"


def _stream_gc_after_eval(
    root: Path,
    plan: SweepPlan,
    result: CandidateResult,
    evaluated_results: Sequence[CandidateResult],
    *,
    store: ArtifactStore,
    shortlisted_ids: Sequence[str] = (),
) -> None:
    policy = plan.config.checkpoint_retention
    if policy == "all":
        return
    cdir = Path(root) / "candidates" / result.candidate_id
    if policy == "none":
        gc_candidate_weights(
            cdir,
            candidate_id=result.candidate_id,
            policy=policy,
            reason="retention=none",
            store=store,
            plan_id=plan.plan_id,
        )
        return
    if result.state == "failed":
        gc_candidate_weights(
            cdir,
            candidate_id=result.candidate_id,
            policy=policy,
            reason="candidate failed",
            store=store,
            plan_id=plan.plan_id,
        )
        return
    shortlist_set = set(shortlisted_ids)
    if policy == "shortlist_and_best" and result.candidate_id in shortlist_set:
        return
    if result.state == "done" and result.gate in {"FAIL", "INCONCLUSIVE"}:
        gc_candidate_weights(
            cdir,
            candidate_id=result.candidate_id,
            policy=policy,
            reason=f"gate={result.gate}",
            store=store,
            plan_id=plan.plan_id,
        )
        return
    plan_order = [candidate.candidate_id for candidate in plan.candidates]
    running = select_best(evaluated_results, selection=plan.config.selection, plan_order=plan_order)
    if running.status == "selected" and running.best_candidate is not None:
        keep = {running.best_candidate}
        if plan.config.selection == "balanced":
            order_map = {cid: idx for idx, cid in enumerate(plan_order)}
            eligible_items = [
                item
                for item in evaluated_results
                if item.state == "done"
                and item.complete
                and item.evaluation is not None
                and _finite(item.evaluation.score)
                and item.gate in {None, "PASS"}
                and item.evaluation.throughput is not None
                and _finite(item.evaluation.throughput)
            ]
            for item in eligible_items:
                s_i = _oriented_score(item.evaluation)
                t_i = float(item.evaluation.throughput)
                o_i = order_map.get(item.candidate_id, len(order_map))
                dominated = any(
                    other.candidate_id != item.candidate_id
                    and _oriented_score(other.evaluation) >= s_i
                    and float(other.evaluation.throughput) >= t_i
                    and (
                        _oriented_score(other.evaluation) > s_i
                        or float(other.evaluation.throughput) > t_i
                        or order_map.get(other.candidate_id, len(order_map)) < o_i
                    )
                    for other in eligible_items
                )
                if not dominated:
                    keep.add(item.candidate_id)
        if policy == "shortlist_and_best":
            keep |= shortlist_set
        apply_retention_policy(
            root,
            policy=policy,
            retain_ids=keep,
            candidate_ids=[item.candidate_id for item in evaluated_results],
            reason=f"superseded by {running.best_candidate}",
            store=store,
            plan_id=plan.plan_id,
        )


def _finalize_retention(
    root: Path,
    plan: SweepPlan,
    selection: SelectionResult,
    *,
    store: ArtifactStore,
    shortlisted_ids: Sequence[str] = (),
) -> None:
    policy = plan.config.checkpoint_retention
    all_ids = [candidate.candidate_id for candidate in plan.candidates]
    if policy == "all":
        retain = set(all_ids)
    elif policy == "none":
        retain = set()
    elif policy == "shortlist_and_best":
        retain = set(shortlisted_ids)
        if selection.best_candidate is not None:
            retain.add(selection.best_candidate)
    else:
        retain = {selection.best_candidate} if selection.best_candidate is not None else set()

    if policy != "all":
        apply_retention_policy(
            root,
            policy=policy,
            retain_ids=retain,
            candidate_ids=all_ids,
            reason="final retention sweep",
            store=store,
            plan_id=plan.plan_id,
        )
    store.put_json(
        "gc_summary.json",
        {
            "schema_version": SWEEP_SCHEMA_VERSION,
            "plan_id": plan.plan_id,
            "policy": policy,
            "retained_candidates": [cid for cid in all_ids if cid in retain],
            "reclaimed_bytes": total_reclaimed_bytes(root),
        },
        inputs={"plan_id": plan.plan_id, "policy": policy},
    )


def _skipped(candidate: Candidate, state: str, reason: str) -> CandidateResult:
    return CandidateResult(
        candidate_id=candidate.candidate_id,
        state=state,
        stage="budget",
        complete=True,
        requested_config_sha256=candidate.requested_config_sha256,
        resolved_config_sha256=None,
        checkpoint_fingerprint=None,
        qda=None,
        evaluation=None,
        gate=None,
        decision=state,
        reason=reason,
        error=None,
        attempt=1,
    )


def _write_result(
    store: ArtifactStore,
    plan: SweepPlan,
    candidate: Candidate,
    result: CandidateResult,
    reference: QdaReference | None = None,
) -> None:
    inputs = _candidate_result_inputs(plan, candidate, reference)
    attempt_path = f"candidates/{candidate.candidate_id}/attempt-{result.attempt}.json"
    store.put_json(attempt_path, result.to_dict(), inputs={**inputs, "attempt": result.attempt})
    store.put_json(f"candidates/{candidate.candidate_id}/result.json", result.to_dict(), inputs=inputs)


def _load_existing(
    store: ArtifactStore,
    plan: SweepPlan,
    candidate: Candidate,
    reference: QdaReference | None = None,
) -> tuple[CandidateResult, str] | None:
    path = f"candidates/{candidate.candidate_id}/result.json"
    if store.record(path) is None:
        return None
    inputs = _candidate_result_inputs(plan, candidate, reference)
    if not store.is_resumable(path, expected_inputs=inputs):
        raise SweepResumeError(f"candidate result input drift: {candidate.candidate_id}")
    payload, digest = store.read_json(path)
    try:
        result = CandidateResult.from_dict(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise SweepResumeError(f"invalid candidate result for {candidate.candidate_id}: {exc}") from exc
    return result, digest


def _attempt_reference(
    store: ArtifactStore, candidate_id: str, result: CandidateResult, digest: str
) -> AttemptReference:
    path = f"candidates/{candidate_id}/attempt-{result.attempt}.json"
    record = store.record(path)
    if record is not None:
        return AttemptReference(result.attempt, path, record["sha256"])
    return AttemptReference(result.attempt, f"candidates/{candidate_id}/result.json", digest)


class _QdaCostAccumulator:
    def __init__(self):
        self.reference_elapsed_s = 0.0
        self.scoring_elapsed_s = 0.0
        self.formal_eval_elapsed_s = 0.0
        self.reference_tokens = 0
        self.scored_tokens = 0
        self.scored_candidates = 0
        self.formally_evaluated_candidates = 0

    def add_score(self, result: QdaResult, elapsed_s: float) -> None:
        self.scoring_elapsed_s += elapsed_s
        if result.status == "measured":
            self.scored_candidates += 1
            self.scored_tokens += result.tokens

    def report(self) -> QdaCostReport:
        return QdaCostReport(
            reference_elapsed_s=self.reference_elapsed_s,
            scoring_elapsed_s=self.scoring_elapsed_s,
            formal_eval_elapsed_s=self.formal_eval_elapsed_s,
            reference_tokens=self.reference_tokens,
            scored_tokens=self.scored_tokens,
            scored_candidates=self.scored_candidates,
            formally_evaluated_candidates=self.formally_evaluated_candidates,
            notes=("formal_eval_elapsed_s covers candidate evaluations only",),
        )


def _record_failed_attempt(
    store: ArtifactStore | None,
    plan: SweepPlan,
    planned_candidate: Candidate,
    *,
    stage: str,
    resolved_config_sha256: str | None,
    checkpoint_fingerprint: str | None,
    qda_result: QdaResult | None,
    error: str,
    attempt: int,
    history: tuple[AttemptReference, ...],
    qda_reference: QdaReference | None = None,
) -> tuple[int, tuple[AttemptReference, ...]]:
    failed = CandidateResult(
        candidate_id=planned_candidate.candidate_id,
        state="failed",
        stage=stage,
        complete=True,
        requested_config_sha256=planned_candidate.requested_config_sha256,
        resolved_config_sha256=resolved_config_sha256,
        checkpoint_fingerprint=checkpoint_fingerprint,
        qda=qda_result,
        evaluation=None,
        gate=None,
        decision="failed",
        reason=error,
        error=error,
        attempt=attempt,
        attempt_history=history,
    )
    if store is not None:
        inputs = _candidate_result_inputs(plan, planned_candidate, qda_reference)
        attempt_path = f"candidates/{planned_candidate.candidate_id}/attempt-{attempt}.json"
        record = store.put_json(attempt_path, failed.to_dict(), inputs={**inputs, "attempt": attempt})
        history = history + (AttemptReference(attempt, attempt_path, record["sha256"]),)
    return attempt + 1, history


def _run_candidate(
    plan: SweepPlan,
    candidate: Candidate,
    *,
    eval_fn: EvaluationFn,
    executor: QuantizeExecutor,
    baseline_cache: _BaselineCache,
    qda_policy: QdaPolicy | None,
    qda_scorer: QdaScorer | None,
    qda_reference: QdaReference | None,
    qda_reference_error: str | None,
    qda_cost: _QdaCostAccumulator,
    clock: Clock,
    attempt: int,
    history: tuple[AttemptReference, ...],
    evaluate: bool = True,
    store: ArtifactStore | None = None,
    repair_hook: Callable[..., StageRepairDirective | None] | None = None,
    candidate_resolver: Callable[[Candidate], Candidate] | None = None,
) -> CandidateResult:
    planned_candidate = candidate
    active_candidate = candidate_resolver(candidate) if candidate_resolver is not None else candidate
    candidate_dir = Path(plan.config.output_dir) / "candidates" / planned_candidate.candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    quant_state_path = candidate_dir / "quantize_state.json"

    resolved_model_path: Path | None = None
    resolved_cfg_sha: str | None = None
    checkpoint_fingerprint: str | None = None
    qda_result: QdaResult | None = None
    qda_done = False

    if plan.config.resume and quant_state_path.is_file() and candidate_has_weights(candidate_dir):
        try:
            saved = json.loads(quant_state_path.read_text(encoding="utf-8"))
            if saved.get("active_config_sha256") == config_sha256(active_candidate.config):
                saved_path = Path(str(saved["resolved_model_path"]))
                # Reuse only a checkpoint that is still complete and unchanged; a missing or
                # replaced shard means re-quantizing, before any evaluation server starts.
                if (
                    saved_path.exists()
                    and checkpoint_missing_shards(saved_path) is None
                    and _checkpoint_fingerprint(saved_path) == str(saved["checkpoint_fingerprint"])
                ):
                    resolved_model_path = saved_path
                    resolved_cfg_sha = str(saved["resolved_config_sha256"])
                    checkpoint_fingerprint = str(saved["checkpoint_fingerprint"])
        except (OSError, ValueError, KeyError, TypeError):
            resolved_model_path = None

    while True:
        stage = "quantize"
        evaluation = None
        gate = None
        reason = ""
        error = None
        try:
            if resolved_model_path is None:
                quantized = executor.run(plan.model, active_candidate, candidate_dir=candidate_dir, plan=plan)
                stage = "audit"
                repair_exported_checkpoint(
                    plan.model,
                    quantized.resolved_model_path,
                    receipt_path=candidate_dir / "export_repair.json",
                )
                audit = audit_autoround_export(quantized.resolved_model_path)
                if audit.status != "passed":
                    raise SweepCandidateError(f"checkpoint audit failed: {audit.to_dict()['issues'][:3]}")
                resolved_model_path = Path(quantized.resolved_model_path)
                resolved_cfg_sha = quantized.resolved_config_sha256
                checkpoint_fingerprint = _checkpoint_fingerprint(resolved_model_path)
                quant_state_path.write_text(
                    json.dumps(
                        {
                            "active_config_sha256": config_sha256(active_candidate.config),
                            "resolved_model_path": str(resolved_model_path),
                            "resolved_config_sha256": resolved_cfg_sha,
                            "checkpoint_fingerprint": checkpoint_fingerprint,
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                qda_done = False

            if not qda_done and qda_policy is not None and qda_policy.mode in {"observe", "prune"}:
                stage = "qda"
                while True:
                    qda_start = clock()
                    if qda_scorer is None or qda_reference is None:
                        qda_result = unavailable_qda_result(qda_reference_error or "QDA reference is unavailable")
                        qda_cost.add_score(qda_result, clock() - qda_start)
                        qda_done = True
                        break
                    try:
                        qda_result = qda_scorer.score(
                            str(resolved_model_path),
                            reference=qda_reference,
                            output_dir=candidate_dir / "qda",
                        )
                        validate_qda_result(qda_result, qda_reference)
                        qda_cost.add_score(qda_result, clock() - qda_start)
                        qda_done = True
                        break
                    except WorkflowPauseSignal:
                        raise
                    except Exception as qda_exc:
                        qda_err = f"{type(qda_exc).__name__}: {qda_exc}"
                        outcome = (
                            repair_hook(
                                phase="qda",
                                planned_candidate=planned_candidate,
                                active_candidate=active_candidate,
                                error_message=qda_err,
                                candidate_dir=candidate_dir,
                            )
                            if repair_hook is not None
                            else None
                        )
                        if outcome is None:
                            qda_result = unavailable_qda_result(qda_err, qda_reference, elapsed_s=clock() - qda_start)
                            qda_cost.add_score(qda_result, clock() - qda_start)
                            qda_done = True
                            break
                        attempt, history = _record_failed_attempt(
                            store,
                            plan,
                            planned_candidate,
                            stage="qda",
                            resolved_config_sha256=resolved_cfg_sha,
                            checkpoint_fingerprint=checkpoint_fingerprint,
                            qda_result=None,
                            error=qda_err,
                            attempt=attempt,
                            history=history,
                            qda_reference=qda_reference,
                        )
                        if outcome.eval_args is not None:
                            active_candidate = replace(active_candidate, eval_args=dict(outcome.eval_args))
                        if outcome.mode == "requantize_candidate":
                            if outcome.candidate is not None:
                                active_candidate = outcome.candidate
                                if outcome.eval_args is not None:
                                    active_candidate = replace(active_candidate, eval_args=dict(outcome.eval_args))
                            if plan.config.checkpoint_retention != "all":
                                gc_candidate_weights(
                                    candidate_dir,
                                    candidate_id=planned_candidate.candidate_id,
                                    policy=plan.config.checkpoint_retention,
                                    reason="repair: requantize after QDA failure",
                                    store=store,
                                    plan_id=plan.plan_id,
                                )
                            quant_state_path.unlink(missing_ok=True)
                            resolved_model_path = None
                            resolved_cfg_sha = None
                            checkpoint_fingerprint = None
                            break
                if resolved_model_path is None:
                    continue

            if not evaluate:
                return CandidateResult(
                    candidate_id=planned_candidate.candidate_id,
                    state="deferred",
                    stage="qda",
                    complete=False,
                    requested_config_sha256=planned_candidate.requested_config_sha256,
                    resolved_config_sha256=resolved_cfg_sha,
                    checkpoint_fingerprint=checkpoint_fingerprint,
                    qda=qda_result,
                    evaluation=None,
                    gate=None,
                    decision="deferred",
                    reason="awaiting QDA shortlist",
                    error=None,
                    attempt=attempt,
                    attempt_history=history,
                )

            stage = "evaluate"
            baseline = None
            baseline_error = None
            if plan.config.tolerable_loss is not None:
                try:
                    baseline = baseline_cache.get_or_evaluate(active_candidate.eval_args, eval_fn)
                except WorkflowPauseSignal:
                    raise
                except Exception as exc:
                    baseline_error = f"{type(exc).__name__}: {exc}"
            eval_start = clock()
            evaluation = eval_fn(
                str(resolved_model_path),
                output_dir=candidate_dir / "eval",
                eval_args=dict(active_candidate.eval_args),
            )
            qda_cost.formal_eval_elapsed_s += clock() - eval_start
            if not isinstance(evaluation, EvaluationResult):
                raise SweepCandidateError("eval_fn must return EvaluationResult")
            if "checkpoint_bytes" not in evaluation.details:
                ckpt_bytes = checkpoint_bytes(resolved_model_path)
                if ckpt_bytes is not None:
                    evaluation = replace(
                        evaluation,
                        details={**copy.deepcopy(evaluation.details), "checkpoint_bytes": ckpt_bytes},
                    )
            qda_cost.formally_evaluated_candidates += 1
            stage = "close"
            gate, reason = _gate(baseline, evaluation, plan.config.tolerable_loss)
            if baseline_error is not None and plan.config.tolerable_loss is not None:
                gate, reason = "INCONCLUSIVE", f"baseline evaluation failed: {baseline_error}"
            state = "done"
            decision = "eligible"
            complete = True
            break
        except WorkflowPauseSignal:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            outcome = (
                repair_hook(
                    phase="quantize" if stage in {"quantize", "audit"} else stage,
                    planned_candidate=planned_candidate,
                    active_candidate=active_candidate,
                    error_message=error,
                    candidate_dir=candidate_dir,
                )
                if repair_hook is not None and stage in {"quantize", "audit", "evaluate"}
                else None
            )
            if outcome is not None:
                attempt, history = _record_failed_attempt(
                    store,
                    plan,
                    planned_candidate,
                    stage=stage,
                    resolved_config_sha256=resolved_cfg_sha,
                    checkpoint_fingerprint=checkpoint_fingerprint,
                    qda_result=qda_result,
                    error=error,
                    attempt=attempt,
                    history=history,
                    qda_reference=qda_reference,
                )
                if outcome.eval_args is not None:
                    active_candidate = replace(active_candidate, eval_args=dict(outcome.eval_args))
                if outcome.mode == "requantize_candidate" or stage in {"quantize", "audit"}:
                    if outcome.candidate is not None:
                        active_candidate = outcome.candidate
                        if outcome.eval_args is not None:
                            active_candidate = replace(active_candidate, eval_args=dict(outcome.eval_args))
                    if resolved_model_path is not None and plan.config.checkpoint_retention != "all":
                        gc_candidate_weights(
                            candidate_dir,
                            candidate_id=planned_candidate.candidate_id,
                            policy=plan.config.checkpoint_retention,
                            reason=f"repair: requantize after {stage} failure",
                            store=store,
                            plan_id=plan.plan_id,
                        )
                    quant_state_path.unlink(missing_ok=True)
                    resolved_model_path = None
                    resolved_cfg_sha = None
                    checkpoint_fingerprint = None
                    qda_done = False
                continue

            state = "failed"
            decision = "failed"
            complete = True
            reason = error
            break

    return CandidateResult(
        candidate_id=planned_candidate.candidate_id,
        state=state,
        stage=stage,
        complete=complete,
        requested_config_sha256=planned_candidate.requested_config_sha256,
        resolved_config_sha256=resolved_cfg_sha,
        checkpoint_fingerprint=checkpoint_fingerprint,
        qda=qda_result,
        evaluation=evaluation,
        gate=gate,
        decision=decision,
        reason=reason,
        error=error,
        attempt=attempt,
        attempt_history=history,
    )


def _evaluate_prepared(
    plan: SweepPlan,
    candidate: Candidate,
    prepared: CandidateResult,
    *,
    eval_fn: EvaluationFn,
    baseline_cache: _BaselineCache,
    qda_cost: _QdaCostAccumulator,
    clock: Clock,
    executor: QuantizeExecutor | None = None,
    store: ArtifactStore | None = None,
    qda_reference: QdaReference | None = None,
    repair_hook: Callable[..., StageRepairDirective | None] | None = None,
    candidate_resolver: Callable[[Candidate], Candidate] | None = None,
) -> CandidateResult:
    if prepared.state == "failed":
        return prepared
    planned_candidate = candidate
    active_candidate = candidate_resolver(candidate) if candidate_resolver is not None else candidate
    candidate_dir = Path(plan.config.output_dir) / "candidates" / planned_candidate.candidate_id
    checkpoint = candidate_dir / "quantized"
    attempt = prepared.attempt
    history = prepared.attempt_history
    resolved_cfg_sha = prepared.resolved_config_sha256
    checkpoint_fingerprint = prepared.checkpoint_fingerprint

    while True:
        try:
            baseline = None
            baseline_error = None
            if plan.config.tolerable_loss is not None:
                try:
                    baseline = baseline_cache.get_or_evaluate(active_candidate.eval_args, eval_fn)
                except WorkflowPauseSignal:
                    raise
                except Exception as exc:
                    baseline_error = f"{type(exc).__name__}: {exc}"
            start = clock()
            evaluation = eval_fn(
                str(checkpoint),
                output_dir=candidate_dir / "eval",
                eval_args=dict(active_candidate.eval_args),
            )
            qda_cost.formal_eval_elapsed_s += clock() - start
            if not isinstance(evaluation, EvaluationResult):
                raise SweepCandidateError("eval_fn must return EvaluationResult")
            if "checkpoint_bytes" not in evaluation.details:
                ckpt_bytes = checkpoint_bytes(checkpoint)
                if ckpt_bytes is not None:
                    evaluation = replace(
                        evaluation,
                        details={**copy.deepcopy(evaluation.details), "checkpoint_bytes": ckpt_bytes},
                    )
            qda_cost.formally_evaluated_candidates += 1
            gate, reason = _gate(baseline, evaluation, plan.config.tolerable_loss)
            if baseline_error is not None and plan.config.tolerable_loss is not None:
                gate, reason = "INCONCLUSIVE", f"baseline evaluation failed: {baseline_error}"
            return replace(
                prepared,
                state="done",
                stage="close",
                complete=True,
                resolved_config_sha256=resolved_cfg_sha,
                checkpoint_fingerprint=checkpoint_fingerprint,
                evaluation=evaluation,
                gate=gate,
                decision="eligible",
                reason=reason,
                error=None,
                attempt=attempt,
                attempt_history=history,
            )
        except WorkflowPauseSignal:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            outcome = (
                repair_hook(
                    phase="evaluate",
                    planned_candidate=planned_candidate,
                    active_candidate=active_candidate,
                    error_message=error,
                    candidate_dir=candidate_dir,
                )
                if repair_hook is not None
                else None
            )
            if outcome is not None:
                attempt, history = _record_failed_attempt(
                    store,
                    plan,
                    planned_candidate,
                    stage="evaluate",
                    resolved_config_sha256=resolved_cfg_sha,
                    checkpoint_fingerprint=checkpoint_fingerprint,
                    qda_result=prepared.qda,
                    error=error,
                    attempt=attempt,
                    history=history,
                    qda_reference=qda_reference,
                )
                if outcome.eval_args is not None:
                    active_candidate = replace(active_candidate, eval_args=dict(outcome.eval_args))
                if outcome.mode == "requantize_candidate":
                    if executor is None:
                        return replace(
                            prepared,
                            state="failed",
                            stage="evaluate",
                            complete=True,
                            gate=None,
                            decision="failed",
                            reason=error,
                            error=error,
                            attempt=attempt,
                            attempt_history=history,
                        )
                    if outcome.candidate is not None:
                        active_candidate = outcome.candidate
                        if outcome.eval_args is not None:
                            active_candidate = replace(active_candidate, eval_args=dict(outcome.eval_args))
                    if plan.config.checkpoint_retention != "all":
                        gc_candidate_weights(
                            candidate_dir,
                            candidate_id=planned_candidate.candidate_id,
                            policy=plan.config.checkpoint_retention,
                            reason="repair: requantize after prune-stage evaluation failure",
                            store=store,
                            plan_id=plan.plan_id,
                        )
                    quantized = executor.run(plan.model, active_candidate, candidate_dir=candidate_dir, plan=plan)
                    repair_exported_checkpoint(
                        plan.model,
                        quantized.resolved_model_path,
                        receipt_path=candidate_dir / "export_repair.json",
                    )
                    audit = audit_autoround_export(quantized.resolved_model_path)
                    if audit.status != "passed":
                        raise SweepCandidateError(f"checkpoint audit failed: {audit.to_dict()['issues'][:3]}")
                    checkpoint = Path(quantized.resolved_model_path)
                    resolved_cfg_sha = quantized.resolved_config_sha256
                    checkpoint_fingerprint = _checkpoint_fingerprint(checkpoint)
                continue

            return replace(
                prepared,
                state="failed",
                stage="evaluate",
                complete=True,
                resolved_config_sha256=resolved_cfg_sha,
                checkpoint_fingerprint=checkpoint_fingerprint,
                gate=None,
                decision="failed",
                reason=error,
                error=error,
                attempt=attempt,
                attempt_history=history,
            )


def select_best(
    results: Sequence[CandidateResult],
    *,
    selection: str = "accuracy",
    plan_order: Sequence[str] | None = None,
) -> SelectionResult:
    if selection not in _SELECTION_MODES:
        raise SweepError(f"unsupported selection mode: {selection!r}")
    order = {candidate_id: index for index, candidate_id in enumerate(plan_order or [])}
    eligible = []
    rejected = []
    for result in results:
        if (
            result.state == "done"
            and result.complete
            and result.evaluation is not None
            and _finite(result.evaluation.score)
            and result.gate in {None, "PASS"}
        ):
            eligible.append(result)
        else:
            reason = result.error or result.reason or f"state={result.state}, gate={result.gate}"
            rejected.append({"candidate_id": result.candidate_id, "reason": reason})
    eligible.sort(key=lambda item: order.get(item.candidate_id, len(order)))
    if not eligible:
        return SelectionResult("inconclusive", None, "no eligible candidate", (), tuple(rejected))

    if selection == "accuracy":
        winner = max(
            eligible,
            key=lambda item: (_oriented_score(item.evaluation), -order.get(item.candidate_id, len(order))),
        )
        reason = "lowest score" if _evaluation_direction(winner.evaluation) == "lower" else "highest score"
    elif selection == "accuracy_then_throughput":
        best_score = max(_oriented_score(item.evaluation) for item in eligible)
        tied = [item for item in eligible if _oriented_score(item.evaluation) == best_score]
        if len(tied) > 1:
            protocol_values = [item.evaluation.details.get("throughput_protocol") for item in tied]
            protocols = set(protocol_values)
            throughputs = [item.evaluation.throughput for item in tied]
            if (
                len(protocols) != 1
                or not isinstance(protocol_values[0], str)
                or not protocol_values[0]
                or any(value is None or not _finite(value) or value <= 0 for value in throughputs)
            ):
                return SelectionResult(
                    "inconclusive",
                    None,
                    "top candidates lack comparable throughput",
                    tuple(item.candidate_id for item in eligible),
                    tuple(rejected),
                )
            winner = max(tied, key=lambda item: item.evaluation.throughput)
            reason = (
                "lowest score, then throughput"
                if _evaluation_direction(winner.evaluation) == "lower"
                else "highest score, then throughput"
            )
        else:
            winner = tied[0]
            reason = "lowest score" if _evaluation_direction(winner.evaluation) == "lower" else "highest score"
    elif selection == "balanced":
        protocol_values = [item.evaluation.details.get("throughput_protocol") for item in eligible]
        protocols = set(protocol_values)
        if (
            any(
                item.evaluation.throughput is None
                or not _finite(item.evaluation.throughput)
                or item.evaluation.throughput <= 0
                for item in eligible
            )
            or len(protocols) != 1
            or not isinstance(protocol_values[0], str)
            or not protocol_values[0]
        ):
            return SelectionResult(
                "inconclusive",
                None,
                "balanced selection requires comparable throughput evidence",
                tuple(item.candidate_id for item in eligible),
                tuple(rejected),
            )
        oriented_scores = [_oriented_score(item.evaluation) for item in eligible]
        min_acc, max_acc = min(oriented_scores), max(oriented_scores)
        max_tput = max(float(item.evaluation.throughput) for item in eligible)

        def _balanced_key(item: CandidateResult) -> tuple[float, float, float, int]:
            acc = _oriented_score(item.evaluation)
            acc_norm = 1.0 if max_acc == min_acc else (acc - min_acc) / (max_acc - min_acc)
            tput = float(item.evaluation.throughput)
            tput_norm = tput / max_tput
            composite = round(0.5 * acc_norm + 0.5 * tput_norm, 12)
            return (composite, acc, tput, -order.get(item.candidate_id, len(order)))

        winner = max(eligible, key=_balanced_key)
        reason = "best balanced accuracy and throughput"
    else:
        protocol_values = [item.evaluation.details.get("throughput_protocol") for item in eligible]
        protocols = set(protocol_values)
        if (
            any(
                item.evaluation.throughput is None
                or not _finite(item.evaluation.throughput)
                or item.evaluation.throughput <= 0
                for item in eligible
            )
            or len(protocols) != 1
            or not isinstance(protocol_values[0], str)
            or not protocol_values[0]
        ):
            return SelectionResult(
                "inconclusive",
                None,
                "throughput selection requires comparable throughput evidence",
                tuple(item.candidate_id for item in eligible),
                tuple(rejected),
            )
        winner = max(eligible, key=lambda item: item.evaluation.throughput)
        reason = "highest throughput among gated candidates"

    for item in eligible:
        if item.candidate_id != winner.candidate_id:
            rejected.append({"candidate_id": item.candidate_id, "reason": "lower ranked than selected candidate"})
    return SelectionResult(
        "selected",
        winner.candidate_id,
        reason,
        tuple(item.candidate_id for item in eligible),
        tuple(rejected),
    )


def execute_sweep(
    plan: SweepPlan,
    *,
    eval_fn: EvaluationFn,
    quantize_executor: QuantizeExecutor | None = None,
    qda_scorer: Any | None = None,
    artifact_store: ArtifactStore | None = None,
    clock: Clock = time.monotonic,
    repair_hook: Callable[..., StageRepairDirective | None] | None = None,
    candidate_resolver: Callable[[Candidate], Candidate] | None = None,
) -> SweepReport:
    qda_policy = _coerce_qda_policy(plan.config.qda)
    if qda_policy is not None and qda_policy.mode == "prune":
        from inc_auto_quant.prune import execute_prune

        return execute_prune(
            plan,
            eval_fn=eval_fn,
            qda_scorer=qda_scorer,
            quantize_executor=quantize_executor,
            artifact_store=artifact_store,
            clock=clock,
            repair_hook=repair_hook,
            candidate_resolver=candidate_resolver,
        )
    root = Path(artifact_store.root) if artifact_store is not None else Path(plan.config.output_dir)
    if artifact_store is not None and root != Path(plan.config.output_dir):
        plan = replace(plan, config=replace(plan.config, output_dir=root))
    root.mkdir(parents=True, exist_ok=True)
    store = artifact_store or ArtifactStore(root)
    if plan.config.resume and store.record("plan.json") is not None:
        stored, _ = store.read_json("plan.json")
        if stored.get("plan_id") != plan.plan_id:
            raise SweepResumeError("stored plan_id does not match the resumed plan")
    store.put_json("plan.json", plan.to_dict(), inputs={"plan_id": plan.plan_id})
    executor = quantize_executor or AutoRoundQuantizeExecutor()
    baseline_cache = _BaselineCache(
        Path(plan.config.baseline_cache_dir) if plan.config.baseline_cache_dir is not None else root / "baselines",
        plan,
        evaluator_protocol_id(eval_fn),
    )
    qda_reference = None
    qda_reference_error = None
    qda_cost = _QdaCostAccumulator()
    if qda_policy is not None and qda_policy.mode == "observe":
        if qda_scorer is None:
            qda_reference_error = "qda_scorer is not configured"
        else:
            reference_start = clock()
            try:
                qda_reference = qda_scorer.prepare_reference(
                    plan.model,
                    config=qda_policy.reference,
                    output_dir=root / "qda" / "reference",
                )
                validate_qda_reference(qda_reference, policy=qda_policy, require_self_check=False)
                if qda_reference.source_fingerprint != plan.inspection.source_fingerprint:
                    raise SweepError("QDA reference source fingerprint does not match the plan")
                qda_cost.reference_tokens = sum(qda_reference.domain_tokens.values())
                store.put_json(
                    "qda/reference.json",
                    qda_reference.to_dict(),
                    inputs={"plan_id": plan.plan_id, "qda_policy_sha256": qda_policy.sha256},
                )
            except Exception as exc:
                qda_reference = None
                qda_reference_error = f"{type(exc).__name__}: {exc}"
            qda_cost.reference_elapsed_s += clock() - reference_start
        if qda_reference_error is not None:
            store.put_json(
                "qda/reference_error.json",
                {"error": qda_reference_error, "policy_sha256": qda_policy.sha256},
                inputs={"plan_id": plan.plan_id, "qda_policy_sha256": qda_policy.sha256},
            )
    tracker = _BudgetTracker(plan.config.budget, clock)
    results = []
    for candidate in plan.candidates:
        previous = _load_existing(store, plan, candidate, qda_reference) if plan.config.resume else None
        if previous is not None:
            prior, digest = previous
            if prior.state != "failed" or not plan.config.retry_failed:
                tracker.started += 1
                results.append(prior)
                tracker.observe_result(prior, config=plan.config)
                continue
            attempt = prior.attempt + 1
            history = prior.attempt_history + (_attempt_reference(store, candidate.candidate_id, prior, digest),)
        else:
            attempt = 1
            history = ()
        if not tracker.before():
            results.append(_skipped(candidate, "skipped_budget", tracker.stop_reason))
            continue
        result = _run_candidate(
            plan,
            candidate,
            eval_fn=eval_fn,
            executor=executor,
            baseline_cache=baseline_cache,
            qda_policy=qda_policy,
            qda_scorer=qda_scorer,
            qda_reference=qda_reference,
            qda_reference_error=qda_reference_error,
            qda_cost=qda_cost,
            clock=clock,
            attempt=attempt,
            history=history,
            store=store,
            repair_hook=repair_hook,
            candidate_resolver=candidate_resolver,
        )
        _write_result(store, plan, candidate, result, qda_reference)
        tracker.observe_result(result, config=plan.config)
        results.append(result)
        _stream_gc_after_eval(root, plan, result, results, store=store)

    selection = select_best(
        results,
        selection=plan.config.selection,
        plan_order=[candidate.candidate_id for candidate in plan.candidates],
    )
    final = []
    for result in results:
        if result.candidate_id == selection.best_candidate:
            result = replace(result, decision="selected", reason=selection.reason)
        elif result.state == "done":
            result = replace(result, decision="not_selected", reason="not selected")
        final.append(result)
        candidate = next(item for item in plan.candidates if item.candidate_id == result.candidate_id)
        _write_result(store, plan, candidate, result, qda_reference)
    _finalize_retention(root, plan, selection, store=store)
    if qda_policy is not None and qda_policy.mode == "observe":
        store.put_json(
            "qda_cost.json",
            qda_cost.report().to_dict(),
            inputs={"plan_id": plan.plan_id, "qda_policy_sha256": qda_policy.sha256},
        )
    report = SweepReport(
        plan_id=plan.plan_id,
        status="completed",
        coverage="full",
        candidates=tuple(final),
        selection=selection,
    )
    store.put_json("sweep_report.json", report.to_dict(), inputs={"plan_id": plan.plan_id})
    from inc_auto_quant.qda_validation import best_recipe_payload

    payload = best_recipe_payload(report)
    if payload is not None:
        store.put_json("best_recipe.json", payload, inputs={"plan_id": plan.plan_id})
    else:
        # A recipe left by an earlier run in this directory is not this run's result.
        store.delete("best_recipe.json")
    return report


def autoround_sweep(
    model: str,
    candidates: Sequence[Candidate],
    *,
    config: SweepConfig,
    eval_fn: EvaluationFn,
    recipe_catalog: RecipeCatalog | None = None,
    analysis: Any | None = None,
    quantize_executor: QuantizeExecutor | None = None,
    qda_scorer: QdaScorer | None = None,
) -> SweepReport:
    plan = plan_sweep(
        model,
        candidates,
        config=config,
        recipe_catalog=recipe_catalog,
        analysis=analysis,
    )
    return execute_sweep(
        plan,
        eval_fn=eval_fn,
        quantize_executor=quantize_executor,
        qda_scorer=qda_scorer,
    )


__getattr__ = renamed_attributes(
    __name__,
    {
        "plan_autoround_sweep": "plan_sweep",
        "AutoRoundCandidate": "Candidate",
    },
    globals(),
)
