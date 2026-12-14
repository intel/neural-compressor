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

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from inc_auto_quant.contracts import config_sha256

_ALLOWED_ACTIONS = frozenset(
    {
        "create_venv",
        "install_locked_packages",
        "retry_failed_operation",
        "resume",
        "migrate_worker",
        "adjust_evaluation_resources",
        "adjust_serving_compat",
        "adjust_candidate_config",
        "apply_reviewed_patch",
        "request_user_decision",
        "stop",
    }
)
_QUALITY_FORBIDDEN_FIELDS = frozenset(
    {
        "task",
        "tasks",
        "metric",
        "metrics",
        "fewshot",
        "few_shot",
        "baseline",
        "gate",
        "selection",
        "evaluation_id",
        "num_runs",
        "temperature",
        "top_p",
        "max_tokens",
        "generation_config",
    }
)
_FORBIDDEN_FIELDS = _QUALITY_FORBIDDEN_FIELDS | frozenset({"max_model_len"})
_RESOURCE_FIELDS = frozenset({"gpu_memory_utilization", "batch_size", "max_num_seqs", "max_num_batched_tokens"})
_SERVING_COMPAT_FIELDS = frozenset(
    {
        "tp_size",
        "tensor_parallel_size",
        "enforce_eager",
        "gpu_memory_utilization",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "hf_overrides",
        "dtype",
        "quantization",
        "trust_remote_code",
    }
)
_CANDIDATE_CONFIG_FIELDS = frozenset(
    {
        "add_ignore_layers",
        "batch_size",
        "seqlen",
        "nsamples",
        "model_free",
        "iters",
        "low_cpu_mem_usage",
        "gradient_accumulate_steps",
        "layer_config_overrides",
    }
)
_LAYER_MENTION_RE = re.compile(r"(?:model\.)?(?:language_model\.)?layers\.\d+\.([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)")
_TENSOR_PARAM_SUFFIXES = (".weight", ".bias", ".qweight", ".scales", ".weight_scale", ".input_scale")


def _extract_suspected_layers(message: str) -> list[str]:
    found: list[str] = []
    for match in _LAYER_MENTION_RE.findall(message):
        cleaned = match
        for suffix in _TENSOR_PARAM_SUFFIXES:
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len(suffix)]
                break
        if cleaned and cleaned not in found:
            found.append(cleaned)
    return found


class RepairError(ValueError):
    pass


class FailureKind(str, Enum):
    """Category of a stage or run failure; the value is what reports store as ``category``."""

    ENVIRONMENT_MISSING = "environment_missing"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    QUANT_CONFIG = "quant_config"
    MODEL_UNSUPPORTED = "model_unsupported"
    RUNTIME_KERNEL = "runtime_kernel"
    EVALUATION_PROTOCOL = "evaluation_protocol"
    UNKNOWN = "unknown"
    # Run-level outcomes recorded as unresolved issues.
    PREFLIGHT = "preflight"
    APPROVAL_DENIED = "approval_denied"
    APPROVAL_REJECTED = "approval_rejected"
    REPAIR_BUDGET = "repair_budget"


class FailureHandling(str, Enum):
    """What the workflow does with a failure of a given kind."""

    #: Try bounded automatic repairs, then retry the failed stage.
    RETRY = "retry"
    #: Needs a person: pause for a decision (approval policy ``gated``) before retrying.
    ASK = "ask"
    #: No repair: the candidate or run fails and the reason is reported.
    FAIL = "fail"


@dataclass(frozen=True)
class FailurePolicy:
    handling: FailureHandling
    #: Repair actions an advisor or the heuristic planner may propose for this kind.
    repair_actions: frozenset[str]


_DECIDE = frozenset({"request_user_decision", "stop"})
#: The single table that decides how each failure kind is handled.
FAILURE_POLICIES: dict[FailureKind, FailurePolicy] = {
    FailureKind.ENVIRONMENT_MISSING: FailurePolicy(FailureHandling.ASK, _DECIDE | {"retry_failed_operation"}),
    FailureKind.RESOURCE_EXHAUSTED: FailurePolicy(
        FailureHandling.RETRY,
        _DECIDE
        | {
            "adjust_evaluation_resources",
            "adjust_serving_compat",
            "adjust_candidate_config",
            "retry_failed_operation",
        },
    ),
    FailureKind.QUANT_CONFIG: FailurePolicy(FailureHandling.RETRY, _DECIDE | {"adjust_candidate_config"}),
    FailureKind.MODEL_UNSUPPORTED: FailurePolicy(
        FailureHandling.ASK, _DECIDE | {"adjust_serving_compat", "apply_reviewed_patch"}
    ),
    FailureKind.RUNTIME_KERNEL: FailurePolicy(
        FailureHandling.RETRY,
        _DECIDE | {"adjust_serving_compat", "retry_failed_operation", "apply_reviewed_patch"},
    ),
    # Changing tasks, metrics or sample counts would make the baseline incomparable.
    FailureKind.EVALUATION_PROTOCOL: FailurePolicy(FailureHandling.FAIL, frozenset()),
    FailureKind.UNKNOWN: FailurePolicy(
        FailureHandling.ASK, _DECIDE | {"retry_failed_operation", "apply_reviewed_patch"}
    ),
    FailureKind.PREFLIGHT: FailurePolicy(FailureHandling.FAIL, frozenset()),
    FailureKind.APPROVAL_DENIED: FailurePolicy(FailureHandling.FAIL, frozenset()),
    FailureKind.APPROVAL_REJECTED: FailurePolicy(FailureHandling.FAIL, frozenset()),
    FailureKind.REPAIR_BUDGET: FailurePolicy(FailureHandling.FAIL, frozenset()),
}


def failure_policy(category: str | FailureKind) -> FailurePolicy:
    """Policy for a diagnosis category; unknown strings are handled as ``FailureKind.UNKNOWN``."""
    try:
        return FAILURE_POLICIES[FailureKind(category)]
    except ValueError:
        return FAILURE_POLICIES[FailureKind.UNKNOWN]


class RepairOutcomeKind(str, Enum):
    """Result of one repair attempt, recorded in the repair tracker."""

    STOPPED = "stopped"
    RETRY_STAGE = "retry_stage"
    APPLIED = "applied"
    REQUANTIZE_CANDIDATE = "requantize_candidate"
    AWAITING_APPROVAL = "awaiting_approval"
    USER_APPROVED_RETRY = "user_approved_retry"
    PATCH_VERIFY_FAILED = "patch_verify_failed"
    PATCH_MATERIALIZED = "patch_materialized"
    NOT_REPAIRABLE = "not_repairable"
    #: Advice contradicted measured evidence (e.g. named layers absent from the model).
    REJECTED_BY_EVIDENCE = "rejected_by_evidence"


@dataclass(frozen=True)
class RepairBudget:
    max_attempts_per_signature: int = 2
    max_total_attempts: int = 5
    max_environment_changes: int = 2
    max_code_changes: int = 0
    no_progress_patience: int = 2

    def __post_init__(self):
        for name in ("max_attempts_per_signature", "max_total_attempts", "no_progress_patience"):
            if getattr(self, name) < 1:
                raise RepairError(f"{name} must be positive")
        for name in ("max_environment_changes", "max_code_changes"):
            if getattr(self, name) < 0:
                raise RepairError(f"{name} must be nonnegative")

    def to_dict(self) -> dict[str, int]:
        return {
            "max_attempts_per_signature": self.max_attempts_per_signature,
            "max_total_attempts": self.max_total_attempts,
            "max_environment_changes": self.max_environment_changes,
            "max_code_changes": self.max_code_changes,
            "no_progress_patience": self.no_progress_patience,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RepairBudget":
        return cls(
            max_attempts_per_signature=data.get("max_attempts_per_signature", 2),
            max_total_attempts=data.get("max_total_attempts", 5),
            max_environment_changes=data.get("max_environment_changes", 2),
            max_code_changes=data.get("max_code_changes", 0),
            no_progress_patience=data.get("no_progress_patience", 2),
        )


@dataclass(frozen=True)
class UnresolvedIssue:
    signature: str
    category: str
    reason: str
    blocking: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "signature": self.signature,
            "category": self.category,
            "reason": self.reason,
            "blocking": self.blocking,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UnresolvedIssue":
        return cls(
            signature=str(data["signature"]),
            category=str(data["category"]),
            reason=str(data["reason"]),
            blocking=bool(data["blocking"]),
        )


@dataclass(frozen=True)
class FailureDiagnosis:
    signature: str
    category: str
    phase: str
    candidate_id: str | None
    evidence: dict[str, Any]
    log_sha256: str
    retry_scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "signature": self.signature,
            "category": self.category,
            "phase": self.phase,
            "candidate_id": self.candidate_id,
            "evidence": dict(self.evidence),
            "log_sha256": self.log_sha256,
            "retry_scope": self.retry_scope,
        }


@dataclass(frozen=True)
class RepairAction:
    kind: str
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)
    action_sha256: str = ""

    def __post_init__(self):
        if self.kind not in _ALLOWED_ACTIONS:
            raise RepairError(f"unsupported repair action: {self.kind!r}")
        expected = config_sha256({"kind": self.kind, "reason": self.reason, "evidence": self.evidence})
        if self.action_sha256 and self.action_sha256 != expected:
            raise RepairError("repair action hash does not match its content")
        object.__setattr__(self, "action_sha256", expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "reason": self.reason,
            "evidence": dict(self.evidence),
            "action_sha256": self.action_sha256,
        }


@dataclass(frozen=True)
class ValidationPlan:
    checks: tuple[str, ...]
    expected: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"checks": list(self.checks), "expected": dict(self.expected)}


@dataclass(frozen=True)
class InvalidationScope:
    execution_id_changed: bool
    rerun: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"execution_id_changed": self.execution_id_changed, "rerun": list(self.rerun)}


@dataclass(frozen=True)
class RollbackPlan:
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"notes": list(self.notes)}


@dataclass(frozen=True)
class RepairAdviceRequest:
    failure: FailureDiagnosis
    plan_id: str
    execution_id: str
    attempt: int
    candidate_config: dict[str, Any] | None
    env_lock: dict[str, Any]
    previous_actions: tuple[dict[str, Any], ...]
    remaining_budget: RepairBudget
    allowed_actions: tuple[str, ...]
    constraints: dict[str, Any]
    evidence_paths: tuple[str, ...]
    request_sha256: str = ""
    schema_version: int = 1

    @classmethod
    def create(
        cls,
        *,
        failure: FailureDiagnosis,
        plan_id: str,
        execution_id: str,
        attempt: int,
        candidate_config: Mapping[str, Any] | None,
        env_lock: Mapping[str, Any],
        previous_actions: Sequence[Mapping[str, Any]] = (),
        remaining_budget: RepairBudget | None = None,
        allowed_actions: Sequence[str] = tuple(sorted(_ALLOWED_ACTIONS)),
        constraints: Mapping[str, Any] | None = None,
        evidence_paths: Sequence[str] = (),
    ) -> "RepairAdviceRequest":
        request = cls(
            failure=failure,
            plan_id=plan_id,
            execution_id=execution_id,
            attempt=attempt,
            candidate_config=dict(candidate_config) if candidate_config is not None else None,
            env_lock=dict(env_lock),
            previous_actions=tuple(dict(item) for item in previous_actions),
            remaining_budget=remaining_budget or RepairBudget(),
            allowed_actions=tuple(allowed_actions),
            constraints=dict(constraints or {}),
            evidence_paths=tuple(evidence_paths),
        )
        return cls(**{**request.__dict__, "request_sha256": config_sha256(request.to_dict(include_sha=False))})

    def to_dict(self, *, include_sha: bool = True) -> dict[str, Any]:
        data = {
            "schema_version": self.schema_version,
            "failure": self.failure.to_dict(),
            "plan_id": self.plan_id,
            "execution_id": self.execution_id,
            "attempt": self.attempt,
            "candidate_config": self.candidate_config,
            "env_lock": dict(self.env_lock),
            "previous_actions": [dict(item) for item in self.previous_actions],
            "remaining_budget": self.remaining_budget.to_dict(),
            "allowed_actions": list(self.allowed_actions),
            "constraints": dict(self.constraints),
            "evidence_paths": list(self.evidence_paths),
        }
        if include_sha:
            data["request_sha256"] = self.request_sha256
        return data


@dataclass(frozen=True)
class RepairPlan:
    request_sha256: str
    diagnosis: FailureDiagnosis
    action: RepairAction
    expected_validation: ValidationPlan
    invalidation_scope: InvalidationScope
    rollback: RollbackPlan | None
    requires_approval: bool
    unresolved: tuple[str, ...] = ()
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_sha256": self.request_sha256,
            "diagnosis": self.diagnosis.to_dict(),
            "action": self.action.to_dict(),
            "expected_validation": self.expected_validation.to_dict(),
            "invalidation_scope": self.invalidation_scope.to_dict(),
            "rollback": self.rollback.to_dict() if self.rollback is not None else None,
            "requires_approval": self.requires_approval,
            "unresolved": list(self.unresolved),
        }


class RepairAdvisor(Protocol):
    """Repair role: choose one bounded repair action for a classified stage failure."""

    def propose(self, request: RepairAdviceRequest) -> RepairPlan: ...


@dataclass(frozen=True)
class RepairOutcome:
    status: str
    changes: dict[str, Any]
    execution_id_changed: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "changes": dict(self.changes),
            "execution_id_changed": self.execution_id_changed,
            "error": self.error,
        }


def classify_failure(
    message: str,
    *,
    phase: str,
    candidate_id: str | None = None,
    log_path: str | Path | None = None,
) -> FailureDiagnosis:
    text = message.lower()
    suspected_layers = _extract_suspected_layers(message)
    route = "unknown"
    subtype = ""
    if any(token in text for token in ("modulenotfounderror", "no module named", "command not found")):
        category, retry, route, subtype = (
            FailureKind.ENVIRONMENT_MISSING,
            "operation",
            "eval_infra",
            "missing_dependency",
        )
    elif any(
        token in text
        for token in (
            "out of memory",
            "cuda oom",
            "resource exhausted",
            "no available memory for cache blocks",
            "kv cache",
        )
    ):
        category, retry, route, subtype = FailureKind.RESOURCE_EXHAUSTED, "candidate", "eval_infra", "kv_cache_oom"
    elif any(
        token in text
        for token in (
            "requires n >=",
            "requires k >=",
            "divisible by",
            "mm_mxfp8",
            "mm_mxfp4",
            "scale shape",
        )
    ) or (suspected_layers and any(token in text for token in ("shape", "align", "dimension"))):
        category, retry, route, subtype = (
            FailureKind.QUANT_CONFIG,
            "candidate",
            "candidate_defect",
            "vllm_block_alignment",
        )
    elif "trust_remote_code" in text:
        category, retry, route, subtype = (
            FailureKind.MODEL_UNSUPPORTED,
            "execution",
            "checkpoint_compat",
            "trust_remote_code_required",
        )
    elif any(
        token in text
        for token in (
            "engine core",
            "enginecore",
            "kernel",
            "vllm",
            "attention backend",
            "cuda error",
            "torch._dynamo",
            "inductor",
            "cudagraph",
        )
    ):
        subtype = (
            "dynamo_cudagraph"
            if any(tok in text for tok in ("torch._dynamo", "inductor", "cudagraph"))
            else "vllm_runtime"
        )
        category, retry, route = FailureKind.RUNTIME_KERNEL, "execution", "checkpoint_compat"
    elif any(token in text for token in ("task", "metric", "sample count", "evaluation id")):
        category, retry, route = FailureKind.EVALUATION_PROTOCOL, "plan", "unknown"
    elif any(token in text for token in ("config", "scheme", "layer_config", "quantization")):
        category, retry, route = FailureKind.QUANT_CONFIG, "plan", "candidate_defect"
    else:
        category, retry, route = FailureKind.UNKNOWN, "none", "unknown"
    normalized = re.sub(r"0x[0-9a-f]+|\d+", "#", message.strip().lower())
    signature = config_sha256(
        {"category": category.value, "phase": phase, "candidate_id": candidate_id, "message": normalized}
    )
    log_hash = ""
    if log_path is not None and Path(log_path).is_file():
        log_hash = hashlib.sha256(Path(log_path).read_bytes()).hexdigest()
    evidence: dict[str, Any] = {"log": str(log_path) if log_path is not None else None}
    if route != "unknown":
        evidence["route"] = route
    if subtype:
        evidence["subtype"] = subtype
    if suspected_layers:
        evidence["suspected_layers"] = suspected_layers
    return FailureDiagnosis(
        signature=signature,
        category=category.value,
        phase=phase,
        candidate_id=candidate_id,
        evidence=evidence,
        log_sha256=log_hash,
        retry_scope=retry,
    )


class WorkflowPauseSignal(RuntimeError):
    """Raised by a repair hook when execution must pause for human/outer-agent approval."""

    def __init__(self, approval: Any):
        super().__init__(getattr(approval, "summary", "workflow paused for approval"))
        self.approval = approval


@dataclass(frozen=True)
class StageRepairDirective:
    mode: str
    candidate: Any | None = None
    eval_args: dict[str, Any] | None = None
    action_sha256: str = ""
    reason: str = ""

    def __post_init__(self):
        if self.mode not in {"retry_stage", "requantize_candidate"}:
            raise RepairError(f"unsupported StageRepairDirective mode: {self.mode!r}")


def heuristic_repair_plan(
    request: RepairAdviceRequest,
    *,
    serving_config: Mapping[str, Any] | None = None,
) -> RepairPlan | None:
    """Deterministic Tier-1 fallback repair planner for unmistakable failure signatures."""
    diagnosis = request.failure
    subtype = str(diagnosis.evidence.get("subtype") or "")
    suspected = [str(item) for item in diagnosis.evidence.get("suspected_layers", ()) if item]
    cand_cfg = dict(request.candidate_config or {})
    srv_cfg = dict(serving_config or {})

    candidate_plan: RepairPlan | None = None
    if subtype == "vllm_block_alignment" and suspected and "adjust_candidate_config" in request.allowed_actions:
        existing_ignore = {part.strip() for part in str(cand_cfg.get("ignore_layers") or "").split(",") if part.strip()}
        missing = [layer for layer in suspected if layer not in existing_ignore]
        if missing:
            action = RepairAction(
                kind="adjust_candidate_config",
                reason="Exclude misaligned linear layers (<128 dims) from block-scaled quantization.",
                evidence={"changes": {"add_ignore_layers": missing}},
            )
            candidate_plan = RepairPlan(
                request_sha256=request.request_sha256,
                diagnosis=diagnosis,
                action=action,
                expected_validation=ValidationPlan(checks=("requantize_and_retry",)),
                invalidation_scope=InvalidationScope(execution_id_changed=False, rerun=("quantize", "candidate_eval")),
                rollback=RollbackPlan(notes=("revert candidate ignore_layers override",)),
                requires_approval=False,
            )

    elif (
        subtype == "dynamo_cudagraph"
        and not bool(srv_cfg.get("enforce_eager"))
        and "adjust_serving_compat" in request.allowed_actions
    ):
        action = RepairAction(
            kind="adjust_serving_compat",
            reason="Enable enforce_eager=True to bypass torch._dynamo / CUDA graph capture crash.",
            evidence={"changes": {"enforce_eager": True}},
        )
        candidate_plan = RepairPlan(
            request_sha256=request.request_sha256,
            diagnosis=diagnosis,
            action=action,
            expected_validation=ValidationPlan(checks=("serving_retry_smoke",)),
            invalidation_scope=InvalidationScope(execution_id_changed=False, rerun=("candidate_eval",)),
            rollback=RollbackPlan(notes=("restore enforce_eager=False",)),
            requires_approval=False,
        )

    elif subtype == "kv_cache_oom" and "adjust_serving_compat" in request.allowed_actions:
        mem = srv_cfg.get("gpu_memory_utilization")
        max_len = srv_cfg.get("max_model_len")
        changes: dict[str, Any] = {}
        exec_changed = False
        rerun: tuple[str, ...] = ("candidate_eval",)
        if mem is None or (isinstance(mem, (int, float)) and float(mem) < 0.90):
            changes["gpu_memory_utilization"] = 0.92
        elif max_len is None or (isinstance(max_len, int) and max_len > 4096):
            changes["max_model_len"] = 4096
            exec_changed = True
            rerun = ("baseline", "candidate_eval")
        if changes:
            action = RepairAction(
                kind="adjust_serving_compat",
                reason="Adjust vLLM KV cache memory / max_model_len after resource exhaustion.",
                evidence={"changes": changes},
            )
            candidate_plan = RepairPlan(
                request_sha256=request.request_sha256,
                diagnosis=diagnosis,
                action=action,
                expected_validation=ValidationPlan(checks=("serving_retry_smoke",)),
                invalidation_scope=InvalidationScope(execution_id_changed=exec_changed, rerun=rerun),
                rollback=RollbackPlan(notes=("restore previous KV cache serving settings",)),
                requires_approval=False,
            )

    elif (
        subtype == "trust_remote_code_required"
        and not bool(srv_cfg.get("trust_remote_code"))
        and "adjust_serving_compat" in request.allowed_actions
    ):
        action = RepairAction(
            kind="adjust_serving_compat",
            reason="Enable trust_remote_code=True required by model repository.",
            evidence={"changes": {"trust_remote_code": True}},
        )
        candidate_plan = RepairPlan(
            request_sha256=request.request_sha256,
            diagnosis=diagnosis,
            action=action,
            expected_validation=ValidationPlan(checks=("serving_retry_smoke",)),
            invalidation_scope=InvalidationScope(execution_id_changed=False, rerun=("candidate_eval",)),
            rollback=RollbackPlan(notes=("restore trust_remote_code=False",)),
            requires_approval=True,
        )

    if candidate_plan is None:
        return None
    try:
        validate_repair_plan(request, candidate_plan)
    except RepairError:
        return None
    return candidate_plan


def _walk_forbidden(value: Any, forbidden_keys: frozenset[str] = _FORBIDDEN_FIELDS) -> set[str]:
    found = set()
    if isinstance(value, dict):
        found.update(key for key in value if key in forbidden_keys)
        for item in value.values():
            found |= _walk_forbidden(item, forbidden_keys)
    elif isinstance(value, list):
        for item in value:
            found |= _walk_forbidden(item, forbidden_keys)
    return found


def validate_repair_plan(request: RepairAdviceRequest, plan: RepairPlan) -> None:
    if request.request_sha256 != config_sha256(request.to_dict(include_sha=False)):
        raise RepairError("repair request hash is inconsistent")
    if plan.request_sha256 != request.request_sha256:
        raise RepairError("repair plan does not match the request")
    if plan.diagnosis.signature != request.failure.signature:
        raise RepairError("repair diagnosis does not match the failure")
    if plan.action.kind not in request.allowed_actions or plan.action.kind not in _ALLOWED_ACTIONS:
        raise RepairError(f"repair action is not allowed: {plan.action.kind}")
    if plan.action.action_sha256 != config_sha256(
        {"kind": plan.action.kind, "reason": plan.action.reason, "evidence": plan.action.evidence}
    ):
        raise RepairError("repair action hash is inconsistent")
    prior_hashes = {
        str(item.get("action_sha256"))
        for item in request.previous_actions
        if isinstance(item, Mapping) and item.get("action_sha256")
    }
    if plan.action.action_sha256 in prior_hashes:
        raise RepairError("repair plan repeats a previously attempted action")
    forbidden_set = _QUALITY_FORBIDDEN_FIELDS if plan.action.kind == "adjust_serving_compat" else _FORBIDDEN_FIELDS
    forbidden = _walk_forbidden(plan.action.evidence, forbidden_set) | _walk_forbidden(
        plan.expected_validation.expected, forbidden_set
    )
    if forbidden:
        raise RepairError(f"repair plan may not change quality fields: {sorted(forbidden)}")
    if plan.action.kind == "adjust_evaluation_resources":
        changes = plan.action.evidence.get("changes")
        if not isinstance(changes, dict) or not changes or set(changes) - _RESOURCE_FIELDS:
            raise RepairError(f"resource changes must be limited to {sorted(_RESOURCE_FIELDS)}")
        if not plan.invalidation_scope.execution_id_changed or "baseline" not in plan.invalidation_scope.rerun:
            raise RepairError("resource changes require a new execution_id and baseline rerun")
    elif plan.action.kind == "adjust_serving_compat":
        changes = plan.action.evidence.get("changes")
        if not isinstance(changes, dict) or not changes or set(changes) - _SERVING_COMPAT_FIELDS:
            raise RepairError(f"serving compat changes must be limited to {sorted(_SERVING_COMPAT_FIELDS)}")
        if set(changes) & {"max_model_len", "hf_overrides"}:
            if not plan.invalidation_scope.execution_id_changed or "baseline" not in plan.invalidation_scope.rerun:
                raise RepairError("max_model_len/hf_overrides changes require execution_id_changed and baseline rerun")
    elif plan.action.kind == "adjust_candidate_config":
        changes = plan.action.evidence.get("changes")
        if not isinstance(changes, dict) or not changes or set(changes) - _CANDIDATE_CONFIG_FIELDS:
            raise RepairError(f"candidate config changes must be limited to {sorted(_CANDIDATE_CONFIG_FIELDS)}")
        if "add_ignore_layers" in changes:
            layers = changes["add_ignore_layers"]
            if (
                not isinstance(layers, list)
                or not layers
                or any(not isinstance(item, str) or not item.strip() for item in layers)
            ):
                raise RepairError("add_ignore_layers must be a nonempty list of nonempty strings")
        if "quantize" not in plan.invalidation_scope.rerun:
            raise RepairError("adjust_candidate_config requires 'quantize' in invalidation_scope.rerun")
    elif plan.action.kind == "apply_reviewed_patch":
        has_patch = bool(plan.action.evidence.get("patch_path") or plan.action.evidence.get("diff"))
        if not has_patch:
            raise RepairError("apply_reviewed_patch requires 'patch_path' or 'diff' in action.evidence")
    if not plan.expected_validation.checks:
        raise RepairError("repair plan requires validation checks")
    if plan.requires_approval and plan.action.kind not in {"retry_failed_operation", "resume"}:
        pass  # approval is handled by the caller; the plan itself is still valid
    if plan.action.kind in {"request_user_decision", "stop"} and not plan.unresolved:
        raise RepairError("decision/stop plans must state the unresolved reason")


class RepairBudgetTracker:
    def __init__(self, budget: RepairBudget):
        self.budget = budget
        self.by_signature: dict[str, int] = {}
        self.total = 0
        self.environment_changes = 0
        self.code_changes = 0
        self.no_progress = 0
        self.tried_actions: list[dict[str, Any]] = []

    def can_attempt(self, signature: str, *, code_change: bool = False) -> bool:
        if code_change and self.code_changes >= self.budget.max_code_changes:
            return False
        return (
            self.by_signature.get(signature, 0) < self.budget.max_attempts_per_signature
            and self.total < self.budget.max_total_attempts
            and self.environment_changes <= self.budget.max_environment_changes
            and self.code_changes <= self.budget.max_code_changes
            and self.no_progress < self.budget.no_progress_patience
        )

    def record(
        self,
        signature: str,
        *,
        progressed: bool,
        environment_changed: bool = False,
        code_changed: bool = False,
        action: RepairAction | None = None,
        outcome: RepairOutcomeKind | str | None = None,
    ) -> None:
        self.by_signature[signature] = self.by_signature.get(signature, 0) + 1
        self.total += 1
        self.environment_changes += int(environment_changed)
        self.code_changes += int(code_changed)
        self.no_progress = 0 if progressed else self.no_progress + 1
        if action is not None:
            self.tried_actions.append(
                {
                    "signature": signature,
                    "kind": action.kind,
                    "reason": action.reason,
                    "action_sha256": action.action_sha256,
                    "outcome": str(getattr(outcome, "value", outcome) or ("progressed" if progressed else "failed")),
                }
            )

    def unresolved(self, signature: str) -> UnresolvedIssue:
        return UnresolvedIssue(
            signature=signature,
            category=FailureKind.REPAIR_BUDGET.value,
            reason="repair budget exhausted",
            blocking=True,
        )


def apply_candidate_config_changes(
    candidate: Any,
    changes: Mapping[str, Any],
    *,
    ignore_layers: Sequence[str] = (),
) -> Any:
    """Apply bounded candidate-config changes; the scheme and the run's ``ignore_layers`` are kept."""
    updated_cfg = dict(candidate.config)
    locked_scheme = updated_cfg.get("scheme")
    if "add_ignore_layers" in changes:
        existing_raw = str(updated_cfg.get("ignore_layers") or "")
        existing = [item.strip() for item in existing_raw.split(",") if item.strip()]
        for prot in ignore_layers:
            if prot and prot not in existing:
                existing.append(prot)
        for added in changes["add_ignore_layers"]:
            clean = str(added).strip()
            if clean and clean not in existing:
                existing.append(clean)
        updated_cfg["ignore_layers"] = ",".join(existing)
    if "layer_config_overrides" in changes and isinstance(changes["layer_config_overrides"], Mapping):
        layer_cfg = dict(updated_cfg.get("layer_config") or {})
        for key, val in changes["layer_config_overrides"].items():
            if isinstance(val, Mapping):
                layer_cfg[str(key)] = dict(val)
        updated_cfg["layer_config"] = layer_cfg
    for scalar_key in (
        "batch_size",
        "seqlen",
        "nsamples",
        "model_free",
        "iters",
        "low_cpu_mem_usage",
        "gradient_accumulate_steps",
    ):
        if scalar_key in changes:
            updated_cfg[scalar_key] = changes[scalar_key]
    if (
        updated_cfg.get("model_free") is False
        and updated_cfg.get("recipe") is None
        and not updated_cfg.get("alg_configs")
    ):
        updated_cfg["recipe"] = "rtn"
    updated_cfg["scheme"] = locked_scheme
    return type(candidate)(
        name=candidate.name,
        config=updated_cfg,
        rationale=candidate.rationale,
        eval_args=dict(candidate.eval_args),
        origin=candidate.origin,
        proxy_of=candidate.proxy_of,
    )


def execute_repair(plan: RepairPlan, *, execution_id_changed: bool | None = None) -> RepairOutcome:
    kind = plan.action.kind
    if kind in {"adjust_evaluation_resources", "adjust_serving_compat", "adjust_candidate_config"}:
        changes = dict(plan.action.evidence.get("changes") or {})
        return RepairOutcome(
            "applied",
            changes,
            execution_id_changed if execution_id_changed is not None else plan.invalidation_scope.execution_id_changed,
        )
    if kind in {"retry_failed_operation", "resume"}:
        return RepairOutcome("retry", {}, False)
    if kind in {"request_user_decision", "stop"}:
        return RepairOutcome("blocked", {}, False, plan.action.reason)
    return RepairOutcome("unsupported", {}, False, f"action {kind} is not implemented by the lightweight executor")
