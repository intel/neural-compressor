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

"""Unified declarative quantization workflow engine."""

import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from inc_auto_quant.advice import (
    AnalysisAdviceRequest,
    QuantizationConstraints,
    QuantizationPermissions,
    apply_analysis_advice,
)
from inc_auto_quant.advisor import AdvisorProfile
from inc_auto_quant.artifacts import ArtifactStore
from inc_auto_quant.benchmark_evaluator import BenchmarkEvalConfig, make_benchmark_eval_fn
from inc_auto_quant.candidates import (
    BUILTIN_SCHEME_POLICIES,
    AutoRoundCandidate,
    build_algorithm_candidates,
    build_scheme_candidates,
    compose_candidates,
)
from inc_auto_quant.capabilities import default_capability_probe
from inc_auto_quant.contracts import CONTRACT_VERSION, config_sha256, execution_id
from inc_auto_quant.evaluation_advisor import (
    EvaluationAdvice,
    EvaluationAdviceRequest,
    EvaluationNeedsReview,
)
from inc_auto_quant.gc import (
    RETENTION_POLICIES,
    apply_retention_policy,
    candidate_has_weights,
    total_reclaimed_bytes,
    validate_retention_policy,
)
from inc_auto_quant.inspection import InspectionError, inspect_autoround_model, inspect_model_details
from inc_auto_quant.patch import (
    PatchApproval,
    PatchExecutor,
    PatchProposal,
    load_patch_proposal,
    pythonpath_overlay,
)
from inc_auto_quant.performance import (
    PerformanceConfig,
    PerformanceError,
    PerformanceProbe,
    attach_performance_to_evaluation,
    measure_pair,
)
from inc_auto_quant.qda import QdaPolicy, QdaScorer
from inc_auto_quant.qda_cli import CliQdaScorer
from inc_auto_quant.repair import (
    RepairAction,
    RepairAdviceRequest,
    RepairBudget,
    RepairBudgetTracker,
    RepairError,
    StageRepairDirective,
    UnresolvedIssue,
    WorkflowPauseSignal,
    apply_candidate_config_changes,
    classify_failure,
    heuristic_repair_plan,
    validate_repair_plan,
)
from inc_auto_quant.sweep import (
    QuantizeExecutor,
    SweepBudget,
    SweepConfig,
    SweepPlan,
    SweepReport,
    execute_sweep,
    plan_autoround_sweep,
)
from inc_auto_quant.vllm_recipe import (
    VllmRecipe,
    encode_serve_args_for_eval,
    serve_args_to_argv,
)

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_PENDING_APPROVAL = 20

_PRODUCER = {"name": "inc-quantization-recipes", "version": "0.1.0", "contract_version": CONTRACT_VERSION}
_THINKING_MODES = ("auto", "on", "off", "both")
_APPROVAL_POLICIES = ("gated", "auto", "deny")
_SAFE_ARG_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_DISALLOWED_SERVE_KEYS = frozenset(
    {
        "api_key",
        "api-key",
        "ssl_keyfile",
        "ssl-keyfile",
        "uvicorn_log_config",
        "uvicorn-log-config",
        "middleware",
    }
)


class WorkflowError(RuntimeError):
    pass


class WorkflowSpecError(WorkflowError):
    pass


class WorkflowBlockedError(WorkflowError):
    pass


class WorkflowApprovalError(WorkflowError):
    pass


@dataclass(frozen=True)
class WorkflowPermissions:
    allow_trust_remote_code: bool = False
    allow_code_patch: bool = False
    approval_policy: str = "gated"

    def __post_init__(self):
        if self.approval_policy not in _APPROVAL_POLICIES:
            raise WorkflowSpecError(f"unsupported approval_policy: {self.approval_policy!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_trust_remote_code": bool(self.allow_trust_remote_code),
            "allow_code_patch": bool(self.allow_code_patch),
            "approval_policy": self.approval_policy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkflowPermissions":
        return cls(
            allow_trust_remote_code=bool(data.get("allow_trust_remote_code", False)),
            allow_code_patch=bool(data.get("allow_code_patch", False)),
            approval_policy=str(data.get("approval_policy", "gated")),
        )


@dataclass(frozen=True)
class ServingSpec:
    tp_size: int | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    enforce_eager: bool = False
    trust_remote_code: bool = False
    thinking_mode: str = "auto"
    hf_overrides: dict[str, Any] = field(default_factory=dict)
    extra_args: dict[str, Any] = field(default_factory=dict)
    vllm_recipe_path: Path | None = None

    def __post_init__(self):
        if self.tp_size is not None and self.tp_size < 1:
            raise WorkflowSpecError("serving.tp_size must be >= 1 or null")
        if self.max_model_len is not None and self.max_model_len < 1:
            raise WorkflowSpecError("serving.max_model_len must be >= 1 or null")
        if self.gpu_memory_utilization is not None and not (0 < self.gpu_memory_utilization <= 1.0):
            raise WorkflowSpecError("serving.gpu_memory_utilization must be in (0, 1]")
        if self.thinking_mode not in _THINKING_MODES:
            raise WorkflowSpecError(f"unsupported thinking_mode: {self.thinking_mode!r}")
        for key in self.extra_args:
            if not isinstance(key, str) or not _SAFE_ARG_KEY.fullmatch(key) or key in _DISALLOWED_SERVE_KEYS:
                raise WorkflowSpecError(f"disallowed or unsafe serving extra_arg key: {key!r}")

    def merged_serve_args(self) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for key, value in self.extra_args.items():
            merged[key] = copy.deepcopy(value)
        if self.tp_size is not None and self.tp_size > 1:
            merged["tensor_parallel_size"] = self.tp_size
        if self.max_model_len is not None:
            merged["max_model_len"] = self.max_model_len
        if self.gpu_memory_utilization is not None:
            merged["gpu_memory_utilization"] = self.gpu_memory_utilization
        if self.enforce_eager:
            merged["enforce_eager"] = True
        if self.trust_remote_code:
            merged["trust_remote_code"] = True
        if self.hf_overrides:
            merged["hf_overrides"] = copy.deepcopy(self.hf_overrides)
        return merged

    def to_argv(self) -> list[str]:
        return serve_args_to_argv(self.merged_serve_args())

    def to_eval_args(self, driver: str = "lm_eval") -> dict[str, Any]:
        serve = self.merged_serve_args()
        encoded, _warnings = encode_serve_args_for_eval(serve, driver=driver) if serve else ({}, ())
        encoded = dict(encoded)
        if self.tp_size is not None:
            encoded["TP"] = str(self.tp_size)
        encoded["THINKING_MODE"] = self.thinking_mode
        return encoded

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp_size": self.tp_size,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "enforce_eager": bool(self.enforce_eager),
            "trust_remote_code": bool(self.trust_remote_code),
            "thinking_mode": self.thinking_mode,
            "hf_overrides": copy.deepcopy(self.hf_overrides),
            "extra_args": copy.deepcopy(self.extra_args),
            "vllm_recipe_path": str(self.vllm_recipe_path) if self.vllm_recipe_path is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ServingSpec":
        return cls(
            tp_size=data.get("tp_size"),
            max_model_len=data.get("max_model_len"),
            gpu_memory_utilization=data.get("gpu_memory_utilization"),
            enforce_eager=bool(data.get("enforce_eager", False)),
            trust_remote_code=bool(data.get("trust_remote_code", False)),
            thinking_mode=str(data.get("thinking_mode", "auto")),
            hf_overrides=copy.deepcopy(dict(data.get("hf_overrides") or {})),
            extra_args=copy.deepcopy(dict(data.get("extra_args") or {})),
            vllm_recipe_path=Path(data["vllm_recipe_path"]) if data.get("vllm_recipe_path") else None,
        )


@dataclass(frozen=True)
class PreflightCheck:
    name: str
    status: str
    detail: str

    def __post_init__(self):
        if self.status not in {"passed", "failed", "skipped"}:
            raise WorkflowSpecError(f"unsupported preflight check status: {self.status!r}")

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreflightCheck":
        return cls(name=str(data["name"]), status=str(data["status"]), detail=str(data["detail"]))


@dataclass(frozen=True)
class HardwareInfo:
    gpu_model: str
    gpu_count: int
    tensor_parallel_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_model": self.gpu_model,
            "gpu_count": self.gpu_count,
            "tensor_parallel_size": self.tensor_parallel_size,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HardwareInfo":
        return cls(
            gpu_model=str(data["gpu_model"]),
            gpu_count=int(data["gpu_count"]),
            tensor_parallel_size=int(data["tensor_parallel_size"]),
        )


@dataclass(frozen=True)
class SoftwareInfo:
    auto_round_version: str
    inc_adapter_version: str

    def to_dict(self) -> dict[str, str]:
        return {
            "auto_round_version": self.auto_round_version,
            "inc_adapter_version": self.inc_adapter_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SoftwareInfo":
        return cls(
            auto_round_version=str(data["auto_round_version"]),
            inc_adapter_version=str(data["inc_adapter_version"]),
        )


@dataclass(frozen=True)
class PreflightReport:
    status: str
    checks: tuple[PreflightCheck, ...]
    hardware: HardwareInfo
    software: SoftwareInfo

    def __post_init__(self):
        if self.status not in {"passed", "failed", "needs_review"}:
            raise WorkflowSpecError(f"unsupported preflight status: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "checks": [check.to_dict() for check in self.checks],
            "hardware": self.hardware.to_dict(),
            "software": self.software.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreflightReport":
        return cls(
            status=str(data["status"]),
            checks=tuple(PreflightCheck.from_dict(item) for item in data.get("checks", ())),
            hardware=HardwareInfo.from_dict(data["hardware"]),
            software=SoftwareInfo.from_dict(data["software"]),
        )


@dataclass(frozen=True)
class EnvironmentLock:
    environment_profile: str
    packages: dict[str, str | None]
    python: str
    platform: str
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "environment_profile": self.environment_profile,
            "packages": dict(sorted(self.packages.items())),
            "python": self.python,
            "platform": self.platform,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnvironmentLock":
        return cls(
            environment_profile=str(data.get("environment_profile", "local_restricted")),
            packages=dict(data.get("packages", {})),
            python=str(data.get("python", "")),
            platform=str(data.get("platform", "")),
            schema_version=int(data.get("schema_version", 1)),
        )


class PreflightProbe(Protocol):
    def run(self, spec: "QuantRunSpec", inspection: Any, *, tp_size: int) -> PreflightReport: ...


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gpu_info() -> tuple[int, str]:
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            text=True,
            timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return 0, ""
    names = [line.strip() for line in output.splitlines() if line.strip()]
    return len(names), names[0] if names else ""


def estimate_peak_disk_gb(inspection: Any, candidate_count: int, retention: str) -> float:
    params = sum(getattr(family, "parameter_count", 0) for family in getattr(inspection, "module_families", ()))
    per_checkpoint_gb = max(0.5, params / 1_000_000_000 * 1.1)
    if retention in {"best_only", "none"}:
        active_slots = min(max(1, candidate_count), 2)
    elif retention == "shortlist_and_best":
        active_slots = min(max(1, candidate_count), 4)
    else:
        active_slots = max(1, candidate_count)
    return round(per_checkpoint_gb * active_slots, 2)


class LocalPreflightProbe:
    def run(self, spec: "QuantRunSpec", inspection: Any, *, tp_size: int) -> PreflightReport:
        checks: list[PreflightCheck] = []
        gpu_count, gpu_model = _gpu_info()
        if gpu_count < tp_size:
            checks.append(PreflightCheck("gpu", "failed", f"need {tp_size} GPU(s), found {gpu_count}"))
        else:
            checks.append(PreflightCheck("gpu", "passed", f"{gpu_count} GPU(s), first={gpu_model}"))

        auto_round = _pkg_version("auto-round")
        checks.append(
            PreflightCheck(
                "auto_round",
                "passed" if auto_round else "failed",
                f"auto-round {auto_round}" if auto_round else "auto-round is not installed",
            )
        )
        vllm = _pkg_version("vllm")
        if spec.benchmark is not None and spec.benchmark.runtime == "vllm":
            checks.append(
                PreflightCheck(
                    "vllm",
                    "passed" if vllm else "failed",
                    f"vLLM {vllm}" if vllm else "vLLM is not installed for the vllm benchmark runtime",
                )
            )
        else:
            checks.append(PreflightCheck("vllm", "skipped", "custom evaluation function or non-vllm runtime"))

        target_dir = Path(spec.workdir)
        probe_dir = target_dir if target_dir.exists() else target_dir.parent
        try:
            free = shutil.disk_usage(probe_dir).free
        except OSError as exc:
            checks.append(PreflightCheck("disk", "failed", str(exc)))
        else:
            needed_gb = max(
                1.0, estimate_peak_disk_gb(inspection, max(1, len(spec.candidates) or 2), spec.checkpoint_retention)
            )
            checks.append(
                PreflightCheck(
                    "disk",
                    "passed" if free >= needed_gb * 1024**3 else "failed",
                    f"{free / 1024**3:.1f} GiB free (estimated peak {needed_gb:.1f} GiB)",
                )
            )

        model_path = Path(spec.model).expanduser()
        if model_path.is_dir():
            checks.append(
                PreflightCheck(
                    "model",
                    "passed" if (model_path / "config.json").is_file() else "failed",
                    str(model_path),
                )
            )
        else:
            checks.append(
                PreflightCheck(
                    "model",
                    "passed" if getattr(inspection, "status", None) == "resolved" else "failed",
                    "remote model metadata inspected",
                )
            )

        failed = any(check.status == "failed" for check in checks)
        return PreflightReport(
            status="failed" if failed else "passed",
            checks=tuple(checks),
            hardware=HardwareInfo(
                gpu_model=gpu_model or "unknown",
                gpu_count=gpu_count,
                tensor_parallel_size=tp_size,
            ),
            software=SoftwareInfo(
                auto_round_version=auto_round or "unknown",
                inc_adapter_version=CONTRACT_VERSION,
            ),
        )


def build_environment_lock(profile: str = "local_restricted") -> EnvironmentLock:
    return EnvironmentLock(
        environment_profile=profile,
        packages={
            "auto-round": _pkg_version("auto-round"),
            "inc-adapter": CONTRACT_VERSION,
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
            "vllm": _pkg_version("vllm"),
        },
        python=sys.version.split()[0],
        platform=platform.platform(),
    )


@dataclass(frozen=True)
class PendingApproval:
    plan_id: str
    kind: str
    target: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    resume_command: tuple[str, ...] = ()
    approval_id: str = ""
    schema_version: int = 1

    def __post_init__(self):
        if self.kind not in {"trust_remote_code", "sandbox_patch", "environment_change"}:
            raise WorkflowApprovalError(f"unsupported approval kind: {self.kind!r}")
        if self.status not in {"pending", "approved", "rejected"}:
            raise WorkflowApprovalError(f"unsupported approval status: {self.status!r}")
        expected = config_sha256(
            {
                "plan_id": self.plan_id,
                "kind": self.kind,
                "target": self.target,
                "details": self.details,
            }
        )
        if self.approval_id and self.approval_id != expected:
            raise WorkflowApprovalError("approval_id does not match approval payload")
        object.__setattr__(self, "approval_id", expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "approval_id": self.approval_id,
            "plan_id": self.plan_id,
            "status": self.status,
            "kind": self.kind,
            "target": self.target,
            "summary": self.summary,
            "details": copy.deepcopy(self.details),
            "resume_command": list(self.resume_command),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PendingApproval":
        return cls(
            plan_id=str(data["plan_id"]),
            kind=str(data["kind"]),
            target=str(data["target"]),
            summary=str(data["summary"]),
            details=copy.deepcopy(dict(data.get("details") or {})),
            status=str(data.get("status", "pending")),
            resume_command=tuple(data.get("resume_command", ())),
            approval_id=str(data.get("approval_id", "")),
            schema_version=int(data.get("schema_version", 1)),
        )


@dataclass(frozen=True)
class QuantRunSpec:
    model: str
    workdir: Path
    revision: str = "main"
    schemes: tuple[str, ...] = ("MXFP8", "W8A16", "W4A16")
    candidates: tuple[AutoRoundCandidate, ...] = ()
    protected_layers: tuple[str, ...] = ()
    export_format: str = "auto_round"
    benchmark: BenchmarkEvalConfig | None = None
    evaluation_id: str = ""
    tolerable_loss: float | None = 0.02
    selection: str = "accuracy"
    budget: SweepBudget = field(default_factory=SweepBudget)
    checkpoint_retention: str = "best_only"
    early_stop_on_go: bool = False
    funnel_order: bool = True
    qda: Any | None = None
    qda_bypass_when_le_top_k: bool = True
    serving: ServingSpec = field(default_factory=ServingSpec)
    permissions: WorkflowPermissions = field(default_factory=WorkflowPermissions)
    preflight_strict: bool = True
    baseline_cache_dir: Path | None = None
    retry_failed: bool = True
    advisor: AdvisorProfile | None = None
    repair_budget: RepairBudget | None = None
    heuristic_self_heal: bool = False
    performance: PerformanceConfig | None = None
    schema_version: int = 1

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise WorkflowSpecError("model is required")
        validate_retention_policy(self.checkpoint_retention)
        if not self.candidates and not self.schemes:
            raise WorkflowSpecError("either candidates or schemes must be nonempty")
        resolved_eval_id = self.evaluation_id
        if not resolved_eval_id:
            if self.benchmark is not None:
                tasks = "-".join(self.benchmark.tasks)
                resolved_eval_id = f"{self.benchmark.driver}:{tasks}:v1"
            else:
                resolved_eval_id = "custom:eval:v1"
            object.__setattr__(self, "evaluation_id", resolved_eval_id)

    def to_dict(self) -> dict[str, Any]:
        if isinstance(self.qda, QdaPolicy):
            qda = self.qda.to_dict()
        elif self.qda is None:
            qda = None
        else:
            qda = copy.deepcopy(self.qda)
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "model": self.model,
            "workdir": str(self.workdir),
            "revision": self.revision,
            "schemes": list(self.schemes),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "protected_layers": list(self.protected_layers),
            "export_format": self.export_format,
            "benchmark": self.benchmark.to_dict() if self.benchmark is not None else None,
            "evaluation_id": self.evaluation_id,
            "tolerable_loss": self.tolerable_loss,
            "selection": self.selection,
            "budget": self.budget.to_dict(),
            "checkpoint_retention": self.checkpoint_retention,
            "early_stop_on_go": self.early_stop_on_go,
            "funnel_order": self.funnel_order,
            "qda": qda,
            "qda_bypass_when_le_top_k": self.qda_bypass_when_le_top_k,
            "serving": self.serving.to_dict(),
            "permissions": self.permissions.to_dict(),
            "preflight_strict": self.preflight_strict,
            "baseline_cache_dir": str(self.baseline_cache_dir) if self.baseline_cache_dir is not None else None,
            "retry_failed": self.retry_failed,
        }
        if self.advisor is not None:
            payload["advisor"] = self.advisor.to_dict()
        if self.repair_budget is not None:
            payload["repair_budget"] = self.repair_budget.to_dict()
        if self.heuristic_self_heal:
            payload["heuristic_self_heal"] = True
        if self.performance is not None:
            payload["performance"] = self.performance.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QuantRunSpec":
        benchmark_raw = data.get("benchmark")
        advisor_raw = data.get("advisor")
        repair_budget_raw = data.get("repair_budget")
        performance_raw = data.get("performance")
        return cls(
            model=str(data["model"]),
            workdir=Path(data["workdir"]),
            revision=str(data.get("revision", "main")),
            schemes=tuple(data.get("schemes", ("MXFP8", "W8A16", "W4A16"))),
            candidates=tuple(AutoRoundCandidate.from_dict(item) for item in data.get("candidates", ())),
            protected_layers=tuple(data.get("protected_layers", ())),
            export_format=str(data.get("export_format", "auto_round")),
            benchmark=BenchmarkEvalConfig.from_dict(benchmark_raw) if benchmark_raw is not None else None,
            evaluation_id=str(data.get("evaluation_id", "")),
            tolerable_loss=data.get("tolerable_loss", 0.02),
            selection=str(data.get("selection", "accuracy")),
            budget=SweepBudget.from_dict(data.get("budget") or {}),
            checkpoint_retention=str(data.get("checkpoint_retention", "best_only")),
            early_stop_on_go=bool(data.get("early_stop_on_go", False)),
            funnel_order=bool(data.get("funnel_order", True)),
            qda=copy.deepcopy(data.get("qda")),
            qda_bypass_when_le_top_k=bool(data.get("qda_bypass_when_le_top_k", True)),
            serving=ServingSpec.from_dict(data.get("serving") or {}),
            permissions=WorkflowPermissions.from_dict(data.get("permissions") or {}),
            preflight_strict=bool(data.get("preflight_strict", True)),
            baseline_cache_dir=Path(data["baseline_cache_dir"]) if data.get("baseline_cache_dir") else None,
            retry_failed=bool(data.get("retry_failed", True)),
            advisor=AdvisorProfile.from_dict(advisor_raw) if isinstance(advisor_raw, Mapping) else None,
            repair_budget=RepairBudget.from_dict(repair_budget_raw) if isinstance(repair_budget_raw, Mapping) else None,
            heuristic_self_heal=bool(data.get("heuristic_self_heal", False)),
            performance=PerformanceConfig.from_dict(performance_raw) if isinstance(performance_raw, Mapping) else None,
            schema_version=int(data.get("schema_version", 1)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "QuantRunSpec":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


@dataclass(frozen=True)
class WorkflowPlan:
    plan_id: str
    execution_id: str
    spec: QuantRunSpec
    sweep_plan: SweepPlan
    serving_spec: ServingSpec
    preflight: PreflightReport
    env_lock: EnvironmentLock
    qda_bypassed_reason: str | None = None
    required_approvals: tuple[PendingApproval, ...] = ()
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "execution_id": self.execution_id,
            "spec": self.spec.to_dict(),
            "sweep_plan": self.sweep_plan.to_dict(),
            "serving_spec": self.serving_spec.to_dict(),
            "preflight": self.preflight.to_dict(),
            "env_lock": self.env_lock.to_dict(),
            "qda_bypassed_reason": self.qda_bypassed_reason,
            "required_approvals": [item.to_dict() for item in self.required_approvals],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkflowPlan":
        return cls(
            plan_id=str(data["plan_id"]),
            execution_id=str(data["execution_id"]),
            spec=QuantRunSpec.from_dict(data["spec"]),
            sweep_plan=SweepPlan.from_dict(data["sweep_plan"]),
            serving_spec=ServingSpec.from_dict(data["serving_spec"]),
            preflight=PreflightReport.from_dict(data["preflight"]),
            env_lock=EnvironmentLock.from_dict(data["env_lock"]),
            qda_bypassed_reason=data.get("qda_bypassed_reason"),
            required_approvals=tuple(PendingApproval.from_dict(item) for item in data.get("required_approvals", ())),
            schema_version=int(data.get("schema_version", 1)),
        )


@dataclass(frozen=True)
class WorkflowReport:
    status: str
    exit_code: int
    plan_id: str
    execution_id: str
    best_candidate: str | None = None
    best_checkpoint_path: str | None = None
    sweep_report_path: str | None = None
    best_recipe_path: str | None = None
    pending_approval_path: str | None = None
    qda_bypassed_reason: str | None = None
    reclaimed_bytes: int = 0
    unresolved: tuple[UnresolvedIssue, ...] = ()
    schema_version: int = 1

    def __post_init__(self):
        if self.status not in {"completed", "paused_approval", "blocked", "failed"}:
            raise WorkflowError(f"unsupported workflow status: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "exit_code": self.exit_code,
            "plan_id": self.plan_id,
            "execution_id": self.execution_id,
            "best_candidate": self.best_candidate,
            "best_checkpoint_path": self.best_checkpoint_path,
            "sweep_report_path": self.sweep_report_path,
            "best_recipe_path": self.best_recipe_path,
            "pending_approval_path": self.pending_approval_path,
            "qda_bypassed_reason": self.qda_bypassed_reason,
            "reclaimed_bytes": self.reclaimed_bytes,
            "unresolved": [item.to_dict() for item in self.unresolved],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkflowReport":
        return cls(
            status=str(data["status"]),
            exit_code=int(data["exit_code"]),
            plan_id=str(data["plan_id"]),
            execution_id=str(data["execution_id"]),
            best_candidate=data.get("best_candidate"),
            best_checkpoint_path=data.get("best_checkpoint_path"),
            sweep_report_path=data.get("sweep_report_path"),
            best_recipe_path=data.get("best_recipe_path"),
            pending_approval_path=data.get("pending_approval_path"),
            qda_bypassed_reason=data.get("qda_bypassed_reason"),
            reclaimed_bytes=int(data.get("reclaimed_bytes", 0)),
            unresolved=tuple(UnresolvedIssue.from_dict(item) for item in data.get("unresolved", ())),
            schema_version=int(data.get("schema_version", 1)),
        )


def _estimate_min_tp(inspection: Any) -> int:
    params = sum(getattr(family, "parameter_count", 0) for family in getattr(inspection, "module_families", ()))
    if params >= 70_000_000_000:
        return 4
    if params >= 30_000_000_000:
        return 2
    return 1


def _detect_local_model_traits(model: str) -> dict[str, bool]:
    traits = {"requires_remote_code": False, "has_thinking_template": False}
    model_dir = Path(model).expanduser()
    if not model_dir.is_dir():
        return traits
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and cfg.get("auto_map"):
                traits["requires_remote_code"] = True
        except (OSError, ValueError):
            pass
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        path = model_dir / name
        if path.is_file():
            try:
                content = path.read_text(encoding="utf-8")
                if "<think>" in content or "enable_thinking" in content:
                    traits["has_thinking_template"] = True
                    break
            except OSError:
                continue
    return traits


def _funnel_rank(candidate: AutoRoundCandidate, original_index: int) -> tuple[int, int, int, int]:
    cfg = candidate.config
    has_origin = 0 if (candidate.origin is not None or cfg.get("recipe") is not None) else 1
    is_fast = 0 if (bool(cfg.get("model_free", False)) or cfg.get("iters") == 0) else 1
    scheme = str(cfg.get("scheme", "")).upper()
    scheme_priority = {
        "MXFP8": 0,
        "FP8": 1,
        "FP8_STATIC": 1,
        "W8A16": 2,
        "MXFP4": 3,
        "NVFP4": 4,
        "W4A16": 5,
    }.get(scheme, 6)
    return (scheme_priority, is_fast, has_origin, original_index)


def _merge_protected_layers(config: Mapping[str, Any], protected_layers: Sequence[str]) -> dict[str, Any]:
    out = copy.deepcopy(dict(config))
    protected = [layer.strip() for layer in protected_layers if layer and layer.strip()]
    if protected:
        existing = [item.strip() for item in str(out.get("ignore_layers") or "").split(",") if item.strip()]
        out["ignore_layers"] = ",".join(dict.fromkeys([*existing, *protected]))
    return out


_BLOCK_SCALED_SCHEMES = frozenset({"MXFP8", "MXFP4", "NVFP4", "FP8_BLOCK"})


def _discover_git_root(start: Path) -> Path:
    for base in (start, Path(__file__).resolve().parent):
        res = subprocess.run(
            ["git", "-C", str(base if base.is_dir() else base.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip()).resolve()
    return start.resolve()


def _git_head_sha(repo: Path) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise WorkflowError(f"failed to resolve git HEAD in {repo}")
    return res.stdout.strip()


def _build_candidates_for_spec(
    spec: QuantRunSpec,
    inspection: Any,
    eval_args: Mapping[str, Any],
    *,
    capability_probe: Any | None = None,
    alignment_ignore_layers: Sequence[str] = (),
) -> tuple[AutoRoundCandidate, ...]:
    if spec.candidates:
        prepared: list[AutoRoundCandidate] = []
        for cand in spec.candidates:
            cfg = _merge_protected_layers(cand.config, spec.protected_layers)
            merged_eval = {**dict(eval_args), **dict(cand.eval_args)}
            prepared.append(
                AutoRoundCandidate(
                    name=cand.name,
                    config=cfg,
                    rationale=cand.rationale,
                    eval_args=merged_eval,
                    origin=cand.origin,
                    proxy_of=cand.proxy_of,
                )
            )
    else:
        probe = capability_probe or default_capability_probe()
        requested_lower = {item.lower() for item in spec.schemes}
        exact_policies = [
            name for name in BUILTIN_SCHEME_POLICIES if name in spec.schemes or name.lower() in requested_lower
        ]
        fallback_policies = [
            name
            for name, policy in BUILTIN_SCHEME_POLICIES.items()
            if name not in exact_policies
            and policy.scheme in spec.schemes
            and policy.scheme.lower() not in {BUILTIN_SCHEME_POLICIES[p].scheme.lower() for p in exact_policies}
        ]
        matched_policies = [*exact_policies, *fallback_policies]
        built: list[AutoRoundCandidate] = []
        if matched_policies:
            schemes = build_scheme_candidates(inspection, policies=matched_policies, probe=probe)
            algorithms = build_algorithm_candidates(probe=probe)
            runtime_cfg = {
                "device_map": "auto",
                "model_free": False,
                "export_format": spec.export_format,
                "reloading": False,
            }
            built.extend(compose_candidates(schemes, algorithms, runtime_config=runtime_cfg, probe=probe))

        covered_schemes = {str(cand.config.get("scheme")) for cand in built}
        for scheme_name in spec.schemes:
            if scheme_name in BUILTIN_SCHEME_POLICIES or scheme_name in covered_schemes:
                continue
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", scheme_name.lower()).strip("-") or "scheme"
            fast_cfg: dict[str, Any] = {
                "scheme": scheme_name,
                "iters": 0,
                "export_format": spec.export_format,
                "device_map": "auto",
                "reloading": False,
            }
            tuned_cfg: dict[str, Any] = {
                "scheme": scheme_name,
                "iters": 200,
                "export_format": spec.export_format,
                "device_map": "auto",
                "reloading": False,
            }
            built.append(AutoRoundCandidate(name=f"{slug}-rtn", config=fast_cfg, rationale=f"Fast RTN {scheme_name}"))
            built.append(
                AutoRoundCandidate(name=f"{slug}-tuned", config=tuned_cfg, rationale=f"Calibrated {scheme_name}")
            )

        prepared = []
        for cand in built:
            scheme_upper = str(cand.config.get("scheme", "")).upper()
            extra_prot = [*spec.protected_layers]
            if alignment_ignore_layers and scheme_upper in _BLOCK_SCALED_SCHEMES:
                extra_prot.extend(alignment_ignore_layers)
            prepared.append(
                AutoRoundCandidate(
                    name=cand.name,
                    config=_merge_protected_layers(cand.config, extra_prot),
                    rationale=cand.rationale,
                    eval_args=dict(eval_args),
                    origin=cand.origin,
                    proxy_of=cand.proxy_of,
                )
            )

    if not prepared:
        raise WorkflowSpecError("no quantization candidates matched the requested specification")

    if spec.funnel_order:
        indexed = list(enumerate(prepared))
        indexed.sort(key=lambda pair: _funnel_rank(pair[1], pair[0]))
        prepared = [pair[1] for pair in indexed]
    return tuple(prepared)


def _resolve_qda_for_candidates(
    spec: QuantRunSpec,
    candidates: Sequence[AutoRoundCandidate],
) -> tuple[QdaPolicy | None, str | None]:
    if spec.qda is None:
        return None, None
    if isinstance(spec.qda, QdaPolicy):
        policy = spec.qda
    elif isinstance(spec.qda, Mapping):
        raw = copy.deepcopy(dict(spec.qda))
        if raw.get("mode") == "prune" and "require_validation" not in raw and not raw.get("validation_report"):
            raw["require_validation"] = False
        policy = QdaPolicy.from_dict(raw)
    else:
        raise WorkflowSpecError(f"unsupported qda policy type: {type(spec.qda).__name__}")

    if policy.mode == "off":
        return None, "qda.mode is off"

    # Resolve candidate names in protected_candidates to canonical candidate_ids when applicable.
    by_name = {cand.name: cand.candidate_id for cand in candidates}
    by_id = {cand.candidate_id for cand in candidates}
    resolved_protected = tuple(
        by_name[item] if item in by_name and item not in by_id else item for item in policy.protected_candidates
    )
    if resolved_protected != policy.protected_candidates:
        policy = replace(policy, protected_candidates=resolved_protected)

    if policy.mode == "prune" and spec.qda_bypass_when_le_top_k and len(candidates) <= policy.top_k:
        return None, f"auto-bypassed QDA prune: candidate_count ({len(candidates)}) <= top_k ({policy.top_k})"

    return policy, None


class QuantWorkflowEngine:
    """Single deterministic control plane for AutoRound sweep, QDA funnel, evaluation, approvals, and GC."""

    def __init__(
        self,
        workdir: str | Path,
        *,
        preflight_probe: PreflightProbe | None = None,
        capability_probe: Any | None = None,
        eval_fn: Callable[..., Any] | None = None,
        quantize_executor: QuantizeExecutor | None = None,
        qda_scorer: QdaScorer | None = None,
        advisor_profile: AdvisorProfile | None = None,
        architecture_advisor: Any | None = None,
        runtime_eval_advisor: Any | None = None,
        self_heal_advisor: Any | None = None,
        patch_executor: PatchExecutor | None = None,
        repo_root: str | Path | None = None,
        performance_probe: PerformanceProbe | None = None,
    ):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.store = ArtifactStore(self.workdir)
        self.preflight_probe = preflight_probe or LocalPreflightProbe()
        self.capability_probe = capability_probe
        self.eval_fn = eval_fn
        self.quantize_executor = quantize_executor
        self.qda_scorer = qda_scorer
        self.advisor_profile = advisor_profile
        self.architecture_advisor = architecture_advisor
        self.runtime_eval_advisor = runtime_eval_advisor
        self.self_heal_advisor = self_heal_advisor
        self.patch_executor = patch_executor or PatchExecutor()
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else None
        self.performance_probe = performance_probe

    def _resolve_role_advisors(self, spec: QuantRunSpec) -> tuple[Any | None, Any | None, Any | None]:
        profile = self.advisor_profile or spec.advisor
        built: dict[str, Any] = {}
        if profile is not None:
            built = profile.build_advisors(workspace_root=self.workdir, artifact_store=self.store)
        arch = self.architecture_advisor if self.architecture_advisor is not None else built.get("analysis")
        eval_adv = self.runtime_eval_advisor if self.runtime_eval_advisor is not None else built.get("evaluation")
        heal = self.self_heal_advisor if self.self_heal_advisor is not None else built.get("repair")
        return arch, eval_adv, heal

    def _apply_serving_changes(self, serving: ServingSpec, changes: Mapping[str, Any]) -> ServingSpec:
        tp = changes.get("tp_size", changes.get("tensor_parallel_size", serving.tp_size))
        max_len = changes.get("max_model_len", serving.max_model_len)
        gpu_mem = changes.get("gpu_memory_utilization", serving.gpu_memory_utilization)
        eager = bool(changes.get("enforce_eager", serving.enforce_eager))
        trust = bool(changes.get("trust_remote_code", serving.trust_remote_code))
        hf_ov = {**dict(serving.hf_overrides), **dict(changes.get("hf_overrides") or {})}
        extra = dict(serving.extra_args)
        handled = {
            "tp_size",
            "tensor_parallel_size",
            "max_model_len",
            "gpu_memory_utilization",
            "enforce_eager",
            "trust_remote_code",
            "hf_overrides",
            "batch_size",
        }
        for key, value in changes.items():
            if key in handled:
                continue
            if isinstance(key, str) and _SAFE_ARG_KEY.fullmatch(key) and key not in _DISALLOWED_SERVE_KEYS:
                extra[key] = copy.deepcopy(value)
        return ServingSpec(
            tp_size=int(tp) if tp is not None else None,
            max_model_len=int(max_len) if max_len is not None else None,
            gpu_memory_utilization=float(gpu_mem) if gpu_mem is not None else None,
            enforce_eager=eager,
            trust_remote_code=trust,
            thinking_mode=serving.thinking_mode,
            hf_overrides=hf_ov,
            extra_args=extra,
            vllm_recipe_path=serving.vllm_recipe_path,
        )

    def _load_approvals(self) -> dict[str, str]:
        if self.store.record("approvals.json") is None:
            return {}
        payload, _ = self.store.read_json("approvals.json")
        return {str(k): str(v) for k, v in payload.get("decisions", {}).items()}

    def _save_approvals(self, decisions: Mapping[str, str], *, plan_id: str) -> None:
        self.store.put_json(
            "approvals.json",
            {"schema_version": 1, "plan_id": plan_id, "decisions": dict(sorted(decisions.items()))},
            inputs={"plan_id": plan_id},
        )

    def _resolve_serving(self, spec: QuantRunSpec, inspection: Any) -> ServingSpec:
        serving = spec.serving
        traits = _detect_local_model_traits(spec.model)
        recipe_args: dict[str, Any] = {}
        if serving.vllm_recipe_path is not None:
            recipe = VllmRecipe.load(serving.vllm_recipe_path)
            recipe_args = copy.deepcopy(dict(recipe.serve_args))

        tp = serving.tp_size or recipe_args.pop("tensor_parallel_size", None) or _estimate_min_tp(inspection)
        max_len = serving.max_model_len or recipe_args.pop("max_model_len", None)
        gpu_mem = serving.gpu_memory_utilization or recipe_args.pop("gpu_memory_utilization", None)
        eager = bool(serving.enforce_eager or recipe_args.pop("enforce_eager", False))
        trust_remote = bool(
            serving.trust_remote_code or recipe_args.pop("trust_remote_code", False) or traits["requires_remote_code"]
        )
        hf_overrides = {**dict(recipe_args.pop("hf_overrides", {}) or {}), **dict(serving.hf_overrides)}
        extra_args = {**recipe_args, **dict(serving.extra_args)}
        return ServingSpec(
            tp_size=int(tp),
            max_model_len=int(max_len) if max_len is not None else None,
            gpu_memory_utilization=float(gpu_mem) if gpu_mem is not None else None,
            enforce_eager=eager,
            trust_remote_code=trust_remote,
            thinking_mode=serving.thinking_mode,
            hf_overrides=hf_overrides,
            extra_args=extra_args,
            vllm_recipe_path=serving.vllm_recipe_path,
        )

    def plan(self, spec: QuantRunSpec) -> WorkflowPlan:
        if Path(spec.workdir) != self.workdir:
            spec = replace(spec, workdir=self.workdir)
        if self.advisor_profile is not None and spec.advisor is None:
            spec = replace(spec, advisor=self.advisor_profile)

        arch_adv, eval_adv, _heal_adv = self._resolve_role_advisors(spec)
        details: dict[str, Any] = {}
        if Path(spec.model).expanduser().is_dir():
            try:
                details = inspect_model_details(spec.model, revision=spec.revision)
            except InspectionError:
                details = {}

        constraints = QuantizationConstraints(
            allowed_schemes=tuple(spec.schemes) if spec.schemes else ("W8A16",),
            protected_layers=spec.protected_layers,
            evaluation_id=spec.evaluation_id,
            permissions=QuantizationPermissions(allow_code_patch=spec.permissions.allow_code_patch),
        )
        inspection = inspect_autoround_model(
            spec.model,
            revision=spec.revision,
            advisor=arch_adv,
            constraints=constraints if arch_adv is not None else None,
            analysis_purpose="autoround_sweep",
        )
        active_profile = self.advisor_profile or spec.advisor
        force_analysis = bool(getattr(active_profile, "force_analysis", False))
        if arch_adv is not None and inspection.advisor is None and (force_analysis or details.get("alignment_risks")):
            req = AnalysisAdviceRequest.create(
                inspection,
                constraints=constraints,
                purpose="autoround_sweep",
            )
            if hasattr(arch_adv, "advise"):
                try:
                    advice = arch_adv.advise(
                        req,
                        tensor_names=details.get("tensor_names"),
                        inspection_details=details,
                    )
                except TypeError:
                    advice = arch_adv.advise(req)
            else:
                advice = arch_adv.propose(req)
            inspection, summary = apply_analysis_advice(inspection, req, advice)
            inspection = replace(inspection, advisor=summary)

        if inspection.status != "resolved" or inspection.unknowns:
            raise WorkflowSpecError(f"model inspection requires review before planning: {list(inspection.unknowns)}")

        alignment_ignore = [
            str(risk["pattern"])
            for risk in details.get("alignment_risks", ())
            if isinstance(risk, Mapping) and risk.get("pattern") and int(risk.get("min_dim", 128)) < 128
        ]

        serving = self._resolve_serving(spec, inspection)
        preflight = self.preflight_probe.run(spec, inspection, tp_size=serving.tp_size or 1)
        env_lock = build_environment_lock()
        exec_id = execution_id(env_lock.to_dict(), preflight.hardware.to_dict(), _PRODUCER)

        eval_extra_args: dict[str, Any] = {}
        eval_review: EvaluationNeedsReview | None = None
        if eval_adv is not None:
            bench_cfg = spec.benchmark or BenchmarkEvalConfig(driver="lm_eval", tasks=("mmlu",), runtime="vllm")
            eval_req = EvaluationAdviceRequest.create(
                model=spec.model,
                evaluation_id=spec.evaluation_id,
                config=bench_cfg,
                hardware=preflight.hardware.to_dict(),
                runtime=env_lock.to_dict(),
                constraints={
                    "serving": serving.to_dict(),
                    "thinking_template": details.get("thinking_template", False),
                    "recommended_tp_size": details.get("recommended_tp_size"),
                },
            )
            eval_out = (
                eval_adv.propose(eval_req, execution_id=exec_id)
                if hasattr(eval_adv, "propose")
                else eval_adv.advise(eval_req)
            )
            self.store.put_json(
                "advisor/evaluation_advice.json",
                eval_out.to_dict(),
                inputs={"request_sha256": eval_req.request_sha256},
            )
            if isinstance(eval_out, EvaluationNeedsReview):
                eval_review = eval_out
            elif isinstance(eval_out, EvaluationAdvice):
                prev_tp = serving.tp_size
                serving = self._apply_serving_changes(serving, eval_out.serve_args)
                for key, val in eval_out.eval_args.items():
                    if isinstance(key, str) and key not in _DISALLOWED_SERVE_KEYS:
                        eval_extra_args[key] = copy.deepcopy(val)
                if spec.benchmark is not None:
                    updated_bench = replace(
                        spec.benchmark,
                        batch_size=eval_out.config.batch_size,
                        max_model_len=eval_out.config.max_model_len,
                        gpu_memory_utilization=eval_out.config.gpu_memory_utilization,
                    )
                    spec = replace(spec, benchmark=updated_bench)
                if serving.tp_size != prev_tp:
                    preflight = self.preflight_probe.run(spec, inspection, tp_size=serving.tp_size or 1)
                    exec_id = execution_id(env_lock.to_dict(), preflight.hardware.to_dict(), _PRODUCER)

        driver = spec.benchmark.driver if spec.benchmark is not None else "lm_eval"
        eval_args = {**serving.to_eval_args(driver=driver), **eval_extra_args}
        candidates = _build_candidates_for_spec(
            spec,
            inspection,
            eval_args,
            capability_probe=self.capability_probe,
            alignment_ignore_layers=alignment_ignore,
        )
        qda_policy, qda_bypassed_reason = _resolve_qda_for_candidates(spec, candidates)

        sweep_cfg = SweepConfig(
            output_dir=self.workdir / "sweep",
            evaluation_id=spec.evaluation_id,
            budget=spec.budget,
            tolerable_loss=spec.tolerable_loss,
            selection=spec.selection,
            qda=qda_policy,
            baseline_cache_dir=spec.baseline_cache_dir or (self.workdir / "baselines"),
            resume=False,
            retry_failed=spec.retry_failed,
            checkpoint_retention=spec.checkpoint_retention,
            early_stop_on_go=spec.early_stop_on_go,
        )
        sweep_plan = plan_autoround_sweep(
            spec.model,
            candidates,
            config=sweep_cfg,
            analysis=inspection,
            revision=spec.revision,
        )

        approvals: list[PendingApproval] = []
        if eval_review is not None:
            review_pending = PendingApproval(
                plan_id=sweep_plan.plan_id,
                kind="environment_change",
                target=spec.model,
                summary=f"RuntimeEvalAdvisor requested review: {eval_review.reason}",
                details={"unresolved": list(eval_review.unresolved), "phase": "pre_serve"},
            )
            review_pending = replace(
                review_pending,
                resume_command=(
                    "inc-quant",
                    "resume",
                    "--workdir",
                    str(self.workdir),
                    "--approve",
                    review_pending.approval_id,
                ),
            )
            approvals.append(review_pending)

        if serving.trust_remote_code and not spec.permissions.allow_trust_remote_code:
            pending = PendingApproval(
                plan_id=sweep_plan.plan_id,
                kind="trust_remote_code",
                target=spec.model,
                summary=f"Model {spec.model!r} requires trust_remote_code=True for vLLM serving/evaluation.",
                details={"model": spec.model, "phase": "pre_serve"},
            )
            pending = replace(
                pending,
                resume_command=(
                    "inc-quant",
                    "resume",
                    "--workdir",
                    str(self.workdir),
                    "--approve",
                    pending.approval_id,
                ),
            )
            approvals.append(pending)

        wf_plan = WorkflowPlan(
            plan_id=sweep_plan.plan_id,
            execution_id=exec_id,
            spec=spec,
            sweep_plan=sweep_plan,
            serving_spec=serving,
            preflight=preflight,
            env_lock=env_lock,
            qda_bypassed_reason=qda_bypassed_reason,
            required_approvals=tuple(approvals),
        )
        inputs = {"plan_id": wf_plan.plan_id, "execution_id": wf_plan.execution_id}
        self.store.put_json("spec.json", spec.to_dict(), inputs=inputs)
        self.store.put_json("inspection.json", inspection.to_dict(), inputs=inputs)
        if details:
            public_details = {k: v for k, v in details.items() if k != "tensor_names"}
            self.store.put_json("inspection_details.json", public_details, inputs=inputs)
        self.store.put_json("serving_spec.json", serving.to_dict(), inputs=inputs)
        self.store.put_json("env_lock.json", env_lock.to_dict(), inputs=inputs)
        self.store.put_json("preflight.json", preflight.to_dict(), inputs=inputs)
        self.store.put_json("workflow_plan.json", wf_plan.to_dict(), inputs=inputs)
        return wf_plan

    def require_approval(
        self,
        *,
        plan_id: str,
        execution_id: str,
        permissions: WorkflowPermissions,
        approval: PendingApproval,
        qda_bypassed_reason: str | None = None,
    ) -> WorkflowReport | None:
        decisions = self._load_approvals()
        decision = decisions.get(approval.approval_id)
        if decision == "approved":
            return None
        if decision == "rejected":
            return self._write_report(
                WorkflowReport(
                    status="blocked",
                    exit_code=EXIT_ERROR,
                    plan_id=plan_id,
                    execution_id=execution_id,
                    qda_bypassed_reason=qda_bypassed_reason,
                    unresolved=(
                        UnresolvedIssue(
                            signature=approval.approval_id,
                            category="approval_rejected",
                            reason=f"approval {approval.approval_id} was rejected: {approval.summary}",
                            blocking=True,
                        ),
                    ),
                )
            )
        if permissions.approval_policy == "auto":
            decisions[approval.approval_id] = "approved"
            self._save_approvals(decisions, plan_id=plan_id)
            return None
        if permissions.approval_policy == "deny":
            return self._write_report(
                WorkflowReport(
                    status="blocked",
                    exit_code=EXIT_ERROR,
                    plan_id=plan_id,
                    execution_id=execution_id,
                    qda_bypassed_reason=qda_bypassed_reason,
                    unresolved=(
                        UnresolvedIssue(
                            signature=approval.approval_id,
                            category="approval_denied",
                            reason=f"approval_policy=deny blocked {approval.kind}: {approval.summary}",
                            blocking=True,
                        ),
                    ),
                )
            )

        # approval_policy == "gated": write pending_approval.json and pause with exit code 20.
        if not approval.resume_command:
            approval = replace(
                approval,
                resume_command=(
                    "inc-quant",
                    "resume",
                    "--workdir",
                    str(self.workdir),
                    "--approve",
                    approval.approval_id,
                ),
            )
        self.store.put_json(
            "pending_approval.json",
            approval.to_dict(),
            inputs={"plan_id": plan_id, "approval_id": approval.approval_id},
        )
        return self._write_report(
            WorkflowReport(
                status="paused_approval",
                exit_code=EXIT_PENDING_APPROVAL,
                plan_id=plan_id,
                execution_id=execution_id,
                pending_approval_path=str(self.workdir / "pending_approval.json"),
                qda_bypassed_reason=qda_bypassed_reason,
            )
        )

    def _write_report(self, report: WorkflowReport) -> WorkflowReport:
        self.store.put_json(
            "workflow_report.json",
            report.to_dict(),
            inputs={"plan_id": report.plan_id, "execution_id": report.execution_id},
        )
        return report

    def _load_patch_manifest(self) -> dict[str, Any]:
        if self.store.record("patches/manifest.json") is None:
            return {"schema_version": 1, "proposals": {}}
        payload, _ = self.store.read_json("patches/manifest.json")
        return {"schema_version": 1, "proposals": dict(payload.get("proposals") or {})}

    def _save_patch_manifest(self, manifest: Mapping[str, Any], *, plan_id: str) -> None:
        self.store.put_json(
            "patches/manifest.json",
            {"schema_version": 1, "proposals": copy.deepcopy(dict(manifest.get("proposals") or {}))},
            inputs={"plan_id": plan_id},
        )

    def _load_candidate_overrides(self) -> dict[str, dict[str, Any]]:
        if self.store.record("repairs/candidate_overrides.json") is None:
            return {}
        payload, _ = self.store.read_json("repairs/candidate_overrides.json")
        return {str(k): copy.deepcopy(dict(v)) for k, v in (payload.get("overrides") or {}).items()}

    def _save_candidate_overrides(self, overrides: Mapping[str, Any], *, plan_id: str) -> None:
        self.store.put_json(
            "repairs/candidate_overrides.json",
            {"schema_version": 1, "overrides": copy.deepcopy(dict(overrides))},
            inputs={"plan_id": plan_id},
        )

    def _load_repair_tracker(self, budget: RepairBudget) -> RepairBudgetTracker:
        tracker = RepairBudgetTracker(budget)
        if self.store.record("repairs/state.json") is None:
            return tracker
        payload, _ = self.store.read_json("repairs/state.json")
        tracker.by_signature = {str(k): int(v) for k, v in (payload.get("by_signature") or {}).items()}
        tracker.total = int(payload.get("total", 0))
        tracker.environment_changes = int(payload.get("environment_changes", 0))
        tracker.code_changes = int(payload.get("code_changes", 0))
        tracker.no_progress = int(payload.get("no_progress", 0))
        tracker.tried_actions = [dict(item) for item in (payload.get("tried_actions") or ())]
        return tracker

    def _save_repair_tracker(self, tracker: RepairBudgetTracker, *, plan_id: str) -> None:
        self.store.put_json(
            "repairs/state.json",
            {
                "schema_version": 1,
                "by_signature": dict(tracker.by_signature),
                "total": tracker.total,
                "environment_changes": tracker.environment_changes,
                "code_changes": tracker.code_changes,
                "no_progress": tracker.no_progress,
                "tried_actions": list(tracker.tried_actions),
            },
            inputs={"plan_id": plan_id},
        )

    def _materialize_approved_patches(self, *, plan_id: str) -> list[Path]:
        manifest = self._load_patch_manifest()
        decisions = self._load_approvals()
        worktrees: list[Path] = []
        dirty = False
        for pid, entry in sorted(manifest["proposals"].items()):
            approval_id = str(entry.get("approval_id") or "")
            if decisions.get(approval_id) != "approved":
                continue
            proposal = PatchProposal.from_dict(entry["proposal"])
            repo_path = Path(str(entry["repo"])).resolve()
            dest = self.workdir / "patches" / pid / "worktree"
            test_cmds = [tuple(str(x) for x in cmd) for cmd in (entry.get("test_commands") or ())]
            if not dest.is_dir():
                ver = self.patch_executor.materialize(
                    proposal,
                    repo=repo_path,
                    approval=PatchApproval(
                        action_sha256=proposal.action_sha256,
                        approved=True,
                        approved_by="approvals.json",
                    ),
                    dest_worktree=dest,
                    test_commands=test_cmds,
                )
                if ver.status != "applied":
                    raise WorkflowError(f"failed to materialize approved sandbox patch {pid}: {ver.error}")
                entry["materialized_worktree"] = str(dest)
                dirty = True
            worktrees.append(dest)
        if dirty:
            self._save_patch_manifest(manifest, plan_id=plan_id)
        return worktrees

    def run(self, spec_or_plan: QuantRunSpec | WorkflowPlan | None = None, *, resume: bool = False) -> WorkflowReport:
        if spec_or_plan is None:
            if self.store.record("workflow_plan.json") is None:
                raise WorkflowSpecError(f"no workflow_plan.json found in {self.workdir}")
            payload, _ = self.store.read_json("workflow_plan.json")
            wf_plan = WorkflowPlan.from_dict(payload)
        elif isinstance(spec_or_plan, QuantRunSpec):
            wf_plan = self.plan(spec_or_plan)
        else:
            wf_plan = spec_or_plan

        if wf_plan.spec.preflight_strict and wf_plan.preflight.status != "passed":
            failed_checks = [c.name for c in wf_plan.preflight.checks if c.status == "failed"]
            return self._write_report(
                WorkflowReport(
                    status="blocked",
                    exit_code=EXIT_ERROR,
                    plan_id=wf_plan.plan_id,
                    execution_id=wf_plan.execution_id,
                    qda_bypassed_reason=wf_plan.qda_bypassed_reason,
                    unresolved=(
                        UnresolvedIssue(
                            signature="preflight_failed",
                            category="preflight",
                            reason=f"preflight checks failed: {', '.join(failed_checks)}",
                            blocking=True,
                        ),
                    ),
                )
            )

        for approval in wf_plan.required_approvals:
            gate_report = self.require_approval(
                plan_id=wf_plan.plan_id,
                execution_id=wf_plan.execution_id,
                permissions=wf_plan.spec.permissions,
                approval=approval,
                qda_bypassed_reason=wf_plan.qda_bypassed_reason,
            )
            if gate_report is not None:
                return gate_report

        eval_fn = self.eval_fn
        if eval_fn is None:
            if wf_plan.spec.benchmark is None:
                raise WorkflowSpecError("benchmark config or custom eval_fn is required to run evaluation")
            eval_fn = make_benchmark_eval_fn(wf_plan.spec.benchmark, source_model=wf_plan.spec.model)

        effective_perf_cfg: PerformanceConfig | None = None
        if wf_plan.spec.performance is not None and wf_plan.spec.performance.enabled:
            effective_perf_cfg = wf_plan.spec.performance
        elif (
            self.performance_probe is not None
            and wf_plan.spec.performance is None
            and wf_plan.spec.selection in {"throughput", "accuracy_then_throughput", "balanced"}
        ):
            effective_perf_cfg = PerformanceConfig(enabled=True)

        qda_scorer = self.qda_scorer
        if qda_scorer is None and wf_plan.sweep_plan.config.qda is not None:
            qda_scorer = CliQdaScorer()

        active_sweep_plan = wf_plan.sweep_plan
        if resume and not active_sweep_plan.config.resume:
            active_sweep_plan = replace(
                active_sweep_plan,
                config=replace(active_sweep_plan.config, resume=True),
            )

        _arch_adv, _eval_adv, heal_adv = self._resolve_role_advisors(wf_plan.spec)
        self_heal_enabled = heal_adv is not None or wf_plan.spec.heuristic_self_heal
        approved_worktrees = self._materialize_approved_patches(plan_id=wf_plan.plan_id)
        overrides = self._load_candidate_overrides()
        unresolved_issues: list[UnresolvedIssue] = []

        def _resolve_candidate(planned_cand: AutoRoundCandidate) -> AutoRoundCandidate:
            ov = overrides.get(planned_cand.candidate_id)
            if not ov:
                return planned_cand
            return AutoRoundCandidate(
                name=planned_cand.name,
                config=copy.deepcopy(dict(ov.get("config", planned_cand.config))),
                rationale=planned_cand.rationale,
                eval_args=copy.deepcopy(dict(ov.get("eval_args", planned_cand.eval_args))),
                origin=planned_cand.origin,
                proxy_of=planned_cand.proxy_of,
            )

        effective_budget = wf_plan.spec.repair_budget or RepairBudget(
            max_code_changes=1 if wf_plan.spec.permissions.approval_policy != "deny" else 0
        )
        budget_tracker = self._load_repair_tracker(effective_budget)
        active_serving = wf_plan.serving_spec
        driver = wf_plan.spec.benchmark.driver if wf_plan.spec.benchmark is not None else "lm_eval"

        if effective_perf_cfg is not None:
            base_eval_fn = eval_fn
            source_model_str = wf_plan.spec.model
            source_model_resolved = (
                Path(source_model_str).expanduser().resolve() if Path(source_model_str).expanduser().exists() else None
            )

            def _eval_with_perf(model_path: str, *, output_dir: Path, eval_args: Mapping[str, Any]):
                eval_result = base_eval_fn(model_path, output_dir=output_dir, eval_args=eval_args)
                is_baseline = str(model_path) == source_model_str
                if not is_baseline and source_model_resolved is not None and Path(model_path).expanduser().exists():
                    is_baseline = Path(model_path).expanduser().resolve() == source_model_resolved
                if is_baseline:
                    return eval_result
                try:
                    pair = measure_pair(
                        source_model_str,
                        str(model_path),
                        config=effective_perf_cfg,
                        serve_args=active_serving.merged_serve_args(),
                        baseline_cache_dir=self.workdir / "performance" / "baseline",
                        output_dir=Path(output_dir).parent / "performance",
                        probe=self.performance_probe,
                    )
                except PerformanceError as exc:
                    if wf_plan.spec.selection in {"throughput", "balanced"}:
                        raise
                    details = copy.deepcopy(dict(eval_result.details))
                    details["performance_error"] = str(exc)
                    return replace(eval_result, details=details)
                return attach_performance_to_evaluation(eval_result, pair)

            eval_fn = _eval_with_perf

        def _repair_hook(
            *,
            phase: str,
            planned_candidate: AutoRoundCandidate,
            active_candidate: AutoRoundCandidate,
            error_message: str,
            candidate_dir: Path,
        ) -> StageRepairDirective | None:
            nonlocal active_serving
            del candidate_dir
            diagnosis = classify_failure(
                error_message,
                phase=phase,
                candidate_id=planned_candidate.candidate_id,
            )
            if not budget_tracker.can_attempt(diagnosis.signature):
                unresolved_issues.append(budget_tracker.unresolved(diagnosis.signature))
                return None

            allowed_actions = {
                "adjust_evaluation_resources",
                "adjust_serving_compat",
                "adjust_candidate_config",
                "retry_failed_operation",
                "request_user_decision",
                "stop",
            }
            if wf_plan.spec.permissions.approval_policy != "deny" and budget_tracker.can_attempt(
                diagnosis.signature, code_change=True
            ):
                allowed_actions.add("apply_reviewed_patch")

            req = RepairAdviceRequest.create(
                failure=diagnosis,
                plan_id=wf_plan.plan_id,
                execution_id=wf_plan.execution_id,
                attempt=budget_tracker.total + 1,
                candidate_config=active_candidate.config,
                env_lock=wf_plan.env_lock.to_dict(),
                previous_actions=budget_tracker.tried_actions,
                remaining_budget=effective_budget,
                allowed_actions=sorted(allowed_actions),
                constraints={"serving": active_serving.to_dict(), "error_excerpt": error_message[-8000:]},
            )

            repair_plan = None
            if heal_adv is not None:
                try:
                    repair_plan = heal_adv.propose(req)
                except Exception:
                    repair_plan = None
            if repair_plan is None and (wf_plan.spec.heuristic_self_heal or heal_adv is not None):
                repair_plan = heuristic_repair_plan(req, serving_config=active_serving.to_dict())
            if repair_plan is None:
                return None

            try:
                validate_repair_plan(req, repair_plan)
            except RepairError:
                return None

            repair_idx = budget_tracker.total + 1
            self.store.put_json(
                f"repairs/plan-{repair_idx:03d}.json",
                repair_plan.to_dict(),
                inputs={"plan_id": wf_plan.plan_id, "request_sha256": req.request_sha256},
            )
            action = repair_plan.action

            if action.kind in {"stop", "request_user_decision"}:
                budget_tracker.record(diagnosis.signature, progressed=False, action=action, outcome="stopped")
                self._save_repair_tracker(budget_tracker, plan_id=wf_plan.plan_id)
                unresolved_issues.append(
                    UnresolvedIssue(
                        signature=diagnosis.signature,
                        category=diagnosis.category,
                        reason="; ".join(repair_plan.unresolved) or action.reason,
                        blocking=False,
                    )
                )
                return None

            if action.kind == "retry_failed_operation":
                budget_tracker.record(diagnosis.signature, progressed=True, action=action, outcome="retry_stage")
                self._save_repair_tracker(budget_tracker, plan_id=wf_plan.plan_id)
                return StageRepairDirective(
                    mode="retry_stage",
                    action_sha256=action.action_sha256,
                    reason=action.reason,
                )

            if action.kind in {"adjust_serving_compat", "adjust_evaluation_resources"}:
                changes = dict(action.evidence.get("changes") or {})
                active_serving = self._apply_serving_changes(active_serving, changes)
                new_eval_args = {**dict(active_candidate.eval_args), **active_serving.to_eval_args(driver=driver)}
                if "batch_size" in changes:
                    new_eval_args["batch_size"] = str(changes["batch_size"])
                overrides[planned_candidate.candidate_id] = {
                    "config": copy.deepcopy(active_candidate.config),
                    "eval_args": copy.deepcopy(new_eval_args),
                }
                self._save_candidate_overrides(overrides, plan_id=wf_plan.plan_id)

                if changes.get("trust_remote_code") is True and not wf_plan.spec.permissions.allow_trust_remote_code:
                    pending = PendingApproval(
                        plan_id=wf_plan.plan_id,
                        kind="trust_remote_code",
                        target=wf_plan.spec.model,
                        summary=f"Self-heal repair requires trust_remote_code=True: {action.reason}",
                        details={
                            "model": wf_plan.spec.model,
                            "phase": phase,
                            "action_sha256": action.action_sha256,
                        },
                    )
                    decisions = self._load_approvals()
                    decision = decisions.get(pending.approval_id)
                    if decision == "rejected" or wf_plan.spec.permissions.approval_policy == "deny":
                        unresolved_issues.append(
                            UnresolvedIssue(
                                signature=pending.approval_id,
                                category="approval_denied",
                                reason=pending.summary,
                                blocking=False,
                            )
                        )
                        return None
                    if decision != "approved":
                        if wf_plan.spec.permissions.approval_policy == "auto":
                            decisions[pending.approval_id] = "approved"
                            self._save_approvals(decisions, plan_id=wf_plan.plan_id)
                        else:
                            budget_tracker.record(
                                diagnosis.signature,
                                progressed=True,
                                environment_changed=(action.kind == "adjust_evaluation_resources"),
                                action=action,
                                outcome="awaiting_approval",
                            )
                            self._save_repair_tracker(budget_tracker, plan_id=wf_plan.plan_id)
                            raise WorkflowPauseSignal(pending)

                budget_tracker.record(
                    diagnosis.signature,
                    progressed=True,
                    environment_changed=(action.kind == "adjust_evaluation_resources"),
                    action=action,
                    outcome="applied",
                )
                self._save_repair_tracker(budget_tracker, plan_id=wf_plan.plan_id)
                return StageRepairDirective(
                    mode="retry_stage",
                    eval_args=new_eval_args,
                    action_sha256=action.action_sha256,
                    reason=action.reason,
                )

            if action.kind == "adjust_candidate_config":
                changes = dict(action.evidence.get("changes") or {})
                repaired_cand = apply_candidate_config_changes(
                    active_candidate,
                    changes,
                    protected_layers=wf_plan.spec.protected_layers,
                )
                overrides[planned_candidate.candidate_id] = {
                    "config": copy.deepcopy(repaired_cand.config),
                    "eval_args": copy.deepcopy(repaired_cand.eval_args),
                }
                self._save_candidate_overrides(overrides, plan_id=wf_plan.plan_id)
                budget_tracker.record(
                    diagnosis.signature,
                    progressed=True,
                    action=action,
                    outcome="requantize_candidate",
                )
                self._save_repair_tracker(budget_tracker, plan_id=wf_plan.plan_id)
                return StageRepairDirective(
                    mode="requantize_candidate",
                    candidate=repaired_cand,
                    eval_args=dict(repaired_cand.eval_args),
                    action_sha256=action.action_sha256,
                    reason=action.reason,
                )

            if action.kind == "apply_reviewed_patch":
                repo_path = (
                    Path(str(action.evidence["repo"])).expanduser().resolve()
                    if action.evidence.get("repo")
                    else (self.repo_root or _discover_git_root(self.workdir))
                )
                base_rev = str(action.evidence.get("base_revision") or _git_head_sha(repo_path))
                if action.evidence.get("diff"):
                    diff_bytes = str(action.evidence["diff"]).encode("utf-8")
                    if not diff_bytes.endswith(b"\n"):
                        diff_bytes += b"\n"
                else:
                    src_patch = Path(str(action.evidence["patch_path"])).expanduser().resolve()
                    diff_bytes = src_patch.read_bytes()
                patch_sha = hashlib.sha256(diff_bytes).hexdigest()
                proposal_id = f"patch-{patch_sha[:12]}"
                patch_dir = self.workdir / "patches" / proposal_id
                patch_dir.mkdir(parents=True, exist_ok=True)
                stored_patch = patch_dir / "fix.patch"
                stored_patch.write_bytes(diff_bytes)

                files = tuple(str(f) for f in (action.evidence.get("files") or ()))
                proposal = load_patch_proposal(
                    stored_patch,
                    proposal_id=proposal_id,
                    base_revision=base_rev,
                    files=files,
                    rationale=action.reason,
                    evidence={"phase": phase, "candidate_id": planned_candidate.candidate_id},
                )
                test_cmds = [tuple(str(x) for x in cmd) for cmd in (action.evidence.get("test_commands") or ())]
                ver = self.patch_executor.verify(proposal, repo=repo_path, test_commands=test_cmds)
                self.store.put_json(
                    f"patches/{proposal_id}/verification.json",
                    ver.to_dict(),
                    inputs={"plan_id": wf_plan.plan_id, "patch_sha256": proposal.patch_sha256},
                )
                if ver.status != "applied":
                    budget_tracker.record(
                        diagnosis.signature,
                        progressed=False,
                        code_changed=False,
                        action=action,
                        outcome="patch_verify_failed",
                    )
                    self._save_repair_tracker(budget_tracker, plan_id=wf_plan.plan_id)
                    return None

                pending = PendingApproval(
                    plan_id=wf_plan.plan_id,
                    kind="sandbox_patch",
                    target=proposal.proposal_id,
                    summary=f"Reviewed sandbox git worktree patch: {action.reason}",
                    details={
                        "proposal_id": proposal.proposal_id,
                        "patch_path": str(stored_patch),
                        "patch_sha256": proposal.patch_sha256,
                        "action_sha256": proposal.action_sha256,
                        "base_revision": proposal.base_revision,
                        "files": list(proposal.files),
                        "patch_diff_sha256": ver.patch_diff_sha256,
                    },
                )
                manifest = self._load_patch_manifest()
                manifest["proposals"][proposal.proposal_id] = {
                    "approval_id": pending.approval_id,
                    "repo": str(repo_path),
                    "test_commands": [list(cmd) for cmd in test_cmds],
                    "proposal": proposal.to_dict(),
                }
                self._save_patch_manifest(manifest, plan_id=wf_plan.plan_id)

                decisions = self._load_approvals()
                decision = decisions.get(pending.approval_id)
                auto_allowed = (
                    wf_plan.spec.permissions.allow_code_patch and wf_plan.spec.permissions.approval_policy == "auto"
                )
                if decision == "rejected" or wf_plan.spec.permissions.approval_policy == "deny":
                    unresolved_issues.append(
                        UnresolvedIssue(
                            signature=pending.approval_id,
                            category="approval_denied",
                            reason=pending.summary,
                            blocking=False,
                        )
                    )
                    return None

                if decision != "approved":
                    if auto_allowed:
                        decisions[pending.approval_id] = "approved"
                        self._save_approvals(decisions, plan_id=wf_plan.plan_id)
                    else:
                        budget_tracker.record(
                            diagnosis.signature,
                            progressed=True,
                            code_changed=True,
                            action=action,
                            outcome="awaiting_approval",
                        )
                        self._save_repair_tracker(budget_tracker, plan_id=wf_plan.plan_id)
                        raise WorkflowPauseSignal(pending)

                dest_wt = patch_dir / "worktree"
                mat = self.patch_executor.materialize(
                    proposal,
                    repo=repo_path,
                    approval=PatchApproval(
                        action_sha256=proposal.action_sha256,
                        approved=True,
                        approved_by="approvals.json",
                    ),
                    dest_worktree=dest_wt,
                    test_commands=test_cmds,
                )
                if mat.status != "applied":
                    return None
                approved_worktrees.append(dest_wt)
                sub_q = dest_wt / "recipes" / "quantization"
                new_entries = [str(sub_q), str(dest_wt)] if sub_q.is_dir() else [str(dest_wt)]
                cur_pp = os.environ.get("PYTHONPATH")
                os.environ["PYTHONPATH"] = os.pathsep.join([*new_entries, cur_pp] if cur_pp else new_entries)

                budget_tracker.record(
                    diagnosis.signature,
                    progressed=True,
                    code_changed=True,
                    action=action,
                    outcome="patch_materialized",
                )
                self._save_repair_tracker(budget_tracker, plan_id=wf_plan.plan_id)
                return StageRepairDirective(
                    mode="retry_stage",
                    action_sha256=action.action_sha256,
                    reason=action.reason,
                )

            return None

        try:
            with pythonpath_overlay(approved_worktrees):
                sweep_report: SweepReport = execute_sweep(
                    active_sweep_plan,
                    eval_fn=eval_fn,
                    quantize_executor=self.quantize_executor,
                    qda_scorer=qda_scorer,
                    repair_hook=_repair_hook if self_heal_enabled else None,
                    candidate_resolver=_resolve_candidate if (self_heal_enabled or overrides) else None,
                )
        except WorkflowPauseSignal as pause_sig:
            gated_perms = replace(wf_plan.spec.permissions, approval_policy="gated")
            gate_report = self.require_approval(
                plan_id=wf_plan.plan_id,
                execution_id=wf_plan.execution_id,
                permissions=gated_perms,
                approval=pause_sig.approval,
                qda_bypassed_reason=wf_plan.qda_bypassed_reason,
            )
            assert gate_report is not None
            return gate_report

        sweep_dir = Path(active_sweep_plan.config.output_dir)
        best_cid = sweep_report.selection.best_candidate
        best_ckpt: str | None = None
        if best_cid is not None:
            cdir = sweep_dir / "candidates" / best_cid
            if active_sweep_plan.config.checkpoint_retention != "none" and not candidate_has_weights(cdir):
                raise WorkflowError(f"selected best candidate {best_cid!r} is missing quantized weight shards")
            if (cdir / "quantized").is_dir():
                best_ckpt = str(cdir / "quantized")

        best_recipe_file = sweep_dir / "best_recipe.json"
        reclaimed = total_reclaimed_bytes(sweep_dir)
        return self._write_report(
            WorkflowReport(
                status="completed",
                exit_code=EXIT_OK,
                plan_id=wf_plan.plan_id,
                execution_id=wf_plan.execution_id,
                best_candidate=best_cid,
                best_checkpoint_path=best_ckpt,
                sweep_report_path=str(sweep_dir / "sweep_report.json"),
                best_recipe_path=str(best_recipe_file) if best_recipe_file.is_file() else None,
                pending_approval_path=None,
                qda_bypassed_reason=wf_plan.qda_bypassed_reason,
                reclaimed_bytes=reclaimed,
                unresolved=tuple(unresolved_issues),
            )
        )

    def resume(self, *, approve: str | None = None, reject: str | None = None) -> WorkflowReport:
        if approve and reject:
            raise WorkflowApprovalError("cannot specify both --approve and --reject")
        if self.store.record("workflow_plan.json") is None:
            raise WorkflowSpecError(f"cannot resume: workflow_plan.json missing in {self.workdir}")
        plan_payload, _ = self.store.read_json("workflow_plan.json")
        wf_plan = WorkflowPlan.from_dict(plan_payload)

        if approve or reject:
            if self.store.record("pending_approval.json") is None:
                raise WorkflowApprovalError("no pending_approval.json exists in workdir")
            pending_payload, _ = self.store.read_json("pending_approval.json")
            pending = PendingApproval.from_dict(pending_payload)
            target_id = approve or reject
            if pending.approval_id != target_id:
                raise WorkflowApprovalError(f"approval_id mismatch: expected {pending.approval_id}, got {target_id}")
            decisions = self._load_approvals()
            new_status = "approved" if approve else "rejected"
            decisions[pending.approval_id] = new_status
            self._save_approvals(decisions, plan_id=wf_plan.plan_id)
            updated_pending = replace(pending, status=new_status)
            self.store.put_json(
                "pending_approval.json",
                updated_pending.to_dict(),
                inputs={"plan_id": wf_plan.plan_id, "approval_id": pending.approval_id},
            )
            if reject:
                return self._write_report(
                    WorkflowReport(
                        status="blocked",
                        exit_code=EXIT_ERROR,
                        plan_id=wf_plan.plan_id,
                        execution_id=wf_plan.execution_id,
                        qda_bypassed_reason=wf_plan.qda_bypassed_reason,
                        unresolved=(
                            UnresolvedIssue(
                                signature=pending.approval_id,
                                category="approval_rejected",
                                reason=f"approval {pending.approval_id} rejected by caller",
                                blocking=True,
                            ),
                        ),
                    )
                )

        return self.run(wf_plan, resume=True)

    def status(self) -> dict[str, Any]:
        info: dict[str, Any] = {"workdir": str(self.workdir), "phase": "uninitialized"}
        if self.store.record("workflow_plan.json") is not None:
            plan_payload, _ = self.store.read_json("workflow_plan.json")
            info["phase"] = "planned"
            info["plan_id"] = plan_payload.get("plan_id")
            info["execution_id"] = plan_payload.get("execution_id")
            info["qda_bypassed_reason"] = plan_payload.get("qda_bypassed_reason")
        if self.store.record("pending_approval.json") is not None:
            pending_payload, _ = self.store.read_json("pending_approval.json")
            if pending_payload.get("status") == "pending":
                info["phase"] = "paused_approval"
                info["pending_approval"] = pending_payload
        if self.store.record("workflow_report.json") is not None:
            report_payload, _ = self.store.read_json("workflow_report.json")
            info["phase"] = report_payload.get("status", info["phase"])
            info["report"] = report_payload
        sweep_dir = self.workdir / "sweep"
        if (sweep_dir / "sweep_report.json").is_file():
            sweep_payload = json.loads((sweep_dir / "sweep_report.json").read_text(encoding="utf-8"))
            info["selection"] = sweep_payload.get("selection")
            info["candidate_states"] = {
                item["candidate_id"]: item["state"] for item in sweep_payload.get("candidates", ())
            }
            candidate_metrics: dict[str, dict[str, Any]] = {}
            for item in sweep_payload.get("candidates", ()):
                ev = item.get("evaluation")
                if not isinstance(ev, Mapping):
                    continue
                det = ev.get("details") if isinstance(ev.get("details"), Mapping) else {}
                summary: dict[str, Any] = {"score": ev.get("score"), "gate": item.get("gate")}
                if ev.get("throughput") is not None:
                    summary["throughput"] = ev.get("throughput")
                perf = det.get("performance")
                if isinstance(perf, Mapping) and perf.get("speedup") is not None:
                    summary["speedup"] = perf.get("speedup")
                if det.get("checkpoint_bytes") is not None:
                    summary["checkpoint_bytes"] = det.get("checkpoint_bytes")
                t_modes = det.get("thinking_modes")
                if isinstance(t_modes, Mapping):
                    summary["thinking_scores"] = {
                        m: m_payload.get("score") for m, m_payload in t_modes.items() if isinstance(m_payload, Mapping)
                    }
                candidate_metrics[str(item["candidate_id"])] = summary
            if candidate_metrics:
                info["candidate_metrics"] = candidate_metrics
        if self.store.record("repairs/state.json") is not None:
            repair_state, _ = self.store.read_json("repairs/state.json")
            info["repairs"] = {
                "total_attempts": repair_state.get("total", 0),
                "code_changes": repair_state.get("code_changes", 0),
            }
        if self.store.record("patches/manifest.json") is not None:
            patch_manifest, _ = self.store.read_json("patches/manifest.json")
            info["patches"] = list((patch_manifest.get("proposals") or {}).keys())
        info["reclaimed_bytes"] = total_reclaimed_bytes(sweep_dir)
        return info

    def gc(self, policy: str = "best_only") -> dict[str, Any]:
        validate_retention_policy(policy)
        sweep_dir = self.workdir / "sweep"
        if not (sweep_dir / "plan.json").is_file():
            raise WorkflowSpecError(f"no sweep/plan.json found in {self.workdir}")
        sweep_store = ArtifactStore(sweep_dir)
        plan_payload, _ = sweep_store.read_json("plan.json")
        all_ids = [
            cand["candidate_id"] if "candidate_id" in cand else AutoRoundCandidate.from_dict(cand).candidate_id
            for cand in plan_payload.get("candidates", ())
        ]
        best_cid: str | None = None
        if sweep_store.record("sweep_report.json") is not None:
            report_payload, _ = sweep_store.read_json("sweep_report.json")
            best_cid = report_payload.get("selection", {}).get("best_candidate")
        shortlisted: set[str] = set()
        if sweep_store.record("shortlist.json") is not None:
            shortlist_payload, _ = sweep_store.read_json("shortlist.json")
            shortlisted = {
                entry["candidate_id"] for entry in shortlist_payload.get("decisions", ()) if entry.get("shortlisted")
            }

        if policy == "all":
            retain = set(all_ids)
        elif policy == "none":
            retain = set()
        elif policy == "shortlist_and_best":
            retain = set(shortlisted)
            if best_cid is not None:
                retain.add(best_cid)
        else:
            retain = {best_cid} if best_cid is not None else set()

        plan_id_val = str(plan_payload.get("plan_id", ""))
        receipts = apply_retention_policy(
            sweep_dir,
            policy=policy,
            retain_ids=retain,
            candidate_ids=all_ids,
            reason=f"manual gc ({policy})",
            store=sweep_store,
            plan_id=plan_id_val,
        )
        summary = {
            "schema_version": 1,
            "plan_id": plan_id_val,
            "policy": policy,
            "retained_candidates": [cid for cid in all_ids if cid in retain],
            "cleaned_candidates": [r.candidate_id for r in receipts],
            "newly_reclaimed_bytes": sum(r.reclaimed_bytes for r in receipts),
            "reclaimed_bytes": total_reclaimed_bytes(sweep_dir),
        }
        sweep_store.put_json(
            "gc_summary.json",
            summary,
            inputs={"plan_id": plan_id_val, "policy": policy},
        )
        return summary
