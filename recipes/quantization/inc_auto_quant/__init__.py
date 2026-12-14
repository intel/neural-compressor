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
"""Automatic LLM quantization recipes for Intel Neural Compressor.

The names in ``__all__`` are the supported API. Everything else lives in its submodule
(for example ``inc_auto_quant.sweep``); importing such names from the package root
still works for one release but emits ``DeprecationWarning``.
"""

import importlib as _importlib
import warnings as _warnings
from typing import Any as _Any

from inc_auto_quant.advisor import AdvisorProfile
from inc_auto_quant.artifacts import ArtifactStore
from inc_auto_quant.benchmark_evaluator import (
    BenchmarkEvalConfig,
    make_benchmark_eval_fn,
)
from inc_auto_quant.candidates import Candidate
from inc_auto_quant.engine import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_PENDING_APPROVAL,
    PreflightReport,
    AutoQuantConfig,
    AutoQuantWorkflow,
    ServingSpec,
    WorkflowError,
    WorkflowPermissions,
    WorkflowPlan,
    WorkflowReport,
)
from inc_auto_quant.inspection import (
    audit_autoround_export,
    inspect_autoround_model,
)
from inc_auto_quant.performance import PerformanceConfig
from inc_auto_quant.qda import (
    QdaPolicy,
    QdaReferenceConfig,
)
from inc_auto_quant.repair import RepairBudget
from inc_auto_quant.sweep import (
    EvaluationResult,
    SweepBudget,
    SweepPlan,
    SweepReport,
    execute_sweep,
    plan_sweep,
    select_best,
)


def _package_version() -> str:
    from importlib import metadata

    try:
        return metadata.version("inc-auto-quant")
    except metadata.PackageNotFoundError:
        return "0.1.0"


__version__ = _package_version()

__all__ = [
    "AdvisorProfile",
    "ArtifactStore",
    "Candidate",
    "BenchmarkEvalConfig",
    "EXIT_ERROR",
    "EXIT_OK",
    "EXIT_PENDING_APPROVAL",
    "EvaluationResult",
    "PerformanceConfig",
    "PreflightReport",
    "QdaPolicy",
    "QdaReferenceConfig",
    "AutoQuantConfig",
    "AutoQuantWorkflow",
    "RepairBudget",
    "ServingSpec",
    "SweepBudget",
    "SweepPlan",
    "SweepReport",
    "WorkflowError",
    "WorkflowPermissions",
    "WorkflowPlan",
    "WorkflowReport",
    "__version__",
    "audit_autoround_export",
    "execute_sweep",
    "inspect_autoround_model",
    "make_benchmark_eval_fn",
    "plan_sweep",
    "select_best",
]

# Former package-root exports: name -> defining submodule.
_SUBMODULE_EXPORTS: dict[str, str] = {
    "SweepConfig": "inc_auto_quant.sweep",
    "AdvisorAgent": "inc_auto_quant.advisor",
    "AdvisorEnvironment": "inc_auto_quant.advisor",
    "AdvisorError": "inc_auto_quant.advisor",
    "AdvisorIdentity": "inc_auto_quant.advice",
    "AdvisorInvocation": "inc_auto_quant.advisor",
    "AdvisorJob": "inc_auto_quant.advisor",
    "AdvisorJobConfig": "inc_auto_quant.advisor",
    "AdvisorJobResult": "inc_auto_quant.advisor",
    "AdvisorRequest": "inc_auto_quant.advisor",
    "AdvisorResult": "inc_auto_quant.advisor",
    "AgentConfig": "inc_auto_quant.advisor",
    "AgentPreflight": "inc_auto_quant.advisor",
    "AlgorithmPreset": "inc_auto_quant.candidates",
    "AnalysisAdvice": "inc_auto_quant.advice",
    "AnalysisAdviceError": "inc_auto_quant.advice",
    "AnalysisAdviceRequest": "inc_auto_quant.advice",
    "AnalysisContext": "inc_auto_quant.inspection",
    "AnalysisContribution": "inc_auto_quant.inspection",
    "AnalysisProvider": "inc_auto_quant.inspection",
    "AgentAnalysisAdvisor": "inc_auto_quant.advisor",
    "ArtifactIntegrityError": "inc_auto_quant.artifacts",
    "AttemptReference": "inc_auto_quant.sweep",
    "AutoRoundAdapter": "inc_auto_quant.backends.autoround",
    "AutoRoundCapabilityError": "inc_auto_quant.backends.autoround",
    "AutoRoundCapabilityProbe": "inc_auto_quant.capabilities",
    "AutoRoundQuantizeExecutor": "inc_auto_quant.sweep",
    "BenchmarkError": "inc_auto_quant.benchmark_evaluator",
    "EvaluationAdvisor": "inc_auto_quant.evaluation_advisor",
    "BenchmarkEvaluator": "inc_auto_quant.benchmark_evaluator",
    "CONTRACT_VERSION": "inc_auto_quant.contracts",
    "CalibrationPolicy": "inc_auto_quant.candidates",
    "CandidateBudgetError": "inc_auto_quant.candidates",
    "CandidateBuildReport": "inc_auto_quant.candidates",
    "CandidateConflictError": "inc_auto_quant.candidates",
    "CandidateError": "inc_auto_quant.candidates",
    "CandidateResult": "inc_auto_quant.sweep",
    "CapabilityDecision": "inc_auto_quant.capabilities",
    "CapabilityError": "inc_auto_quant.capabilities",
    "CapabilityProbe": "inc_auto_quant.capabilities",
    "CheckpointGcReceipt": "inc_auto_quant.gc",
    "CheckpointReport": "inc_auto_quant.inspection",
    "CliEndpointProfile": "inc_auto_quant.advisor",
    "CliQdaScorer": "inc_auto_quant.qda_cli",
    "CodexCliAgent": "inc_auto_quant.advisor",
    "CodexTrajectoryAdapter": "inc_auto_quant.advisor",
    "CopilotCliAgent": "inc_auto_quant.advisor",
    "CopilotTrajectoryAdapter": "inc_auto_quant.advisor",
    "DEFAULT_SELF_CHECK_MAX_KL": "inc_auto_quant.qda",
    "DeclaredCapabilityProbe": "inc_auto_quant.capabilities",
    "DirectEvalscopeEvaluator": "inc_auto_quant.benchmark_evaluator",
    "DirectLmEvalEvaluator": "inc_auto_quant.benchmark_evaluator",
    "OpenAIHttpAgent": "inc_auto_quant.advisor",
    "EnvironmentHandle": "inc_auto_quant.advisor",
    "EnvironmentLock": "inc_auto_quant.engine",
    "EvalscopeScriptEvaluator": "inc_auto_quant.benchmark_evaluator",
    "EvaluationAdvice": "inc_auto_quant.evaluation_advisor",
    "EvaluationAdviceError": "inc_auto_quant.evaluation_advisor",
    "EvaluationAdviceRequest": "inc_auto_quant.evaluation_advisor",
    "EvaluationNeedsReview": "inc_auto_quant.evaluation_advisor",
    "EvaluationPlan": "inc_auto_quant.vllm_recipe",
    "ExportRepairReceipt": "inc_auto_quant.export_check",
    "FailureDiagnosis": "inc_auto_quant.repair",
    "GenericAnalysisProvider": "inc_auto_quant.inspection",
    "HarborAgentAdapter": "inc_auto_quant.harbor",
    "HarborSandboxEnvironment": "inc_auto_quant.harbor",
    "HarborUnavailable": "inc_auto_quant.harbor",
    "HardwareInfo": "inc_auto_quant.engine",
    "HttpTrajectoryAdapter": "inc_auto_quant.advisor",
    "InspectionError": "inc_auto_quant.inspection",
    "InvalidationScope": "inc_auto_quant.repair",
    "IsolatedWorkspaceEnvironment": "inc_auto_quant.advisor",
    "KimiCodeCliAgent": "inc_auto_quant.advisor",
    "KimiTrajectoryAdapter": "inc_auto_quant.advisor",
    "LmEvalScriptEvaluator": "inc_auto_quant.benchmark_evaluator",
    "LocalPreflightProbe": "inc_auto_quant.engine",
    "LocalRestrictedEnvironment": "inc_auto_quant.advisor",
    "ModelInspection": "inc_auto_quant.inspection",
    "ModuleFamily": "inc_auto_quant.inspection",
    "ModuleMappingAdvice": "inc_auto_quant.advice",
    "PairedPerformanceReport": "inc_auto_quant.performance",
    "PatchApproval": "inc_auto_quant.patch",
    "PatchError": "inc_auto_quant.patch",
    "PatchExecutor": "inc_auto_quant.patch",
    "PatchProposal": "inc_auto_quant.patch",
    "PatchVerification": "inc_auto_quant.patch",
    "PendingApproval": "inc_auto_quant.engine",
    "PerformanceError": "inc_auto_quant.performance",
    "PerformanceMeasurement": "inc_auto_quant.performance",
    "PerformanceProbe": "inc_auto_quant.performance",
    "PipelineFacts": "inc_auto_quant.capabilities",
    "PreflightCheck": "inc_auto_quant.engine",
    "PreflightProbe": "inc_auto_quant.engine",
    "QdaCostReport": "inc_auto_quant.qda",
    "QdaError": "inc_auto_quant.qda",
    "QdaIdentityError": "inc_auto_quant.qda",
    "QdaPolicyError": "inc_auto_quant.qda",
    "QdaPolicyValidation": "inc_auto_quant.qda_validation",
    "QdaReference": "inc_auto_quant.qda",
    "QdaResult": "inc_auto_quant.qda",
    "QdaScorer": "inc_auto_quant.qda",
    "QdaValidationError": "inc_auto_quant.qda_validation",
    "QuantizationConstraints": "inc_auto_quant.advice",
    "QuantizationPermissions": "inc_auto_quant.advice",
    "QuantizationResult": "inc_auto_quant.backends.autoround",
    "QuantizeExecutor": "inc_auto_quant.sweep",
    "RETENTION_POLICIES": "inc_auto_quant.gc",
    "RecipeCatalog": "inc_auto_quant.recipe_catalog",
    "RecipeCatalogError": "inc_auto_quant.recipe_catalog",
    "RecipeError": "inc_auto_quant.vllm_recipe",
    "RecipeMatch": "inc_auto_quant.vllm_recipe",
    "RecipeOrigin": "inc_auto_quant.recipe_catalog",
    "RecipeTemplate": "inc_auto_quant.recipe_catalog",
    "RepairAction": "inc_auto_quant.repair",
    "RepairAdviceRequest": "inc_auto_quant.repair",
    "RepairAdvisor": "inc_auto_quant.repair",
    "RepairBudgetTracker": "inc_auto_quant.repair",
    "RepairError": "inc_auto_quant.repair",
    "RepairOutcome": "inc_auto_quant.repair",
    "RepairPlan": "inc_auto_quant.repair",
    "RollbackPlan": "inc_auto_quant.repair",
    "AgentEvaluationAdvisor": "inc_auto_quant.advisor",
    "SCHEMA_VERSION": "inc_auto_quant.contracts",
    "SchemePreset": "inc_auto_quant.candidates",
    "ScriptRunner": "inc_auto_quant.benchmark_evaluator",
    "SelectionResult": "inc_auto_quant.sweep",
    "AgentRepairAdvisor": "inc_auto_quant.advisor",
    "ShortlistDecision": "inc_auto_quant.qda",
    "ShortlistEntry": "inc_auto_quant.qda",
    "SoftwareInfo": "inc_auto_quant.engine",
    "StageRepairDirective": "inc_auto_quant.repair",
    "StructuredAdvisor": "inc_auto_quant.advisor",
    "SubprocessPerformanceProbe": "inc_auto_quant.performance",
    "SweepCandidateError": "inc_auto_quant.sweep",
    "SweepError": "inc_auto_quant.sweep",
    "SweepPlanError": "inc_auto_quant.sweep",
    "SweepResumeError": "inc_auto_quant.sweep",
    "THINKING_MODES": "inc_auto_quant.thinking",
    "TensorInfo": "inc_auto_quant.inspection",
    "TrajectoryWriter": "inc_auto_quant.advisor",
    "UnresolvedIssue": "inc_auto_quant.repair",
    "ValidationPlan": "inc_auto_quant.repair",
    "VllmRecipe": "inc_auto_quant.vllm_recipe",
    "VllmVersionPin": "inc_auto_quant.vllm_recipe",
    "WarmSandboxPool": "inc_auto_quant.harbor",
    "WorkflowApprovalError": "inc_auto_quant.engine",
    "WorkflowBlockedError": "inc_auto_quant.engine",
    "WorkflowPauseSignal": "inc_auto_quant.repair",
    "WorkflowSpecError": "inc_auto_quant.engine",
    "agent_for": "inc_auto_quant.advisor",
    "apply_analysis_advice": "inc_auto_quant.advice",
    "apply_candidate_config_changes": "inc_auto_quant.repair",
    "apply_retention_policy": "inc_auto_quant.gc",
    "apply_thinking_mode_to_eval_args": "inc_auto_quant.thinking",
    "artifact_record": "inc_auto_quant.contracts",
    "attach_performance_to_evaluation": "inc_auto_quant.performance",
    "autoround_sweep": "inc_auto_quant.sweep",
    "best_recipe_payload": "inc_auto_quant.qda_validation",
    "build_algorithm_candidates": "inc_auto_quant.candidates",
    "build_autoround_init_kwargs": "inc_auto_quant.backends.autoround",
    "build_environment_lock": "inc_auto_quant.engine",
    "build_scheme_candidates": "inc_auto_quant.candidates",
    "candidate_has_weights": "inc_auto_quant.gc",
    "candidate_id": "inc_auto_quant.contracts",
    "candidates_to_dicts": "inc_auto_quant.candidates",
    "canonical_json_bytes": "inc_auto_quant.contracts",
    "catalog_bytes": "inc_auto_quant.recipe_catalog",
    "check_quantized_export_semantics": "inc_auto_quant.export_check",
    "checkpoint_bytes": "inc_auto_quant.performance",
    "classify_failure": "inc_auto_quant.repair",
    "classify_tensor": "inc_auto_quant.inspection",
    "combine_thinking_results": "inc_auto_quant.thinking",
    "compose_candidates": "inc_auto_quant.candidates",
    "config_sha256": "inc_auto_quant.contracts",
    "decode_float_elements": "inc_auto_quant.export_check",
    "default_capability_probe": "inc_auto_quant.capabilities",
    "detect_alignment_risks": "inc_auto_quant.inspection",
    "detect_thinking_capable": "inc_auto_quant.thinking",
    "encode_serve_args_for_eval": "inc_auto_quant.vllm_recipe",
    "estimate_peak_disk_gb": "inc_auto_quant.engine",
    "execute_prune": "inc_auto_quant.prune",
    "execute_repair": "inc_auto_quant.repair",
    "execution_id": "inc_auto_quant.contracts",
    "extract_json_object": "inc_auto_quant.advisor",
    "freeze_recipe": "inc_auto_quant.vllm_recipe",
    "from_inc_autoround_config": "inc_auto_quant.backends.autoround",
    "gc_candidate_weights": "inc_auto_quant.gc",
    "heuristic_repair_plan": "inc_auto_quant.repair",
    "inspect_model_details": "inc_auto_quant.inspection",
    "is_lower_better_metric": "inc_auto_quant.sweep",
    "layer_config_from_local": "inc_auto_quant.backends.autoround",
    "load_advisor_profile": "inc_auto_quant.advisor",
    "load_endpoint_profile": "inc_auto_quant.advisor",
    "load_patch_proposal": "inc_auto_quant.patch",
    "match_recipe": "inc_auto_quant.vllm_recipe",
    "measure_pair": "inc_auto_quant.performance",
    "measure_performance": "inc_auto_quant.performance",
    "new_invocation_id": "inc_auto_quant.advisor",
    "patch_action_sha256": "inc_auto_quant.patch",
    "plan_id": "inc_auto_quant.contracts",
    "pythonpath_overlay": "inc_auto_quant.patch",
    "read_safetensors_header": "inc_auto_quant.inspection",
    "redact_env": "inc_auto_quant.advisor",
    "repair_exported_checkpoint": "inc_auto_quant.export_check",
    "resolve_export_dir": "inc_auto_quant.backends.autoround",
    "resolve_recipe": "inc_auto_quant.vllm_recipe",
    "resolve_thinking_modes": "inc_auto_quant.thinking",
    "select_shortlist": "inc_auto_quant.qda",
    "serve_args_to_argv": "inc_auto_quant.vllm_recipe",
    "sha256_bytes": "inc_auto_quant.contracts",
    "skills_sha256": "inc_auto_quant.advisor",
    "source_identity": "inc_auto_quant.inspection",
    "spot_check_scale_tensors": "inc_auto_quant.export_check",
    "to_inc_autoround_config": "inc_auto_quant.backends.autoround",
    "total_reclaimed_bytes": "inc_auto_quant.gc",
    "unavailable_qda_result": "inc_auto_quant.qda",
    "validate_analysis_advice": "inc_auto_quant.advice",
    "validate_evaluation_advice": "inc_auto_quant.evaluation_advisor",
    "validate_qda_reference": "inc_auto_quant.qda",
    "validate_qda_result": "inc_auto_quant.qda",
    "validate_qda_validation": "inc_auto_quant.qda_validation",
    "validate_repair_plan": "inc_auto_quant.repair",
    "validation_for": "inc_auto_quant.qda_validation",
}


# Names renamed in 0.2: old name -> (defining submodule, new name).
_RENAMED: dict[str, tuple[str, str]] = {
    "QuantWorkflowEngine": ("inc_auto_quant.engine", "AutoQuantWorkflow"),
    "QuantRunSpec": ("inc_auto_quant.engine", "AutoQuantConfig"),
    "AutoRoundCandidate": ("inc_auto_quant.candidates", "Candidate"),
    "plan_autoround_sweep": ("inc_auto_quant.sweep", "plan_sweep"),
    "SchemePolicy": ("inc_auto_quant.candidates", "SchemePreset"),
    "AlgorithmPolicy": ("inc_auto_quant.candidates", "AlgorithmPreset"),
    "BUILTIN_SCHEME_POLICIES": ("inc_auto_quant.candidates", "BUILTIN_SCHEME_PRESETS"),
    "BUILTIN_ALGORITHM_POLICIES": ("inc_auto_quant.candidates", "BUILTIN_ALGORITHM_PRESETS"),
    "DEFAULT_SCHEME_POLICIES": ("inc_auto_quant.candidates", "DEFAULT_SCHEME_PRESETS"),
    "DEFAULT_ALGORITHM_POLICIES": ("inc_auto_quant.candidates", "DEFAULT_ALGORITHM_PRESETS"),
    "BenchmarkEvaluationAdvisor": ("inc_auto_quant.evaluation_advisor", "EvaluationAdvisor"),
    "ArchitectureAdvisor": ("inc_auto_quant.advisor", "AgentAnalysisAdvisor"),
    "RuntimeEvalAdvisor": ("inc_auto_quant.advisor", "AgentEvaluationAdvisor"),
    "SelfHealAdvisor": ("inc_auto_quant.advisor", "AgentRepairAdvisor"),
    "DirectOpenAIAdvisor": ("inc_auto_quant.advisor", "OpenAIHttpAgent"),
    "CodexCliAdapter": ("inc_auto_quant.advisor", "CodexCliAgent"),
    "CopilotCliAdapter": ("inc_auto_quant.advisor", "CopilotCliAgent"),
    "KimiCodeCliAdapter": ("inc_auto_quant.advisor", "KimiCodeCliAgent"),
    "adapter_for": ("inc_auto_quant.advisor", "agent_for"),
}


def __getattr__(name: str) -> _Any:
    if name in _RENAMED:
        module, new = _RENAMED[name]
        message = f"inc_auto_quant.{name} is deprecated; use {module}.{new}"
    elif name in _SUBMODULE_EXPORTS:
        module, new = _SUBMODULE_EXPORTS[name], name
        message = f"importing {name!r} from inc_auto_quant is deprecated; import it from {module}"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    _warnings.warn(message, DeprecationWarning, stacklevel=2)
    return getattr(_importlib.import_module(module), new)


def __dir__() -> list[str]:
    return sorted({*globals(), *_SUBMODULE_EXPORTS, *_RENAMED})
