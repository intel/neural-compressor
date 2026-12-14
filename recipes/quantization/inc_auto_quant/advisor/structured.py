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
"""Unified dual-transport StructuredAdvisor and 3-role quant advisors.

Supports both ``OpenAIHttpAgent`` (HTTP JSON Schema) and CLI agent adapters
(``CodexCliAgent``, ``CopilotCliAgent``, ``KimiCodeCliAgent``) with:
- Robust JSON extraction from raw text, Markdown fences, and CLI JSONL streams;
- Bounded self-correction retry when schema/domain validation fails;
- Automatic fallback to a secondary backend on transport unavailability;
- Deterministic ``AdvisorInvocation`` evidence records matching
  ``schema/advisor_invocation.schema.json``.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Generic, Mapping, Sequence, TypeVar

from inc_auto_quant._compat import renamed_attributes
from inc_auto_quant.advice import (
    AnalysisAdviceRequest,
    validate_analysis_advice,
)
from inc_auto_quant.artifacts import ArtifactStore
from inc_auto_quant.benchmark_evaluator import BenchmarkEvalConfig
from inc_auto_quant.evaluation_advisor import (
    EvaluationAdvice,
    EvaluationAdviceError,
    EvaluationAdviceRequest,
    EvaluationNeedsReview,
    validate_evaluation_advice,
)
from inc_auto_quant.repair import (
    FailureDiagnosis,
    InvalidationScope,
    RepairAction,
    RepairAdviceRequest,
    RepairError,
    RepairPlan,
    RollbackPlan,
    ValidationPlan,
    validate_repair_plan,
)

from .base import (
    AdvisorAgent,
    AdvisorError,
    AdvisorInvocation,
    AdvisorRequest,
    AdvisorResult,
    AgentConfig,
    new_invocation_id,
)
from .cli import agent_for
from .endpoint import CliEndpointProfile
from .environment import IsolatedWorkspaceEnvironment, LocalRestrictedEnvironment

T = TypeVar("T")

_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schema"
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _load_schema(filename: str) -> dict[str, Any]:
    path = _SCHEMA_DIR / filename
    if not path.is_file():
        return {"type": "object"}
    return json.loads(path.read_text(encoding="utf-8"))


def _unwrap_cli_stream(raw: str) -> list[str]:
    """Extract candidate assistant message texts from Codex/Copilot/Kimi JSONL."""
    candidates: list[str] = []
    kimi_parts: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            event = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "item.completed":
            item = event.get("item") or {}
            if isinstance(item, dict) and item.get("type") == "agent_message" and item.get("text"):
                candidates.append(str(item["text"]))
        elif kind == "assistant.message":
            data = event.get("data") or {}
            if isinstance(data, dict) and data.get("content"):
                candidates.append(str(data["content"]))
        elif kind == "context.append_loop_event":
            inner = event.get("event") or {}
            if isinstance(inner, dict) and inner.get("type") == "content.part":
                part = inner.get("part") or {}
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                    kimi_parts.append(str(part["text"]))
        elif isinstance(event.get("result"), str):
            candidates.append(event["result"])
        elif isinstance(event.get("output"), str):
            candidates.append(event["output"])
    if kimi_parts:
        candidates.append("".join(kimi_parts))
    return candidates


def _scan_balanced_json_objects(text: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    start = -1
    depth = 0
    in_str = False
    escape = False
    for idx, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                snippet = text[start : idx + 1]
                try:
                    parsed = json.loads(snippet)
                    if isinstance(parsed, dict):
                        found.append(parsed)
                except ValueError:
                    pass
                start = -1
    return found


def extract_json_object(raw_output: str | None) -> dict[str, Any]:
    """Extract a JSON object from direct JSON, Markdown fences, or CLI JSONL."""
    if not raw_output or not raw_output.strip():
        raise AdvisorError("advisor output is empty")
    text = raw_output.strip()

    # 1. Direct JSON object (avoid mistaking a single JSONL stream event unless it is not a CLI event)
    if "\n" not in text:
        try:
            direct = json.loads(text)
            if isinstance(direct, dict) and direct.get("type") not in {
                "thread.started",
                "item.completed",
                "turn.completed",
                "session.tools_updated",
                "user.message",
                "assistant.message",
                "result",
                "metadata",
                "profile.bind",
                "context.append_message",
                "context.append_loop_event",
            }:
                return direct
        except ValueError:
            pass
    else:
        try:
            direct = json.loads(text)
            if isinstance(direct, dict):
                return direct
        except ValueError:
            pass

    # 2. Unwrap CLI JSONL streams (prefer last assistant message)
    stream_texts = _unwrap_cli_stream(text)
    search_pool = list(reversed(stream_texts)) + [text]

    for candidate_text in search_pool:
        stripped = candidate_text.strip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
        for match in reversed(list(_FENCE_RE.finditer(stripped))):
            try:
                parsed = json.loads(match.group(1))
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
        balanced = _scan_balanced_json_objects(stripped)
        if balanced:
            return balanced[-1]

    raise AdvisorError("failed to extract a valid JSON object from advisor output")


class StructuredAdvisor(Generic[T]):
    """Transport-agnostic structured advisor with validation, retry, and fallback."""

    def __init__(
        self,
        agent: AdvisorAgent,
        *,
        agent_config: AgentConfig,
        fallback_agent: AdvisorAgent | None = None,
        fallback_config: AgentConfig | None = None,
        workspace_root: str | Path | None = None,
        artifact_store: ArtifactStore | None = None,
        environment_profile: str | None = None,
        skills_dir: str | Path | None = None,
        max_retries: int = 1,
        timeout_s: int = 900,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.agent = agent
        self.agent_config = agent_config
        self.fallback_agent = fallback_agent
        self.fallback_config = fallback_config
        self.workspace_root = Path(workspace_root) if workspace_root is not None else None
        self.artifact_store = artifact_store
        if environment_profile is None:
            environment_profile = "local_restricted" if agent_config.backend == "openai_http" else "isolated_workspace"
        self.environment_profile = environment_profile
        self.skills_dir = Path(skills_dir) if skills_dir is not None else None
        self.max_retries = max(0, int(max_retries))
        self.timeout_s = timeout_s
        self.clock = clock
        self.invocations: list[AdvisorInvocation] = []

    def advisor_identity(self, *, config: AgentConfig | None = None, version: str = "1.0") -> dict[str, Any]:
        cfg = config or self.agent_config
        return cfg.identity(version=version)

    def _make_environment(self, root: Path, invocation_id: str, *, profile: str):
        if profile == "local_restricted":
            return LocalRestrictedEnvironment(root, invocation_id)
        return IsolatedWorkspaceEnvironment(root, invocation_id)

    def _record_invocation(self, invocation: AdvisorInvocation, run_root: Path) -> None:
        self.invocations.append(invocation)
        inv_dir = run_root / invocation.invocation_id
        inv_dir.mkdir(parents=True, exist_ok=True)
        (inv_dir / "invocation.json").write_text(
            json.dumps(invocation.to_dict(), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        if self.artifact_store is not None:
            self.artifact_store.put_json(
                f"invocations/{invocation.invocation_id}.json",
                invocation.to_dict(),
                inputs={"invocation_id": invocation.invocation_id, "request_sha256": invocation.request_sha256},
            )

    def invoke(
        self,
        *,
        role: str,
        prompt: str,
        validator: Callable[[dict[str, Any], AgentConfig], T],
        output_schema: Mapping[str, Any] | None = None,
        domain_request_sha256: str | None = None,
        evidence_paths: Sequence[str] = (),
        plan_id: str = "0" * 64,
        execution_id: str = "0" * 64,
        approval_Status_fn: Callable[[T], str] | None = None,
    ) -> tuple[T, AdvisorInvocation]:
        temp_ctx = None
        if self.workspace_root is not None:
            run_root = self.workspace_root
            run_root.mkdir(parents=True, exist_ok=True)
        elif self.artifact_store is not None:
            run_root = Path(self.artifact_store.root) / "advisor_runs"
            run_root.mkdir(parents=True, exist_ok=True)
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="inc-structured-advisor-")
            run_root = Path(temp_ctx.name)

        try:
            transports: list[tuple[AdvisorAgent, AgentConfig, str]] = [
                (self.agent, self.agent_config, self.environment_profile)
            ]
            if self.fallback_agent is not None and self.fallback_config is not None:
                fb_profile = (
                    "local_restricted" if self.fallback_config.backend == "openai_http" else "isolated_workspace"
                )
                transports.append((self.fallback_agent, self.fallback_config, fb_profile))

            last_error = "advisor did not produce a valid response"
            global_attempt = 0

            for active_agent, active_config, active_profile in transports:
                preflight = active_agent.preflight()
                if not preflight.available:
                    global_attempt += 1
                    inv_id = new_invocation_id()
                    base_req = AdvisorRequest.create(
                        role=role,
                        prompt=prompt,
                        model=active_config.model,
                        evidence_paths=tuple(evidence_paths),
                        skills_dir=self.skills_dir,
                        timeout_s=self.timeout_s,
                        output_schema=output_schema,
                    )
                    inv = AdvisorInvocation(
                        invocation_id=inv_id,
                        role=role,
                        request_sha256=domain_request_sha256 or base_req.request_sha256,
                        response_sha256=None,
                        plan_id=plan_id,
                        execution_id=execution_id,
                        attempt=global_attempt,
                        agent=active_config.identity(version=preflight.version or "unknown"),
                        environment_profile=active_profile,
                        status="unavailable",
                        trajectory_sha256=None,
                        validation={
                            "schema": "not_run",
                            "evidence": "not_run",
                            "policy": "not_run",
                            "approval": "not_required",
                        },
                        cost={"elapsed_s": 0.0, "prompt_tokens": None, "completion_tokens": None, "cost_usd": None},
                        error=preflight.detail,
                    )
                    self._record_invocation(inv, run_root)
                    last_error = f"advisor backend {active_config.backend} unavailable: {preflight.detail}"
                    continue

                current_prompt = prompt
                transport_unavailable = False
                for retry_idx in range(self.max_retries + 1):
                    global_attempt += 1
                    inv_id = new_invocation_id()
                    req = AdvisorRequest.create(
                        role=role,
                        prompt=current_prompt,
                        model=active_config.model,
                        evidence_paths=tuple(evidence_paths),
                        skills_dir=self.skills_dir,
                        timeout_s=self.timeout_s,
                        output_schema=output_schema,
                    )
                    env = self._make_environment(run_root, inv_id, profile=active_profile)
                    started = self.clock()
                    try:
                        res: AdvisorResult = active_agent.run(req, environment=env)
                    finally:
                        close_fn = getattr(env, "close", None)
                        if callable(close_fn):
                            close_fn()
                    elapsed = max(0.0, self.clock() - started)
                    usage = res.usage or {}
                    cost = {
                        "elapsed_s": round(elapsed, 6),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "cost_usd": None,
                    }
                    agent_id = active_config.identity(version=preflight.version or "1.0")

                    if res.status != "succeeded":
                        inv = AdvisorInvocation(
                            invocation_id=inv_id,
                            role=role,
                            request_sha256=domain_request_sha256 or req.request_sha256,
                            response_sha256=res.response_sha256,
                            plan_id=plan_id,
                            execution_id=execution_id,
                            attempt=global_attempt,
                            agent=agent_id,
                            environment_profile=active_profile,
                            status="unavailable",
                            trajectory_sha256=res.trajectory_sha256,
                            validation={
                                "schema": "not_run",
                                "evidence": "not_run",
                                "policy": "not_run",
                                "approval": "not_required",
                            },
                            cost=cost,
                            error=res.error or f"advisor returned status={res.status}",
                        )
                        self._record_invocation(inv, run_root)
                        last_error = inv.error or "advisor execution failed"
                        transport_unavailable = True
                        break

                    schema_state = "failed"
                    policy_state = "not_run"
                    try:
                        raw_dict = extract_json_object(res.output)
                        schema_state = "passed"
                        validated_value = validator(raw_dict, active_config)
                        policy_state = "passed"
                    except Exception as exc:
                        err_text = f"{type(exc).__name__}: {exc}"
                        if schema_state == "passed":
                            policy_state = "failed"
                        inv = AdvisorInvocation(
                            invocation_id=inv_id,
                            role=role,
                            request_sha256=domain_request_sha256 or req.request_sha256,
                            response_sha256=res.response_sha256,
                            plan_id=plan_id,
                            execution_id=execution_id,
                            attempt=global_attempt,
                            agent=agent_id,
                            environment_profile=active_profile,
                            status="rejected",
                            trajectory_sha256=res.trajectory_sha256,
                            validation={
                                "schema": schema_state,
                                "evidence": policy_state,
                                "policy": policy_state,
                                "approval": "not_required",
                            },
                            cost=cost,
                            error=err_text,
                        )
                        self._record_invocation(inv, run_root)
                        last_error = err_text
                        if retry_idx < self.max_retries:
                            snippet = (res.output or "")[-1500:]
                            current_prompt = (
                                f"{prompt}\n\n"
                                "### Validation Error on Previous Output (Self-Correction Required)\n"
                                f"Your previous output failed validation with:\n`{err_text}`\n"
                                f"Previous snippet:\n```text\n{snippet}\n```\n"
                                "Return ONLY a single corrected JSON object strictly conforming to the schema and rules."
                            )
                            continue
                        break

                    approval_state = approval_Status_fn(validated_value) if approval_Status_fn else "not_required"
                    inv = AdvisorInvocation(
                        invocation_id=inv_id,
                        role=role,
                        request_sha256=domain_request_sha256 or req.request_sha256,
                        response_sha256=res.response_sha256,
                        plan_id=plan_id,
                        execution_id=execution_id,
                        attempt=global_attempt,
                        agent=agent_id,
                        environment_profile=active_profile,
                        status="validated",
                        trajectory_sha256=res.trajectory_sha256,
                        validation={
                            "schema": "passed",
                            "evidence": "passed",
                            "policy": "passed",
                            "approval": approval_state,
                        },
                        cost=cost,
                        error=None,
                    )
                    self._record_invocation(inv, run_root)
                    return validated_value, inv

                if not transport_unavailable:
                    # Schema/policy rejection exhausted retries on a working transport; do not waste fallback calls.
                    break

            raise AdvisorError(last_error)
        finally:
            if temp_ctx is not None:
                temp_ctx.cleanup()


class AgentAnalysisAdvisor:
    """``AnalysisAdvisor`` backed by an agent: maps unknown module families, scheme presets
    and alignment risks; output is validated against ``analysis_advice.schema.json``."""

    def __init__(self, structured: StructuredAdvisor[dict[str, Any]]):
        self.structured = structured
        self._schema = _load_schema("analysis_advice.schema.json")

    def propose(self, request: AnalysisAdviceRequest) -> dict[str, Any]:
        return self.advise(request)

    def advise(
        self,
        request: AnalysisAdviceRequest,
        *,
        tensor_names: Sequence[str] | None = None,
        inspection_details: Mapping[str, Any] | None = None,
        plan_id: str = "0" * 64,
        execution_id: str = "0" * 64,
    ) -> dict[str, Any]:
        identity = self.structured.advisor_identity()
        prompt_payload = {
            "request": request.to_dict(include_sha=True),
            "inspection_details": dict(inspection_details) if inspection_details else None,
            "sample_tensor_names": list(tensor_names[:120]) if tensor_names else None,
            "required_envelope": {
                "schema_version": 1,
                "request_sha256": request.request_sha256,
                "advisor": identity,
            },
        }
        prompt = (
            "Analyze the inspected model structure and resolve unclassified module families or "
            "alignment risks for AutoRound quantization.\n"
            "Rules:\n"
            "1. Only resolve unknowns actually present in `request.inspection.unknowns`.\n"
            "2. Every `module_mappings[].pattern` must match real model tensor names.\n"
            "3. Map families into standard families (`attention`, `routed_experts`, `shared_expert`, "
            "`dense_mlp`, `router`, `embedding`, `lm_head`, `vision`, `mtp`, `ple`, `norms`) where applicable.\n"
            "4. For small projections with alignment risk (`min_dim < 128` under MXFP8/MXFP4), include "
            '`scheme_policies` entries with `{"action": "ignore", "pattern": ..., "rationale": ...}`.\n'
            "5. Return ONLY valid JSON matching `analysis_advice.schema.json`.\n\n"
            f"Context JSON:\n```json\n{json.dumps(prompt_payload, indent=2, sort_keys=True)}\n```"
        )

        def _validate(raw: dict[str, Any], active_cfg: AgentConfig) -> dict[str, Any]:
            enriched = dict(raw)
            enriched.setdefault("schema_version", 1)
            enriched.setdefault("request_sha256", request.request_sha256)
            enriched.setdefault("advisor", active_cfg.identity(version="1.0"))
            enriched.setdefault("module_mappings", [])
            enriched.setdefault("scheme_policies", [])
            enriched.setdefault("resolved_unknowns", [])
            enriched.setdefault("warnings", [])
            enriched.setdefault("unknowns", [])
            enriched.setdefault("evidence_refs", ["safetensors_headers"])
            enriched.setdefault("requires_review", False)
            return validate_analysis_advice(request, enriched, tensor_names=tensor_names)

        value, _ = self.structured.invoke(
            role="analysis",
            prompt=prompt,
            output_schema=self._schema,
            validator=_validate,
            domain_request_sha256=request.request_sha256,
            evidence_paths=request.evidence_paths,
            plan_id=plan_id,
            execution_id=execution_id,
            approval_Status_fn=lambda data: "required" if data.get("requires_review") else "not_required",
        )
        return value


class AgentEvaluationAdvisor:
    """``EvaluationAdvisor`` backed by an agent: proposes vLLM serving and runtime arguments
    without changing the benchmark protocol."""

    def __init__(self, structured: StructuredAdvisor[EvaluationAdvice | EvaluationNeedsReview]):
        self.structured = structured
        self._schema = _load_schema("evaluation_advice.schema.json")

    def propose(
        self,
        request: EvaluationAdviceRequest,
        *,
        plan_id: str = "0" * 64,
        execution_id: str = "0" * 64,
    ) -> EvaluationAdvice | EvaluationNeedsReview:
        identity = self.structured.advisor_identity()
        prompt_payload = {
            "request": request.to_dict(include_sha=True),
            "required_envelope": {
                "schema_version": 1,
                "request_sha256": request.request_sha256,
                "advisor": identity,
            },
        }
        prompt = (
            "Recommend safe vLLM serving and benchmark runtime settings for this model and hardware.\n"
            "Hard red lines:\n"
            "- NEVER change `driver`, `tasks`, `num_runs`, `temperature`, `top_p`, `max_tokens`, or `generation_config`.\n"
            "- You MAY set `serve_args` (`tensor_parallel_size`, `max_model_len`, `gpu_memory_utilization`, "
            "`enforce_eager`, `hf_overrides`, `trust_remote_code`), `eval_args`, `max_model_len`, "
            "`gpu_memory_utilization`, or `batch_size`.\n"
            "- If the model cannot be served safely without human intervention, return the `needs_review` variant "
            "with `reason` and `unresolved`.\n"
            "Return ONLY valid JSON.\n\n"
            f"Context JSON:\n```json\n{json.dumps(prompt_payload, indent=2, sort_keys=True)}\n```"
        )

        def _validate(raw: dict[str, Any], active_cfg: AgentConfig) -> EvaluationAdvice | EvaluationNeedsReview:
            req_sha = str(raw.get("request_sha256") or request.request_sha256)
            adv_id = (
                dict(raw["advisor"]) if isinstance(raw.get("advisor"), dict) else active_cfg.identity(version="1.0")
            )
            if "unresolved" in raw and "reason" in raw and "serve_args" not in raw:
                review = EvaluationNeedsReview(
                    request_sha256=req_sha,
                    reason=str(raw["reason"]),
                    unresolved=tuple(str(x) for x in raw.get("unresolved") or ()),
                    advisor=adv_id,
                    evidence_refs=tuple(str(x) for x in raw.get("evidence_refs") or ()),
                    schema_version=int(raw.get("schema_version", 1)),
                )
                validate_evaluation_advice(request, review)
                return review

            cfg_dict = dict(raw["config"]) if isinstance(raw.get("config"), dict) else request.config.to_dict()
            merged_cfg = BenchmarkEvalConfig(
                driver=cfg_dict.get("driver", request.config.driver),
                tasks=tuple(cfg_dict.get("tasks", request.config.tasks)),
                backend=cfg_dict.get("backend", request.config.backend),
                runtime=cfg_dict.get("runtime", request.config.runtime),
                batch_size=str(cfg_dict.get("batch_size", request.config.batch_size)),
                num_runs=int(cfg_dict.get("num_runs", request.config.num_runs)),
                temperature=float(cfg_dict.get("temperature", request.config.temperature)),
                top_p=cfg_dict.get("top_p", request.config.top_p),
                max_tokens=cfg_dict.get("max_tokens", request.config.max_tokens),
                max_model_len=cfg_dict.get("max_model_len", request.config.max_model_len),
                gpu_memory_utilization=cfg_dict.get("gpu_memory_utilization", request.config.gpu_memory_utilization),
                generation_config=dict(cfg_dict.get("generation_config", request.config.generation_config)),
                model_family=cfg_dict.get("model_family", request.config.model_family),
            )
            if bool(raw.get("requires_review", False)):
                review = EvaluationNeedsReview(
                    request_sha256=req_sha,
                    reason=str(raw.get("reason") or (raw.get("warnings") or ["advisor requested review"])[0]),
                    unresolved=tuple(str(x) for x in raw.get("unsupported_args") or ("requires_review",)),
                    advisor=adv_id,
                    evidence_refs=tuple(str(x) for x in raw.get("evidence_refs") or ()),
                    schema_version=int(raw.get("schema_version", 1)),
                )
                validate_evaluation_advice(request, review)
                return review

            advice = EvaluationAdvice(
                request_sha256=req_sha,
                config=merged_cfg,
                serve_args=dict(raw.get("serve_args") or {}),
                eval_args=dict(raw.get("eval_args") or {}),
                warnings=tuple(str(x) for x in raw.get("warnings") or ()),
                unsupported_args=tuple(str(x) for x in raw.get("unsupported_args") or ()),
                requires_review=False,
                advisor=adv_id,
                evidence_refs=tuple(str(x) for x in raw.get("evidence_refs") or ()),
                schema_version=int(raw.get("schema_version", 1)),
            )
            validate_evaluation_advice(request, advice)
            return advice

        value, _ = self.structured.invoke(
            role="evaluation",
            prompt=prompt,
            output_schema=self._schema,
            validator=_validate,
            domain_request_sha256=request.request_sha256,
            evidence_paths=request.evidence_paths,
            plan_id=plan_id,
            execution_id=execution_id,
            approval_Status_fn=lambda item: "required" if isinstance(item, EvaluationNeedsReview) else "not_required",
        )
        return value


class AgentRepairAdvisor:
    """``RepairAdvisor`` backed by an agent: picks one bounded repair action (serving
    arguments, candidate config, or a reviewed patch) for a classified failure."""

    def __init__(self, structured: StructuredAdvisor[RepairPlan]):
        self.structured = structured
        self._schema = _load_schema("repair_plan.schema.json")

    def propose(self, request: RepairAdviceRequest) -> RepairPlan:
        prompt_payload = {
            "request": request.to_dict(include_sha=True),
            "routing_guide": {
                "adjust_evaluation_resources": {
                    "when": "OOM or batch contention during evaluation",
                    "changes_keys": ["gpu_memory_utilization", "batch_size", "max_num_seqs", "max_num_batched_tokens"],
                    "invalidation_scope": {"execution_id_changed": True, "rerun": ["baseline", "candidate_eval"]},
                },
                "adjust_serving_compat": {
                    "when": "vLLM startup, CUDA graph/torch.compile hang, TP mismatch, or KV cache max_model_len crash",
                    "changes_keys": [
                        "enforce_eager",
                        "tp_size",
                        "gpu_memory_utilization",
                        "max_model_len",
                        "hf_overrides",
                    ],
                },
                "adjust_candidate_config": {
                    "when": "Quantization OOM OR vLLM kernel crash caused by quantizing an incompatible/unaligned layer (e.g., N < 128 in MXFP8/MXFP4)",
                    "changes_keys": [
                        "add_ignore_layers",
                        "batch_size",
                        "seqlen",
                        "nsamples",
                        "model_free",
                        "iters",
                    ],
                    "invalidation_scope": {"execution_id_changed": False, "rerun": ["quantize", "candidate_eval"]},
                },
                "apply_reviewed_patch": {
                    "when": "Framework/loader bug requiring a minimal isolated git patch; requires approval when gated",
                    "evidence_keys": ["repo", "base_revision", "diff", "files", "test_commands"],
                },
            },
        }
        prompt = (
            "Diagnose the quantization/QDA/evaluation failure and propose ONE bounded RepairPlan.\n"
            "Hard red lines:\n"
            "1. NEVER modify benchmark tasks, metrics, fewshot, num_runs, temperature, top_p, max_tokens, or gate.\n"
            "2. NEVER repeat dead-end actions listed in `request.previous_actions`.\n"
            "3. Never change the candidate's target `scheme` or remove the run's `ignore_layers`.\n"
            "4. Return ONLY valid JSON matching `repair_plan.schema.json`.\n\n"
            f"Context JSON:\n```json\n{json.dumps(prompt_payload, indent=2, sort_keys=True)}\n```"
        )

        def _validate(raw: dict[str, Any], _active_cfg: AgentConfig) -> RepairPlan:
            req_sha = str(raw.get("request_sha256") or request.request_sha256)
            diag_raw = raw.get("diagnosis")
            if isinstance(diag_raw, dict):
                diagnosis = FailureDiagnosis(
                    signature=str(diag_raw.get("signature") or request.failure.signature),
                    category=str(diag_raw.get("category") or request.failure.category),
                    phase=str(diag_raw.get("phase") or request.failure.phase),
                    candidate_id=diag_raw.get("candidate_id", request.failure.candidate_id),
                    evidence=dict(diag_raw.get("evidence") or request.failure.evidence),
                    log_sha256=str(diag_raw.get("log_sha256") or request.failure.log_sha256),
                    retry_scope=str(diag_raw.get("retry_scope") or request.failure.retry_scope),
                )
            else:
                diagnosis = request.failure

            act_raw = raw.get("action")
            if not isinstance(act_raw, dict) or "kind" not in act_raw or "reason" not in act_raw:
                raise RepairError("repair plan requires an action object with kind and reason")
            action = RepairAction(
                kind=str(act_raw["kind"]),
                reason=str(act_raw["reason"]),
                evidence=dict(act_raw.get("evidence") or {}),
                action_sha256=str(act_raw.get("action_sha256") or ""),
            )

            val_raw = raw.get("expected_validation")
            if isinstance(val_raw, dict) and val_raw.get("checks"):
                validation = ValidationPlan(
                    checks=tuple(str(x) for x in val_raw["checks"]),
                    expected=dict(val_raw.get("expected") or {}),
                )
            else:
                validation = ValidationPlan(checks=("phase_retry_smoke",))

            scope_raw = raw.get("invalidation_scope")
            if isinstance(scope_raw, dict):
                scope = InvalidationScope(
                    execution_id_changed=bool(scope_raw.get("execution_id_changed", False)),
                    rerun=tuple(str(x) for x in scope_raw.get("rerun") or ()),
                )
            else:
                scope = InvalidationScope(False, ("candidate_eval",))

            rb_raw = raw.get("rollback")
            rollback = (
                RollbackPlan(tuple(str(x) for x in rb_raw.get("notes") or ())) if isinstance(rb_raw, dict) else None
            )
            requires_approval = bool(raw.get("requires_approval", action.kind == "apply_reviewed_patch"))
            plan = RepairPlan(
                request_sha256=req_sha,
                diagnosis=diagnosis,
                action=action,
                expected_validation=validation,
                invalidation_scope=scope,
                rollback=rollback,
                requires_approval=requires_approval,
                unresolved=tuple(str(x) for x in raw.get("unresolved") or ()),
                schema_version=int(raw.get("schema_version", 1)),
            )
            validate_repair_plan(request, plan)
            return plan

        value, _ = self.structured.invoke(
            role="repair",
            prompt=prompt,
            output_schema=self._schema,
            validator=_validate,
            domain_request_sha256=request.request_sha256,
            evidence_paths=request.evidence_paths,
            plan_id=request.plan_id,
            execution_id=request.execution_id,
            approval_Status_fn=lambda p: "required" if p.requires_approval else "not_required",
        )
        return value


@dataclass(frozen=True)
class AdvisorProfile:
    """Declarative dual-transport configuration for the 3 inner advisor roles."""

    backend: str = "openai_http"
    model: str = "gpt-4o"
    executable: str | None = None
    base_url: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    wire_api: str = "completions"
    provider_type: str = "openai"
    roles: tuple[str, ...] = ("analysis", "evaluation", "repair")
    fallback_backend: str | None = None
    fallback_executable: str | None = None
    fallback_model: str | None = None
    skills_dir: str | None = None
    max_retries: int = 1
    timeout_s: int = 300
    force_analysis: bool = False
    force_evaluation: bool = False
    extra_env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from .base import redact_env

        return {
            "backend": self.backend,
            "model": self.model,
            "executable": self.executable,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "wire_api": self.wire_api,
            "provider_type": self.provider_type,
            "roles": list(self.roles),
            "fallback_backend": self.fallback_backend,
            "fallback_executable": self.fallback_executable,
            "fallback_model": self.fallback_model,
            "skills_dir": self.skills_dir,
            "max_retries": self.max_retries,
            "timeout_s": self.timeout_s,
            "force_analysis": self.force_analysis,
            "force_evaluation": self.force_evaluation,
            "extra_env": redact_env(self.extra_env),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdvisorProfile":
        if "api_key" in data:
            raise AdvisorError("api_key must not be stored in AdvisorProfile; use api_key_env")
        return cls(
            backend=str(data.get("backend", "openai_http")),
            model=str(data.get("model", "gpt-4o")),
            executable=data.get("executable"),
            base_url=data.get("base_url"),
            api_key_env=data.get("api_key_env", "OPENAI_API_KEY"),
            wire_api=str(data.get("wire_api", "completions")),
            provider_type=str(data.get("provider_type", "openai")),
            roles=tuple(data.get("roles", ("analysis", "evaluation", "repair"))),
            fallback_backend=data.get("fallback_backend"),
            fallback_executable=data.get("fallback_executable"),
            fallback_model=data.get("fallback_model"),
            skills_dir=data.get("skills_dir"),
            max_retries=int(data.get("max_retries", 1)),
            timeout_s=int(data.get("timeout_s", 300)),
            force_analysis=bool(data.get("force_analysis", False)),
            force_evaluation=bool(data.get("force_evaluation", False)),
            extra_env=dict(data.get("extra_env") or {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> "AdvisorProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def _build_pair(self, backend: str, executable: str | None, model: str) -> tuple[AdvisorAgent, AgentConfig]:
        default_exec = {
            "openai_http": self.base_url or "openai_http",
            "codex": "codex",
            "copilot_cli": "copilot",
            "kimi_code": "kimi",
        }.get(backend, backend)
        cfg = AgentConfig(
            backend=backend,
            executable=executable or default_exec,
            model=model,
            env=dict(self.extra_env),
        )
        endpoint = None
        if self.base_url or backend == "openai_http":
            endpoint = CliEndpointProfile(
                backend=backend,
                base_url=self.base_url or "https://api.openai.com/v1",
                model=model,
                api_key_env=self.api_key_env,
                wire_api=self.wire_api,
                provider_type=self.provider_type,
                extra_env=dict(self.extra_env),
            )
        return agent_for(cfg, endpoint), cfg

    def build_advisors(
        self,
        *,
        workspace_root: str | Path | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> dict[str, Any]:
        primary_agent, primary_cfg = self._build_pair(self.backend, self.executable, self.model)
        fb_agent, fb_cfg = (None, None)
        if self.fallback_backend:
            fb_agent, fb_cfg = self._build_pair(
                self.fallback_backend,
                self.fallback_executable,
                self.fallback_model or self.model,
            )

        def _make_structured() -> StructuredAdvisor[Any]:
            return StructuredAdvisor(
                primary_agent,
                agent_config=primary_cfg,
                fallback_agent=fb_agent,
                fallback_config=fb_cfg,
                workspace_root=workspace_root,
                artifact_store=artifact_store,
                skills_dir=self.skills_dir,
                max_retries=self.max_retries,
                timeout_s=self.timeout_s,
            )

        built: dict[str, Any] = {}
        if "analysis" in self.roles:
            built["analysis"] = AgentAnalysisAdvisor(_make_structured())
        if "evaluation" in self.roles:
            built["evaluation"] = AgentEvaluationAdvisor(_make_structured())
        if "repair" in self.roles:
            built["repair"] = AgentRepairAdvisor(_make_structured())
        return built


def load_advisor_profile(path: str | Path | None) -> AdvisorProfile | None:
    if path is None:
        return None
    return AdvisorProfile.load(path)


__getattr__ = renamed_attributes(
    __name__,
    {
        "ArchitectureAdvisor": "AgentAnalysisAdvisor",
        "RuntimeEvalAdvisor": "AgentEvaluationAdvisor",
        "SelfHealAdvisor": "AgentRepairAdvisor",
    },
    globals(),
)
