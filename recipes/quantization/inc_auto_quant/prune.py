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
"""Validated QDA prune execution (PR6).

This module is imported lazily by ``execute_sweep``; it reuses the PR4
candidate execution, baseline cache, budget and result-writing helpers while
changing only the evaluation set.
"""

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from inc_auto_quant.artifacts import ArtifactStore
from inc_auto_quant.gc import apply_retention_policy, gc_candidate_weights
from inc_auto_quant.qda import (
    QdaPolicy,
    QdaPolicyError,
    QdaReference,
    QdaScorer,
    select_shortlist,
    validate_qda_reference,
)
from inc_auto_quant.qda_validation import (
    QdaPolicyValidation,
    best_recipe_payload,
    validate_qda_validation,
)
from inc_auto_quant.sweep import (
    AutoRoundQuantizeExecutor,
    CandidateResult,
    Clock,
    EvaluationFn,
    QuantizeExecutor,
    SweepError,
    SweepPlan,
    SweepReport,
    SweepResumeError,
    _attempt_reference,
    _BaselineCache,
    evaluator_protocol_id,
    _BudgetTracker,
    _evaluate_prepared,
    _finalize_retention,
    _load_existing,
    _QdaCostAccumulator,
    _run_candidate,
    _skipped,
    _stream_gc_after_eval,
    _write_result,
    select_best,
)


def _as_policy(value: Any) -> QdaPolicy:
    if isinstance(value, QdaPolicy):
        return value
    if isinstance(value, dict):
        try:
            return QdaPolicy.from_dict(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise QdaPolicyError(f"invalid QDA policy: {exc}") from exc
    raise SweepError("prune requires a QDA policy")


def _reference(
    plan: SweepPlan,
    policy: QdaPolicy,
    scorer: QdaScorer,
    root: Path,
    store: ArtifactStore,
    cost: _QdaCostAccumulator,
    clock: Clock,
) -> tuple[QdaReference | None, str | None]:
    start = clock()
    try:
        reference = scorer.prepare_reference(
            plan.model,
            config=policy.reference,
            output_dir=root / "qda" / "reference",
        )
        validate_qda_reference(
            reference,
            policy=policy,
            require_self_check=policy.reference.self_check_max_kl is not None,
        )
        if reference.source_fingerprint != plan.inspection.source_fingerprint:
            raise SweepError("QDA reference source fingerprint does not match the plan")
        cost.reference_tokens = sum(reference.domain_tokens.values())
        store.put_json(
            "qda/reference.json",
            reference.to_dict(),
            inputs={"plan_id": plan.plan_id, "qda_policy_sha256": policy.sha256},
        )
        return reference, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        cost.reference_elapsed_s += clock() - start


def _report(
    plan: SweepPlan,
    results: list[CandidateResult],
    *,
    coverage: str,
    store: ArtifactStore,
    validation: QdaPolicyValidation | None,
    cost: _QdaCostAccumulator,
    reference: QdaReference | None = None,
    shortlisted_ids: tuple[str, ...] = (),
    require_validation: bool = True,
) -> SweepReport:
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
        _write_result(store, plan, candidate, result, reference)
    _finalize_retention(
        Path(store.root),
        plan,
        selection,
        store=store,
        shortlisted_ids=shortlisted_ids,
    )
    report = SweepReport(
        plan_id=plan.plan_id,
        status="completed",
        coverage=coverage,
        candidates=tuple(final),
        selection=selection,
    )
    store.put_json("sweep_report.json", report.to_dict(), inputs={"plan_id": plan.plan_id})
    store.put_json(
        "qda_cost.json",
        cost.report().to_dict(),
        inputs={"plan_id": plan.plan_id},
    )
    payload = best_recipe_payload(report, validation=validation, require_validation=require_validation)
    if payload is not None:
        store.put_json("best_recipe.json", payload, inputs={"plan_id": plan.plan_id})
    else:
        # A recipe left by an earlier run in this directory is not this run's result.
        store.delete("best_recipe.json")
    return report


def _full_eval_fallback(
    plan: SweepPlan,
    *,
    eval_fn: EvaluationFn,
    executor: QuantizeExecutor,
    store: ArtifactStore,
    baseline: _BaselineCache,
    cost: _QdaCostAccumulator,
    clock: Clock,
    repair_hook: Any | None = None,
    candidate_resolver: Any | None = None,
) -> SweepReport:
    root = Path(store.root)
    tracker = _BudgetTracker(plan.config.budget, clock)
    results = []
    for candidate in plan.candidates:
        if not tracker.before():
            results.append(_skipped(candidate, "skipped_budget", tracker.stop_reason))
            continue
        result = _run_candidate(
            plan,
            candidate,
            eval_fn=eval_fn,
            executor=executor,
            baseline_cache=baseline,
            qda_policy=None,
            qda_scorer=None,
            qda_reference=None,
            qda_reference_error=None,
            qda_cost=cost,
            clock=clock,
            attempt=1,
            history=(),
            evaluate=True,
            store=store,
            repair_hook=repair_hook,
            candidate_resolver=candidate_resolver,
        )
        _write_result(store, plan, candidate, result, None)
        results.append(result)
        tracker.observe_result(result, config=plan.config)
        _stream_gc_after_eval(root, plan, result, results, store=store)
    return _report(plan, results, coverage="full", store=store, validation=None, cost=cost)


def execute_prune(
    plan: SweepPlan,
    *,
    eval_fn: EvaluationFn,
    qda_scorer: QdaScorer | None,
    quantize_executor: QuantizeExecutor | None = None,
    artifact_store: ArtifactStore | None = None,
    clock: Clock = time.monotonic,
    repair_hook: Any | None = None,
    candidate_resolver: Any | None = None,
) -> SweepReport:
    policy = _as_policy(plan.config.qda)
    if policy.mode != "prune":
        raise SweepError("execute_prune requires QDA mode='prune'")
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
    baseline = _BaselineCache(
        Path(plan.config.baseline_cache_dir) if plan.config.baseline_cache_dir is not None else root / "baselines",
        plan,
        evaluator_protocol_id(eval_fn),
    )
    cost = _QdaCostAccumulator()
    if qda_scorer is None:
        if policy.fallback == "fail":
            raise SweepError("QDA prune requires a qda_scorer")
        return _full_eval_fallback(
            plan,
            eval_fn=eval_fn,
            executor=executor,
            store=store,
            baseline=baseline,
            cost=cost,
            clock=clock,
            repair_hook=repair_hook,
            candidate_resolver=candidate_resolver,
        )
    reference, error = _reference(plan, policy, qda_scorer, root, store, cost, clock)
    if reference is None:
        store.put_json(
            "qda/reference_error.json",
            {"error": error, "policy_sha256": policy.sha256},
            inputs={"plan_id": plan.plan_id, "qda_policy_sha256": policy.sha256},
        )
        if policy.fallback == "fail":
            raise SweepError(f"QDA reference unavailable: {error}")
        decision = select_shortlist(
            {},
            policy=policy,
            candidate_order=[candidate.candidate_id for candidate in plan.candidates],
            reference=None,
        )
        decision = replace(decision, fallback="full_eval", coverage="full")
        store.put_json("shortlist.json", decision.to_dict(), inputs={"plan_id": plan.plan_id})
        return _full_eval_fallback(
            plan,
            eval_fn=eval_fn,
            executor=executor,
            store=store,
            baseline=baseline,
            cost=cost,
            clock=clock,
            repair_hook=repair_hook,
            candidate_resolver=candidate_resolver,
        )
    validation: QdaPolicyValidation | None = None
    if policy.require_validation:
        if policy.validation_report is None:
            raise SweepError("QDA prune requires a validation_report")
        validation = QdaPolicyValidation.load(policy.validation_report)
        validate_qda_validation(validation, policy=policy, reference=reference, plan=plan)
        if not set(policy.protected_candidates):
            raise SweepError("QDA prune requires at least one protected anchor")
    elif policy.validation_report is not None:
        validation = QdaPolicyValidation.load(policy.validation_report)
        validate_qda_validation(validation, policy=policy, reference=reference, plan=plan)

    tracker = _BudgetTracker(plan.config.budget, clock)
    results: dict[str, CandidateResult] = {}
    for candidate in plan.candidates:
        previous = _load_existing(store, plan, candidate, reference) if plan.config.resume else None
        if previous is not None:
            prior, digest = previous
            if prior.state != "failed" or not plan.config.retry_failed:
                results[candidate.candidate_id] = prior
                tracker.started += 1
                tracker.observe_result(prior, config=plan.config)
                continue
            attempt = prior.attempt + 1
            history = prior.attempt_history + (_attempt_reference(store, candidate.candidate_id, prior, digest),)
        else:
            attempt = 1
            history = ()
        if not tracker.before():
            results[candidate.candidate_id] = _skipped(candidate, "skipped_budget", tracker.stop_reason)
            continue
        result = _run_candidate(
            plan,
            candidate,
            eval_fn=eval_fn,
            executor=executor,
            baseline_cache=baseline,
            qda_policy=policy,
            qda_scorer=qda_scorer,
            qda_reference=reference,
            qda_reference_error=None,
            qda_cost=cost,
            clock=clock,
            attempt=attempt,
            history=history,
            evaluate=False,
            store=store,
            repair_hook=repair_hook,
            candidate_resolver=candidate_resolver,
        )
        results[candidate.candidate_id] = result
        _write_result(store, plan, candidate, result, reference)
        if result.state == "failed" and plan.config.checkpoint_retention != "all":
            gc_candidate_weights(
                root / "candidates" / candidate.candidate_id,
                candidate_id=candidate.candidate_id,
                policy=plan.config.checkpoint_retention,
                reason="candidate failed prior to QDA shortlist",
                store=store,
                plan_id=plan.plan_id,
            )

    qda_results = {candidate_id: result.qda for candidate_id, result in results.items() if result.qda is not None}
    disqualified = {
        candidate_id
        for candidate_id, result in results.items()
        if result.state in {"failed", "skipped_budget", "skipped_incompatible"}
    }
    decision = select_shortlist(
        qda_results,
        policy=policy,
        candidate_order=[candidate.candidate_id for candidate in plan.candidates],
        reference=reference,
        disqualified_candidates=disqualified,
    )
    store.put_json(
        "shortlist.json",
        decision.to_dict(),
        inputs={"plan_id": plan.plan_id, "qda_policy_sha256": policy.sha256},
    )
    by_id = {entry.candidate_id: entry for entry in decision.decisions}
    shortlisted_ids = tuple(entry.candidate_id for entry in decision.decisions if entry.shortlisted)

    # Immediately reclaim disk space for pruned candidates before running long formal evaluations.
    if plan.config.checkpoint_retention != "all":
        eval_keep = {entry.candidate_id for entry in decision.decisions if entry.full_eval_required}
        eval_keep |= {cid for cid, res in results.items() if res.state == "done"}
        apply_retention_policy(
            root,
            policy=plan.config.checkpoint_retention,
            retain_ids=eval_keep,
            candidate_ids=[candidate.candidate_id for candidate in plan.candidates],
            reason="pruned by QDA shortlist",
            store=store,
            plan_id=plan.plan_id,
        )

    # max_trials was spent on preparation; max_hours and no-gain patience still
    # apply, measured from the start of the sweep, not from the end of preparation.
    eval_budget = _BudgetTracker(
        replace(plan.config.budget, max_trials=None),
        clock,
    )
    eval_budget.start = tracker.start
    final: list[CandidateResult] = []
    for candidate in plan.candidates:
        result = results[candidate.candidate_id]
        if result.state in {"done", "failed", "skipped_budget"}:
            final.append(result)
            eval_budget.observe_result(result, config=plan.config)
            continue
        entry = by_id[candidate.candidate_id]
        if decision.fallback == "fail":
            result = replace(
                result,
                state="skipped_incompatible",
                complete=True,
                decision="skipped_incompatible",
                reason="QDA fallback=fail, candidate not evaluated",
            )
        elif entry.full_eval_required:
            if not eval_budget.before():
                result = replace(
                    result,
                    state="skipped_budget",
                    stage="budget",
                    complete=True,
                    decision="skipped_budget",
                    reason=eval_budget.stop_reason,
                )
                _write_result(store, plan, candidate, result, reference)
            else:
                result = _evaluate_prepared(
                    plan,
                    candidate,
                    result,
                    eval_fn=eval_fn,
                    baseline_cache=baseline,
                    qda_cost=cost,
                    clock=clock,
                    executor=executor,
                    store=store,
                    qda_reference=reference,
                    repair_hook=repair_hook,
                    candidate_resolver=candidate_resolver,
                )
                _write_result(store, plan, candidate, result, reference)
                eval_budget.observe_result(result, config=plan.config)
        else:
            result = replace(
                result,
                state="deferred",
                complete=True,
                decision="deferred",
                reason="not selected by QDA shortlist",
            )
        final.append(result)
        _stream_gc_after_eval(
            root,
            plan,
            result,
            final,
            store=store,
            shortlisted_ids=shortlisted_ids,
        )
    coverage = "full" if decision.coverage == "full" else "shortlisted"
    return _report(
        plan,
        final,
        coverage=coverage,
        store=store,
        validation=validation,
        cost=cost,
        reference=reference,
        shortlisted_ids=shortlisted_ids,
        require_validation=policy.require_validation,
    )
