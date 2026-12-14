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

import pytest
from inc_auto_quant import RepairBudget
from inc_auto_quant.repair import (
    classify_failure,
    execute_repair,
    FailureDiagnosis,
    InvalidationScope,
    RepairAction,
    RepairAdviceRequest,
    RepairBudgetTracker,
    RepairError,
    RepairPlan,
    RollbackPlan,
    validate_repair_plan,
    ValidationPlan,
)


def failure():
    return classify_failure("No module named 'vllm'", phase="preflight")


def request(issue=None, budget=None):
    issue = issue or failure()
    return RepairAdviceRequest.create(
        failure=issue,
        plan_id="a" * 64,
        execution_id="b" * 64,
        attempt=1,
        candidate_config={"scheme": "W4A16"},
        env_lock={"packages": {}},
        remaining_budget=budget or RepairBudget(),
        evidence_paths=("log.txt",),
    )


def plan(req, action=None, *, scope=None, validation=None, unresolved=()):
    action = action or RepairAction(
        "adjust_evaluation_resources",
        "lower GPU memory",
        {"changes": {"gpu_memory_utilization": 0.5}},
    )
    return RepairPlan(
        request_sha256=req.request_sha256,
        diagnosis=req.failure,
        action=action,
        expected_validation=validation or ValidationPlan(("import_smoke",)),
        invalidation_scope=scope or InvalidationScope(True, ("baseline", "candidate_eval")),
        rollback=RollbackPlan(("restore previous resource settings",)),
        requires_approval=False,
        unresolved=unresolved,
    )


def test_classifier_uses_evidence_and_is_stable():
    first = classify_failure("CUDA out of memory at 0x1234", phase="execute", candidate_id="c")
    second = classify_failure("CUDA out of memory at 0x9999", phase="execute", candidate_id="c")
    assert first.category == "resource_exhausted"
    assert first.signature == second.signature
    assert classify_failure("No module named x", phase="preflight").category == "environment_missing"


def test_valid_resource_plan_applies_only_resource_changes():
    req = request()
    repair = plan(req)
    validate_repair_plan(req, repair)
    outcome = execute_repair(repair)
    assert outcome.status == "applied"
    assert outcome.changes == {"gpu_memory_utilization": 0.5}
    assert outcome.execution_id_changed is True


def test_repair_rejects_quality_changes_and_missing_rerun_scope():
    req = request()
    bad = plan(
        req,
        action=RepairAction(
            "adjust_evaluation_resources",
            "change task",
            {"changes": {"tasks": ["hellaswag"]}},
        ),
    )
    with pytest.raises(RepairError, match="quality fields"):
        validate_repair_plan(req, bad)
    bad_scope = plan(
        req,
        action=RepairAction(
            "adjust_evaluation_resources",
            "resource",
            {"changes": {"gpu_memory_utilization": 0.4}},
        ),
        scope=InvalidationScope(False, ("candidate_eval",)),
    )
    with pytest.raises(RepairError, match="baseline"):
        validate_repair_plan(req, bad_scope)


def test_repair_request_hash_and_decision_rules():
    req = request()
    wrong = RepairPlan(
        request_sha256="0" * 64,
        diagnosis=req.failure,
        action=RepairAction("stop", "stop", {}),
        expected_validation=ValidationPlan(("none",)),
        invalidation_scope=InvalidationScope(False, ()),
        rollback=None,
        requires_approval=False,
        unresolved=("stop",),
    )
    with pytest.raises(RepairError, match="request"):
        validate_repair_plan(req, wrong)
    stop = plan(
        req,
        action=RepairAction("stop", "budget exhausted", {}),
        scope=InvalidationScope(False, ()),
        unresolved=("budget",),
    )
    validate_repair_plan(req, stop)


def test_budget_tracker_blocks_repeated_signature():
    issue = failure()
    tracker = RepairBudgetTracker(
        RepairBudget(max_attempts_per_signature=1, max_total_attempts=2, no_progress_patience=2)
    )
    assert tracker.can_attempt(issue.signature)
    tracker.record(issue.signature, progressed=False)
    assert not tracker.can_attempt(issue.signature)
    assert tracker.unresolved(issue.signature).blocking
