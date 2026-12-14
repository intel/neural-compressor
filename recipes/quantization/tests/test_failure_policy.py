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

"""Failure kinds, the retry/ask/fail table, and evidence checks on repair advice."""

import json
from pathlib import Path

import pytest
from inc_auto_quant import (
    EXIT_OK,
    Candidate,
    EXIT_PENDING_APPROVAL,
    AutoQuantConfig,
    AutoQuantWorkflow,
    WorkflowPermissions,
)
from inc_auto_quant.capabilities import DeclaredCapabilityProbe
from inc_auto_quant.repair import (
    FAILURE_POLICIES,
    FailureHandling,
    FailureKind,
    InvalidationScope,
    RepairAction,
    RepairPlan,
    ValidationPlan,
    classify_failure,
    failure_policy,
)

from test_engine_cli import FakePreflightProbe, FakeQuantizeExecutor, eval_res, write_checkpoint


def test_every_failure_kind_has_a_policy_and_classifier_uses_the_enum():
    assert set(FAILURE_POLICIES) == set(FailureKind)
    diagnosis = classify_failure("ModuleNotFoundError: No module named 'flash_attn'", phase="evaluate")
    assert diagnosis.category == FailureKind.ENVIRONMENT_MISSING.value
    assert failure_policy(diagnosis.category).handling is FailureHandling.ASK
    assert failure_policy("not-a-kind") is FAILURE_POLICIES[FailureKind.UNKNOWN]
    assert failure_policy(FailureKind.EVALUATION_PROTOCOL).handling is FailureHandling.FAIL
    # Protocol failures are never repaired: changing tasks or metrics breaks comparability.
    assert not FAILURE_POLICIES[FailureKind.EVALUATION_PROTOCOL].repair_actions


class RecordingAdvisor:
    """Repair advisor that records requests and answers with a fixed action."""

    def __init__(self, kind=None, changes=None):
        self.kind = kind
        self.changes = changes or {}
        self.requests = []

    def propose(self, request):
        self.requests.append(request)
        if self.kind is None:
            return None
        action = RepairAction(kind=self.kind, reason="test advice", evidence={"changes": dict(self.changes)})
        return RepairPlan(
            request_sha256=request.request_sha256,
            diagnosis=request.failure,
            action=action,
            expected_validation=ValidationPlan(checks=("requantize_smoke",)),
            invalidation_scope=InvalidationScope(execution_id_changed=False, rerun=("quantize", "candidate_eval")),
            rollback=None,
            requires_approval=False,
        )


def _run(tmp_path, error, advisor, *, approval_policy="gated", fail_times=99):
    model_dir = write_checkpoint(tmp_path / "model")
    failures = {"left": fail_times}

    def eval_fn(target, eval_args=None, **_kwargs):
        del eval_args
        if Path(target) == model_dir:
            return eval_res(0.80)
        if failures["left"] > 0:
            failures["left"] -= 1
            raise RuntimeError(error)
        return eval_res(0.795)

    spec = AutoQuantConfig(
        model=str(model_dir),
        workdir=str(tmp_path / "run"),
        candidates=(Candidate("c1", {"scheme": "W8A16", "export_format": "auto_round"}),),
        evaluation_id="eval:v1",
        permissions=WorkflowPermissions(approval_policy=approval_policy),
    )
    workflow = AutoQuantWorkflow(
        spec.workdir,
        preflight_probe=FakePreflightProbe(),
        capability_probe=DeclaredCapabilityProbe(),
        quantize_executor=FakeQuantizeExecutor(),
        eval_fn=eval_fn,
        repair_advisor=advisor,
    )
    return workflow, workflow.run(spec)


def test_fail_kind_is_not_sent_to_the_advisor(tmp_path):
    advisor = RecordingAdvisor(kind="stop")
    _, report = _run(tmp_path, "evaluation id mismatch: sample count 50 != 100", advisor)
    assert advisor.requests == []
    assert report.best_candidate is None
    assert [issue.category for issue in report.unresolved] == [FailureKind.EVALUATION_PROTOCOL.value]


def test_advisor_request_lists_only_actions_allowed_for_the_kind(tmp_path):
    advisor = RecordingAdvisor()
    _run(tmp_path, "scheme config rejected by layer_config", advisor, approval_policy="auto")
    allowed = set(advisor.requests[0].allowed_actions)
    assert allowed <= FAILURE_POLICIES[FailureKind.QUANT_CONFIG].repair_actions
    assert "adjust_serving_compat" not in allowed


def test_ask_kind_pauses_for_a_user_decision_and_retries_after_approval(tmp_path):
    workflow, paused = _run(
        tmp_path, "ModuleNotFoundError: No module named 'flash_attn'", RecordingAdvisor(), fail_times=1
    )
    assert paused.status == "paused_approval" and paused.exit_code == EXIT_PENDING_APPROVAL
    pending = json.loads(Path(paused.pending_approval_path).read_text())
    assert pending["kind"] == "user_decision"
    assert pending["details"]["category"] == FailureKind.ENVIRONMENT_MISSING.value

    # The operator installs the package, then approves the retry.
    resumed = workflow.resume(approve=pending["approval_id"])
    assert resumed.status == "completed" and resumed.exit_code == EXIT_OK
    assert resumed.best_candidate is not None


@pytest.mark.parametrize("policy", ["auto", "deny"])
def test_ask_kind_without_a_person_is_reported_and_the_run_continues(tmp_path, policy):
    _, report = _run(
        tmp_path, "ModuleNotFoundError: No module named 'flash_attn'", RecordingAdvisor(), approval_policy=policy
    )
    assert report.status == "completed"
    assert report.best_candidate is None
    assert [issue.category for issue in report.unresolved] == [FailureKind.ENVIRONMENT_MISSING.value]


def test_repair_naming_layers_absent_from_the_model_is_rejected(tmp_path):
    advisor = RecordingAdvisor("adjust_candidate_config", {"add_ignore_layers": ["mlp.not_in_this_model"]})
    workflow, report = _run(
        tmp_path, "mm_mxfp8 requires N >= 128 at model.layers.0.mlp.not_in_this_model.weight", advisor
    )
    assert report.best_candidate is None
    assert any("absent from the model" in issue.reason for issue in report.unresolved)
    tracker = json.loads((Path(workflow.workdir) / "repairs" / "state.json").read_text())
    assert tracker["tried_actions"][-1]["outcome"] == "rejected_by_evidence"
