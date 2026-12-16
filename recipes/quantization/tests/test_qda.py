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

from pathlib import Path

import pytest
from inc_auto_quant import QdaPolicy, QdaReferenceConfig
from inc_auto_quant.contracts import sha256_bytes
from inc_auto_quant.qda import (
    QdaCostReport,
    QdaIdentityError,
    QdaReference,
    QdaResult,
    select_shortlist,
    unavailable_qda_result,
    validate_qda_reference,
    validate_qda_result,
)


def prompts(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text('{"prompt":"hello"}\n')
    return path


def reference(tmp_path, **overrides):
    path = prompts(tmp_path)
    config = QdaReferenceConfig(
        prompts=path,
        answers=1,
        seed=17,
        max_tokens=64,
        tp=1,
        self_check_max_kl=0.01,
    )
    values = {
        "status": "available",
        "source": "org/source",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "source_fingerprint": "1" * 64,
        "prompts_sha256": sha256_bytes(path.read_bytes()),
        "content_sha256": "2" * 64,
        "tokenizer_sha256": "3" * 64,
        "qda_version": "test-qda",
        "vllm_version": "test-vllm",
        "tp": 1,
        "domains": ("general", "code"),
        "domain_tokens": {"general": 80, "code": 20},
        "self_check_kl_nats": 0.001,
        "config": config,
    }
    values.update(overrides)
    return QdaReference(**values)


def policy(tmp_path, **overrides):
    values = {
        "reference": reference(tmp_path).config,
        "mode": "observe",
        "top_k": 2,
        "per_domain": 1,
        "protected_candidates": (),
        "kl_tie_nats": 0.0,
        "max_optional_keep": None,
        "fallback": "full_eval",
    }
    values.update(overrides)
    return QdaPolicy(**values)


def qda_result(kl, domains=None, *, reference_value=None, **overrides):
    domains = domains or {"general": kl, "code": kl}
    values = {
        "status": "measured",
        "kl_nats": kl,
        "domains_kl_nats": domains,
        "flip_rate": 0.01,
        "tokens": 100,
        "score_sha256": "4" * 64,
        "reference_content_sha256": reference_value.content_sha256 if reference_value else "2" * 64,
        "tokenizer_sha256": reference_value.tokenizer_sha256 if reference_value else "3" * 64,
        "kernels": {"dense": "test"},
        "elapsed_s": 1.5,
        "reason": None,
    }
    values.update(overrides)
    return QdaResult(**values)


def test_reference_validation_accepts_matching_identity(tmp_path):
    ref = reference(tmp_path)
    validate_qda_reference(ref, policy=policy(tmp_path))


def test_reference_validation_rejects_identity_and_self_check(tmp_path):
    ref = reference(tmp_path)
    with pytest.raises(QdaIdentityError, match="prompts hash"):
        validate_qda_reference(reference(tmp_path, prompts_sha256="0" * 64), policy=policy(tmp_path))
    with pytest.raises(QdaIdentityError, match="self-check"):
        validate_qda_reference(
            reference(tmp_path, self_check_kl_nats=0.02),
            policy=policy(tmp_path),
        )
    with pytest.raises(QdaIdentityError, match="TP"):
        validate_qda_reference(reference(tmp_path, tp=2), policy=policy(tmp_path))


def test_result_validation_accepts_matching_identity(tmp_path):
    ref = reference(tmp_path)
    validate_qda_result(qda_result(0.1, reference_value=ref), ref)


def test_result_validation_rejects_identity_domain_and_kernel(tmp_path):
    ref = reference(tmp_path)
    with pytest.raises(QdaIdentityError, match="reference identity"):
        validate_qda_result(qda_result(0.1, reference_value=ref, reference_content_sha256="9" * 64), ref)
    with pytest.raises(QdaIdentityError, match="domain coverage"):
        validate_qda_result(qda_result(0.1, {"general": 0.1}, reference_value=ref), ref)
    with pytest.raises(QdaIdentityError, match="kernel"):
        validate_qda_result(qda_result(0.1, reference_value=ref, kernels={}), ref)
    with pytest.raises(QdaIdentityError, match="not measured"):
        validate_qda_result(
            QdaResult(
                status="unavailable",
                kl_nats=None,
                domains_kl_nats={},
                flip_rate=None,
                tokens=0,
                score_sha256=None,
                reference_content_sha256=ref.content_sha256,
                elapsed_s=0.0,
                reason="missing",
            ),
            ref,
        )


def test_observe_keeps_full_evaluation_set_and_order(tmp_path):
    ref = reference(tmp_path)
    results = {
        "a": qda_result(0.1, reference_value=ref),
        "b": qda_result(0.9, reference_value=ref),
    }
    decision = select_shortlist(
        results, policy=policy(tmp_path, mode="observe"), candidate_order=("b", "a"), reference=ref
    )
    assert decision.coverage == "full"
    assert decision.fallback is None
    assert [item.candidate_id for item in decision.decisions] == ["b", "a"]
    assert all(item.shortlisted and item.full_eval_required for item in decision.decisions)
    assert {item.decision for item in decision.decisions} == {"observe"}


def test_off_mode_does_not_claim_qda(tmp_path):
    decision = select_shortlist({}, policy=policy(tmp_path, mode="off"), candidate_order=("a",))
    assert decision.coverage == "full"
    assert decision.decisions[0].decision == "not_requested"


def test_prune_global_top_k_and_tie(tmp_path):
    ref = reference(tmp_path)
    results = {
        "a": qda_result(0.10, reference_value=ref),
        "b": qda_result(0.20, reference_value=ref),
        "c": qda_result(0.30, reference_value=ref),
        "d": qda_result(0.50, reference_value=ref),
    }
    decision = select_shortlist(
        results,
        policy=policy(tmp_path, mode="prune", top_k=2, kl_tie_nats=0.10),
        candidate_order=("a", "b", "c", "d"),
        reference=ref,
    )
    assert decision.coverage == "shortlisted"
    by_id = {item.candidate_id: item for item in decision.decisions}
    assert by_id["a"].shortlisted and by_id["b"].shortlisted
    assert by_id["c"].shortlisted and "kl_tie" in by_id["c"].rules
    assert not by_id["d"].shortlisted and by_id["d"].decision == "deferred"


def test_prune_domain_top_and_protected_are_deterministic(tmp_path):
    ref = reference(tmp_path)
    results = {
        "a": qda_result(0.10, {"general": 0.10, "code": 0.50}, reference_value=ref),
        "b": qda_result(0.20, {"general": 0.20, "code": 0.05}, reference_value=ref),
        "c": qda_result(0.30, {"general": 0.30, "code": 0.40}, reference_value=ref),
    }
    decision = select_shortlist(
        results,
        policy=policy(
            tmp_path,
            mode="prune",
            top_k=1,
            per_domain=1,
            protected_candidates=("c",),
        ),
        candidate_order=("a", "b", "c"),
        reference=ref,
    )
    by_id = {item.candidate_id: item for item in decision.decisions}
    assert by_id["a"].decision == "shortlisted"
    assert by_id["b"].shortlisted and "domain_top:code" in by_id["b"].rules
    assert by_id["c"].decision == "protected"
    assert by_id["c"].shortlisted


def test_max_optional_keep_cannot_drop_protected(tmp_path):
    ref = reference(tmp_path)
    results = {
        "a": qda_result(0.1, reference_value=ref),
        "b": qda_result(0.2, reference_value=ref),
        "c": qda_result(0.3, reference_value=ref),
        "p": qda_result(0.9, reference_value=ref),
    }
    decision = select_shortlist(
        results,
        policy=policy(
            tmp_path,
            mode="prune",
            top_k=3,
            per_domain=1,
            protected_candidates=("p",),
            max_optional_keep=1,
        ),
        candidate_order=("a", "b", "c", "p"),
        reference=ref,
    )
    by_id = {item.candidate_id: item for item in decision.decisions}
    assert by_id["a"].shortlisted
    assert not by_id["b"].shortlisted
    assert not by_id["c"].shortlisted
    assert by_id["p"].shortlisted and by_id["p"].decision == "protected"


def test_unavailable_results_fall_back_to_full_eval_when_globally_unmeasured(tmp_path):
    ref = reference(tmp_path)
    decision = select_shortlist(
        {"a": unavailable_qda_result("down", ref), "b": unavailable_qda_result("down", ref)},
        policy=policy(tmp_path, mode="prune"),
        candidate_order=("a", "b"),
        reference=ref,
        disqualified_candidates=("b",),
    )
    assert decision.coverage == "full"
    assert decision.fallback == "full_eval"
    by_id = {item.candidate_id: item for item in decision.decisions}
    assert by_id["a"].shortlisted and by_id["a"].full_eval_required
    assert not by_id["b"].shortlisted and not by_id["b"].full_eval_required


def test_partial_failure_isolates_candidate_without_collapsing_shortlist(tmp_path):
    ref = reference(tmp_path)
    decision = select_shortlist(
        {
            "a": qda_result(0.05, reference_value=ref),
            "c": qda_result(0.25, reference_value=ref),
            "d": unavailable_qda_result("vllm crash", ref),
        },
        policy=QdaPolicy(
            reference=QdaReferenceConfig(prompts=tmp_path / "prompts.jsonl"),
            mode="prune",
            top_k=1,
            per_domain=1,
            protected_candidates=("p",),
        ),
        candidate_order=("a", "b", "c", "d", "p"),
        reference=ref,
        disqualified_candidates=("b",),
    )
    assert decision.coverage == "shortlisted"
    assert decision.fallback is None
    by_id = {item.candidate_id: item for item in decision.decisions}
    assert by_id["a"].shortlisted and by_id["a"].full_eval_required
    assert not by_id["b"].shortlisted and by_id["b"].decision == "disqualified"
    assert not by_id["c"].shortlisted and by_id["c"].decision == "deferred"
    assert not by_id["d"].shortlisted and by_id["d"].decision == "disqualified"
    assert by_id["p"].shortlisted and by_id["p"].decision == "protected"
    assert QdaReferenceConfig(prompts=tmp_path / "prompts.jsonl").self_check_max_kl is None
    explicit_threshold = QdaReferenceConfig.from_dict(
        {"prompts": str(tmp_path / "prompts.jsonl"), "self_check_max_kl": 1e-3}
    )
    assert explicit_threshold.self_check_max_kl == pytest.approx(1e-3)


def test_unavailable_results_can_fail_closed(tmp_path):
    ref = reference(tmp_path)
    decision = select_shortlist(
        {},
        policy=policy(tmp_path, mode="prune", fallback="fail"),
        candidate_order=("a",),
        reference=ref,
    )
    assert decision.fallback == "fail"
    assert not decision.decisions[0].shortlisted
    assert decision.decisions[0].decision == "unavailable"


def test_observe_rejects_identity_mismatch_when_reference_is_supplied(tmp_path):
    ref = reference(tmp_path)
    bad = qda_result(0.1, reference_value=ref, tokenizer_sha256="9" * 64)
    with pytest.raises(QdaIdentityError, match="tokenizer identity"):
        select_shortlist(
            {"a": bad},
            policy=policy(tmp_path, mode="observe"),
            candidate_order=("a",),
            reference=ref,
        )


def test_prune_rejects_identity_mismatch(tmp_path):
    ref = reference(tmp_path)
    bad = qda_result(0.1, reference_value=ref, reference_content_sha256="9" * 64)
    with pytest.raises(QdaIdentityError, match="reference identity"):
        select_shortlist(
            {"a": bad},
            policy=policy(tmp_path, mode="prune"),
            candidate_order=("a",),
            reference=ref,
        )


def test_cost_report_serializes_separate_costs():
    report = QdaCostReport(
        reference_elapsed_s=2.0,
        scoring_elapsed_s=3.0,
        formal_eval_elapsed_s=20.0,
        reference_tokens=100,
        scored_tokens=200,
        scored_candidates=2,
        formally_evaluated_candidates=1,
    )
    assert report.to_dict() == {
        "schema_version": 1,
        "reference_elapsed_s": 2.0,
        "scoring_elapsed_s": 3.0,
        "formal_eval_elapsed_s": 20.0,
        "reference_tokens": 100,
        "scored_tokens": 200,
        "scored_candidates": 2,
        "formally_evaluated_candidates": 1,
        "notes": [],
    }
