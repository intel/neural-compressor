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

import json
from dataclasses import replace
from pathlib import Path

import pytest
from inc_auto_quant import Candidate, QdaPolicy, QdaReferenceConfig, SweepPlan
from inc_auto_quant.sweep import SweepConfig
from inc_auto_quant.contracts import sha256_bytes
from inc_auto_quant.inspection import ModelInspection, ModuleFamily
from inc_auto_quant.qda import QdaReference
from inc_auto_quant.qda_validation import (
    QdaPolicyValidation,
    QdaValidationError,
    validate_qda_validation,
    validation_for,
)


def build(tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt":"hello"}\n')
    config = QdaReferenceConfig(prompts=prompts, self_check_max_kl=0.01)
    analysis = ModelInspection(
        revision="local",
        source_fingerprint="1" * 64,
        status="resolved",
        unknowns=(),
        module_families=(ModuleFamily("attention", 1, 4, ("BF16",), ((2, 2),)),),
        capabilities={},
    )
    candidate = Candidate("a", {"scheme": "MXFP4"})
    plan = SweepPlan(
        plan_id="a" * 64,
        model="org/model",
        inspection=analysis,
        candidates=(candidate,),
        config=SweepConfig(output_dir=tmp_path / "sweep", evaluation_id="test"),
        recipe_catalog_sha256=None,
    )
    policy = QdaPolicy(reference=config, mode="prune", top_k=1, protected_candidates=(candidate.candidate_id,))
    reference = QdaReference(
        status="available",
        source="org/model",
        revision="local",
        source_fingerprint=analysis.source_fingerprint,
        prompts_sha256=sha256_bytes(prompts.read_bytes()),
        content_sha256="2" * 64,
        tokenizer_sha256="3" * 64,
        qda_version="qda",
        vllm_version="vllm",
        tp=1,
        domains=("general",),
        domain_tokens={"general": 10},
        self_check_kl_nats=0.001,
        config=config,
        path=str(tmp_path / "reference"),
    )
    validation = validation_for(
        policy=policy,
        reference=reference,
        plan=plan,
        observed={"winner_retention": 1.0, "near_winner_retention": 1.0, "protected_retention": 1.0},
        thresholds={"winner_retention": 1.0, "near_winner_retention": 0.8, "protected_retention": 1.0},
        evidence=({"kind": "formal_eval", "path": "eval.json", "sha256": "4" * 64},),
        costs={"cold_s": 1.0, "warm_s": 2.0},
    )
    return plan, policy, reference, validation


def test_validation_for_is_valid_and_round_trips(tmp_path):
    plan, policy, reference, validation = build(tmp_path)
    validate_qda_validation(validation, policy=policy, reference=reference, plan=plan)
    rebuilt = QdaPolicyValidation.from_dict(json.loads(json.dumps(validation.to_dict())))
    assert rebuilt == validation
    assert validation.validation_id == rebuilt.validation_id


def test_validation_rejects_policy_model_protocol_and_retention(tmp_path):
    plan, policy, reference, validation = build(tmp_path)
    with pytest.raises(QdaValidationError, match="policy"):
        validate_qda_validation(
            replace(validation, policy_sha256="0" * 64, validation_id=""),
            policy=policy,
            reference=reference,
            plan=plan,
        )
    bad_model = {"model": "other", "revision": "local", "source_fingerprint": plan.inspection.source_fingerprint}
    with pytest.raises(QdaValidationError, match="model identity"):
        validate_qda_validation(
            replace(validation, model=bad_model, validation_id=""),
            policy=policy,
            reference=reference,
            plan=plan,
        )
    bad_protocol = dict(validation.qda_protocol)
    bad_protocol["reference_content_sha256"] = "9" * 64
    with pytest.raises(QdaValidationError, match="protocol"):
        validate_qda_validation(
            replace(validation, qda_protocol=bad_protocol, validation_id=""),
            policy=policy,
            reference=reference,
            plan=plan,
        )
    low = dict(validation.observed)
    low["winner_retention"] = 0.5
    with pytest.raises(QdaValidationError, match="winner retention"):
        validate_qda_validation(
            replace(validation, observed=low, validation_id=""),
            policy=policy,
            reference=reference,
            plan=plan,
        )


def test_validation_requires_checked_long_generation_and_formal_evidence(tmp_path):
    _, policy, reference, validation = build(tmp_path)
    with pytest.raises(QdaValidationError, match="long_generation"):
        replace(validation, long_generation={"checked": False, "risk": "low"}, validation_id="")
    with pytest.raises(QdaValidationError, match="formal evidence"):
        replace(validation, evidence=(), validation_id="")
