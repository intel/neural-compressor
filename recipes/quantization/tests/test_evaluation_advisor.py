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

from dataclasses import replace

import pytest
from inc_auto_quant import BenchmarkEvalConfig
from inc_auto_quant.advice import AdvisorIdentity
from inc_auto_quant.evaluation_advisor import (
    EvaluationAdvice,
    EvaluationAdviceError,
    EvaluationAdviceRequest,
    EvaluationNeedsReview,
    validate_evaluation_advice,
)


def config(**overrides):
    values = {
        "driver": "lm_eval_script",
        "tasks": ("piqa",),
        "batch_size": "auto",
        "num_runs": 1,
        "temperature": 0.0,
        "max_tokens": None,
        "generation_config": {},
    }
    values.update(overrides)
    return BenchmarkEvalConfig(**values)


def request():
    return EvaluationAdviceRequest.create(
        model="org/model",
        evaluation_id="piqa-v1",
        config=config(),
        hardware={"gpu_model": "H200", "gpu_count": 1},
        runtime={"vllm_version": "0.33.0"},
        constraints={"tasks": ["piqa"]},
        evidence_paths=("eval.json",),
    )


def advisor():
    return AdvisorIdentity("kimi-code", "1", "kimi-k3", "9" * 64).to_dict()


def advice(req, **overrides):
    values = {
        "request_sha256": req.request_sha256,
        "config": req.config,
        "serve_args": {"enforce_eager": True},
        "eval_args": {"EXTRA_SERVE_ARGS": "--enforce-eager"},
        "warnings": (),
        "unsupported_args": (),
        "requires_review": False,
        "advisor": advisor(),
        "evidence_refs": ("eval.json",),
    }
    values.update(overrides)
    return EvaluationAdvice(**values)


def test_valid_evaluation_advice():
    req = request()
    validate_evaluation_advice(req, advice(req))
    assert req.request_sha256 == replace(req).request_sha256


def test_advice_rejects_request_mismatch_and_quality_changes():
    req = request()
    with pytest.raises(EvaluationAdviceError, match="does not match"):
        validate_evaluation_advice(req, advice(req, request_sha256="0" * 64))
    with pytest.raises(EvaluationAdviceError, match="tasks"):
        validate_evaluation_advice(req, advice(req, config=config(tasks=("hellaswag",))))
    with pytest.raises(EvaluationAdviceError, match="generation"):
        validate_evaluation_advice(
            req,
            advice(req, config=config(generation_config={"temperature": 1})),
        )


def test_advisor_needs_review_and_requires_review_are_rejected_by_validation():
    req = request()
    needs = EvaluationNeedsReview(
        request_sha256=req.request_sha256,
        reason="special model needs a wrapper",
        unresolved=("wrapper",),
        advisor=advisor(),
    )
    validate_evaluation_advice(req, needs)
    with pytest.raises(EvaluationAdviceError, match="requires_review"):
        validate_evaluation_advice(req, advice(req, requires_review=True))


def test_make_benchmark_eval_fn_uses_validated_advisor(tmp_path):
    import json

    from inc_auto_quant import make_benchmark_eval_fn
    from inc_auto_quant.benchmark_evaluator import BenchmarkError

    script = tmp_path / "lm_eval.sh"
    script.write_text(
        "#!/bin/bash\nmkdir -p results\ncat > results/results_fake.json <<'JSON'\n"
        + json.dumps(
            {
                "results": {"piqa": {"acc,none": 0.75}},
                "configs": {"piqa": {"metric_list": [{"metric": "acc"}], "dataset_path": "piqa"}},
                "n-samples": {"piqa": {"effective": 100}},
            }
        )
        + "\nJSON\n"
    )
    script.chmod(0o755)
    cfg = config()
    req = EvaluationAdviceRequest.create(
        model="org/model",
        evaluation_id="piqa-v1",
        config=cfg,
        hardware={"gpu_model": "H200", "gpu_count": 1},
        runtime={"vllm_version": "0.33.0"},
        constraints={"tasks": ["piqa"]},
    )

    class Advisor:
        def propose(self, request):
            assert request is req
            return EvaluationAdvice(
                request_sha256=req.request_sha256,
                config=cfg,
                serve_args={"enforce_eager": True},
                eval_args={"EXTRA_SERVE_ARGS": "--enforce-eager"},
                warnings=(),
                unsupported_args=(),
                requires_review=False,
                advisor=advisor(),
                evidence_refs=(),
            )

    eval_fn = make_benchmark_eval_fn(
        cfg,
        advisor=Advisor(),
        advisor_request=req,
        script_path=script,
    )
    result = eval_fn("org/model", output_dir=tmp_path / "eval", eval_args={})
    assert result.score == pytest.approx(0.75)

    class NeedsReview:
        def propose(self, request):
            return EvaluationNeedsReview(
                request_sha256=request.request_sha256,
                reason="needs wrapper",
                unresolved=("wrapper",),
                advisor=advisor(),
            )

    with pytest.raises(BenchmarkError, match="requires review"):
        make_benchmark_eval_fn(cfg, advisor=NeedsReview(), advisor_request=req, script_path=script)
