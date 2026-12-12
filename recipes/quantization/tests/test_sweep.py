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

import copy
import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest
from inc_auto_quant import (
    ArtifactStore,
    AutoRoundCandidate,
    AutoRoundQuantizeExecutor,
    EvaluationResult,
    QdaPolicy,
    QdaReference,
    QdaReferenceConfig,
    QdaResult,
    QuantizationResult,
    SweepBudget,
    SweepConfig,
    SweepPlanError,
    SweepResumeError,
    autoround_sweep,
    config_sha256,
    execute_sweep,
    inspect_autoround_model,
    plan_autoround_sweep,
    select_best,
    sha256_bytes,
)
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

ROOT = Path(__file__).resolve().parents[1]


def schema_registry():
    resources = []
    for path in (ROOT / "schema").glob("*.schema.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        resources.append((path.name, Resource.from_contents(payload, default_specification=DRAFT202012)))
    return Registry().with_resources(resources)


def validate_schema(name, payload):
    schema = json.loads((ROOT / "schema" / f"{name}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema, registry=schema_registry()).validate(payload)


def make_safetensors(entries):
    header = {}
    payload = b""
    for name, dtype, shape, data in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(payload), len(payload) + len(data)]}
        payload += data
    raw = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(raw)) + raw + payload


def write_checkpoint(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    name = "model.layers.0.self_attn.q_proj.weight"
    data = make_safetensors([(name, "U8", (4,), b"\0" * 4)])
    (root / "model.safetensors").write_bytes(data)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 4.0}, "weight_map": {name: "model.safetensors"}})
    )
    return root


def candidates():
    return [
        AutoRoundCandidate("w4a16", {"scheme": "W4A16", "model_free": False, "export_format": "auto_round"}),
        AutoRoundCandidate("w8a16", {"scheme": "W8A16", "model_free": False, "export_format": "auto_round"}),
    ]


class FakeExecutor:
    def __init__(self, failures=()):
        self.failures = set(failures)
        self.calls = []

    def run(self, model, candidate, *, candidate_dir, plan):
        del plan
        self.calls.append(candidate.name)
        if candidate.name in self.failures:
            raise RuntimeError(f"boom: {candidate.name}")
        output = write_checkpoint(Path(candidate_dir) / "quantized")
        return QuantizationResult(
            model=model,
            output_dir=Path(candidate_dir) / "quantized",
            resolved_model_path=output,
            export_format="auto_round",
            layer_config={},
            resolved_recipe="rtn",
            auto_round_version="test",
            reloading=False,
            requested_config_sha256=candidate.requested_config_sha256,
            resolved_config_sha256=config_sha256({"candidate": candidate.name}),
        )


class FakeEval:
    def __init__(self, scores, *, baseline=0.8, metrics_by_candidate=None, throughputs=None, protocol="v1"):
        self.scores = scores
        self.baseline = baseline
        self.metrics_by_candidate = metrics_by_candidate or {}
        self.throughputs = throughputs or {}
        self.protocol = protocol
        self.calls = []

    def __call__(self, model_path, *, output_dir, eval_args):
        del output_dir, eval_args
        path = Path(model_path)
        self.calls.append(str(path))
        if path.name == "quantized":
            candidate_id = path.parent.name
            name = candidate_id.split("--", 1)[0]
            score = self.scores[name]
            metric = self.metrics_by_candidate.get(name)
            throughput = self.throughputs.get(name)
            details = {"throughput_protocol": self.protocol} if self.protocol is not None else {}
        else:
            score = self.baseline
            metric = None
            throughput = None
            details = {}
        metric = metric or {
            "metric": "acc,none",
            "score": score,
            "num_samples": 100,
            "sample_fingerprint": "f" * 64,
        }
        return EvaluationResult(
            score=score,
            metrics={"task": metric},
            throughput=throughput,
            details=details,
        )


def qda_reference(tmp_path, plan=None):
    prompts = tmp_path / "qda-prompts.jsonl"
    prompts.write_text('{"prompt":"hello"}\n')
    config = QdaReferenceConfig(prompts=prompts, self_check_max_kl=0.01)
    return (
        QdaReference(
            status="available",
            source=plan.model if plan is not None else "test/model",
            revision="local",
            source_fingerprint=plan.inspection.source_fingerprint if plan is not None else "1" * 64,
            prompts_sha256=sha256_bytes(prompts.read_bytes()),
            content_sha256="2" * 64,
            tokenizer_sha256="3" * 64,
            qda_version="fake-qda",
            vllm_version="fake-vllm",
            tp=1,
            domains=("general",),
            domain_tokens={"general": 100},
            self_check_kl_nats=0.001,
            config=config,
        ),
        config,
    )


class FakeQdaScorer:
    def __init__(self, reference, *, prepare_error=None, identity_mismatch=False):
        self.reference = reference
        self.prepare_error = prepare_error
        self.identity_mismatch = identity_mismatch
        self.calls = []

    def prepare_reference(self, source, *, config, output_dir):
        del source, config, output_dir
        if self.prepare_error:
            raise RuntimeError(self.prepare_error)
        return self.reference

    def score(self, checkpoint, *, reference, output_dir):
        del output_dir
        self.calls.append(checkpoint)
        candidate_id = Path(checkpoint).parent.name
        name = candidate_id.split("--", 1)[0]
        return QdaResult(
            status="measured",
            kl_nats={"w4a16": 0.1, "w8a16": 0.2, "extra": 0.3}[name],
            domains_kl_nats={"general": {"w4a16": 0.1, "w8a16": 0.2, "extra": 0.3}[name]},
            flip_rate=0.01,
            tokens=100,
            score_sha256="4" * 64,
            reference_content_sha256=("9" * 64) if self.identity_mismatch else reference.content_sha256,
            tokenizer_sha256=reference.tokenizer_sha256,
            kernels={"dense": "fake"},
            elapsed_s=0.5,
            reason=None,
        )


def make_plan(tmp_path, selected_candidates=None, **config_kwargs):
    model = write_checkpoint(tmp_path / "model")
    analysis = inspect_autoround_model(str(model))
    selected_candidates = selected_candidates or candidates()
    config = SweepConfig(
        output_dir=tmp_path / "sweep",
        evaluation_id=config_kwargs.pop("evaluation_id", "test-eval-v1"),
        **config_kwargs,
    )
    plan = plan_autoround_sweep(str(model), selected_candidates, config=config, analysis=analysis)
    return plan, analysis


def test_plan_is_deterministic_and_does_not_create_output(tmp_path):
    plan, _ = make_plan(tmp_path)
    assert len(plan.plan_id) == 64
    assert len(plan.candidates) == 2
    assert not (tmp_path / "sweep").exists()
    again = plan_autoround_sweep(
        plan.model,
        plan.candidates,
        config=plan.config,
        analysis=plan.inspection,
    )
    assert again.plan_id == plan.plan_id


def test_plan_deduplicates_configs_and_rejects_name_conflict(tmp_path):
    model = write_checkpoint(tmp_path / "model")
    analysis = inspect_autoround_model(str(model))
    config = SweepConfig(output_dir=tmp_path / "sweep", evaluation_id="test")
    first = AutoRoundCandidate("one", {"scheme": "W4A16"})
    second = AutoRoundCandidate("two", {"scheme": "W4A16"})
    plan = plan_autoround_sweep(str(model), [first, second], config=config, analysis=analysis)
    assert len(plan.candidates) == 1
    with pytest.raises(SweepPlanError, match="different configs"):
        plan_autoround_sweep(
            str(model),
            [AutoRoundCandidate("same", {"scheme": "W4A16"}), AutoRoundCandidate("same", {"scheme": "W8A16"})],
            config=config,
            analysis=analysis,
        )


def test_plan_rejects_analysis_drift(tmp_path):
    plan, analysis = make_plan(tmp_path)
    drifted = replace(analysis, source_fingerprint="0" * 64)
    with pytest.raises(SweepPlanError, match="fingerprint"):
        plan_autoround_sweep(plan.model, plan.candidates, config=plan.config, analysis=drifted)


def test_baseline_is_evaluated_once_and_candidates_are_selected(tmp_path):
    plan, _ = make_plan(tmp_path)
    eval_fn = FakeEval({"w4a16": 0.81, "w8a16": 0.79})
    report = execute_sweep(plan, eval_fn=eval_fn, quantize_executor=FakeExecutor())
    assert report.status == "completed"
    assert report.selection.status == "selected"
    assert report.selection.best_candidate == plan.candidates[0].candidate_id
    assert len([path for path in eval_fn.calls if path.endswith("quantized")]) == 2
    assert len([path for path in eval_fn.calls if not path.endswith("quantized")]) == 1
    assert (plan.config.output_dir / "baselines").is_dir()


def test_baseline_cache_is_reused_across_sweeps(tmp_path):
    shared_cache = tmp_path / "baselines"
    plan, _ = make_plan(tmp_path, baseline_cache_dir=shared_cache)
    first_eval = FakeEval({"w4a16": 0.81, "w8a16": 0.79})
    execute_sweep(plan, eval_fn=first_eval, quantize_executor=FakeExecutor())
    second_plan = replace(
        plan,
        config=replace(plan.config, output_dir=tmp_path / "sweep2", baseline_cache_dir=shared_cache),
    )
    second_eval = FakeEval({"w4a16": 0.81, "w8a16": 0.79})
    execute_sweep(second_plan, eval_fn=second_eval, quantize_executor=FakeExecutor())
    assert len([path for path in second_eval.calls if path.endswith("quantized")]) == 2
    assert len([path for path in second_eval.calls if not path.endswith("quantized")]) == 0


def test_failure_isolation_keeps_valid_winner(tmp_path):
    plan, _ = make_plan(tmp_path)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(failures=("w4a16",)),
    )
    assert report.status == "completed"
    failed = report.candidates[0]
    assert failed.state == "failed"
    assert failed.stage == "quantize"
    assert report.selection.best_candidate == plan.candidates[1].candidate_id


def test_resume_skips_done_candidates(tmp_path):
    plan, _ = make_plan(tmp_path)
    executor = FakeExecutor()
    eval_fn = FakeEval({"w4a16": 0.81, "w8a16": 0.79})
    execute_sweep(plan, eval_fn=eval_fn, quantize_executor=executor)
    calls = (len(executor.calls), len(eval_fn.calls))
    resumed_eval = FakeEval({"w4a16": 0.1, "w8a16": 0.1})
    report = execute_sweep(
        replace(plan, config=replace(plan.config, resume=True)),
        eval_fn=resumed_eval,
        quantize_executor=FakeExecutor(),
    )
    assert (len(executor.calls), len(eval_fn.calls)) == calls
    assert resumed_eval.calls == []
    assert report.selection.best_candidate == plan.candidates[0].candidate_id


def test_resume_rejects_plan_drift(tmp_path):
    plan, _ = make_plan(tmp_path)
    execute_sweep(plan, eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}), quantize_executor=FakeExecutor())
    changed = plan_autoround_sweep(
        plan.model,
        plan.candidates,
        config=replace(plan.config, evaluation_id="other-eval", resume=True),
        analysis=plan.inspection,
    )
    with pytest.raises(SweepResumeError, match="plan_id"):
        execute_sweep(changed, eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}), quantize_executor=FakeExecutor())


def test_retry_failed_records_attempt_history(tmp_path):
    plan, _ = make_plan(tmp_path)
    execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(failures=("w4a16",)),
    )
    resumed = replace(plan, config=replace(plan.config, resume=True))
    report = execute_sweep(
        resumed,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(),
    )
    result = report.candidates[0]
    assert result.state == "done"
    assert result.attempt == 2
    assert len(result.attempt_history) == 1
    assert result.attempt_history[0].result_path.endswith("attempt-1.json")


def test_budget_marks_remaining_candidates_skipped(tmp_path):
    from inc_auto_quant import SweepBudget

    plan, _ = make_plan(
        tmp_path,
        selected_candidates=candidates() + [AutoRoundCandidate("extra", {"scheme": "MXFP4"})],
        budget=SweepBudget(max_candidates=1),
    )
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79, "extra": 0.9}),
        quantize_executor=FakeExecutor(),
    )
    assert [result.state for result in report.candidates] == ["done", "skipped_budget", "skipped_budget"]
    assert report.selection.best_candidate == plan.candidates[0].candidate_id


def test_no_gain_patience_stops_sweep(tmp_path):
    from inc_auto_quant import SweepBudget

    plan, _ = make_plan(
        tmp_path,
        selected_candidates=candidates() + [AutoRoundCandidate("extra", {"scheme": "MXFP4"})],
        budget=SweepBudget(min_gain=0, no_gain_patience=1),
    )
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.8, "w8a16": 0.8, "extra": 0.9}),
        quantize_executor=FakeExecutor(),
    )
    assert report.candidates[2].state == "skipped_budget"


def test_no_eligible_candidate_is_inconclusive(tmp_path):
    plan, _ = make_plan(tmp_path, tolerable_loss=0.02)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.1, "w8a16": 0.1}, baseline=0.9),
        quantize_executor=FakeExecutor(),
    )
    assert report.selection.status == "inconclusive"
    assert report.selection.best_candidate is None


def test_incomparable_metrics_are_inconclusive(tmp_path):
    plan, _ = make_plan(tmp_path)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval(
            {"w4a16": 0.81, "w8a16": 0.79},
            metrics_by_candidate={
                "w4a16": {
                    "metric": "acc,none",
                    "score": 0.81,
                    "num_samples": 101,
                    "sample_fingerprint": "f" * 64,
                }
            },
        ),
        quantize_executor=FakeExecutor(),
    )
    assert report.candidates[0].gate == "INCONCLUSIVE"
    assert report.selection.best_candidate == plan.candidates[1].candidate_id


def test_tolerable_loss_none_is_ungated_and_skips_baseline_eval(tmp_path):
    plan, _ = make_plan(tmp_path, tolerable_loss=None)
    eval_fn = FakeEval({"w4a16": 0.1, "w8a16": 0.2}, baseline=0.9)
    report = execute_sweep(
        plan,
        eval_fn=eval_fn,
        quantize_executor=FakeExecutor(),
    )
    assert report.candidates[0].gate is None
    assert report.selection.best_candidate == plan.candidates[1].candidate_id
    assert all(path.endswith("quantized") for path in eval_fn.calls)


def test_lower_is_better_perplexity_gating_selection_and_patience(tmp_path):
    cand_list = [
        AutoRoundCandidate("ppl_mid", {"scheme": "W8A16"}),
        AutoRoundCandidate("ppl_best", {"scheme": "MXFP8"}),
        AutoRoundCandidate("ppl_bad", {"scheme": "W4A16"}),
    ]
    plan, _ = make_plan(
        tmp_path,
        selected_candidates=cand_list,
        tolerable_loss=0.02,
        budget=SweepBudget(min_gain=0.05, no_gain_patience=2),
    )

    class PerplexityEval:
        def __call__(self, model_path, *, output_dir, eval_args):
            del output_dir, eval_args
            scores = {"ppl_mid": 10.15, "ppl_best": 10.05, "ppl_bad": 12.5}
            val = 10.0
            for key, cand_val in scores.items():
                if f"/{key}--" in model_path:
                    val = cand_val
                    break
            return EvaluationResult(
                val,
                {
                    "wikitext": {
                        "metric": "word_perplexity,none",
                        "score": val,
                        "num_samples": 100,
                        "sample_fingerprint": "fp",
                    }
                },
            )

    report = execute_sweep(plan, eval_fn=PerplexityEval(), quantize_executor=FakeExecutor())
    by_id = {r.candidate_id: r for r in report.candidates}
    assert by_id[cand_list[0].candidate_id].gate == "GO"
    assert by_id[cand_list[1].candidate_id].gate == "GO"
    assert by_id[cand_list[2].candidate_id].gate == "NO-GO"
    assert report.selection.best_candidate == cand_list[1].candidate_id


def test_prune_isolates_single_quantize_failure_without_full_eval_collapse(tmp_path):
    extra = [
        AutoRoundCandidate("w4a16", {"scheme": "W4A16"}),
        AutoRoundCandidate("broken", {"scheme": "NVFP4"}),
        AutoRoundCandidate("mxfp4", {"scheme": "MXFP4"}),
        AutoRoundCandidate("w8a16", {"scheme": "W8A16"}),
    ]
    plan, ref, _ = make_prune_plan(tmp_path, selected_candidates=extra, protected=("w8a16",))
    eval_fn = FakeEval({"w4a16": 0.82, "mxfp4": 0.75, "w8a16": 0.80})
    report = execute_sweep(
        plan,
        eval_fn=eval_fn,
        quantize_executor=FakeExecutor(failures={extra[1].name}),
        qda_scorer=FakeQdaScorer(ref),
    )
    assert report.coverage == "shortlisted"
    by_id = {r.candidate_id: r for r in report.candidates}
    assert by_id[extra[1].candidate_id].state == "failed"
    assert by_id[extra[2].candidate_id].state == "deferred"
    assert report.selection.best_candidate == extra[0].candidate_id


def test_accuracy_then_throughput_and_protocol_check(tmp_path):
    plan, _ = make_plan(tmp_path, selection="accuracy_then_throughput")
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.8, "w8a16": 0.8}, throughputs={"w4a16": 10, "w8a16": 20}),
        quantize_executor=FakeExecutor(),
    )
    assert report.selection.best_candidate == plan.candidates[1].candidate_id

    missing = execute_sweep(
        plan,
        eval_fn=FakeEval(
            {"w4a16": 0.8, "w8a16": 0.8},
            throughputs={"w4a16": 10, "w8a16": 20},
            protocol=None,
        ),
        quantize_executor=FakeExecutor(),
    )
    assert missing.selection.status == "inconclusive"


def test_select_best_is_pure_and_order_stable():
    def result(candidate_id, score, gate="GO"):
        return type(
            "R",
            (),
            {
                "candidate_id": candidate_id,
                "state": "done",
                "complete": True,
                "gate": gate,
                "evaluation": EvaluationResult(
                    score,
                    {"task": {"metric": "acc", "score": score, "num_samples": 1, "sample_fingerprint": None}},
                ),
                "reason": "",
                "error": None,
            },
        )()

    selection = select_best([result("b", 0.8), result("a", 0.8)], plan_order=["a", "b"])
    assert selection.best_candidate == "a"
    assert selection.status == "selected"


def test_plan_and_report_validate_against_schemas(tmp_path):
    plan, _ = make_plan(tmp_path)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(),
    )
    validate_schema("plan", plan.to_dict())
    validate_schema("sweep_report", report.to_dict())
    validate_schema("candidate_result", report.candidates[0].to_dict())
    validate_schema("evaluation_result", report.candidates[0].evaluation.to_dict())


def test_artifacts_and_report_are_recorded(tmp_path):
    plan, _ = make_plan(tmp_path)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(),
    )
    store = ArtifactStore(plan.config.output_dir)
    assert store.record("plan.json") is not None
    assert store.record("sweep_report.json") is not None
    assert store.record(f"candidates/{plan.candidates[0].candidate_id}/result.json") is not None
    assert store.read_json("sweep_report.json")[0] == report.to_dict()
    assert store.verify_all() == []


def test_malformed_qda_policy_is_rejected(tmp_path):
    from inc_auto_quant import QdaPolicyError

    plan, _ = make_plan(tmp_path)
    plan = replace(plan, config=replace(plan.config, qda={"mode": "observe"}))
    with pytest.raises(QdaPolicyError, match="invalid QDA policy"):
        execute_sweep(plan, eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}), quantize_executor=FakeExecutor())


def test_observe_attaches_qda_and_keeps_formal_selection(tmp_path):
    ref, config = qda_reference(tmp_path)
    policy = QdaPolicy(reference=config, mode="observe", top_k=1, per_domain=1)
    plan, _ = make_plan(tmp_path, qda=policy)
    validate_schema("plan", plan.to_dict())
    ref = replace(ref, source_fingerprint=plan.inspection.source_fingerprint)
    scorer = FakeQdaScorer(ref)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(),
        qda_scorer=scorer,
    )
    assert len(scorer.calls) == 2
    assert all(result.qda.status == "measured" for result in report.candidates)
    assert report.selection.best_candidate == plan.candidates[0].candidate_id
    store = ArtifactStore(plan.config.output_dir)
    assert store.record("qda/reference.json") is not None
    assert store.record("qda_cost.json") is not None
    cost = store.read_json("qda_cost.json")[0]
    assert cost["scored_candidates"] == 2
    assert cost["formally_evaluated_candidates"] == 2
    assert cost["reference_tokens"] == 100
    assert cost["scoring_elapsed_s"] >= 0
    assert cost["formal_eval_elapsed_s"] >= 0


def test_observe_qda_failure_does_not_change_formal_evaluation(tmp_path):
    ref, config = qda_reference(tmp_path)
    policy = QdaPolicy(reference=config, mode="observe", top_k=1, per_domain=1)
    plan, _ = make_plan(tmp_path, qda=policy)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(),
        qda_scorer=FakeQdaScorer(ref, prepare_error="qda executable missing"),
    )
    assert all(result.qda.status == "unavailable" for result in report.candidates)
    assert report.selection.best_candidate == plan.candidates[0].candidate_id
    store = ArtifactStore(plan.config.output_dir)
    assert store.record("qda/reference_error.json") is not None


def test_observe_identity_mismatch_is_rejected_but_eval_continues(tmp_path):
    ref, config = qda_reference(tmp_path)
    policy = QdaPolicy(reference=config, mode="observe", top_k=1, per_domain=1)
    plan, _ = make_plan(tmp_path, qda=policy)
    ref = replace(ref, source_fingerprint=plan.inspection.source_fingerprint)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(),
        qda_scorer=FakeQdaScorer(ref, identity_mismatch=True),
    )
    assert all(result.qda.status == "unavailable" for result in report.candidates)
    assert report.selection.best_candidate == plan.candidates[0].candidate_id


def make_prune_plan(tmp_path, selected_candidates=None, protected=("w8a16",), fallback="full_eval"):
    validation_path = tmp_path / "qda-validation.json"
    ref, config = qda_reference(tmp_path)
    selected_candidates = selected_candidates or candidates()
    protected_names = set(protected)
    protected_ids = tuple(
        candidate.candidate_id for candidate in selected_candidates if candidate.name in protected_names
    )
    policy = QdaPolicy(
        reference=config,
        mode="prune",
        top_k=1,
        per_domain=1,
        protected_candidates=protected_ids,
        fallback=fallback,
        validation_report=validation_path,
    )
    plan, _ = make_plan(tmp_path, selected_candidates=selected_candidates, qda=policy)
    ref = replace(ref, source_fingerprint=plan.inspection.source_fingerprint)
    from inc_auto_quant import validation_for

    validation = validation_for(
        policy=policy,
        reference=ref,
        plan=plan,
        observed={"winner_retention": 1.0, "near_winner_retention": 1.0, "protected_retention": 1.0},
        thresholds={"winner_retention": 1.0, "near_winner_retention": 0.8, "protected_retention": 1.0},
        evidence=({"kind": "formal_eval", "path": "eval.json", "sha256": "4" * 64},),
        costs={"cold_s": 1.0, "warm_s": 2.0},
        long_generation={"checked": True, "risk": "low"},
    )
    validation_path.write_text(json.dumps(validation.to_dict()))
    return plan, ref, validation


def test_prune_shortlists_protected_and_publishes_best_recipe(tmp_path):
    plan, ref, validation = make_prune_plan(
        tmp_path,
        selected_candidates=candidates() + [AutoRoundCandidate("extra", {"scheme": "MXFP4"})],
    )
    scorer = FakeQdaScorer(ref)
    eval_fn = FakeEval({"w4a16": 0.81, "w8a16": 0.79, "extra": 0.9})
    report = execute_sweep(
        plan,
        eval_fn=eval_fn,
        quantize_executor=FakeExecutor(),
        qda_scorer=scorer,
    )
    assert report.coverage == "shortlisted"
    assert report.selection.best_candidate == plan.candidates[0].candidate_id
    states = {result.candidate_id: result.state for result in report.candidates}
    assert states[plan.candidates[0].candidate_id] == "done"
    assert states[plan.candidates[1].candidate_id] == "done"
    assert states[plan.candidates[2].candidate_id] == "deferred"
    assert len([path for path in eval_fn.calls if path.endswith("quantized")]) == 2
    store = ArtifactStore(plan.config.output_dir)
    assert store.record("shortlist.json") is not None
    assert store.record("best_recipe.json") is not None
    best = store.read_json("best_recipe.json")[0]
    assert best["coverage"] == "shortlisted"
    assert best["validation_sha256"] == validation.validation_id


def test_prune_requires_matching_validation(tmp_path):
    from inc_auto_quant import QdaValidationError

    plan, ref, validation = make_prune_plan(tmp_path)
    validation_path = plan.config.qda.validation_report
    tampered = dict(validation.to_dict())
    tampered["policy_sha256"] = "0" * 64
    tampered["validation_id"] = ""
    validation_path.write_text(json.dumps(tampered))
    with pytest.raises(QdaValidationError):
        execute_sweep(
            plan,
            eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
            quantize_executor=FakeExecutor(),
            qda_scorer=FakeQdaScorer(ref),
        )


def test_prune_reference_failure_falls_back_to_full_eval(tmp_path):
    plan, ref, _ = make_prune_plan(tmp_path)
    eval_fn = FakeEval({"w4a16": 0.81, "w8a16": 0.79})
    report = execute_sweep(
        plan,
        eval_fn=eval_fn,
        quantize_executor=FakeExecutor(),
        qda_scorer=FakeQdaScorer(ref, prepare_error="qda missing"),
    )
    assert report.coverage == "full"
    assert len([path for path in eval_fn.calls if path.endswith("quantized")]) == 2
    store = ArtifactStore(plan.config.output_dir)
    assert store.record("shortlist.json") is not None
    assert store.record("best_recipe.json") is not None


def test_prune_reference_failure_honors_fail_fallback(tmp_path):
    from inc_auto_quant import SweepError

    plan, ref, _ = make_prune_plan(tmp_path, fallback="fail")
    with pytest.raises(SweepError, match="reference unavailable"):
        execute_sweep(
            plan,
            eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
            quantize_executor=FakeExecutor(),
            qda_scorer=FakeQdaScorer(ref, prepare_error="qda missing"),
        )


def test_prune_requires_protected_anchor(tmp_path):
    from inc_auto_quant import SweepError

    plan, ref, _ = make_prune_plan(tmp_path, protected=())
    with pytest.raises(SweepError, match="protected anchor"):
        execute_sweep(
            plan,
            eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
            quantize_executor=FakeExecutor(),
            qda_scorer=FakeQdaScorer(ref),
        )


def test_prune_identity_mismatch_falls_back_full(tmp_path):
    plan, ref, _ = make_prune_plan(tmp_path)
    report = execute_sweep(
        plan,
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=FakeExecutor(),
        qda_scorer=FakeQdaScorer(ref, identity_mismatch=True),
    )
    assert report.coverage == "full"
    assert report.selection.best_candidate == plan.candidates[0].candidate_id
