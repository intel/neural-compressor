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
import struct
from pathlib import Path

import pytest
from inc_auto_quant import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_PENDING_APPROVAL,
    AutoQuantConfig,
    AutoQuantWorkflow,
    Candidate,
    EvaluationResult,
    PreflightReport,
    QdaPolicy,
    QdaReferenceConfig,
    ServingSpec,
    WorkflowError,
    WorkflowPermissions,
    execute_sweep,
    inspect_autoround_model,
    plan_sweep,
)
from inc_auto_quant.backends.autoround import QuantizationResult
from inc_auto_quant.capabilities import DeclaredCapabilityProbe
from inc_auto_quant.cli import main as cli_main
from inc_auto_quant.contracts import config_sha256, sha256_bytes
from inc_auto_quant.engine import HardwareInfo, PreflightCheck, SoftwareInfo
from inc_auto_quant.gc import candidate_has_weights
from inc_auto_quant.prune import execute_prune
from inc_auto_quant.qda import QdaReference, QdaResult
from inc_auto_quant.sweep import SweepConfig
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
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [len(payload), len(payload) + len(data)],
        }
        payload += data
    raw = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(raw)) + raw + payload


def write_checkpoint(root, payload_size=256):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    name = "model.layers.0.self_attn.q_proj.weight"
    data = make_safetensors([(name, "U8", (payload_size,), b"\0" * payload_size)])
    (root / "model.safetensors").write_bytes(data)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": float(payload_size)}, "weight_map": {name: "model.safetensors"}})
    )
    return root


def eval_res(score: float) -> EvaluationResult:
    return EvaluationResult(
        score=score,
        metrics={"acc": {"metric": "acc,none", "score": score, "num_samples": 100}},
    )


class FakePreflightProbe:
    def __init__(self, status="passed"):
        self.status = status

    def run(self, spec, inspection, *, tp_size=1):
        del spec, inspection
        return PreflightReport(
            status=self.status,
            checks=(PreflightCheck("gpu", self.status, "synthetic"),),
            hardware=HardwareInfo(gpu_model="B200", gpu_count=1, tensor_parallel_size=tp_size),
            software=SoftwareInfo(auto_round_version="0.18.0", inc_adapter_version="0.1.0"),
        )


class FakeQuantizeExecutor:
    def __init__(self, payload_size=256):
        self.payload_size = payload_size
        self.calls = []

    def run(self, model, candidate, *, candidate_dir, plan):
        del plan
        self.calls.append(candidate.candidate_id)
        out = write_checkpoint(Path(candidate_dir) / "quantized", payload_size=self.payload_size)
        digest = config_sha256(candidate.config)
        return QuantizationResult(
            model=str(model),
            output_dir=out,
            resolved_model_path=out,
            export_format=str(candidate.config.get("export_format", "auto_round")),
            layer_config={},
            resolved_recipe=candidate.config.get("recipe"),
            auto_round_version="0.18.0",
            reloading=False,
            requested_config_sha256=digest,
            resolved_config_sha256=digest,
        )


class FakeQdaScorer:
    def __init__(self, kl_by_name):
        self.kl_by_name = dict(kl_by_name)

    def prepare_reference(self, source, *, config, output_dir):
        analysis = inspect_autoround_model(source)
        prompts_path = Path(config.prompts)
        return QdaReference(
            status="available",
            source=str(source),
            revision=analysis.revision,
            source_fingerprint=analysis.source_fingerprint,
            prompts_sha256=sha256_bytes(prompts_path.read_bytes()),
            content_sha256="2" * 64,
            tokenizer_sha256="3" * 64,
            qda_version="0.1.0",
            vllm_version="0.14.0",
            tp=config.tp,
            domains=("general",),
            domain_tokens={"general": 32},
            self_check_kl_nats=0.0001,
            config=config,
            path=str(output_dir),
        )

    def score(self, checkpoint, *, reference, output_dir):
        del output_dir
        cid = Path(checkpoint).parent.name
        name = cid.split("--", 1)[0]
        kl = self.kl_by_name[name]
        return QdaResult(
            status="measured",
            kl_nats=kl,
            domains_kl_nats={"general": kl},
            flip_rate=0.01,
            tokens=32,
            score_sha256="5" * 64,
            reference_content_sha256=reference.content_sha256,
            tokenizer_sha256=reference.tokenizer_sha256,
            kernels={"linear": "marlin"},
            elapsed_s=0.1,
            reason=None,
        )


def test_candidate_order_and_qda_auto_bypass(tmp_path):
    model_dir = write_checkpoint(tmp_path / "model")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt":"hi"}\n')
    spec = AutoQuantConfig(
        model=str(model_dir),
        workdir=str(tmp_path / "run"),
        schemes=("W4A16", "W8A16"),
        ignore_layers=("lm_head", "custom_gate"),
        qda=QdaPolicy(
            reference=QdaReferenceConfig(prompts=prompts),
            mode="prune",
            top_k=4,
            require_validation=False,
        ),
    )
    engine = AutoQuantWorkflow(
        spec.workdir,
        preflight_probe=FakePreflightProbe(),
        capability_probe=DeclaredCapabilityProbe(),
    )
    plan = engine.plan(spec)

    # W8A16 (8-bit mild) must precede W4A16 (4-bit aggressive) in funnel order.
    schemes = [cand.config.get("scheme") for cand in plan.sweep_plan.candidates]
    w8_indices = [idx for idx, s in enumerate(schemes) if s == "W8A16"]
    w4_indices = [idx for idx, s in enumerate(schemes) if s == "W4A16"]
    assert w8_indices and w4_indices
    assert max(w8_indices) < min(w4_indices)

    for cand in plan.sweep_plan.candidates:
        ignore = set(str(cand.config.get("ignore_layers", "")).split(","))
        assert {"lm_head", "custom_gate"}.issubset(ignore)

    # Since candidate count <= top_k (or if top_k >= count), verify auto-bypass when count <= top_k:
    explicit_two = AutoQuantConfig(
        model=str(model_dir),
        workdir=str(tmp_path / "run2"),
        candidates=(
            Candidate("c1", {"scheme": "W8A16", "export_format": "auto_round"}),
            Candidate("c2", {"scheme": "W4A16", "export_format": "auto_round"}),
        ),
        qda=QdaPolicy(
            reference=QdaReferenceConfig(prompts=prompts),
            mode="prune",
            top_k=3,
            require_validation=False,
        ),
    )
    plan2 = AutoQuantWorkflow(
        explicit_two.workdir,
        preflight_probe=FakePreflightProbe(),
        capability_probe=DeclaredCapabilityProbe(),
    ).plan(explicit_two)
    assert plan2.sweep_plan.config.qda is None
    assert "auto-bypassed" in (plan2.qda_bypassed_reason or "")


def test_streaming_checkpoint_gc_bounds_live_weights_and_preserves_metadata(tmp_path):
    model_dir = write_checkpoint(tmp_path / "model")
    cands = [
        Candidate("c1", {"scheme": "W8A16", "iters": 0, "model_free": True, "export_format": "auto_round"}),
        Candidate("c2", {"scheme": "W8A16", "iters": 1, "model_free": False, "export_format": "auto_round"}),
        Candidate("c3", {"scheme": "W4A16", "iters": 1, "model_free": False, "export_format": "auto_round"}),
        Candidate("c4", {"scheme": "W4A16", "iters": 2, "model_free": False, "export_format": "auto_round"}),
    ]
    scores = {
        str(model_dir): 0.80,
        cands[0].candidate_id: 0.75,  # fails gate (loss 0.05 > 0.02) -> immediately GC'd!
        cands[1].candidate_id: 0.79,  # passes gate -> becomes leader
        cands[2].candidate_id: 0.795,  # beats c2 -> c2 immediately GC'd!
        cands[3].candidate_id: 0.785,  # worse than c3 -> c4 immediately GC'd!
    }
    peak_live_checkpoints = 0
    sweep_dir = tmp_path / "sweep"

    def eval_fn(target, eval_args, **_kwargs):
        del eval_args
        nonlocal peak_live_checkpoints
        candidates_root = sweep_dir / "candidates"
        if candidates_root.is_dir():
            live = sum(1 for p in candidates_root.iterdir() if p.is_dir() and candidate_has_weights(sweep_dir, p.name))
            peak_live_checkpoints = max(peak_live_checkpoints, live)
        key = str(model_dir) if Path(target) == model_dir else Path(target).parent.name
        return eval_res(scores[key])

    plan = plan_sweep(
        model_dir,
        cands,
        config=SweepConfig(
            output_dir=sweep_dir,
            evaluation_id="eval:v1",
            tolerable_loss=0.02,
            checkpoint_retention="best_only",
        ),
    )
    report = execute_sweep(plan, eval_fn=eval_fn, quantize_executor=FakeQuantizeExecutor(payload_size=1024))

    assert report.selection.best_candidate == cands[2].candidate_id
    # Streaming GC guarantees at most 2 checkpoints exist concurrently during evaluation (leader + active candidate).
    assert peak_live_checkpoints <= 2

    # At sweep end, ONLY the winner retains .safetensors weights; all others keep metadata + gc_receipt.json.
    for cand in cands:
        cid = cand.candidate_id
        has_weights = candidate_has_weights(sweep_dir, cid)
        cand_dir = sweep_dir / "candidates" / cid
        assert (cand_dir / "result.json").is_file()
        if cid == report.selection.best_candidate:
            assert has_weights is True
        else:
            assert has_weights is False
            assert (cand_dir / "gc_receipt.json").is_file()
            assert (cand_dir / "quantized" / "config.json").is_file()

    gc_summary = json.loads((sweep_dir / "gc_summary.json").read_text())
    assert gc_summary["reclaimed_bytes"] >= 3 * 1024


def test_stop_on_first_pass_halts_after_first_passing_candidate(tmp_path):
    model_dir = write_checkpoint(tmp_path / "model")
    cands = [
        Candidate("mild", {"scheme": "W8A16", "export_format": "auto_round"}),
        Candidate("mid", {"scheme": "W4A16", "iters": 1, "export_format": "auto_round"}),
        Candidate("heavy", {"scheme": "W4A16", "iters": 200, "export_format": "auto_round"}),
    ]
    executor = FakeQuantizeExecutor()

    def eval_fn(target, eval_args=None, **_kwargs):
        del eval_args
        if Path(target) == model_dir:
            return eval_res(0.80)
        return eval_res(0.795)

    plan = plan_sweep(
        model_dir,
        cands,
        config=SweepConfig(
            output_dir=tmp_path / "sweep",
            evaluation_id="eval:v1",
            tolerable_loss=0.02,
            stop_on_first_pass=True,
        ),
    )
    report = execute_sweep(plan, eval_fn=eval_fn, quantize_executor=executor)
    assert report.selection.best_candidate == cands[0].candidate_id
    # Only the first candidate was quantized; remaining funnel candidates were skipped!
    assert executor.calls == [cands[0].candidate_id]
    assert [r.state for r in report.candidates] == ["done", "skipped_budget", "skipped_budget"]


def test_practical_zero_base_qda_prune_reclaims_pruned_weights_before_formal_eval(tmp_path):
    model_dir = write_checkpoint(tmp_path / "model")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt":"hello"}\n')
    cands = [
        Candidate("anchor", {"scheme": "W8A16", "export_format": "auto_round"}),
        Candidate("good", {"scheme": "W4A16", "iters": 1, "export_format": "auto_round"}),
        Candidate("bad1", {"scheme": "W4A16", "iters": 2, "export_format": "auto_round"}),
        Candidate("bad2", {"scheme": "W4A16", "iters": 3, "export_format": "auto_round"}),
    ]
    qda_policy = QdaPolicy(
        reference=QdaReferenceConfig(prompts=prompts),
        mode="prune",
        top_k=2,
        per_domain=2,
        protected_candidates=(cands[0].candidate_id,),
        require_validation=False,
    )
    sweep_dir = tmp_path / "prune_sweep"
    plan = plan_sweep(
        model_dir,
        cands,
        config=SweepConfig(
            output_dir=sweep_dir,
            evaluation_id="eval:v1",
            tolerable_loss=0.02,
            qda=qda_policy,
            checkpoint_retention="best_only",
        ),
    )
    eval_calls = []

    def eval_fn(target, eval_args=None, **_kwargs):
        del eval_args
        if Path(target) == model_dir:
            return eval_res(0.80)
        cid = Path(target).parent.name
        eval_calls.append(cid)
        if cid == cands[1].candidate_id:
            # Verify bad1 and bad2 weights were ALREADY reclaimed BEFORE good's formal eval runs!
            assert not candidate_has_weights(sweep_dir, cands[2].candidate_id)
            assert not candidate_has_weights(sweep_dir, cands[3].candidate_id)
            return eval_res(0.795)
        return eval_res(0.790)

    scorer = FakeQdaScorer({"anchor": 0.01, "good": 0.02, "bad1": 0.50, "bad2": 0.80})
    report = execute_prune(
        plan,
        eval_fn=eval_fn,
        quantize_executor=FakeQuantizeExecutor(payload_size=512),
        qda_scorer=scorer,
    )
    assert report.selection.best_candidate == cands[1].candidate_id
    assert eval_calls == [cands[0].candidate_id, cands[1].candidate_id]
    assert (sweep_dir / "best_recipe.json").is_file()
    assert candidate_has_weights(sweep_dir, cands[1].candidate_id)
    assert not candidate_has_weights(sweep_dir, cands[0].candidate_id)


def test_pending_approval_exit_20_and_cli_resume_and_gc(tmp_path, capsys):
    model_dir = write_checkpoint(tmp_path / "model")
    workdir = tmp_path / "workflow_run"
    spec = AutoQuantConfig(
        model=str(model_dir),
        workdir=str(workdir),
        candidates=(
            Candidate("c1", {"scheme": "W8A16", "export_format": "auto_round"}),
            Candidate("c2", {"scheme": "W4A16", "export_format": "auto_round"}),
        ),
        evaluation_id="eval:v1",
        serving=ServingSpec(trust_remote_code=True),
        permissions=WorkflowPermissions(allow_trust_remote_code=False, approval_policy="gated"),
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec.to_dict()), encoding="utf-8")
    validate_schema("quant_run_spec", spec.to_dict())

    def eval_fn(target, eval_args=None, **_kwargs):
        del eval_args
        if Path(target) == model_dir:
            return eval_res(0.80)
        return eval_res(0.795)

    engine = AutoQuantWorkflow(
        workdir,
        preflight_probe=FakePreflightProbe(),
        capability_probe=DeclaredCapabilityProbe(),
        quantize_executor=FakeQuantizeExecutor(payload_size=512),
        eval_fn=eval_fn,
    )

    paused = engine.run(spec)
    assert paused.status == "paused_approval"
    assert paused.exit_code == EXIT_PENDING_APPROVAL
    validate_schema("workflow_report", paused.to_dict())

    pending_payload = json.loads(Path(paused.pending_approval_path).read_text(encoding="utf-8"))
    validate_schema("pending_approval", pending_payload)
    approval_id = pending_payload["approval_id"]

    # Wrong approval_id is rejected
    with pytest.raises(WorkflowError, match="approval_id mismatch"):
        engine.resume(approve="0" * 64)

    # Approve and complete
    completed = engine.resume(approve=approval_id)
    assert completed.status == "completed"
    assert completed.exit_code == EXIT_OK
    assert completed.best_candidate is not None
    validate_schema("workflow_report", completed.to_dict())

    # CLI inspect, status, and gc subcommands
    assert cli_main(["inspect", "--model", str(model_dir)]) == EXIT_OK
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["status"] == "resolved"

    assert cli_main(["status", "--workdir", str(workdir)]) == EXIT_OK
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["report"]["status"] == "completed"

    assert cli_main(["gc", "--workdir", str(workdir), "--policy", "none"]) == EXIT_OK
    gc_out = json.loads(capsys.readouterr().out)
    assert gc_out["policy"] == "none"
    assert gc_out["newly_reclaimed_bytes"] >= 512

    # CLI plan + reject approval path
    reject_workdir = tmp_path / "reject_run"
    reject_spec = AutoQuantConfig(
        model=str(model_dir),
        workdir=str(reject_workdir),
        candidates=(Candidate("c1", {"scheme": "W8A16", "export_format": "auto_round"}),),
        evaluation_id="eval:v1",
        serving=ServingSpec(trust_remote_code=True),
        permissions=WorkflowPermissions(allow_trust_remote_code=False, approval_policy="gated"),
        preflight_strict=False,
    )
    reject_spec_path = tmp_path / "reject_spec.json"
    reject_spec_path.write_text(json.dumps(reject_spec.to_dict()), encoding="utf-8")
    assert cli_main(["plan", "--spec", str(reject_spec_path)]) == EXIT_OK
    capsys.readouterr()
    assert cli_main(["run", "--spec", str(reject_spec_path)]) == EXIT_PENDING_APPROVAL
    run_out = json.loads(capsys.readouterr().out)
    rej_pending = json.loads(Path(run_out["pending_approval_path"]).read_text(encoding="utf-8"))
    assert cli_main(["resume", "--workdir", str(reject_workdir), "--reject", rej_pending["approval_id"]]) == EXIT_ERROR
    rej_out = json.loads(capsys.readouterr().out)
    assert rej_out["status"] == "blocked"


def test_preflight_strict_controls_blocked_report(tmp_path):
    model_dir = write_checkpoint(tmp_path / "model")
    spec = AutoQuantConfig(
        model=str(model_dir),
        workdir=str(tmp_path / "blocked"),
        candidates=(Candidate("c1", {"scheme": "W8A16", "export_format": "auto_round"}),),
        evaluation_id="eval:v1",
        preflight_strict=True,
    )
    engine = AutoQuantWorkflow(
        spec.workdir,
        preflight_probe=FakePreflightProbe(status="failed"),
        capability_probe=DeclaredCapabilityProbe(),
    )
    blocked = engine.run(spec)
    assert blocked.status == "blocked"
    assert blocked.exit_code == EXIT_ERROR
    assert blocked.unresolved and blocked.unresolved[0].category == "preflight"
    assert cli_main(["inspect", "--model", str(tmp_path / "missing")]) == EXIT_ERROR


def test_quant_run_spec_rejects_unknown_fields_and_non_boolean_flags(tmp_path):
    base = {"model": "m", "workdir": str(tmp_path / "w"), "schemes": ["W8A16"]}
    assert AutoQuantConfig.from_dict(base).tolerable_loss == 0.02
    with pytest.raises(WorkflowError, match="unknown AutoQuantConfig field.*tolerable_losss"):
        AutoQuantConfig.from_dict({**base, "tolerable_losss": 0.005})
    with pytest.raises(WorkflowError, match="stop_on_first_pass.*boolean"):
        AutoQuantConfig.from_dict({**base, "stop_on_first_pass": "false"})
    with pytest.raises(WorkflowError, match="candidate_order"):
        AutoQuantConfig.from_dict({**base, "candidate_order": "random"})
    # A spec written by to_dict() must load back unchanged (workflow_plan.json path).
    spec = AutoQuantConfig.from_dict(
        {**base, "stop_on_first_pass": True, "heuristic_repair": True, "model_free": True}
    )
    assert AutoQuantConfig.from_dict(spec.to_dict()) == spec
    assert spec.to_dict()["model_free"] is True
    with pytest.raises(WorkflowError, match="model_free.*boolean"):
        AutoQuantConfig.from_dict({**base, "model_free": "true"})
    validate_schema("quant_run_spec", spec.to_dict())


def test_model_free_spec_propagates_to_generated_candidates(tmp_path):
    model_dir = write_checkpoint(tmp_path / "model")
    workdir = tmp_path / "model_free_plan"
    engine = AutoQuantWorkflow(
        workdir,
        preflight_probe=FakePreflightProbe(),
        capability_probe=DeclaredCapabilityProbe(),
    )
    plan = engine.plan(
        AutoQuantConfig(
            model=str(model_dir),
            workdir=workdir,
            schemes=("MXFP8",),
            model_free=True,
        )
    )
    candidates = plan.sweep_plan.candidates
    assert candidates
    assert all(candidate.config.get("model_free") is True for candidate in candidates)
    # Model-free only supports a plain RTN pipeline; tuned pipelines are skipped.
    assert all("recipe" in candidate.config for candidate in candidates)
    assert all(candidate.config.get("recipe") == "rtn" for candidate in candidates)


def test_model_free_spec_skips_tuned_custom_scheme_candidate(tmp_path):
    model_dir = write_checkpoint(tmp_path / "model")
    workdir = tmp_path / "model_free_custom"
    engine = AutoQuantWorkflow(
        workdir,
        preflight_probe=FakePreflightProbe(),
        capability_probe=DeclaredCapabilityProbe(),
    )
    plan = engine.plan(
        AutoQuantConfig(
            model=str(model_dir),
            workdir=workdir,
            schemes=("CUSTOM_MX",),
            model_free=True,
        )
    )
    candidates = plan.sweep_plan.candidates
    assert [candidate.name for candidate in candidates] == ["custom_mx-rtn"]
    assert candidates[0].config["model_free"] is True


def test_explicit_onpar_candidate_spec_validates_and_plans(tmp_path):
    model_dir = write_checkpoint(tmp_path / "model")
    data = {
        "schema_version": 2,
        "model": str(model_dir),
        "workdir": str(tmp_path / "onpar_plan"),
        "candidates": [
            {
                "name": "onpar-test",
                "config": {
                    "scheme": "MXFP8",
                    "model_free": True,
                    "export_format": "llm_compressor",
                    "ignore_layers": "lm_head,embed_tokens",
                    "quant_lm_head": True,
                    "layer_config": {"layers.0.self_attn.q_proj": {"bits": 4, "data_type": "mx_fp"}},
                },
                "rationale": "module-for-module on-par",
                "eval_args": {},
                "origin": None,
                "proxy_of": None,
            }
        ],
        "tolerable_loss": None,
    }
    spec = AutoQuantConfig.from_dict(data)
    validate_schema("quant_run_spec", spec.to_dict())
    workflow = AutoQuantWorkflow(
        tmp_path / "onpar_plan",
        preflight_probe=FakePreflightProbe(),
        capability_probe=DeclaredCapabilityProbe(),
    )
    plan = workflow.plan(spec)
    candidate = plan.sweep_plan.candidates[0]
    assert candidate.config["model_free"] is True
    assert candidate.config["export_format"] == "llm_compressor"
    assert candidate.config["layer_config"]["layers.0.self_attn.q_proj"] == {"bits": 4, "data_type": "mx_fp"}
    assert candidate.config["quant_lm_head"] is True


def test_schema_version_1_config_keys_load_with_deprecation_warning(tmp_path):
    base = {"model": "m", "workdir": str(tmp_path / "w"), "schemes": ["W8A16"], "schema_version": 1}
    legacy = {
        **base,
        "protected_layers": ["lm_head"],
        "early_stop_on_go": True,
        "heuristic_self_heal": True,
        "funnel_order": False,
        "budget": {"max_candidates": 3},
    }
    with pytest.warns(DeprecationWarning) as caught:
        spec = AutoQuantConfig.from_dict(legacy)
    assert len(caught) == 5
    assert spec.ignore_layers == ("lm_head",)
    assert spec.stop_on_first_pass and spec.heuristic_repair
    assert spec.candidate_order == "input"
    assert spec.budget.max_trials == 3
    assert spec.schema_version == 2 and spec.to_dict()["schema_version"] == 2
    with pytest.raises(WorkflowError, match="ignore_layers"):
        AutoQuantConfig.from_dict({**base, "protected_layers": ["a"], "ignore_layers": ["b"]})
    with pytest.raises(WorkflowError, match="schema_version"):
        AutoQuantConfig.from_dict({**base, "schema_version": 3})


def test_benchmark_timeout_is_an_execution_limit_not_protocol_identity():
    from inc_auto_quant.benchmark_evaluator import BenchmarkEvalConfig

    plain = BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa",))
    limited = BenchmarkEvalConfig.from_dict({**plain.to_dict(), "timeout_s": 1800})
    assert "timeout_s" not in plain.to_dict()
    assert limited.timeout_s == 1800 and limited.to_dict()["timeout_s"] == 1800
    assert limited.protocol_dict() == plain.protocol_dict()
    with pytest.raises(Exception, match="timeout_s"):
        BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa",), timeout_s=0)


def test_cli_version_and_audit_exit_codes(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("inc-quant ")

    checkpoint = write_checkpoint(tmp_path / "ckpt")
    report_path = tmp_path / "audit.json"
    assert cli_main(["audit", "--checkpoint", str(checkpoint), "--output", str(report_path)]) == EXIT_OK
    report = json.loads(report_path.read_text())
    assert report["status"] == "passed" and report["issues"] == []
    assert report["checkpoint"] == str(checkpoint.resolve())

    capsys.readouterr()
    (checkpoint / "model.safetensors").unlink()
    assert cli_main(["audit", "--checkpoint", str(checkpoint)]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "failed" and failed["issues"]
