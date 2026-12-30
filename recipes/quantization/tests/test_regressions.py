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
"""Regression tests for review findings: baseline identity, funnel order, GPU preflight,
stale deliverables, resume integrity, prune time budget and concurrent manifest writes."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

from inc_auto_quant import (
    ArtifactStore,
    AutoQuantConfig,
    AutoQuantWorkflow,
    Candidate,
    QdaPolicy,
    QdaReferenceConfig,
    SweepBudget,
)
from inc_auto_quant import engine as engine_module
from inc_auto_quant import (
    execute_sweep,
)
from inc_auto_quant.capabilities import DeclaredCapabilityProbe
from inc_auto_quant.engine import LocalPreflightProbe, _funnel_rank, estimate_peak_disk_gb, visible_gpus
from inc_auto_quant.gc import checkpoint_missing_shards
from test_engine_cli import FakePreflightProbe, FakeQuantizeExecutor, eval_res
from test_sweep import FakeEval, FakeExecutor, FakeQdaScorer, make_plan, make_prune_plan, write_checkpoint


def _quantized_calls(eval_fn):
    return [path for path in eval_fn.calls if path.endswith("quantized")]


def _baseline_calls(eval_fn):
    return [path for path in eval_fn.calls if not path.endswith("quantized")]


# --- baseline cache identity -------------------------------------------------------------


def test_baseline_cache_key_includes_evaluator_protocol(tmp_path):
    shared = tmp_path / "baselines"
    plan, _ = make_plan(tmp_path, baseline_cache_dir=shared)
    first = FakeEval({"w4a16": 0.81, "w8a16": 0.79})
    first.evaluation_id = "protocol-a"
    execute_sweep(plan, eval_fn=first, quantize_executor=FakeExecutor())
    assert len(_baseline_calls(first)) == 1

    def rerun(output, protocol):
        eval_fn = FakeEval({"w4a16": 0.81, "w8a16": 0.79})
        eval_fn.evaluation_id = protocol
        other = replace(plan, config=replace(plan.config, output_dir=tmp_path / output, baseline_cache_dir=shared))
        execute_sweep(other, eval_fn=eval_fn, quantize_executor=FakeExecutor())
        return eval_fn

    # Same run-level evaluation_id, different benchmark protocol: the cached baseline must not be reused.
    assert len(_baseline_calls(rerun("sweep-b", "protocol-b"))) == 1
    # Same protocol again: cache hit.
    assert len(_baseline_calls(rerun("sweep-a2", "protocol-a"))) == 0


# --- funnel order ------------------------------------------------------------------------


def test_funnel_ranks_every_declared_scheme_by_weight_precision():
    def rank(scheme):
        return _funnel_rank(Candidate(scheme.lower(), {"scheme": scheme}), 0)[0]

    assert rank("MXFP8") < rank("FP8_BLOCK") == rank("FP8_STATIC") < rank("W8A16") < rank("MXFP4")
    assert rank("MXFP4") < rank("NVFP4") == rank("NVFP4_E5M3") < rank("W4A16")
    assert rank("W4A16") < rank("UNKNOWN_SCHEME")


# --- GPU preflight -----------------------------------------------------------------------


GPUS = [
    ("0", "GPU-aaaa1111", "NVIDIA H200"),
    ("1", "GPU-bbbb2222", "NVIDIA H200"),
    ("2", "GPU-cccc3333", "NVIDIA H200"),
]


def test_visible_gpus_follows_cuda_visible_devices():
    assert visible_gpus(GPUS, None) == GPUS
    assert visible_gpus(GPUS, "2,0") == [GPUS[2], GPUS[0]]
    assert visible_gpus(GPUS, "GPU-bbbb") == [GPUS[1]]
    assert visible_gpus(GPUS, "GPU-") == []  # ambiguous UUID prefix
    assert visible_gpus(GPUS, "1,7,2") == [GPUS[1]]  # stops at the first invalid entry
    assert visible_gpus(GPUS, "") == []
    assert visible_gpus(GPUS, "-1") == []


def _spec(tmp_path, **kwargs):
    model = write_checkpoint(tmp_path / "model")
    return AutoQuantConfig(
        model=str(model),
        workdir=str(tmp_path / "run"),
        candidates=(Candidate("c1", {"scheme": "W8A16", "export_format": "auto_round"}),),
        evaluation_id="eval:v1",
        **kwargs,
    )


def _gpu_check(report):
    return next(check for check in report.checks if check.name == "gpu")


def test_preflight_gpu_check_without_nvidia_smi_is_skipped(tmp_path, monkeypatch):
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(engine_module.subprocess, "run", missing)
    report = LocalPreflightProbe().run(_spec(tmp_path), None, tp_size=1)
    assert _gpu_check(report).status == "skipped"


def test_preflight_gpu_check_counts_only_visible_devices(tmp_path, monkeypatch):
    def fake_smi(*_args, **_kwargs):
        stdout = "".join(f"{index}, {uuid}, {name}\n" for index, uuid, name in GPUS)
        return subprocess.CompletedProcess(["nvidia-smi"], 0, stdout=stdout, stderr="")

    monkeypatch.setattr(engine_module.subprocess, "run", fake_smi)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    spec = _spec(tmp_path)
    assert _gpu_check(LocalPreflightProbe().run(spec, None, tp_size=1)).status == "passed"
    assert _gpu_check(LocalPreflightProbe().run(spec, None, tp_size=2)).status == "failed"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert _gpu_check(LocalPreflightProbe().run(spec, None, tp_size=2)).status == "passed"


def test_disk_estimate_counts_every_candidate_in_prune_mode():
    assert estimate_peak_disk_gb(None, 6, "best_only") == 1.0
    assert estimate_peak_disk_gb(None, 6, "best_only", prune=True) == 3.0


# --- deliverables of a completed run -----------------------------------------------------


def _engine(spec, eval_fn):
    return AutoQuantWorkflow(
        spec.workdir,
        preflight_probe=FakePreflightProbe(),
        capability_probe=DeclaredCapabilityProbe(),
        quantize_executor=FakeQuantizeExecutor(),
        eval_fn=eval_fn,
    )


def _scored(model_dir, candidate_score):
    def eval_fn(target, eval_args=None, **_kwargs):
        del eval_args
        return eval_res(0.80 if Path(target) == Path(model_dir) else candidate_score)

    return eval_fn


def test_rerun_without_winner_removes_previous_best_recipe(tmp_path):
    spec = _spec(tmp_path)
    first = _engine(spec, _scored(spec.model, 0.795)).run(spec)
    assert first.best_candidate is not None and first.best_recipe_path is not None
    recipe = Path(first.best_recipe_path)
    assert recipe.is_file()

    # Same workdir, stricter evaluation: nothing passes the gate.
    second = _engine(spec, _scored(spec.model, 0.10)).run(spec)
    assert second.best_candidate is None
    assert second.best_recipe_path is None
    assert not recipe.exists()
    assert ArtifactStore(Path(spec.workdir) / "sweep").record("best_recipe.json") is None


def test_retention_none_reports_no_checkpoint_path(tmp_path):
    spec = _spec(tmp_path, checkpoint_retention="none")
    report = _engine(spec, _scored(spec.model, 0.795)).run(spec)
    assert report.status == "completed"
    assert report.best_candidate is not None
    assert report.best_checkpoint_path is None
    assert report.best_recipe_path is not None


# --- resume integrity --------------------------------------------------------------------


def test_resume_requantizes_when_a_shard_is_missing(tmp_path):
    plan, _ = make_plan(tmp_path, checkpoint_retention="all")
    execute_sweep(plan, eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}), quantize_executor=FakeExecutor())
    broken = plan.config.output_dir / "candidates" / plan.candidates[0].candidate_id / "quantized"
    (broken / "model.safetensors").rename(broken / "model-renamed.safetensors")
    assert checkpoint_missing_shards(broken) is not None

    # Simulate an interruption after quantization but before result.json was recorded.
    ArtifactStore(plan.config.output_dir).delete(f"candidates/{plan.candidates[0].candidate_id}/result.json")
    executor = FakeExecutor()
    execute_sweep(
        replace(plan, config=replace(plan.config, resume=True)),
        eval_fn=FakeEval({"w4a16": 0.81, "w8a16": 0.79}),
        quantize_executor=executor,
    )
    assert executor.calls == ["w4a16"]
    assert checkpoint_missing_shards(broken) is None


# --- prune time budget -------------------------------------------------------------------


def test_prune_max_hours_stops_before_next_formal_evaluation(tmp_path):
    plan, ref, _ = make_prune_plan(
        tmp_path,
        selected_candidates=[
            Candidate("w4a16", {"scheme": "W4A16"}),
            Candidate("w8a16", {"scheme": "W8A16"}),
            Candidate("extra", {"scheme": "MXFP4"}),
        ],
    )
    plan = replace(plan, config=replace(plan.config, budget=SweepBudget(max_hours=1.0)))
    now = [0.0]

    class SlowEval(FakeEval):
        def __call__(self, model_path, *, output_dir, eval_args):
            result = super().__call__(model_path, output_dir=output_dir, eval_args=eval_args)
            if Path(model_path).name == "quantized":
                now[0] += 2 * 3600  # one formal evaluation exceeds the whole budget
            return result

    eval_fn = SlowEval({"w4a16": 0.81, "w8a16": 0.79, "extra": 0.9})
    report = execute_sweep(
        plan,
        eval_fn=eval_fn,
        quantize_executor=FakeExecutor(),
        qda_scorer=FakeQdaScorer(ref),
        clock=lambda: now[0],
    )
    assert len(_quantized_calls(eval_fn)) == 1
    states = sorted(result.state for result in report.candidates)
    assert states == ["deferred", "done", "skipped_budget"]


# --- artifact manifest -------------------------------------------------------------------


def test_two_stores_on_one_root_keep_each_others_records(tmp_path):
    first = ArtifactStore(tmp_path)
    second = ArtifactStore(tmp_path)  # loaded before `first` writes anything
    first.put_json("a.json", {"a": 1})
    second.put_json("b.json", {"b": 2})
    manifest = json.loads((tmp_path / "artifact_manifest.json").read_text())
    assert sorted(row["path"] for row in manifest["artifacts"]) == ["a.json", "b.json"]
    assert ArtifactStore(tmp_path).verify_all() == []


def test_store_delete_removes_file_and_record(tmp_path):
    store = ArtifactStore(tmp_path)
    store.put_json("gone.json", {"x": 1})
    assert store.delete("gone.json") is True
    assert not (tmp_path / "gone.json").exists()
    assert store.record("gone.json") is None
    assert ArtifactStore(tmp_path).record("gone.json") is None
    assert store.delete("gone.json") is False


def test_prune_mode_spec_drives_disk_estimate(tmp_path, monkeypatch):
    seen = {}
    real = engine_module.estimate_peak_disk_gb

    def spy(inspection, candidate_count, retention, *, prune=False):
        seen.update(count=candidate_count, prune=prune)
        return real(inspection, candidate_count, retention, prune=prune)

    monkeypatch.setattr(engine_module, "estimate_peak_disk_gb", spy)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt":"hi"}\n')
    spec = _spec(tmp_path, qda=QdaPolicy(reference=QdaReferenceConfig(prompts=prompts), mode="prune", top_k=1))
    LocalPreflightProbe().run(spec, None, tp_size=1)
    assert seen == {"count": 1, "prune": True}


# --- public API surface ------------------------------------------------------------------


def test_package_root_exports_only_public_api_and_warns_for_moved_names():
    import warnings

    import inc_auto_quant

    assert len(inc_auto_quant.__all__) <= 32
    for name in inc_auto_quant.__all__:
        assert hasattr(inc_auto_quant, name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from inc_auto_quant import classify_failure  # moved to inc_auto_quant.repair
    from inc_auto_quant.repair import classify_failure as direct

    assert classify_failure is direct
    assert any(issubclass(w.category, DeprecationWarning) and "inc_auto_quant.repair" in str(w.message) for w in caught)


def test_renamed_names_resolve_to_new_objects_with_deprecation_warning():
    import importlib
    import sys

    import pytest
    from inc_auto_quant import AutoQuantConfig, AutoQuantWorkflow, Candidate, plan_sweep
    from inc_auto_quant.advisor import AgentRepairAdvisor, CodexCliAgent, OpenAIHttpAgent
    from inc_auto_quant.backends.autoround import AutoRoundAdapter

    expected = {
        ("inc_auto_quant", "QuantWorkflowEngine"): AutoQuantWorkflow,
        ("inc_auto_quant", "QuantRunSpec"): AutoQuantConfig,
        ("inc_auto_quant", "AutoRoundCandidate"): Candidate,
        ("inc_auto_quant", "plan_autoround_sweep"): plan_sweep,
        ("inc_auto_quant.engine", "QuantRunSpec"): AutoQuantConfig,
        ("inc_auto_quant.candidates", "AutoRoundCandidate"): Candidate,
        ("inc_auto_quant.advisor", "SelfHealAdvisor"): AgentRepairAdvisor,
        ("inc_auto_quant.advisor", "CodexCliAdapter"): CodexCliAgent,
        ("inc_auto_quant.advisor.http", "DirectOpenAIAdvisor"): OpenAIHttpAgent,
    }
    for (module, old), new in expected.items():
        with pytest.warns(DeprecationWarning, match=old):
            assert getattr(importlib.import_module(module), old) is new

    sys.modules.pop("inc_auto_quant.autoround_adapter", None)
    with pytest.warns(DeprecationWarning, match="backends.autoround"):
        shim = importlib.import_module("inc_auto_quant.autoround_adapter")
    assert shim.AutoRoundAdapter is AutoRoundAdapter


def test_workflow_accepts_deprecated_advisor_keyword(tmp_path):
    import pytest
    from inc_auto_quant import AutoQuantWorkflow

    sentinel = object()
    with pytest.warns(DeprecationWarning, match="self_heal_advisor"):
        workflow = AutoQuantWorkflow(tmp_path / "w", self_heal_advisor=sentinel)
    assert workflow.repair_advisor is sentinel
    with pytest.raises(TypeError, match="bogus"):
        AutoQuantWorkflow(tmp_path / "w", bogus=1)
