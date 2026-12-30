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
"""Phase 4 unit and integration tests: Thinking dual-mode, throughput probing, export repair/sanity, and AutoRoundConfig alignment."""

import json
import math
import struct
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from inc_auto_quant import (
    AutoQuantConfig,
    AutoQuantWorkflow,
    BenchmarkEvalConfig,
    Candidate,
    EvaluationResult,
    PerformanceConfig,
    PreflightReport,
    ServingSpec,
    audit_autoround_export,
    execute_sweep,
    plan_sweep,
    select_best,
)
from inc_auto_quant.backends.autoround import QuantizationResult, from_inc_autoround_config, to_inc_autoround_config
from inc_auto_quant.benchmark_evaluator import (
    BenchmarkError,
    DirectEvalscopeEvaluator,
    DirectLmEvalEvaluator,
    ScriptRun,
    ScriptRunner,
)
from inc_auto_quant.engine import HardwareInfo, PreflightCheck, SoftwareInfo
from inc_auto_quant.export_check import decode_float_elements, repair_exported_checkpoint, spot_check_scale_tensors
from inc_auto_quant.inspection import inspect_model_details
from inc_auto_quant.performance import PerformanceMeasurement, SubprocessPerformanceProbe, measure_pair
from inc_auto_quant.sweep import SweepConfig
from inc_auto_quant.thinking import (
    apply_thinking_mode_to_eval_args,
    combine_thinking_results,
    detect_thinking_capable,
    resolve_thinking_modes,
)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> int:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes = header_bytes + (b" " * pad)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)
    return offset


def _encode_bf16(values: list[float]) -> bytes:
    out = bytearray()
    for val in values:
        bits32 = struct.unpack("<I", struct.pack("<f", val))[0]
        out.extend(struct.pack("<H", (bits32 >> 16) & 0xFFFF))
    return bytes(out)


def _encode_f16(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}e", *values)


def _encode_f32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _make_source_model(
    root: Path,
    *,
    thinking_capable: bool = False,
    multimodal_nested: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if multimodal_nested:
        cfg = {
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "model_type": "qwen3_vl",
            "vision_config": {"hidden_size": 256},
            "text_config": {"model_type": "qwen3_text", "hidden_size": 256, "rope_theta": 1000000.0},
        }
    else:
        cfg = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 256, "rope_theta": 10000.0}
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensors = {
        "model.embed_tokens.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2)),
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2)),
        "model.layers.0.self_attn.k_proj.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2)),
        "model.layers.0.self_attn.v_proj.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2)),
        "model.layers.0.self_attn.o_proj.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2)),
        "model.layers.0.mlp.gate_proj.weight": ("BF16", [512, 256], b"\x00" * (512 * 256 * 2)),
        "model.layers.0.mlp.up_proj.weight": ("BF16", [512, 256], b"\x00" * (512 * 256 * 2)),
        "model.layers.0.mlp.down_proj.weight": ("BF16", [256, 512], b"\x00" * (256 * 512 * 2)),
        "lm_head.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2)),
    }
    total = _write_safetensors(root / "model.safetensors", tensors)
    index = {"metadata": {"total_size": total}, "weight_map": {k: "model.safetensors" for k in tensors}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    if thinking_capable:
        (root / "chat_template.jinja").write_text(
            "{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>{% endif %}{{ messages }}",
            encoding="utf-8",
        )
    return root


class _StaticPreflightProbe:
    def run(self, spec: AutoQuantConfig, inspection: Any, *, tp_size: int) -> PreflightReport:
        del spec, inspection, tp_size
        return PreflightReport(
            status="passed",
            checks=(PreflightCheck(name="gpu", status="passed", detail="ok"),),
            hardware=HardwareInfo(gpu_model="H100", gpu_count=2, tensor_parallel_size=1),
            software=SoftwareInfo(auto_round_version="0.12.0", inc_adapter_version="0.1.0"),
        )


# ---------------------------------------------------------------------------
# 1. Thinking Dual-Mode Tests
# ---------------------------------------------------------------------------


def test_thinking_capability_detection_and_mode_resolution(tmp_path: Path):
    plain = _make_source_model(tmp_path / "plain", thinking_capable=False)
    assert detect_thinking_capable(plain) is False
    assert resolve_thinking_modes("auto", plain) == ("on",)
    assert resolve_thinking_modes("on", plain) == ("on",)
    assert resolve_thinking_modes("both", plain) == ("on", "off")

    # Think-only model (<think> tag without enable_thinking Jinja toggle) -> not dual-mode toggleable.
    think_only = _make_source_model(tmp_path / "think_only", thinking_capable=False)
    (think_only / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "<think>{{ message }}</think>"}), encoding="utf-8"
    )
    assert detect_thinking_capable(think_only) is False
    assert resolve_thinking_modes("auto", think_only) == ("on",)

    # Multi-template list in tokenizer_config.json with enable_thinking -> dual-mode capable.
    multi_tpl = _make_source_model(tmp_path / "multi_tpl", thinking_capable=False)
    (multi_tpl / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": [
                    {"name": "default", "template": "{% if enable_thinking %}<think>{% endif %}"},
                    {"name": "tool_use", "template": "{{ messages }}"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert detect_thinking_capable(multi_tpl) is True
    assert resolve_thinking_modes("auto", multi_tpl) == ("on", "off")

    # Candidate checkpoint missing template falls back to source_model.
    bare_ckpt = tmp_path / "bare_ckpt"
    bare_ckpt.mkdir()
    assert resolve_thinking_modes("auto", bare_ckpt, fallback_model=multi_tpl) == ("on", "off")

    with pytest.raises(ValueError, match="unsupported thinking_mode"):
        resolve_thinking_modes("invalid_mode", plain)


def test_apply_thinking_mode_to_eval_args_across_drivers():
    lm_off = apply_thinking_mode_to_eval_args({"THINKING_MODE": "auto"}, "off", driver="lm_eval")
    assert lm_off["THINKING_MODE"] == "off"
    assert lm_off["apply_chat_template"] is True
    assert lm_off["lm_eval_model_args"] == {"enable_thinking": False}

    lm_on = apply_thinking_mode_to_eval_args({"THINKING_MODE": "auto"}, "on", driver="lm_eval")
    assert lm_on["THINKING_MODE"] == "on"
    assert "lm_eval_model_args" not in lm_on

    es_off = apply_thinking_mode_to_eval_args({"THINKING_MODE": "both"}, "off", driver="evalscope")
    assert es_off["chat_template_kwargs"] == {"enable_thinking": False}

    ess_off = apply_thinking_mode_to_eval_args({"THINKING_MODE": "both"}, "off", driver="evalscope_script")
    parsed_extra = json.loads(ess_off["EXTRA_GENERATION_CONFIG"])
    assert parsed_extra["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_direct_lm_eval_dual_mode_runs_on_and_off_and_combines(tmp_path: Path):
    model_dir = _make_source_model(tmp_path / "qwen3_think", thinking_capable=True)
    recorded_cmds: list[list[str]] = []

    class _FakeRunner(ScriptRunner):
        def run(self, command, *, cwd: Path, log_path: Path, env=None):
            del env
            recorded_cmds.append(list(command))
            cwd.mkdir(parents=True, exist_ok=True)
            log_path.write_text("ok\n", encoding="utf-8")
            model_args_str = command[command.index("--model_args") + 1]
            is_off = "enable_thinking=False" in model_args_str or '"enable_thinking":false' in model_args_str
            val = 0.72 if is_off else 0.84
            payload = {
                "results": {"gsm8k": {"exact_match,strict-match": val}},
                "n-samples": {"gsm8k": {"effective": 100}},
            }
            (cwd / "results_1.json").write_text(json.dumps(payload), encoding="utf-8")
            return ScriptRun(0, log_path, 0.1)

    cfg = BenchmarkEvalConfig(driver="lm_eval", tasks=("gsm8k",))
    evaluator = DirectLmEvalEvaluator(cfg, runner=_FakeRunner())
    res = evaluator.evaluate(str(model_dir), output_dir=tmp_path / "eval_out", eval_args={"THINKING_MODE": "auto"})

    assert len(recorded_cmds) == 2
    assert any("enable_thinking=False" in " ".join(cmd) for cmd in recorded_cmds)
    assert res.score == pytest.approx((0.84 + 0.72) / 2.0)
    assert set(res.details["thinking_modes"]) == {"on", "off"}
    assert "thinking_on:gsm8k" in res.metrics
    assert "thinking_off:gsm8k" in res.metrics


def test_direct_evalscope_dual_mode_reuses_single_vllm_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_dir = _make_source_model(tmp_path / "qwen3_es", thinking_capable=True)
    server_starts: list[list[str]] = []
    evalscope_argvs: list[list[str]] = []

    class _FakeProc:
        def __init__(self, cmd, **kwargs):
            del kwargs
            server_starts.append(list(cmd))
            self.pid = 99999
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            del timeout
            self.returncode = 0
            return 0

    class _FakeEvalscopeRunner(ScriptRunner):
        def run(self, command, *, cwd: Path, log_path: Path, env=None):
            del env
            evalscope_argvs.append(list(command))
            cwd.mkdir(parents=True, exist_ok=True)
            log_path.write_text("ok\n", encoding="utf-8")
            work_dir = Path(command[command.index("--work-dir") + 1])
            gen_json = json.loads(command[command.index("--generation-config") + 1])
            is_off = gen_json.get("extra_body", {}).get("chat_template_kwargs", {}).get("enable_thinking") is False
            score = 0.70 if is_off else 0.85
            rep_dir = work_dir / "reports" / "qwen3_es"
            rep_dir.mkdir(parents=True, exist_ok=True)
            (rep_dir / "aime25.json").write_text(
                json.dumps({"metrics": [{"name": "acc", "score": score, "num": 30}]}),
                encoding="utf-8",
            )
            return ScriptRun(0, log_path, 0.1)

    cfg = BenchmarkEvalConfig(driver="evalscope", tasks=("aime25",), temperature=0.6, top_p=0.95, max_tokens=2048)
    evaluator = DirectEvalscopeEvaluator(cfg, runner=_FakeEvalscopeRunner())
    monkeypatch.setattr(subprocess, "Popen", _FakeProc)
    monkeypatch.setattr("os.killpg", lambda pid, sig: None)
    monkeypatch.setattr(DirectEvalscopeEvaluator, "_wait_server_ready", lambda self, proc, port, log, timeout: None)
    res = evaluator.evaluate(str(model_dir), output_dir=tmp_path / "es_dual", eval_args={"THINKING_MODE": "both"})

    # Single vLLM server spawned and shared across thinking=on and thinking=off!
    assert len(server_starts) == 1
    assert len(evalscope_argvs) == 2
    api_urls = {cmd[cmd.index("--api-url") + 1] for cmd in evalscope_argvs}
    assert len(api_urls) == 1
    assert res.score == pytest.approx(0.775)
    assert res.details["thinking_modes"]["on"]["score"] == pytest.approx(0.85)
    assert res.details["thinking_modes"]["off"]["score"] == pytest.approx(0.70)


def test_dual_mode_sweep_gate_catches_single_mode_collapse(tmp_path: Path):
    source = _make_source_model(tmp_path / "src_dual", thinking_capable=True)
    candidates = [
        Candidate("good-dual", {"scheme": "MXFP8", "iters": 0}),
        Candidate("bad-off-mode", {"scheme": "W4A16", "iters": 0}),
    ]
    plan = plan_sweep(
        str(source),
        candidates,
        config=SweepConfig(output_dir=tmp_path / "sweep", evaluation_id="dual:v1", tolerable_loss=0.02),
    )

    class _FakeExecutor:
        def run(self, model: str, candidate: Candidate, *, candidate_dir: Path, plan: Any):
            del model, plan
            qdir = candidate_dir / "quantized"
            _make_source_model(qdir, thinking_capable=True)
            return QuantizationResult(
                model=str(source),
                output_dir=qdir,
                resolved_model_path=qdir,
                export_format="auto_round",
                layer_config={},
                resolved_recipe=None,
                auto_round_version="0.12.0",
                reloading=False,
                requested_config_sha256=candidate.requested_config_sha256,
                resolved_config_sha256=candidate.requested_config_sha256,
            )

    def _dual_result(on_score: float, off_score: float) -> EvaluationResult:
        on_r = EvaluationResult(
            on_score,
            {"gsm8k": {"score": on_score, "metric": "acc", "num_samples": 100}},
            details={"evaluation_id": "dual:v1"},
        )
        off_r = EvaluationResult(
            off_score,
            {"gsm8k": {"score": off_score, "metric": "acc", "num_samples": 100}},
            details={"evaluation_id": "dual:v1"},
        )
        return combine_thinking_results({"on": on_r, "off": off_r}, requested_mode="both")

    def _eval_fn(model_path: str, *, output_dir: Path, eval_args):
        del output_dir, eval_args
        if Path(model_path).resolve() == source.resolve():
            return _dual_result(0.80, 0.70)
        if "good-dual" in str(model_path):
            return _dual_result(0.795, 0.692)  # both modes within 2% loss -> GO
        # bad-off-mode improves thinking=on to 0.85 (average 0.745 <= 2% loss!),
        # BUT collapses thinking=off from 0.70 to 0.64 (8.57% loss > 2%) -> must FAIL the gate
        return _dual_result(0.85, 0.64)

    report = execute_sweep(plan, eval_fn=_eval_fn, quantize_executor=_FakeExecutor())
    by_name = {item.candidate_id.split("--")[0]: item for item in report.candidates}
    assert by_name["good-dual"].gate == "PASS"
    assert by_name["bad-off-mode"].gate == "FAIL"
    rejected_reasons = {item["candidate_id"]: item["reason"] for item in report.selection.rejected}
    assert "thinking=off" in rejected_reasons[by_name["bad-off-mode"].candidate_id]
    assert report.selection.best_candidate == by_name["good-dual"].candidate_id


# ---------------------------------------------------------------------------
# 2. Throughput Probing & Balanced Selection Tests
# ---------------------------------------------------------------------------


def test_measure_pair_caches_baseline_and_subprocess_probe(tmp_path: Path):
    base_dir = _make_source_model(tmp_path / "base_m")
    cand_dir = _make_source_model(tmp_path / "cand_m")
    # Make candidate weights smaller to verify compression_ratio > 1.0
    _write_safetensors(cand_dir / "model.safetensors", {"w": ("BF16", [64, 64], b"\x00" * (64 * 64 * 2))})
    (cand_dir / "model.safetensors.index.json").unlink()

    fake_helper = tmp_path / "fake_perf_driver.py"
    fake_helper.write_text(
        textwrap.dedent("""\
            import json, pathlib, sys
            args = sys.argv[1:]
            model = args[args.index("--model") + 1]
            out = pathlib.Path(args[args.index("--output-json") + 1])
            tput = 180.0 if "cand_m" in model else 100.0
            out.write_text(json.dumps({
                "output_tokens_per_s": tput,
                "total_tokens_per_s": tput * 2.5,
                "elapsed_s": 2.0,
                "output_tokens": 360,
                "prompt_tokens": 540,
                "num_prompts": 8,
                "gpu_peak_mem_gb": 12.5,
                "vllm_version": "0.8.5"
            }))
            """),
        encoding="utf-8",
    )

    # Verify SubprocessPerformanceProbe end-to-end with real Python subprocess
    calls: list[str] = []

    class _CountingProbe(SubprocessPerformanceProbe):
        def run(self, model_path: str, *, config: PerformanceConfig, serve_args, log_path: Path):
            calls.append(model_path)
            out_json = log_path.parent / "probe_raw.json"
            proc = subprocess.run(
                [sys.executable, str(fake_helper), "--model", model_path, "--output-json", str(out_json)],
                check=True,
                capture_output=True,
                text=True,
            )
            log_path.write_text(proc.stdout, encoding="utf-8")
            raw = json.loads(out_json.read_text(encoding="utf-8"))
            return PerformanceMeasurement(
                protocol_id=config.protocol_id(serve_args),
                output_tokens_per_s=raw["output_tokens_per_s"],
                total_tokens_per_s=raw["total_tokens_per_s"],
                elapsed_s=raw["elapsed_s"],
                output_tokens=raw["output_tokens"],
                prompt_tokens=raw["prompt_tokens"],
                num_prompts=raw["num_prompts"],
                gpu_peak_mem_gb=raw["gpu_peak_mem_gb"],
                vllm_version=raw["vllm_version"],
            )

    perf_cfg = PerformanceConfig(enabled=True, num_prompts=8, prompt_len=64, output_len=64)
    probe = _CountingProbe()
    pair1 = measure_pair(
        base_dir,
        cand_dir,
        config=perf_cfg,
        serve_args={"tensor_parallel_size": 1},
        baseline_cache_dir=tmp_path / "perf_base_cache",
        output_dir=tmp_path / "cand1_perf",
        probe=probe,
    )
    pair2 = measure_pair(
        base_dir,
        cand_dir,
        config=perf_cfg,
        serve_args={"tensor_parallel_size": 1},
        baseline_cache_dir=tmp_path / "perf_base_cache",
        output_dir=tmp_path / "cand2_perf",
        probe=probe,
    )

    # Baseline measured ONLY once, reused from cache on pair2!
    assert calls == [str(base_dir), str(cand_dir), str(cand_dir)]
    assert pair1.speedup == pytest.approx(1.8)
    assert pair1.compression_ratio is not None and pair1.compression_ratio > 10.0
    assert pair2.speedup == pytest.approx(1.8)


def test_workflow_engine_balanced_selection_with_performance_probe(tmp_path: Path):
    source = _make_source_model(tmp_path / "src_perf")
    workdir = tmp_path / "wf_balanced"
    cands = (
        Candidate("mxfp8-accurate", {"scheme": "MXFP8", "iters": 0}),
        Candidate("nvfp4-fast", {"scheme": "NVFP4", "iters": 0}),
        Candidate("w4a16-slow", {"scheme": "W4A16", "iters": 0}),
    )
    spec = AutoQuantConfig(
        model=str(source),
        workdir=workdir,
        candidates=cands,
        candidate_order="input",
        selection="balanced",
        tolerable_loss=0.03,
        checkpoint_retention="best_only",
        performance=PerformanceConfig(enabled=True, num_prompts=8, prompt_len=64, output_len=64),
    )

    class _FakeQuantExecutor:
        def run(self, model: str, candidate: Candidate, *, candidate_dir: Path, plan: Any):
            del model, plan
            qdir = candidate_dir / "quantized"
            _make_source_model(qdir)
            return QuantizationResult(
                model=str(source),
                output_dir=qdir,
                resolved_model_path=qdir,
                export_format="auto_round",
                layer_config={},
                resolved_recipe=None,
                auto_round_version="0.12.0",
                reloading=False,
                requested_config_sha256=candidate.requested_config_sha256,
                resolved_config_sha256=candidate.requested_config_sha256,
            )

    perf_calls: list[str] = []

    class _FakePerfProbe:
        def run(self, model_path: str, *, config: PerformanceConfig, serve_args, log_path: Path):
            log_path.write_text("perf ok\n", encoding="utf-8")
            perf_calls.append(model_path)
            if Path(model_path).resolve() == source.resolve():
                tput = 100.0
            elif "mxfp8-accurate" in model_path:
                tput = 120.0
            elif "nvfp4-fast" in model_path:
                tput = 240.0
            else:
                tput = 105.0
            return PerformanceMeasurement(
                protocol_id=config.protocol_id(serve_args),
                output_tokens_per_s=tput,
                total_tokens_per_s=tput * 2.0,
                elapsed_s=1.0,
                output_tokens=128,
                prompt_tokens=128,
                num_prompts=8,
                gpu_peak_mem_gb=16.0,
            )

    def _eval_fn(model_path: str, *, output_dir: Path, eval_args):
        del output_dir, eval_args
        if Path(model_path).resolve() == source.resolve():
            score = 0.800
        elif "mxfp8-accurate" in model_path:
            score = 0.799  # norm_acc=1.0, norm_tput=0.5 -> composite=0.75
        elif "nvfp4-fast" in model_path:
            score = 0.795  # norm_acc=(0.795-0.785)/(0.799-0.785)=0.714, norm_tput=1.0 -> composite=0.857 (WINNER!)
        else:
            score = 0.785  # norm_acc=0.0, norm_tput=0.4375 -> composite=0.219
        return EvaluationResult(
            score,
            {"mmlu": {"score": score, "metric": "acc", "num_samples": 100}},
            details={"evaluation_id": "e:v1"},
        )

    engine = AutoQuantWorkflow(
        workdir,
        preflight_probe=_StaticPreflightProbe(),
        eval_fn=_eval_fn,
        quantize_executor=_FakeQuantExecutor(),
        performance_probe=_FakePerfProbe(),
    )
    wf_report = engine.run(spec)
    assert wf_report.status == "completed"
    assert wf_report.best_candidate is not None and wf_report.best_candidate.startswith("nvfp4-fast--")
    # Baseline measured once + 3 candidates = 4 probe calls total
    assert len(perf_calls) == 4

    status = engine.status()
    best_metrics = status["candidate_metrics"][wf_report.best_candidate]
    assert best_metrics["throughput"] == pytest.approx(240.0)
    assert best_metrics["speedup"] == pytest.approx(2.4)
    assert best_metrics["checkpoint_bytes"] > 0


# ---------------------------------------------------------------------------
# 3. Export Post-Repair & Deep Tensor Sanity Checks Tests
# ---------------------------------------------------------------------------


def test_decode_float_elements_and_scale_spot_checks(tmp_path: Path):
    assert decode_float_elements(_encode_f32([1.5, -2.0]), "F32") == pytest.approx([1.5, -2.0])
    assert decode_float_elements(_encode_f16([0.5, 4.0]), "F16") == pytest.approx([0.5, 4.0])
    assert decode_float_elements(_encode_bf16([0.25, -8.0]), "BF16") == pytest.approx([0.25, -8.0])

    # NaN in BF16 scale tensor -> caught by audit_autoround_export
    nan_dir = tmp_path / "nan_ckpt"
    nan_dir.mkdir()
    (nan_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"bits": 4, "quant_method": "auto-round"}}), encoding="utf-8"
    )
    _write_safetensors(
        nan_dir / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.qweight": ("I32", [32, 32], b"\x01" * (32 * 32 * 4)),
            "model.layers.0.mlp.down_proj.scales": ("BF16", [4], _encode_bf16([0.5, float("nan"), 0.25, 0.125])),
        },
    )
    nan_audit = audit_autoround_export(nan_dir)
    assert nan_audit.status == "failed"
    assert any(i["kind"] == "invalid_scale_tensor" and "NaN" in i["detail"] for i in nan_audit.issues)

    # All-zero F16 scale tensor -> caught
    zero_dir = tmp_path / "zero_scale_ckpt"
    zero_dir.mkdir()
    (zero_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"bits": 8, "quant_method": "auto-round"}}), encoding="utf-8"
    )
    _write_safetensors(
        zero_dir / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight_packed": ("U8", [64, 64], b"\x02" * (64 * 64)),
            "model.layers.0.mlp.down_proj.weight_scale": ("F16", [8], _encode_f16([0.0] * 8)),
        },
    )
    zero_issues = spot_check_scale_tensors(zero_dir)
    assert len(zero_issues) == 1 and "all-zero" in zero_issues[0]["detail"]


def test_audit_catches_zero_packed_layers_and_fused_projection_mismatch(tmp_path: Path):
    # 1. Fake export: quantization_config claims 4-bit auto-round, but all weights stayed BF16!
    fake_q = tmp_path / "fake_quant"
    _make_source_model(fake_q)
    cfg = json.loads((fake_q / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = {"bits": 4, "quant_method": "auto-round"}
    (fake_q / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    fake_report = audit_autoround_export(fake_q)
    assert fake_report.status == "failed"
    assert any(i["kind"] == "zero_packed_layers" for i in fake_report.issues)

    # 2. Fused QKV mismatch: q_proj has 8-bit while k_proj/v_proj have 4-bit
    mismatch_q = tmp_path / "mismatch_quant"
    mismatch_q.mkdir()
    (mismatch_q / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "bits": 4,
                    "quant_method": "auto-round",
                    "extra_config": {
                        "model.layers.0.self_attn.q_proj": {"bits": 8, "data_type": "mx_fp"},
                        "model.layers.0.self_attn.k_proj": {"bits": 4, "data_type": "mx_fp"},
                        "model.layers.0.self_attn.v_proj": {"bits": 4, "data_type": "mx_fp"},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        mismatch_q / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.qweight": ("I32", [16, 16], b"\x01" * (16 * 16 * 4)),
            "model.layers.0.self_attn.q_proj.scales": ("BF16", [4], _encode_bf16([0.1, 0.2, 0.3, 0.4])),
        },
    )
    mm_report = audit_autoround_export(mismatch_q)
    assert mm_report.status == "failed"
    assert any(i["kind"] == "fused_projection_mismatch" for i in mm_report.issues)


def test_audit_catches_mxfp_scale_layout_mismatch_and_accepts_valid_mxfp(tmp_path: Path):
    # 1. Fake MXFP8 export: config claims mxfp8-quantized but weights are still F32 block-128 (Hy4-style passthrough)
    bad = tmp_path / "mxfp8_block_passthrough"
    bad.mkdir()
    (bad / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "format": "mixed-precision",
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "group_0": {
                            "format": "mxfp8-quantized",
                            "targets": ["Linear"],
                            "weights": {"num_bits": 8, "group_size": 32, "scale_dtype": "torch.uint8"},
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        bad / "model.safetensors",
        {
            "model.layers.0.self_attn.o_proj.weight": ("F8_E4M3", [64, 128], b"\x01" * (64 * 128)),
            "model.layers.0.self_attn.o_proj.weight_scale": ("F32", [2, 4], b"\x01" * (2 * 4 * 4)),
        },
    )
    bad_report = audit_autoround_export(bad)
    assert bad_report.status == "failed"
    assert any(issue["kind"] == "scale_layout_mismatch" for issue in bad_report.issues)

    # 2. Valid mixed mxfp4/mxfp8 checkpoint passes layout checks
    good = tmp_path / "mxfp_mixed_valid"
    good.mkdir()
    (good / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "format": "mixed-precision",
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "group_0": {"format": "mxfp8-quantized", "targets": ["Linear"]},
                        "group_1": {"format": "mxfp4-pack-quantized", "targets": ["RoutedExperts"]},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        good / "model.safetensors",
        {
            "model.layers.0.self_attn.o_proj.weight": ("F8_E4M3", [64, 128], b"\x01" * (64 * 128)),
            "model.layers.0.self_attn.o_proj.weight_scale": ("U8", [64, 4], b"\x7f" * (64 * 4)),
            "model.layers.0.mlp.experts.0.up_proj.weight_packed": ("U8", [64, 64], b"\x11" * (64 * 64)),
            "model.layers.0.mlp.experts.0.up_proj.weight_scale": ("U8", [64, 4], b"\x7f" * (64 * 4)),
        },
    )
    good_report = audit_autoround_export(good)
    assert not any(issue["kind"] == "scale_layout_mismatch" for issue in good_report.issues)

    # 3. Corrupted mxfp4 layout is caught too
    bad_mxfp4 = tmp_path / "mxfp4_bad_shape"
    bad_mxfp4.mkdir()
    (bad_mxfp4 / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "format": "mixed-precision",
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "group_0": {"format": "mxfp4-pack-quantized", "targets": ["RoutedExperts"]}
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        bad_mxfp4 / "model.safetensors",
        {
            "model.layers.0.mlp.experts.0.up_proj.weight_packed": ("U8", [64, 64], b"\x11" * (64 * 64)),
            "model.layers.0.mlp.experts.0.up_proj.weight_scale": ("U8", [64, 8], b"\x7f" * (64 * 8)),
        },
    )
    bad_mxfp4_report = audit_autoround_export(bad_mxfp4)
    assert any(issue["kind"] == "scale_layout_mismatch" for issue in bad_mxfp4_report.issues)


def test_repair_fills_missing_index_total_size(tmp_path: Path):
    ckpt = tmp_path / "missing_total"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "auto-round"}}), encoding="utf-8"
    )
    payload = _write_safetensors(
        ckpt / "model.safetensors",
        {"a.weight": ("BF16", [4], b"\x00" * 8)},
    )
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a.weight": "model.safetensors"}}), encoding="utf-8"
    )
    receipt = repair_exported_checkpoint(None, ckpt)
    assert "repair_index_total_size" in receipt.actions
    index = json.loads((ckpt / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["metadata"]["total_size"] == payload


def test_repair_exported_checkpoint_restores_structure_and_passes_sweep_audit(tmp_path: Path):
    source = _make_source_model(tmp_path / "src_vl", thinking_capable=True, multimodal_nested=True)
    cand = Candidate("mxfp4-vl", {"scheme": "MXFP4", "iters": 0})
    plan = plan_sweep(
        str(source),
        [cand],
        config=SweepConfig(output_dir=tmp_path / "sweep_repair", evaluation_id="vl:v1", tolerable_loss=None),
    )

    class _BrokenExportExecutor:
        def run(self, model: str, candidate: Candidate, *, candidate_dir: Path, plan: Any):
            del model, plan
            qdir = candidate_dir / "quantized"
            qdir.mkdir(parents=True, exist_ok=True)
            # Flattened / incomplete config missing architectures, vision_config, rope_theta, and gate_up_proj
            broken_cfg = {
                "model_type": "qwen3_text",
                "hidden_size": 256,
                "quantization_config": {
                    "bits": 4,
                    "quant_method": "auto-round",
                    "extra_config": {
                        "model.layers.0.mlp.gate_proj": {"bits": 4, "data_type": "mx_fp"},
                        "model.layers.0.mlp.up_proj": {"bits": 4, "data_type": "mx_fp"},
                    },
                },
            }
            (qdir / "config.json").write_text(json.dumps(broken_cfg), encoding="utf-8")
            tensors = {
                "model.layers.0.mlp.gate_proj.qweight": ("I32", [32, 32], b"\x03" * (32 * 32 * 4)),
                "model.layers.0.mlp.gate_proj.scales": ("BF16", [8], _encode_bf16([0.125] * 8)),
                "model.layers.0.mlp.up_proj.qweight": ("I32", [32, 32], b"\x03" * (32 * 32 * 4)),
                "model.layers.0.mlp.up_proj.scales": ("BF16", [8], _encode_bf16([0.125] * 8)),
            }
            _write_safetensors(qdir / "model.safetensors", tensors)
            # Deliberately wrong total_size in index.json and missing chat_template.jinja!
            bad_index = {
                "metadata": {"total_size": 999999},
                "weight_map": {k: "model.safetensors" for k in tensors},
            }
            (qdir / "model.safetensors.index.json").write_text(json.dumps(bad_index), encoding="utf-8")
            return QuantizationResult(
                model=str(source),
                output_dir=qdir,
                resolved_model_path=qdir,
                export_format="auto_round",
                layer_config={},
                resolved_recipe=None,
                auto_round_version="0.12.0",
                reloading=False,
                requested_config_sha256=candidate.requested_config_sha256,
                resolved_config_sha256=candidate.requested_config_sha256,
            )

    def _eval_fn(model_path: str, *, output_dir: Path, eval_args):
        del output_dir, eval_args
        # By the time eval_fn runs, repair_exported_checkpoint has already fixed config.json & chat_template.jinja!
        repaired_cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        assert repaired_cfg["architectures"] == ["Qwen3VLForConditionalGeneration"]
        assert "vision_config" in repaired_cfg
        assert "model.layers.0.mlp.gate_up_proj" in repaired_cfg["quantization_config"]["extra_config"]
        assert (Path(model_path) / "chat_template.jinja").is_file()
        return EvaluationResult(
            0.82,
            {"mmmu": {"score": 0.82, "metric": "acc", "num_samples": 100}},
            details={"evaluation_id": "vl:v1"},
        )

    report = execute_sweep(plan, eval_fn=_eval_fn, quantize_executor=_BrokenExportExecutor())
    assert report.selection.status == "selected"
    cdir = tmp_path / "sweep_repair" / "candidates" / cand.candidate_id
    receipt = json.loads((cdir / "export_repair.json").read_text(encoding="utf-8"))
    assert set(receipt["actions"]) == {
        "restore_config_structure",
        "fill_fused_gate_up_extra_config",
        "repair_index_total_size",
        "copy_chat_template_jinja",
    }


# ---------------------------------------------------------------------------
# 4. INC AutoRoundConfig <-> inc_auto_quant Round-Trip Tests
# ---------------------------------------------------------------------------


def test_inc_autoround_config_bidirectional_conversion():
    class _FakeIncAutoRoundConfig:
        def __init__(self, **kwargs):
            self.non_tunable_params = [
                "white_list",
                "options",
                "shared_layers",
                "layer_config",
                "recipe",
                "alg_configs",
            ]
            for k, v in kwargs.items():
                setattr(self, k, v)

        def get_params_dict(self):
            return dict(self.__dict__)

    cand = Candidate(
        "mxfp8-hmt",
        {
            "scheme": "MXFP8",
            "recipe": "rtn",
            "alg_configs": ["hadamard", "rtn"],
            "layer_config": {"model.layers.0.mlp.experts": {"bits": 4, "data_type": "mx_fp"}},
            "ignore_layers": "lm_head",
            "data_type": "mx_fp",
            "sym": True,
            "model_free": False,
            "reloading": False,
        },
    )
    inc_cfg = to_inc_autoround_config(cand, output_dir="/tmp/out_q", config_cls=_FakeIncAutoRoundConfig)
    assert inc_cfg.scheme == "MXFP8"
    assert inc_cfg.recipe == "rtn"
    assert inc_cfg.alg_configs == ["hadamard", "rtn"]
    assert inc_cfg.layer_config == {"model.layers.0.mlp.experts": {"bits": 4, "data_type": "mx_fp"}}
    assert inc_cfg.ignore_layers == "lm_head"
    assert inc_cfg.dtype == "mx_fp"
    assert inc_cfg.use_sym is True
    assert inc_cfg.output_dir == "/tmp/out_q"

    round_tripped = from_inc_autoround_config(inc_cfg)
    assert round_tripped["scheme"] == "MXFP8"
    assert round_tripped["recipe"] == "rtn"
    assert round_tripped["alg_configs"] == ["hadamard", "rtn"]
    assert round_tripped["layer_config"] == {"model.layers.0.mlp.experts": {"bits": 4, "data_type": "mx_fp"}}
    assert round_tripped["ignore_layers"] == "lm_head"
    assert round_tripped["data_type"] == "mx_fp"
    assert round_tripped["sym"] is True
    assert round_tripped["reloading"] is False


def test_repair_retargets_exact_lm_head_target_for_vllm(tmp_path: Path):
    ckpt = tmp_path / "retarget_lm_head"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "group_0": {"format": "mxfp8-quantized", "targets": ["Linear", "lm_head"]},
                        "group_1": {"format": "mxfp8-quantized", "targets": ["lm_head_proj"]},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    standalone = {
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"format": "mxfp8-quantized", "targets": ["lm_head"]}},
    }
    (ckpt / "quantization_config.json").write_text(json.dumps(standalone), encoding="utf-8")

    receipt = repair_exported_checkpoint(None, ckpt)
    assert "retarget_lm_head_for_vllm" in receipt.actions
    config = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    groups = config["quantization_config"]["config_groups"]
    assert groups["group_0"]["targets"] == ["Linear", "re:.*lm_head.*"]
    assert groups["group_1"]["targets"] == ["lm_head_proj"]
    standalone_after = json.loads((ckpt / "quantization_config.json").read_text(encoding="utf-8"))
    assert standalone_after["config_groups"]["group_0"]["targets"] == ["re:.*lm_head.*"]
    assert receipt.actions.count("retarget_lm_head_for_vllm") == 2
