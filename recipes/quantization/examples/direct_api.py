"""Advanced direct API: build candidates, freeze a sweep plan and execute it."""

from pathlib import Path

from inc_auto_quant import (
    BenchmarkEvalConfig,
    EvaluationResult,
    execute_sweep,
    inspect_autoround_model,
    make_benchmark_eval_fn,
    plan_sweep,
    SweepConfig,
)
from inc_auto_quant.candidates import build_algorithm_candidates, build_scheme_candidates, compose_candidates
from inc_auto_quant.capabilities import AutoRoundCapabilityProbe
from inc_auto_quant.sweep import AutoRoundQuantizeExecutor

MODEL = "/path/to/model"
WORKDIR = Path("./runs/direct-qwen")


def fake_eval(model_path: str, *, output_dir: Path, eval_args: dict) -> EvaluationResult:
    """Replace with make_benchmark_eval_fn for a real evaluation."""
    del model_path, output_dir, eval_args
    return EvaluationResult(
        score=0.0,
        metrics={"placeholder": {"metric": "acc", "score": 0.0, "num_samples": 1, "sample_fingerprint": None}},
        details={"driver": "placeholder"},
    )


def main():
    WORKDIR.mkdir(parents=True, exist_ok=True)
    analysis = inspect_autoround_model(MODEL)
    probe = AutoRoundCapabilityProbe()
    schemes = build_scheme_candidates(analysis, policies=["conservative", "aggressive"], probe=probe)
    algorithms = build_algorithm_candidates(recipes=["rtn", "hmt-awq-rtn"], probe=probe)
    candidates = compose_candidates(
        schemes,
        algorithms,
        runtime_config={"device_map": "auto", "model_free": False, "export_format": "auto_round"},
        probe=probe,
    )
    plan = plan_sweep(
        MODEL,
        candidates,
        config=SweepConfig(
            output_dir=WORKDIR / "sweep",
            evaluation_id="lm-eval:piqa:v1",
            tolerable_loss=0.02,
        ),
        analysis=analysis,
    )
    # Real path:
    # eval_fn = make_benchmark_eval_fn(BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa",)))
    report = execute_sweep(plan, eval_fn=fake_eval, quantize_executor=AutoRoundQuantizeExecutor())
    print(report.to_dict())


if __name__ == "__main__":
    main()
