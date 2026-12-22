# Examples

- `workflow_run.py`: high-level declarative sweep using `AutoQuantConfig` and `AutoQuantWorkflow`, including outer-agent approval handling (`EXIT_PENDING_APPROVAL` / exit code `20`) and streaming checkpoint garbage collection (`checkpoint_retention="best_only"`).
- `direct_api.py`: low-level composable API (`inspect_autoround_model` -> `build_scheme_candidates` / `build_algorithm_candidates` -> `compose_candidates` -> `plan_sweep` -> `execute_sweep`).
- `gpt-oss-120b/`: measured `inc-quant` runs that quantize GPT-OSS 120B routed experts to NVFP4 and NVFP4_E5M3, including specs, artifact metadata, evaluation commands/results, and the AutoRound/vLLM compatibility notes.

Replace placeholder model paths and workspace directories before running on GPU hardware. In `direct_api.py`, swap `fake_eval` for `make_benchmark_eval_fn(BenchmarkEvalConfig(...))` when executing formal benchmarks. For complete step-by-step instructions, see [`../docs/USAGE_GUIDE.md`](../docs/USAGE_GUIDE.md).
