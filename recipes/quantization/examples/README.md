# Python API Examples

- `workflow_run.py`: high-level declarative sweep using `QuantRunSpec` and `QuantWorkflowEngine`, including outer-agent approval handling (`EXIT_PENDING_APPROVAL` / exit code `20`) and streaming checkpoint garbage collection (`checkpoint_retention="best_only"`).
- `direct_api.py`: low-level composable API (`inspect_autoround_model` -> `build_scheme_candidates` / `build_algorithm_candidates` -> `compose_candidates` -> `plan_autoround_sweep` -> `execute_sweep`).

Replace placeholder model paths and workspace directories before running on GPU hardware. In `direct_api.py`, swap `fake_eval` for `make_benchmark_eval_fn(BenchmarkEvalConfig(...))` when executing formal benchmarks. For complete step-by-step instructions, see [`../docs/USAGE_GUIDE.md`](../docs/USAGE_GUIDE.md).

