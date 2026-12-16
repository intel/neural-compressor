---
name: benchmark-evaluate
description: >
  Plan and execute formal accuracy evaluation (including both thinking modes) for a
  source model or quantized checkpoint using lm_eval or evalscope, frozen vLLM
  recipes, and SHA-256-verified raw JSON evidence.
---

# Benchmark Evaluate

This skill configures and verifies formal benchmark execution through `inc_auto_quant.benchmark_evaluator`. Never reimplement benchmark harnesses or assemble ad-hoc shell pipelines outside `make_benchmark_eval_fn` / `AutoQuantWorkflow`.

## Inputs

- Source model or quantized checkpoint path
- Target runtime (`vllm`) and explicit GPU allocation (`CUDA_VISIBLE_DEVICES`, `tp_size`)
- Driver (`lm_eval`, `evalscope`, `lm_eval_script`, or `evalscope_script`) and benchmark `tasks`
- Thinking mode (`auto | on | off | both`)
- Optional frozen `VllmRecipe` JSON, `max_model_len`, `gpu_memory_utilization`, `enforce_eager`, and `hf_overrides`

## Outputs

Written under the evaluation directory:

- `evaluation_plan.json` and `vllm_recipe.json` (when a recipe is frozen)
- `evaluation_identity.json`
- Raw `lm_eval` (`results_*.json`) or `evalscope` report JSONs plus server/runner logs
- Normalized `EvaluationResult` (per-task scores, sample counts, raw SHA-256 hashes, and `details["thinking_modes"]` when both thinking modes are evaluated)

## Workflow

1. Inspect checkpoint `config.json`, `quantization_config`, and chat templates (`resolve_thinking_modes`). Never guess model architecture or Thinking support from directory names alone.
2. When using a `VllmRecipe`, load it from a frozen local JSON file recording `source_url` and `content_sha256`; never scrape live web pages during execution.
3. Precedence order:
   - User hard constraints (`ServingSpec` / `BenchmarkEvalConfig`) first;
   - Actual visible GPUs and `tp_size`;
   - Pinned vLLM version/commit (`VllmVersionPin` rejects unpinned `nightly` / `main` / `latest`);
   - Recipe serving defaults.
4. Validate via `match_recipe` and `resolve_recipe`. Unsupported or unsafe serving arguments (`api_key`, `ssl_keyfile`, `middleware`) must fail closed, never silently drop.
5. Keep `driver`, `tasks`, `num_runs`, `temperature`, `top_p`, and `max_tokens` locked across baseline and all candidates.
6. Optional: invoke `AgentEvaluationAdvisor` (`EvaluationAdviceRequest`) when custom runtime flags are needed. Validate responses with `validate_evaluation_advice` before execution.
7. Execute via `make_benchmark_eval_fn(config, evaluation_plan=...)`. When `driver="evalscope"` evaluates `("on", "off")`, reuse a single managed vLLM OpenAI server across both passes.
8. Verify required tasks, metrics, sample counts, and raw JSON hashes. When both thinking modes are evaluated, verify that both `thinking=on` and `thinking=off` independently satisfy `tolerable_loss`.
9. If vLLM serving or benchmark execution raises an error, return the structured failure to `AutoQuantWorkflow` / `AgentRepairAdvisor` rather than relaxing tasks, metrics, or gates.

## API Example

```python
from inc_auto_quant import (
    BenchmarkEvalConfig,
    VllmRecipe,
    make_benchmark_eval_fn,
    resolve_recipe,
)

config = BenchmarkEvalConfig(
    driver="evalscope",
    tasks=("gsm8k", "aime24"),
    max_model_len=16384,
    gpu_memory_utilization=0.85,
)
recipe = VllmRecipe.load("vllm_recipe.json")
plan = resolve_recipe(
    recipe,
    config,
    model="/models/Qwen3-8B",
    hardware={"gpu_model": "H200", "gpu_count": 1},
    runtime={"vllm_commit": "0123456789abcdef0123456789abcdef01234567"},
)
eval_fn = make_benchmark_eval_fn(config, evaluation_plan=plan)
result = eval_fn("/models/Qwen3-8B", output_dir="runs/eval-baseline", eval_args={"THINKING_MODE": "auto"})
```

## Prohibited

- Altering `tasks`, `metrics`, few-shot settings, sample limits, or baseline scores to pass gating.
- Treating server startup or a truncated `--limit` smoke check as a formal benchmark score.
- Allowing a `VllmRecipe` or advisor to override user constraints.
- Scraping terminal tables instead of reading raw JSON output files.
- Reusing a cached baseline across mismatched `evaluation_id`, runtime versions, or `eval_args`.
