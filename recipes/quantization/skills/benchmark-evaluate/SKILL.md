---
name: benchmark-evaluate
description: >
  Plan and execute formal accuracy evaluation (including both thinking modes) for a
  source model or quantized checkpoint using lm_eval or evalscope, frozen vLLM
  recipes, and SHA-256-verified raw JSON evidence. Also explains when to use the
  standalone neural-compressor benchmark suites (IFBench, HumanEval+, agent
  benchmarks, T2I/VBench) outside the inc-quant BenchmarkEvalConfig gate.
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

## Scope: formal inc-quant drivers vs standalone benchmark suites

`inc_auto_quant.benchmark_evaluator` natively supports exactly four drivers:

- `lm_eval` — direct `python -m lm_eval --model vllm ...`
- `evalscope` — managed vLLM OpenAI server + `evalscope.run.run_task`
- `lm_eval_script` — wraps `benchmark/lm_eval/run_lm_eval.sh`
- `evalscope_script` — wraps `benchmark/evalscope/run_evalscope.sh`

These are the **only** drivers wired into `BenchmarkEvalConfig`, baseline vs candidate
gating (`tolerable_loss`), `sweep_report.json`, repair, QDA, and `best_recipe.json`.
`lm_eval` also supports chat-template tasks (`gsm8k_llama`, `mmlu_llama`), RULER
long-context tasks (`*ruler*`, `niah_*`, `--ruler_max_pos`) and LongBench tasks
against a vLLM endpoint (see `benchmark/README.md`). `evalscope` also covers
`aime26`, `gpqa_diamond`, `math_500`, `live_code_bench` and the 300-sample
`openai_mrcr` long-context dataset.

`neural-compressor/benchmark/` additionally ships **standalone benchmark suites**.
They are not accepted by the declarative `inc-quant` / `BenchmarkEvalConfig` gate;
they target a vLLM OpenAI-compatible endpoint (or vLLM-Omni / generation runtimes)
and manage their own environments and result formats:

| Suite | Entry point / docs | What it evaluates |
|---|---|---|
| HumanEval+ | `benchmark/humaneval_plus/run_humaneval_plus.sh`, `run_humaneval_plus_independent.sh` | EvalPlus pass@1; N samples per problem or independent repeated runs (e.g. 7-run mean/std) |
| IFBench | `benchmark/ifbench/run_ifbench.sh`, `run_ifbench_suite.sh` | Precise instruction following (strict/loose prompt-level and instruction-level accuracy; repeated suite) |
| Agent benchmarks | `benchmark/agent_benchmarks/README.md` | SWE-Verified / SWE-Verified Mini, SWE-bench Pro, MCP-Atlas, Terminal-Bench 2.0/2.1 (Harbor + Terminus-2), Multimodal MMMU / MMMU-Pro / SimpleVQA / OmniDocBench 1.5 (lmms-eval) |
| T2I | `benchmark/t2i/run_t2i.sh` | DrawBench / COCO2014 image generation + scoring for BF16 and AutoRound MXFP8 (vLLM-Omni) |
| VBench | `benchmark/vbench/run_vbench.sh` | Wan2.2 T2V/I2V video generation and quality (BF16 / MXFP8 / NVFP4 / NVFP4 E5M3) |
| vLLM QDQ plugin | `benchmark/vllm-qdq-plugin/` | Quant-dequant (QDQ) simulation on GPUs without native kernels (`VLLM_QDQ=1`) + Sage3 Triton diffusion attention |

Also used by the formal drivers: `benchmark/lm_eval/run_lm_eval.sh` and
`benchmark/evalscope/run_evalscope.sh`. Shared helpers such as
`benchmark/agent_benchmarks/serve_vllm_model.sh` / `start_vllm_serve.sh` manage
vLLM server launch/health/PID/stop; pinned versions live in
`benchmark/agent_benchmarks/versions.env`.

### Using standalone suites without breaking formal gating

1. Serve the quantized checkpoint with vLLM as an OpenAI-compatible endpoint
   (`vllm serve`, `benchmark/agent_benchmarks/serve_vllm_model.sh`, or
   `start_vllm_serve.sh`; multimodal needs the vision tower enabled and the
   dedicated lmms-eval environment).
2. Run the suite's setup script once if needed (each suite has its own env /
   containers / pinned versions, e.g. EvalPlus, IFBench clone + venv, Harbor,
   lmms-eval, uv), then run its `run_*.sh` with host/port/served model and
   suite options (`--runs N`, `--mini`, `--benchmark ...`).
3. Read each suite's structured raw artifacts — `state.json`,
   `summary.json` / `summary.md`, `results.json`, `report.json` — never scrape
   terminal tables and never treat `--limit` smoke runs as formal scores.
4. These suites do **not** populate `EvaluationResult` for the sweep. If you need
   one inside a Python sweep, pass a custom `eval_fn` to
   `AutoQuantWorkflow(eval_fn=...)` that returns a schema-compatible
   `EvaluationResult` (per-task metrics, sample counts, raw evidence SHA-256);
   the declarative `inc-quant` CLI spec cannot select these drivers. Keep quality
   gates unchanged and do not fabricate metric fields.
5. For formal baseline-vs-candidate acceptance, use only the four integrated
   drivers above. Report standalone suite scores separately with their protocol
   and environment details.

## Prohibited

- Altering `tasks`, `metrics`, few-shot settings, sample limits, or baseline scores to pass gating.
- Treating server startup or a truncated `--limit` smoke check as a formal benchmark score.
- Allowing a `VllmRecipe` or advisor to override user constraints.
- Scraping terminal tables instead of reading raw JSON output files.
- Reusing a cached baseline across mismatched `evaluation_id`, runtime versions, or `eval_args`.
- Presenting a standalone benchmark suite (IFBench, HumanEval+, agent benchmarks, T2I/VBench) as an inc-quant `BenchmarkEvalConfig` gate or mixing its score into `best_recipe.json` without an explicit custom `eval_fn` adapter.
