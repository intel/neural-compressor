---
name: autoround-sweep
description: >
  End-to-end AutoRound post-training quantization sweep: inspect safetensors
  headers, compose funnel-ordered candidates, run through AutoQuantWorkflow /
  inc-quant with streaming checkpoint GC, evaluation in both thinking modes, optional
  QDA KL pruning, paired throughput probing, and auditable winner selection.
---

# AutoRound Sweep

You are the launcher and the watcher. `inc-quant` / `AutoQuantWorkflow` does
the work — never build a custom quantization, evaluation, or retry loop outside
it. Never modify `tasks`, `metrics`, `tolerable_loss`, or `selection` to force
a failing candidate to pass.

When the target is **module-for-module on-par with a reference checkpoint**
(NVFP4/FP8 -> MXFP4/MXFP8, explicit `layer_config`/`ignore_layers`, `model_free`),
also load the [`onpar-quantization`](../onpar-quantization/SKILL.md) skill and
[`docs/ONPAR_QUANTIZATION.md`](../../docs/ONPAR_QUANTIZATION.md).

Use `inc-quant` (`AutoQuantWorkflow`) as the single workflow controller. Never construct an ad-hoc quantization, evaluation, QDA, or retry shell loop outside `inc_auto_quant`.

## 1. Intake

Collect the target model path or Hugging Face repo ID, workspace directory, allowed schemes, protected layers, export format (`auto_round` or `llm_compressor`), benchmark driver and tasks, Thinking mode (`auto | on | off | both`), optional throughput probe settings, GPU allocation (`CUDA_VISIBLE_DEVICES` and `tp_size`), sweep budget, and approval policy.

## 2. Inspect (Zero Weight Download)

Run `inc-quant inspect --model <model> --details --output inspection.json` (or `inspect_autoround_model` + `inspect_model_details`). Resolve `config.json`, safetensors index, and byte headers only; never load weight tensors on the control plane. Check `alignment_risks` (`< 128` microscaling dimensions), `thinking_capable`, and any `unclassified:*` tensors (`status="needs_review"`).

## 3. Plan

Write `quant_run_spec.json` and run `inc-quant plan --spec quant_run_spec.json` (with `--advisor-profile advisor_profile.json` when using inner advisors). With `candidate_order: "scheme"`, planning orders candidates by scheme (`MXFP8`, `FP8`, `W8A16`, `MXFP4`, `NVFP4`, `W4A16`, then others), applies `< 128` alignment exclusions, bypasses QDA automatically when `len(candidates) <= top_k`, runs GPU/package/disk preflight checks, and freezes `<workdir>/workflow_plan.json`.

## 4. Execute and Handle Approvals

- Run `inc-quant run --workdir <dir>` (or `--spec quant_run_spec.json`).
- If the process exits with code `20` (`EXIT_PENDING_APPROVAL`), read `<workdir>/pending_approval.json`, request explicit user confirmation, and resume with `inc-quant resume --workdir <dir> --approve <approval_id>` (or `--reject <approval_id>`).
- Each candidate runs: AutoRound quantization -> deterministic post-export repair (`export_repair.json`) -> checkpoint and scale-tensor sanity audit -> optional QDA KL scoring -> formal benchmark evaluation -> optional subprocess throughput probe -> streaming checkpoint GC (`checkpoint_retention="best_only"` by default).

## 5. Benchmark Evaluation and Thinking Modes

Use `BenchmarkEvalConfig` (`lm_eval`, `evalscope`, `lm_eval_script`, or `evalscope_script`). Baseline and candidates must share `evaluation_id`, runtime, task/metric definitions, and sample counts. On `enable_thinking`-capable models, `thinking_mode="auto"` evaluates both `on` and `off` and gates each mode independently against `tolerable_loss`. Never scrape terminal tables for scores; rely strictly on raw JSON artifacts.

## 6. QDA KL Proxy

- `observe`: attach token-level KL divergence metrics while keeping full formal evaluation on all candidates.
- `prune`: requires a matching `QdaPolicyValidation`, protected anchor evaluation, reference self-check, and `fallback` policy (`full_eval` or `fail`). Unavailable QDA never silently drops a candidate.

## 7. Inner Advisors and Self-Healing

- `AgentAnalysisAdvisor`: maps `unclassified:*` tensors (verified against ground-truth `tensor_names`) and emits `scheme_policies` into candidate generation.
- `AgentEvaluationAdvisor`: proposes safe vLLM serving flags or pauses with `needs_review` (`exit 20`).
- `AgentRepairAdvisor` / `heuristic_repair`: executes bounded repairs within `RepairBudget`:
  1. `adjust_serving_compat` (in-place stage retry),
  2. `adjust_candidate_config` (reclaims broken shards and backtracks `Evaluate/QDA -> Quantize`),
  3. `apply_reviewed_patch` (verified in an isolated `git worktree`, gated via `pending_approval.json`, and applied via `PYTHONPATH` overlay without touching the main working tree).

## 8. Deliver

Verify `<workdir>/workflow_report.json`, `sweep/sweep_report.json`, candidate audit status, raw evaluation SHA-256 digests, and `sweep/best_recipe.json`. A shortlisted winner requires `coverage="full"` or `coverage="shortlist_validated"` before publication as `best_recipe.json`.

## Prohibited

- Building a second quantization, evaluation, or retry loop outside `inc-quant` / `AutoQuantWorkflow`.
- Modifying `tasks`, `metrics`, `num_runs`, `temperature`, `baseline`, `tolerable_loss`, or `selection` to make a failing candidate pass.
- Running arbitrary shell commands from an advisor response.
- Applying an unapproved code patch or modifying tracked files in the main repository workspace.
- Reporting an unvalidated shortlist or small `--limit` smoke run as a production `best_recipe.json`.
