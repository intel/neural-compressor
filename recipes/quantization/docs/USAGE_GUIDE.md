# Step-by-Step Usage Guide

This manual walks through installing `inc_auto_quant`, inspecting a model without loading weights, authoring a declarative `AutoQuantConfig`, running and resuming sweeps via `inc-quant`, configuring accuracy and throughput benchmarks, enabling QDA KL-divergence proxy pruning, wiring inner advisors, and integrating with `neural_compressor.torch.quantization.AutoRoundConfig`.

---

## Table of Contents

1. [Installation and Environment Setup](#1-installation-and-environment-setup)
2. [Step-by-Step CLI Tutorial (`inc-quant`)](#2-step-by-step-cli-tutorial-inc-quant)
   - [Step 1: Header-Only Model Inspection](#step-1-header-only-model-inspection)
   - [Step 2: Authoring `quant_run_spec.json`](#step-2-authoring-quant_run_specjson)
   - [Step 3: Dry-Run Planning (`inc-quant plan`)](#step-3-dry-run-planning-inc-quant-plan)
   - [Step 4: Executing the Sweep (`inc-quant run`)](#step-4-executing-the-sweep-inc-quant-run)
   - [Step 5: Handling Approval Pauses and Resuming (`inc-quant resume`)](#step-5-handling-approval-pauses-and-resuming-inc-quant-resume)
   - [Step 6: Checking Status and Reclaiming Disk Space (`inc-quant status`, `inc-quant gc`)](#step-6-checking-status-and-reclaiming-disk-space-inc-quant-status-inc-quant-gc)
3. [Configuration Reference](#3-configuration-reference)
4. [Benchmark Evaluation and Thinking Modes](#4-benchmark-evaluation-and-thinking-modes)
5. [Paired vLLM Throughput Measurement and Selection Policies](#5-paired-vllm-throughput-measurement-and-selection-policies)
6. [QDA KL-Divergence Proxy Scoring and Validated Pruning](#6-qda-kl-divergence-proxy-scoring-and-validated-pruning)
7. [Outer-Agent Integration Playbook (`inc-quant`)](#7-outer-agent-integration-playbook-inc-quant)
   - [Mounting Skills per Coding Agent](#71-mounting-skills-per-coding-agent)
   - [Outer-Agent Control Boundary](#72-outer-agent-control-boundary)
   - [Step-by-Step Outer-Agent Execution Loop](#73-step-by-step-outer-agent-execution-loop)
   - [Launching an Outer Agent on a Quantization Task](#74-launching-an-outer-agent-on-a-quantization-task)
8. [Configuring LLM Endpoints and Inner Advisors (`codex`, `copilot_cli`, `kimi_code`, `openai_http`)](#8-configuring-llm-endpoints-and-inner-advisors-codex-copilot_cli-kimi_code-openai_http)
   - [Configuring Inner Advisor Endpoints (`--advisor-profile`)](#81-configuring-inner-advisor-endpoints---advisor-profile)
   - [Configuring Outer-Agent Self-Hosted LLM Endpoints](#82-configuring-outer-agent-self-hosted-llm-endpoints)
   - [AdvisorProfile Reference and Transport Fallback](#83-advisorprofile-reference-and-transport-fallback)
   - [Three Inner Advisor Roles and Three-Tier Self-Healing](#84-three-inner-advisor-roles-and-three-tier-self-healing)
9. [Python API Tutorials](#9-python-api-tutorials)
   - [Declarative Workflow (`AutoQuantWorkflow`)](#91-declarative-workflow-quantworkflowengine)
   - [Low-Level Candidate Composition and Sweep (`execute_sweep`)](#92-low-level-candidate-composition-and-sweep-execute_sweep)
   - [Neural Compressor Core `AutoRoundConfig` Interoperability](#93-neural-compressor-core-autoroundconfig-interoperability)
10. [Workspace Layout and Troubleshooting](#10-workspace-layout-and-troubleshooting)
11. [Model-Specific Quantization Recipes & Field Experience](#11-model-specific-quantization-recipes--field-experience)

---

## 1. Installation and Environment Setup

`inc_auto_quant` separates its control plane from GPU execution libraries so planning, schema validation, and inspection work on CPU-only hosts without importing PyTorch, AutoRound, or vLLM.

### 1.1 Control-Plane Installation (CPU or GPU Host)

```bash
cd neural-compressor/recipes/quantization
python -m pip install -e ".[test]"

# Verify CLI availability
inc-quant --help
```

### 1.2 GPU Quantization and Evaluation Runtime

Install the quantization and serving stack in the Python environment that executes `inc-quant run`:

```bash
# Install Neural Compressor from repository root
cd neural-compressor
python -m pip install -e .

# Install AutoRound, vLLM, and at least one formal benchmark harness
python -m pip install auto-round vllm lm-eval
# Optional: install evalscope for OpenAI-server benchmark evaluation
python -m pip install evalscope
```

> **Multi-user GPU hosts:** Always pin free devices explicitly via `CUDA_VISIBLE_DEVICES` before running `inc-quant run` or `inc-quant resume`. On shared machines, set `ServingSpec.tp_size` to match the number of visible GPUs.

### 1.3 Linking Agent Skills (Optional)

If an outer coding agent (Codex CLI, Copilot CLI, Kimi Code, or Claude Code) drives `inc-quant`, link the read-only skill definitions into the agent's skill directory (see [Section 7.1](#71-mounting-skills-per-coding-agent) for all agent targets):

```bash
python recipes/quantization/scripts/sync_skills.py --target ~/.codex/skills
python recipes/quantization/scripts/sync_skills.py --target ~/.copilot/skills
python recipes/quantization/scripts/sync_skills.py --target ~/.claude/skills
```

---

## 2. Step-by-Step CLI Tutorial (`inc-quant`)

### Step 1: Header-Only Model Inspection

Inspect a local model directory or Hugging Face repository ID before allocating GPUs. `inc-quant inspect` reads only `config.json`, `model.safetensors.index.json`, and safetensors byte headers (using HTTP `Range` requests for remote repositories—weight tensors are never downloaded).

```bash
inc-quant inspect \
  --model /models/Qwen3-8B \
  --details \
  --output runs/qwen3-8b/inspection_preview.json
```

Key fields in the JSON output:

- `status`: `"resolved"` when all weight tensors map to known module families (`attention`, `routed_experts`, `shared_expert`, `dense_mlp`, `router`, `embedding`, `lm_head`, `vision`, `mtp`, `ple`, `hyper_connection`, `indexer`, `engram`, `compressor`, `norms`), or `"needs_review"` if novel `unclassified:<name>` tensors appear.
- `module_families`: parameter counts, shard counts, dtypes, and sample tensor names per family.
- `details.alignment_risks` (emitted with `--details`): linear projections whose `in_features` or `out_features` is smaller than the 128-element microscaling block size (`MXFP8` / `MXFP4`) or fails divisibility checks.
- `details.thinking_capable`: whether `chat_template.jinja` or `tokenizer_config.json` exposes a toggleable `enable_thinking` flag.
- `details.tp_constraints`: attention head counts (`num_attention_heads`, `num_key_value_heads`) used to validate Tensor Parallelism divisibility.

### Step 2: Authoring `quant_run_spec.json`

Create a declarative specification file (`runs/qwen3-8b/quant_run_spec.json`). Below is a complete production configuration covering funnel candidate ordering, accuracy gating, evaluation in both thinking modes, paired vLLM throughput measurement, and streaming checkpoint garbage collection:

```json
{
  "schema_version": 2,
  "model": "/models/Qwen3-8B",
  "workdir": "runs/qwen3-8b",
  "revision": "main",
  "schemes": ["MXFP8", "W8A16", "W4A16", "MXFP4"],
  "ignore_layers": ["lm_head", "embed_tokens", "mlp.gate$"],
  "export_format": "llm_compressor",
  "candidate_order": "scheme",
  "stop_on_first_pass": false,
  "checkpoint_retention": "best_only",
  "tolerable_loss": 0.015,
  "selection": "balanced",
  "budget": {
    "max_trials": 6,
    "max_hours": 8.0,
    "min_gain": 0.001,
    "no_gain_patience": 3
  },
  "benchmark": {
    "driver": "lm_eval",
    "tasks": ["gsm8k", "mmlu"],
    "backend": "vllm",
    "runtime": "vllm",
    "batch_size": "auto",
    "num_runs": 1,
    "temperature": 0.0,
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.85,
    "timeout_s": 3600
  },
  "serving": {
    "tp_size": 1,
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.85,
    "enforce_eager": false,
    "trust_remote_code": false,
    "thinking_mode": "auto"
  },
  "performance": {
    "enabled": true,
    "num_prompts": 32,
    "prompt_len": 256,
    "output_len": 128,
    "warmup_prompts": 4,
    "gpu_memory_utilization": 0.85,
    "max_model_len": 4096,
    "seed": 42
  },
  "permissions": {
    "allow_trust_remote_code": false,
    "allow_code_patch": false,
    "approval_policy": "gated"
  },
  "preflight_strict": true,
  "retry_failed": true,
  "heuristic_repair": true
}
```

### Step 3: Dry-Run Planning (`inc-quant plan`)

Freeze the execution plan and run hardware/software preflight checks before starting quantization:

```bash
CUDA_VISIBLE_DEVICES=0 inc-quant plan \
  --spec runs/qwen3-8b/quant_run_spec.json \
  --output runs/qwen3-8b/plan_summary.json
```

`inc-quant plan` performs the following deterministic steps:

1. Runs `inspect_autoround_model` and `inspect_model_details`, automatically excluding projections with `< 128` dimensions from microscaling schemes (`MXFP8` / `MXFP4`).
2. Builds and deduplicates candidates by canonical `requested_config_sha256`.
3. When `candidate_order: "scheme"`, sorts candidates by scheme (`MXFP8`, then `FP8`/`FP8_STATIC`, `W8A16`, `MXFP4`, `NVFP4`, `W4A16`, then any other scheme such as `FP8_BLOCK`), then RTN before tuned, then recipe-derived before ad hoc, then input order.
4. Checks GPU count vs. `tp_size`, `auto-round` and `vllm` package installation, model readability, and free disk space against peak checkpoint retention estimates.
5. Writes these files directly under `runs/qwen3-8b/` (the `workdir`):
   - `spec.json` (the specification as loaded)
   - `inspection.json`
   - `env_lock.json`
   - `preflight.json`
   - `workflow_plan.json`

   `plan` does not fail on a failed preflight check; with `preflight_strict: true` (the default), `run` ends with status `blocked` instead.

### Step 4: Executing the Sweep (`inc-quant run`)

Execute the frozen plan (or pass `--spec` directly to plan and run in one command):

```bash
CUDA_VISIBLE_DEVICES=0 inc-quant run --workdir runs/qwen3-8b
```

For each candidate, `AutoQuantWorkflow` executes:

1. **Baseline Evaluation & Caching:** Evaluates the unquantized source model once (keyed by source fingerprint, `evaluation_id`, and resolved `eval_args`) and caches the result under `<workdir>/baselines/` (or `baseline_cache_dir`). The run-level `evaluation_id` defaults to `<driver>:<tasks>:v1` and does not cover batch size, `max_model_len`, generation settings or thinking mode; give runs that share a cache but differ in those settings distinct `evaluation_id` values.
2. **AutoRound Quantization:** Runs `AutoRoundAdapter` and records exact constructor arguments and per-layer resolved schemes in `quantization_run.json`.
3. **Deterministic Post-Export Repair:** Restores stripped top-level/multimodal `config.json` fields, fills missing `gate_up_proj` `extra_config` entries when `gate_proj` and `up_proj` match, reconciles `model.safetensors.index.json` `metadata.total_size`, copies `chat_template.jinja` if absent, and writes `export_repair.json`.
4. **Checkpoint & Tensor Sanity Audit:** Verifies shard coverage, byte offsets, non-zero packed layers, fused-projection (`qkv_proj`, `gate_up_proj`) scheme consistency, and pure-Python F32/F16/BF16/F64 scale tensor sanity (rejecting `NaN`, `Inf`, and all-zero scales before vLLM loads the weights).
5. **Optional QDA Proxy Scoring:** Computes token-level KL divergence against the cached FP16/BF16 reference when `qda` is enabled.
6. **Formal Benchmark Evaluation:** Runs `lm_eval` or `evalscope` across resolved Thinking modes and gates relative degradation against `tolerable_loss`.
7. **Optional Throughput Probing:** Measures offline vLLM `tokens_per_s`, `ttft_ms`, peak GPU memory, `speedup`, and `compression_ratio` in an isolated subprocess.
8. **Streaming Checkpoint GC:** Immediately deletes weight shards (`.safetensors`, `.bin`, `.pt`, `.gguf`) of failed, `FAIL`, or dominated candidates while preserving all JSON audit/evaluation records and writing `gc_receipt.json`.

**CLI Exit Codes:**

| Exit Code | Constant | Meaning |
|---|---|---|
| `0` | `EXIT_OK` | Workflow completed (`status: "completed"`); `best_candidate` in `workflow_report.json` is `null` when no candidate was eligible. `inc-quant audit`: the checkpoint passed. |
| `1` | `EXIT_AUDIT_FAILED` | `inc-quant audit` only: the checkpoint failed the audit. |
| `2` | `EXIT_ERROR` | Invalid specification, unrecoverable execution error, or a run that ended `blocked` (preflight failed under `preflight_strict`, approval rejected, or permission denied under `approval_policy: "deny"`). |
| `20` | `EXIT_PENDING_APPROVAL` | Workflow paused safely before a privileged operation; inspect `<workdir>/pending_approval.json`. |

### Step 5: Handling Approval Pauses and Resuming (`inc-quant resume`)

When `permissions.approval_policy` is `"gated"` (default) and the run encounters a privileged action—such as `serving.trust_remote_code: true`, an advisor `needs_review` escalation, or a verified `git worktree` runtime patch—`inc-quant run` exits with code `20` and writes `<workdir>/pending_approval.json`:

```json
{
  "approval_id": "9f8e7d6c5b4a...",
  "kind": "trust_remote_code",
  "plan_id": "32a35357d263...",
  "resume_command": [
    "inc-quant",
    "resume",
    "--workdir",
    "runs/qwen3-8b",
    "--approve",
    "9f8e7d6c5b4a..."
  ],
  "schema_version": 1,
  "status": "pending",
  "summary": "Model serving requires trust_remote_code=True",
  "target": "/models/Qwen3-8B"
}
```

Inspect the payload, obtain human confirmation if running as an outer agent, and resume:

```bash
# Approve and continue execution from the exact checkpointed state
CUDA_VISIBLE_DEVICES=0 inc-quant resume \
  --workdir runs/qwen3-8b \
  --approve 9f8e7d6c5b4a...

# Or reject and mark the workflow blocked (exit code 2)
inc-quant resume --workdir runs/qwen3-8b --reject 9f8e7d6c5b4a...
```

If a run was interrupted by host preemption or timeout without a pending approval, resume without `--approve`—completed baseline and candidate artifacts verified by `ArtifactStore` are reused without recomputation:

```bash
CUDA_VISIBLE_DEVICES=0 inc-quant resume --workdir runs/qwen3-8b
```

### Step 6: Checking Status and Reclaiming Disk Space (`inc-quant status`, `inc-quant gc`)

```bash
# Inspect candidate states, winner selection, and reclaimed disk bytes
inc-quant status --workdir runs/qwen3-8b

# Apply a tighter retention policy after inspection (for example, delete all weight shards once uploaded)
inc-quant gc --workdir runs/qwen3-8b --policy none
```

Check an exported checkpoint without loading it, and print the installed version:

```bash
inc-quant audit --checkpoint runs/qwen3-8b/sweep/candidates/<candidate_id>/quantized --output audit.json
inc-quant --version
```

`audit` runs the same structure check as the sweep's `audit` stage (index and shard coverage, byte offsets, at least one quantized layer, fused-projection scheme consistency, scale tensors). It exits `0` when the checkpoint passes and `1` when it fails.

Retention policies (`checkpoint_retention` / `--policy`):

- `best_only` (default): retains weight shards only for the winning candidate (and Pareto-non-dominated active candidates mid-sweep when `selection="balanced"`).
- `shortlist_and_best`: retains weight shards for QDA-shortlisted candidates and the winner.
- `all`: retains weight shards for every candidate.
- `none`: deletes all quantized weight shards while keeping `quantization_run.json`, `export_repair.json`, `result.json`, and `best_recipe.json`.

---

## 3. Configuration Reference

### 3.1 `AutoQuantConfig` Top-Level Fields

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | `string` | *required* | Local model path or Hugging Face repo ID (`org/model`). |
| `workdir` | `string` | *required* | Run directory; every artifact is written under it (layout in Section 10.1). |
| `revision` | `string` | `"main"` | Git revision or commit hash for remote Hugging Face repositories. |
| `schemes` | `list[string]` | `["MXFP8", "W8A16", "W4A16"]` | Scheme names or policy aliases (`MXFP8`, `MXFP4`, `NVFP4`, `FP8-block`, `W8A16`, `W4A16`, `conservative`, `aggressive`, `mixed-mxfp4-experts`, `mixed-mxfp8-attention`, `mixed-int4-experts`, `autoscheme-4bit`, `autoscheme-3bit`). Ignored when `candidates` is explicitly populated. |
| `candidates` | `list[object]` | `[]` | Explicit `Candidate` entries (`name`, `config`, `eval_args`, `protected`, `scheme_family`). |
| `ignore_layers` | `list[string]` | `[]` | Layer substrings or regex patterns forced to FP16/BF16 (`bits: 16`). |
| `export_format` | `string` | `"auto_round"` | Checkpoint export format (`"auto_round"` or `"llm_compressor"` for `compressed-tensors`). |
| `model_free` | `bool` | `false` | Propagate `model_free: true` to generated candidates (streams already-quantized sources; only plain-RTN pipelines survive the capability probe). Explicit candidates set `model_free` in their own `config`. |
| `benchmark` | `object \| null` | `null` | `BenchmarkEvalConfig` object (Section 4). |
| `evaluation_id` | `string` | `""` | Evaluation identity used in `plan_id` and the baseline cache key; `<driver>:<task1-task2-…>:v1` when omitted. It does not cover other benchmark or serving settings. |
| `tolerable_loss` | `float \| null` | `0.02` | Maximum allowed relative accuracy drop vs. baseline (`0.02` = 2.0%). Set `null` for ungated sweeps. |
| `selection` | `string` | `"accuracy"` | Winner ranking policy among `PASS` candidates: `"accuracy"`, `"accuracy_then_throughput"`, `"throughput"`, or `"balanced"`. |
| `budget` | `object` | `{}` | `max_trials` (`int\|null`), `max_hours` (`float\|null`), `min_gain` (`float`, default `0.0`), `no_gain_patience` (`int\|null`). |
| `checkpoint_retention` | `string` | `"best_only"` | `"best_only"`, `"shortlist_and_best"`, `"all"`, or `"none"`. |
| `candidate_order` | `"scheme" \| "input"` | `"scheme"` | `"scheme"` orders candidates from highest bit-width/fidelity to most aggressive compression; `"input"` preserves the original list order. |
| `stop_on_first_pass` | `bool` | `false` | Stops evaluating remaining candidates once the first `PASS` candidate passes gating. |
| `qda` | `object \| null` | `null` | `QdaPolicy` configuration (`off`, `observe`, or `prune`; Section 6). |
| `qda_bypass_when_le_top_k` | `bool` | `true` | Automatically skips QDA overhead when `len(candidates) <= qda.top_k`. |
| `serving` | `object` | `{}` | `ServingSpec` runtime flags (`tp_size`, `max_model_len`, `gpu_memory_utilization`, `enforce_eager`, `trust_remote_code`, `thinking_mode`, `hf_overrides`, `extra_args`, `vllm_recipe_path`). |
| `performance` | `object \| null` | `null` | `PerformanceConfig` for offline vLLM throughput probing (Section 5). |
| `permissions` | `object` | `{}` | `allow_trust_remote_code` (`bool`), `allow_code_patch` (`bool`), `approval_policy` (`"gated" \| "auto" \| "deny"`). |
| `advisor` | `object \| null` | `null` | Inline `AdvisorProfile` (can also be supplied via CLI `--advisor-profile`). |
| `repair_budget` | `object \| null` | `null` | `max_attempts_per_signature` (default `2`), `max_total_attempts` (default `5`), `max_environment_changes` (default `2`), `max_code_changes` (default `0`; when `repair_budget` is omitted, `1` unless `approval_policy` is `"deny"`), `no_progress_patience` (default `2`). |
| `heuristic_repair` | `bool` | `false` | Enables deterministic rule-based self-healing even when no LLM advisor is configured. |
| `preflight_strict` | `bool` | `true` | `run` ends with status `blocked` when any preflight check failed. The GPU check counts `nvidia-smi` devices, so set `false` on non-NVIDIA hosts. |
| `baseline_cache_dir` | `string \| null` | `null` | Shared baseline cache directory across runs (defaults to `<workdir>/baselines`). |
| `retry_failed` | `bool` | `true` | Retries previously failed candidates upon `inc-quant resume`. |

---

## 4. Benchmark Evaluation and Thinking Modes

### 4.1 Choosing a Benchmark Driver

`BenchmarkEvalConfig.driver` supports four drivers:

| Driver | Execution Mechanism | Best Used For |
|---|---|---|
| `lm_eval` | Direct Python invocation (`python -m lm_eval --model vllm ...`) | Standard log-likelihood and generation tasks (`mmlu`, `gsm8k`, `piqa`, `hellaswag`, `humaneval`) without external shell wrappers. |
| `evalscope` | Launches a single managed `vllm.entrypoints.openai.api_server` process group and runs `evalscope.run.run_task` against `http://127.0.0.1:<port>/v1` | Reasoning benchmarks (`aime24`, `gpqa`, `math_500`, `live_code_bench`) and models evaluated in both thinking modes. |
| `lm_eval_script` | Executes repository script `benchmark/lm_eval/run_lm_eval.sh` in an isolated working directory | Custom site-specific wrapper environments. |
| `evalscope_script` | Executes repository script `benchmark/evalscope/run_evalscope.sh` | Custom site-specific EvalScope wrapper scripts. |

`BenchmarkEvalConfig` fields:

| Field | Default | Description |
|---|---|---|
| `driver` | *required* | `lm_eval`, `evalscope`, `lm_eval_script` or `evalscope_script`. |
| `tasks` | *required* | Benchmark task names for the driver. |
| `backend`, `runtime` | `"vllm"` | Inference backend and runtime; `runtime: "vllm"` enables the vLLM preflight check. |
| `batch_size` | `"auto"` | Passed to the driver. |
| `num_runs` | `1` | Repetitions per evaluation. |
| `temperature`, `top_p`, `max_tokens` | `0.0`, `null`, `null` | Generation settings. |
| `max_model_len`, `gpu_memory_utilization` | `null` | vLLM settings for the evaluation server. |
| `generation_config` | `{}` | Extra generation arguments passed to the driver. |
| `model_family` | `null` | Optional label used to resolve a vLLM recipe. |
| `timeout_s` | `null` (3600 s) | Wall-clock limit for one evaluation run. It is an execution limit: changing it does not change `details.evaluation_id`, so cached scores stay valid. |

Scores are always parsed from raw JSON output artifacts (`results_*.json` or EvalScope report JSONs) and bound to sample counts and SHA-256 evidence digests—terminal tables are never scraped.

### 4.2 Thinking Modes (`serving.thinking_mode`)

Hybrid reasoning models (such as Qwen3, Qwen3.5, Qwen4, GLM-4.5+, and DeepSeek-V3.1+) expose an `enable_thinking` Jinja switch in `chat_template.jinja` or `tokenizer_config.json`. Quantization errors—especially in `MXFP4` or 4-bit attention projections—can preserve long chain-of-thought accuracy (`thinking=on`) while causing severe regressions in direct non-thinking responses (`thinking=off`), or vice versa.

`serving.thinking_mode` accepts four values:

- `"auto"` (default): inspects the checkpoint's chat template (falling back to the source model directory if needed). If `enable_thinking` is supported, evaluates **both** `("on", "off")`; otherwise evaluates a single standard pass `("on",)` without injecting unsupported `enable_thinking=False` kwargs into plain instruct models.
- `"both"`: forces sequential `thinking=on` and `thinking=off` evaluation passes.
- `"on"`: evaluates only with thinking enabled.
- `"off"`: evaluates only with thinking disabled (`enable_thinking=False` via `--model_args` in `lm_eval` or `extra_body.chat_template_kwargs` in `evalscope`).

**Single-Server Reuse & Per-Mode Gating:**
- When `driver="evalscope"` evaluates `("on", "off")`, `DirectEvalscopeEvaluator` starts **one** vLLM OpenAI server and runs both client passes against it before tearing down the server process group, eliminating duplicate weight-loading overhead.
- During candidate gating (`sweep._gate`), relative loss is checked **independently for every active mode**. If `tolerable_loss` is `0.02`, a candidate with `+0.5%` gain in `thinking=on` and `-3.1%` drop in `thinking=off` is gated `FAIL`, preventing composite averages from masking single-mode collapse.

### 4.3 Freezing a vLLM Serving Recipe (`vllm_recipe_path`)

To pin model-specific vLLM flags from a reproducible JSON file, pass `serving.vllm_recipe_path`:

```json
{
  "schema_version": 1,
  "model_id": "Qwen/Qwen3-30B-A3B",
  "source_url": "https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.html",
  "content_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "vllm_version": "0.8.5",
  "serve_args": {
    "enable_expert_parallel": true,
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.9
  }
}
```

User constraints in `ServingSpec` take precedence over recipe defaults. Unmapped or unsafe flags (`api_key`, `ssl_keyfile`, `middleware`, `uvicorn_log_config`) are rejected at plan time rather than silently ignored. Model-specific structured flags used by on-par recipes — `attention_config`, `engram_config`, `kernel_config`, `safetensors_load_strategy`, `disable_custom_all_reduce`, `block_size` — are accepted; see [`ONPAR_QUANTIZATION.md`](ONPAR_QUANTIZATION.md).

---

## 5. Paired vLLM Throughput Measurement and Selection Policies

When `performance.enabled` is `true`, `AutoQuantWorkflow` runs `SubprocessPerformanceProbe` (`python -m inc_auto_quant.performance`) in a fresh child process after each `PASS` candidate's accuracy evaluation so vLLM releases 100% of GPU memory upon probe exit.

### 5.1 Measurement Protocol

1. **Length-Calibrated Prompts:** Repeats a deterministic text span tokenized to exact `prompt_len` input tokens.
2. **Forced Decode Length:** Invokes offline `vllm.LLM.generate` with `SamplingParams(temperature=0.0, ignore_eos=True, min_tokens=output_len, max_tokens=output_len)` after `warmup_prompts` warmup requests so early EOS tokens cannot distort decode throughput.
3. **Baseline Caching:** Measures the unquantized source model once per `(source_model, protocol_id)` and caches `<baseline_cache_dir>/perf_baseline_<hash>.json`.
4. **Paired Metrics Attached to `evaluation.details["performance"]`:**
   - `tokens_per_s` (output tokens / wall-clock elapsed seconds)
   - `total_tokens_per_s` ((input + output tokens) / elapsed seconds)
   - `ttft_ms` and `mean_latency_ms`
   - `peak_gpu_mem_mb`
   - `checkpoint_bytes`, `speedup` (candidate vs. baseline `tokens_per_s`), and `compression_ratio` (baseline vs. candidate weight bytes)

### 5.2 Candidate Selection Policies (`selection`)

Only candidates with `state="done"` and `gate="PASS"` (and matching `throughput_protocol` when throughput is used) enter winner selection:

- `"accuracy"`: highest formal benchmark score wins.
- `"accuracy_then_throughput"`: ranks by formal benchmark score first; breaks ties within `1e-9` using `tokens_per_s`.
- `"throughput"`: highest `tokens_per_s` among accuracy-gated (`PASS`) candidates wins.
- `"balanced"`: min-max normalizes both accuracy and `tokens_per_s` across eligible `PASS` candidates and maximizes `0.5 * norm_accuracy + 0.5 * norm_throughput`. During streaming GC (`checkpoint_retention="best_only"`), all Pareto-non-dominated `(accuracy, throughput)` candidates retain their checkpoints until final sweep selection prunes down to the single winner.

---

## 6. QDA KL-Divergence Proxy Scoring and Validated Pruning

For large candidate matrices (for example, 16–32 mixed-precision expert/attention combinations), evaluating every candidate on full MMLU/GSM8K/AIME suites is expensive. QDA (`inc_auto_quant.qda` + `inc_auto_quant.prune`) measures token-level KL divergence (in nats) against cached FP16/BF16 reference logits to rank or prune candidates before formal evaluation.

### 6.1 Modes (`qda.mode`)

- `"off"`: QDA is disabled; all candidates run formal benchmark evaluation.
- `"observe"`: computes KL divergence for every candidate and attaches `qda` metrics to `result.json`, while still running full formal evaluation on all candidates (used to collect calibration evidence on a new model family).
- `"prune"`: evaluates `protected` anchor candidates formally first, scores remaining candidates with `qda-kl`, and runs formal evaluation **only** on shortlisted candidates (`top_k`, `per_domain_top_k`, and ties within `kl_tie_nats`).

### 6.2 Configuring External `qda-kl`

`qda-kl` can live in a dedicated virtualenv separate from the sweep process. Pass a `CliQdaScorer` in Python or configure `qda` in `AutoQuantConfig`:

```json
{
  "qda": {
    "mode": "observe",
    "top_k": 4,
    "per_domain_top_k": 1,
    "kl_tie_nats": 0.002,
    "fallback": "full_eval"
  }
}
```

Fail-closed guarantees:

- In `prune` mode, a matching `QdaPolicyValidation` record (binding model fingerprint, reference prompt SHA-256, tokenizer hash, vLLM/QDA versions, TP size, and domain coverage) is mandatory; missing or mismatched validation raises `QdaError` unless `fallback="full_eval"`.
- If `qda-kl` crashes on a custom tokenizer (e.g., slow remote-code tokenizers) and `fallback="full_eval"`, the sweep automatically degrades to `coverage="full"` formal evaluation instead of silently dropping candidates.
- When `qda_bypass_when_le_top_k: true` (default) and `len(candidates) <= top_k`, `AutoQuantWorkflow` skips QDA reference preparation entirely and records `qda_bypassed_reason` in `workflow_plan.json`.

---

## 7. Outer-Agent Integration Playbook (`inc-quant`)

An **Outer Agent** (Codex CLI, GitHub Copilot CLI, Kimi Code, or Claude Code running in an operator's session) translates natural-language quantization goals into declarative `AutoQuantConfig` files, invokes `inc-quant` subcommands, relays approval prompts (`exit 20`) to the human operator, and summarizes verified JSON artifacts. It never reimplements quantization, evaluation, or retry logic in custom scripts.

### 7.1 Mounting Skills per Coding Agent

Link `recipes/quantization/skills/` (`autoround-sweep`, `benchmark-evaluate`, `onpar-quantization`, `quantization-recipes`, `advisor-analysis`, `advisor-repair`, `advisor-endpoint`) into your Outer Agent's skill discovery path using `scripts/sync_skills.py`:

```bash
# Codex CLI
python recipes/quantization/scripts/sync_skills.py --target ~/.codex/skills

# GitHub Copilot CLI
python recipes/quantization/scripts/sync_skills.py --target ~/.copilot/skills

# Claude Code
python recipes/quantization/scripts/sync_skills.py --target ~/.claude/skills

# Verify symlinks without modifying files
python recipes/quantization/scripts/sync_skills.py --target ~/.codex/skills --check
```

For **Kimi Code**, pass `--skills-dir` directly at launch (or symlink into `$KIMI_CODE_HOME/skills`):

```bash
kimi --skills-dir /path/to/neural-compressor/recipes/quantization/skills
```

### 7.2 Outer-Agent Control Boundary

| Permitted Outer-Agent Actions | Prohibited Outer-Agent Actions |
|---|---|
| Query free GPUs (`nvidia-smi`) and set `CUDA_VISIBLE_DEVICES` | Writing custom sweep or evaluation wrapper scripts (`run_full.py`) |
| Run `inc-quant inspect --model <model> --details` | Loading full model weights in ad-hoc Python snippets to inspect layers |
| Author `quant_run_spec.json` and `advisor_profile.json` | Modifying `tasks`, `metrics`, `tolerable_loss`, or `selection` mid-run to force `PASS` |
| Run `inc-quant plan`, `inc-quant run`, `inc-quant status`, `inc-quant gc` | Scraping terminal stdout tables instead of reading `workflow_report.json` / `result.json` |
| Read `<workdir>/pending_approval.json` on exit code `20`, ask the human user, and run `inc-quant resume --approve <id>` or `--reject <id>` | Auto-approving `trust_remote_code` or `sandbox_patch` without explicit human permission unless the user pre-authorized `approval_policy="auto"` |

### 7.3 Step-by-Step Outer-Agent Execution Loop

When driven by the `autoround-sweep` skill, the Outer Agent executes a deterministic six-step state machine:

```text
[1. Intake & GPU Check]
    Check free GPUs (`nvidia-smi`) -> select `CUDA_VISIBLE_DEVICES` & `tp_size`
          |
          v
[2. Header-Only Inspect]
    `inc-quant inspect --model <model> --details --output <workdir>/inspect.json`
    Read `module_families`, `alignment_risks`, `thinking_capable`, `status`
          |
          v
[3. Write Declarative Spec]
    Write `<workdir>/quant_run_spec.json` (+ optional `advisor_profile.json`)
          |
          v
[4. Freeze Plan & Preflight]
    `CUDA_VISIBLE_DEVICES=<gpus> inc-quant plan --spec <workdir>/quant_run_spec.json`
    Verify `preflight_status == "passed"` and review ordered `candidates`
          |
          v
[5. Execute Sweep]
    `CUDA_VISIBLE_DEVICES=<gpus> inc-quant run --workdir <workdir>`
          |
          +---> Exit Code 20 (`EXIT_PENDING_APPROVAL`)?
          |       1. Read `<workdir>/pending_approval.json`
          |       2. Present `kind`, `target`, `summary`, `details` to human user
          |       3. On user "Approve": `inc-quant resume --workdir <workdir> --approve <approval_id>`
          |          On user "Reject":  `inc-quant resume --workdir <workdir> --reject <approval_id>`
          |       4. Loop until exit code != 20
          |
          v
[6. Verify & Deliver]
    Read `<workdir>/workflow_report.json` and `<workdir>/sweep/best_recipe.json`
    Report `best_candidate`, accuracy vs. baseline per Thinking mode, `speedup`, and checkpoint path
```

Shell pattern for handling `inc-quant` exit codes cleanly inside an automation script or agent tool call:

```bash
set +e
CUDA_VISIBLE_DEVICES=0 inc-quant run \
  --spec runs/qwen3-8b/quant_run_spec.json \
  --advisor-profile runs/qwen3-8b/advisor_profile.json
rc=$?
set -e

if [ "$rc" -eq 20 ]; then
  cat runs/qwen3-8b/pending_approval.json
  # Stop here and ask the user whether to approve `approval_id`
elif [ "$rc" -ne 0 ]; then
  inc-quant status --workdir runs/qwen3-8b
  exit "$rc"
fi
```

### 7.4 Launching an Outer Agent on a Quantization Task

Once skills and endpoints (Section 8.2) are configured, give the Outer Agent a bounded task prompt:

```bash
# Example 1: Codex CLI as Outer Agent
codex "Use the autoround-sweep skill and inc-quant CLI to quantize /models/Qwen3-8B \
into runs/qwen3-8b using MXFP8 and W4A16 (export_format=llm_compressor), evaluate on \
gsm8k and mmlu with tolerable_loss=0.02 and balanced throughput selection on GPU 0. \
Pause and ask me if exit code 20 occurs."

# Example 2: GitHub Copilot CLI as Outer Agent
copilot -p "Follow the autoround-sweep skill to inspect /models/Qwen3-8B, write \
runs/qwen3-8b/quant_run_spec.json, and run inc-quant plan on GPU 0."

# Example 3: Kimi Code CLI as Outer Agent
kimi --skills-dir recipes/quantization/skills -p \
  "Use autoround-sweep and inc-quant to plan and run an MXFP8/MXFP4 sweep for /models/Qwen3-8B."
```

---

## 8. Configuring LLM Endpoints and Inner Advisors (`codex`, `copilot_cli`, `kimi_code`, `openai_http`)

In internal or on-premises GPU clusters, coding agents and inner advisors typically connect to a self-hosted OpenAI-compatible server (vLLM, SGLang, LiteLLM, or an enterprise gateway) rather than public SaaS APIs. This section covers endpoint configuration for **both** inner advisors (`--advisor-profile`) and outer CLI agents.

### 8.1 Configuring Inner Advisor Endpoints (`--advisor-profile`)

`inc_auto_quant` never requires an LLM for known models. When you attach `--advisor-profile advisor_profile.json`, `AutoQuantWorkflow` invokes schema-bound inner advisors (`AgentAnalysisAdvisor`, `AgentEvaluationAdvisor`, `AgentRepairAdvisor`) in isolated workspaces without touching your global `~/.codex`, `~/.copilot`, or `~/.kimi` configuration.

> **Security invariant:** Store only the **environment variable name** (`api_key_env`), never the secret token itself. Passing `"api_key"` inside any profile JSON raises `AdvisorError`. If your internal vLLM server requires no authentication, omit `--api-key-env` (or set `"api_key_env": null`), and `inc_auto_quant` automatically injects `"EMPTY"`.

#### Backend 1: Direct OpenAI-Compatible HTTP (`openai_http`)

Zero external CLI binaries required. Calls `POST <base_url>/chat/completions` directly via Python `urllib` with JSON Schema `response_format` (automatically falling back to `json_object` if the server returns HTTP 400), full header redaction, and ATIF v1.6 trajectory output.

Create `advisor_profile.json`:

```json
{
  "backend": "openai_http",
  "base_url": "http://127.0.0.1:8000/v1",
  "model": "Qwen/Qwen3-32B",
  "api_key_env": "INC_ADVISOR_API_KEY",
  "roles": ["analysis", "evaluation", "repair"],
  "max_retries": 2,
  "timeout_s": 300
}
```

#### Backend 2: Codex CLI (`codex`)

Probe `/v1/models` and generate a `0600`-permission profile with `scripts/configure_advisor_endpoint.py`:

```bash
export INC_ADVISOR_API_KEY="sk-..."

python recipes/quantization/scripts/configure_advisor_endpoint.py \
  --backend codex \
  --base-url http://127.0.0.1:8000/v1 \
  --model deepseek-ai/DeepSeek-V3 \
  --api-key-env INC_ADVISOR_API_KEY \
  --wire-api responses \
  --out runs/qwen3-8b/advisor_profile.json
```

- **Wire API requirement:** Codex CLI (`>= 0.154`) requires `--wire-api responses` (your vLLM/gateway endpoint must expose `/v1/responses`).
- **Isolated provisioning:** Per invocation, `CodexCliAgent` creates an isolated `$CODEX_HOME/config.toml` (`0600`), stages skills into `$CODEX_HOME/skills`, and executes `codex exec --sandbox read-only --skip-git-repo-check --json --output-schema <schema.json>`.

#### Backend 3: GitHub Copilot CLI (`copilot_cli`)

```bash
export INC_ADVISOR_API_KEY="sk-..."

python recipes/quantization/scripts/configure_advisor_endpoint.py \
  --backend copilot_cli \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --api-key-env INC_ADVISOR_API_KEY \
  --wire-api completions \
  --provider-type openai \
  --out runs/qwen3-8b/advisor_profile.json
```

- **Supported `--provider-type` values:** `openai` (Chat Completions), `openai_responses` (`/v1/responses`), or `anthropic`.
- **Isolated provisioning:** Per invocation, `CopilotCliAgent` injects `COPILOT_PROVIDER_BASE_URL`, `COPILOT_MODEL`, `COPILOT_PROVIDER_WIRE_API`, `COPILOT_PROVIDER_TYPE`, and `COPILOT_PROVIDER_API_KEY` into an isolated `$HOME`, stages skills into `$HOME/.copilot/skills`, and runs `copilot -p <prompt> --no-color --output-format json --add-dir <workdir>` (never passing `--allow-all` or `--yolo`).

#### Backend 4: Kimi Code CLI (`kimi_code`)

```bash
export INC_ADVISOR_API_KEY="sk-..."

python recipes/quantization/scripts/configure_advisor_endpoint.py \
  --backend kimi_code \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --api-key-env INC_ADVISOR_API_KEY \
  --wire-api completions \
  --max-context-size 262144 \
  --effort high \
  --out runs/qwen3-8b/advisor_profile.json
```

- **Isolated provisioning:** Per invocation, `KimiCodeCliAgent` writes `[providers.inc]` (`type = "openai"` for `completions` or `"openai_responses"` for `responses`) and `[models."<model>"]` into an isolated `$KIMI_CODE_HOME/config.toml` (`0600`), runs `kimi -p <prompt> --output-format stream-json --skills-dir <skills>`, and converts Kimi's `wire.jsonl` into an ATIF v1.6 `trajectory.json`.

Pass any of the four profiles above to `plan`, `run`, or `resume`:

```bash
CUDA_VISIBLE_DEVICES=0 inc-quant run \
  --spec runs/qwen3-8b/quant_run_spec.json \
  --advisor-profile runs/qwen3-8b/advisor_profile.json
```

### 8.2 Configuring Outer-Agent Self-Hosted LLM Endpoints

When you run `codex`, `copilot`, or `kimi` **interactively as the Outer Agent** against your own OpenAI-compatible LLM server, configure the agent's user-level config or environment using the exact same wire formats:

#### 1. Outer Codex CLI (`~/.codex/config.toml`)

```toml
model = "deepseek-ai/DeepSeek-V3"
model_provider = "local_vllm"

[model_providers.local_vllm]
name = "local_vllm"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
env_key = "INC_ADVISOR_API_KEY"
```

#### 2. Outer GitHub Copilot CLI (Environment Variables)

```bash
export COPILOT_PROVIDER_BASE_URL="http://127.0.0.1:8000/v1"
export COPILOT_MODEL="Qwen/Qwen3-32B"
export COPILOT_PROVIDER_TYPE="openai"          # openai | openai_responses | anthropic
export COPILOT_PROVIDER_WIRE_API="completions" # completions | responses
export COPILOT_PROVIDER_API_KEY="${INC_ADVISOR_API_KEY:-EMPTY}"

copilot
```

#### 3. Outer Kimi Code CLI (`~/.kimi/config.toml` or `$KIMI_CODE_HOME/config.toml`)

```toml
default_model = "Qwen/Qwen3-32B"
default_effort = "high"

[providers.local_vllm]
type = "openai"
base_url = "http://127.0.0.1:8000/v1"
api_key = "sk-or-EMPTY"

[models."Qwen/Qwen3-32B"]
provider = "local_vllm"
model = "Qwen/Qwen3-32B"
max_context_size = 262144
capabilities = ["thinking", "tool_use"]
```

### 8.3 `AdvisorProfile` Reference and Transport Fallback

You can combine a primary CLI advisor with an automatic `openai_http` fallback (used if the CLI binary is unavailable or times out) and restrict active roles:

```json
{
  "backend": "codex",
  "executable": "codex",
  "base_url": "http://127.0.0.1:8000/v1",
  "model": "deepseek-ai/DeepSeek-V3",
  "api_key_env": "INC_ADVISOR_API_KEY",
  "wire_api": "responses",
  "provider_type": "openai",
  "roles": ["analysis", "evaluation", "repair"],
  "skills_dir": "recipes/quantization/skills",
  "fallback_backend": "openai_http",
  "fallback_model": "Qwen/Qwen3-32B",
  "max_retries": 2,
  "timeout_s": 300,
  "force_analysis": false,
  "force_evaluation": false
}
```

| Field | Default | Description |
|---|---|---|
| `backend` | `"openai_http"` | `"openai_http"`, `"codex"`, `"copilot_cli"`, or `"kimi_code"`. |
| `model` | `"gpt-4o"` | Model ID served at `base_url`. |
| `executable` | `null` | Optional path/name override for CLI binary (`codex`, `copilot`, `kimi`). |
| `base_url` | `null` | OpenAI-compatible API root ending at `/v1`. |
| `api_key_env` | `"OPENAI_API_KEY"` | Environment variable name read at invocation time (`null` uses `"EMPTY"`). |
| `wire_api` | `"completions"` | `"responses"` (required for Codex CLI) or `"completions"`. |
| `provider_type` | `"openai"` | `"openai"`, `"openai_responses"`, or `"anthropic"`. |
| `roles` | `["analysis", "evaluation", "repair"]` | Subset of inner advisor roles to enable. |
| `skills_dir` | `null` | Path to `recipes/quantization/skills` staged read-only into CLI sandboxes. |
| `fallback_backend` | `null` | Secondary backend invoked automatically if the primary transport fails. |
| `fallback_executable` | `null` | Optional binary override for `fallback_backend`. |
| `fallback_model` | `null` | Optional model override for `fallback_backend` (defaults to `model`). |
| `max_retries` | `1` | Schema/domain self-correction retries when JSON validation fails. |
| `timeout_s` | `300` | Per-invocation wall-clock timeout in seconds. |
| `force_analysis` | `false` | Invoke `AgentAnalysisAdvisor` even when deterministic inspection status is `"resolved"`. |
| `force_evaluation` | `false` | Always invoke `AgentEvaluationAdvisor` prior to benchmark evaluation. |

### 8.4 Three Inner Advisor Roles and Three-Tier Self-Healing

1. **`AgentAnalysisAdvisor` (`role="analysis"`):**
   - Triggered when `inspection.status == "needs_review"` or `force_analysis: true`.
   - Every proposed `module_mappings[].pattern` is verified against ground-truth safetensors `tensor_names` (hallucinated layer names are rejected). Validated `module_mappings` and `scheme_policies` feed directly into `build_scheme_candidates`.
2. **`AgentEvaluationAdvisor` (`role="evaluation"`):**
   - Triggered before serving or when `force_evaluation: true`.
   - May adjust only safe runtime flags (`serve_args`, `max_model_len`, `gpu_memory_utilization`, `batch_size`). Any attempt to modify `tasks`, `driver`, `num_runs`, `temperature`, `top_p`, or `max_tokens` fails validation. Returning `needs_review` pauses the workflow with exit code `20`.
3. **`AgentRepairAdvisor` (`role="repair"`) + `heuristic_repair`:**
   - Invoked on quantization, QDA, or benchmark evaluation exceptions within `RepairBudget` limits (duplicate `action_sha256` proposals are rejected to prevent retry loops):
     - **Tier 1 — In-Place Serving Adjustment (`adjust_serving_compat`):** Adjusts `gpu_memory_utilization`, `max_model_len`, `enforce_eager`, or `hf_overrides` and retries the failed evaluation stage without re-quantizing.
     - **Tier 2 — Cross-Phase Re-Quantization Backtrack (`adjust_candidate_config`):** When vLLM or checkpoint audit fails due to unaligned block-scaled dimensions, fused QKV mismatch, or unsupported `export_format`, deletes the broken candidate weights, updates `layer_config` / `export_format`, and re-runs `Quantize -> Audit -> Evaluate` for that candidate.
     - **Tier 3 — Isolated Worktree Patch (`apply_reviewed_patch`):** Verifies a unified diff and unit test command inside a temporary `git worktree` via `PatchExecutor.verify` (never touching the main repository), pauses with `pending_approval.json` (`exit 20`), and after `--approve` materializes the worktree via `PYTHONPATH` overlay for subprocess execution.

---

## 9. Python API Tutorials

### 9.1 Declarative Workflow (`AutoQuantWorkflow`)

```python
from pathlib import Path
from inc_auto_quant import (
    EXIT_PENDING_APPROVAL,
    BenchmarkEvalConfig,
    PerformanceConfig,
    AutoQuantConfig,
    AutoQuantWorkflow,
    ServingSpec,
    SweepBudget,
    WorkflowPermissions,
)

spec = AutoQuantConfig(
    model="/models/Qwen3-8B",
    workdir=Path("runs/qwen3-8b-py"),
    schemes=("MXFP8", "W4A16"),
    ignore_layers=("lm_head", "embed_tokens", "mlp.gate$"),
    export_format="llm_compressor",
    benchmark=BenchmarkEvalConfig(
        driver="lm_eval",
        tasks=("gsm8k", "piqa"),
        max_model_len=8192,
        gpu_memory_utilization=0.85,
    ),
    tolerable_loss=0.02,
    selection="balanced",
    budget=SweepBudget(max_trials=4, max_hours=4.0),
    checkpoint_retention="best_only",
    serving=ServingSpec(tp_size=1, thinking_mode="auto"),
    performance=PerformanceConfig(enabled=True, num_prompts=16, prompt_len=256, output_len=128),
    permissions=WorkflowPermissions(approval_policy="gated"),
    heuristic_repair=True,
)

engine = AutoQuantWorkflow(spec.workdir)
report = engine.run(spec)

if report.exit_code == EXIT_PENDING_APPROVAL:
    print(f"Paused for approval: {report.pending_approval_path}")
else:
    print(f"Status: {report.status}, Winner: {report.best_candidate}, Reclaimed: {report.reclaimed_bytes} bytes")
```

### 9.2 Low-Level Candidate Composition and Sweep (`execute_sweep`)

Use the composable primitives directly when constructing custom scheme/algorithm matrices:

```python
from pathlib import Path
from inc_auto_quant import (
    AutoRoundCapabilityProbe,
    AutoRoundQuantizeExecutor,
    BenchmarkEvalConfig,
    SweepConfig,
    build_algorithm_candidates,
    build_scheme_candidates,
    compose_candidates,
    execute_sweep,
    inspect_autoround_model,
    make_benchmark_eval_fn,
    plan_sweep,
)

model_path = "/models/Qwen3-8B"
workdir = Path("runs/custom-matrix")

inspection = inspect_autoround_model(model_path)
probe = AutoRoundCapabilityProbe()

schemes = build_scheme_candidates(
    inspection,
    policies=["mxfp8", "mixed-mxfp4-experts", "w4a16"],
    probe=probe,
)
algorithms = build_algorithm_candidates(
    recipes=["rtn", "hmt-awq-rtn", "auto-round-light"],
    probe=probe,
)
candidates = compose_candidates(
    schemes,
    algorithms,
    runtime_config={
        "device_map": "auto",
        "model_free": False,
        "export_format": "llm_compressor",
    },
    probe=probe,
)

plan = plan_sweep(
    model_path,
    candidates,
    config=SweepConfig(
        output_dir=workdir / "sweep",
        evaluation_id="lm_eval:piqa-hellaswag:v1",
        tolerable_loss=0.02,
        selection="accuracy",
        checkpoint_retention="best_only",
    ),
    analysis=inspection,
)

eval_fn = make_benchmark_eval_fn(
    BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa", "hellaswag"), gpu_memory_utilization=0.85)
)
report = execute_sweep(plan, eval_fn=eval_fn, quantize_executor=AutoRoundQuantizeExecutor())
print("Best candidate:", report.selection.best_candidate)
```

### 9.3 Neural Compressor Core `AutoRoundConfig` Interoperability

Convert seamlessly between `inc_auto_quant` candidate configs (including winning recipes in `best_recipe.json`) and `neural_compressor.torch.quantization.AutoRoundConfig`:

```python
import json
from pathlib import Path
from neural_compressor.torch.quantization import convert, prepare
from inc_auto_quant import from_inc_autoround_config, to_inc_autoround_config

best_recipe = json.loads(Path("runs/qwen3-8b/sweep/best_recipe.json").read_text())

# 1. Convert winning inc_auto_quant candidate dict -> INC AutoRoundConfig
quant_config = to_inc_autoround_config(
    best_recipe["config"],
    output_dir="exports/qwen3-8b-winner",
    export_format="llm_compressor",
    reloading=False,
)

# 2. Run standard Neural Compressor prepare/convert API (supports string model paths and model_free=True)
prepared = prepare(model="/models/Qwen3-8B", quant_config=quant_config)
exported_path = convert(prepared)

# 3. Round-trip an existing INC AutoRoundConfig into an inc_auto_quant sweep dict
candidate_dict = from_inc_autoround_config(quant_config)
```

---

## 10. Workspace Layout and Troubleshooting

### 10.1 Workdir layout

```text
<workdir>/
├── spec.json                   AutoQuantConfig as loaded
├── inspection.json             header-only model inspection
├── preflight.json, env_lock.json
├── workflow_plan.json          frozen plan (plan_id, execution_id, candidates)
├── approvals.json              approvals granted through `resume --approve`
├── pending_approval.json       present while a run waits for approval (exit 20)
├── workflow_report.json        final status, best candidate, unresolved issues
├── artifact_manifest.json
├── advisor/                    advisor outputs (e.g. evaluation_advice.json), when enabled
├── invocations/                redacted advisor requests/responses, when enabled
├── baselines/                  <key>.json per evaluation protocol; runs/<key>/ logs
├── performance/baseline/       cached baseline throughput, when throughput is measured
└── sweep/
    ├── plan.json
    ├── sweep_report.json       every candidate's state, gate, score; the selection
    ├── best_recipe.json        the selected candidate's config and scores
    ├── gc_summary.json
    ├── qda/reference.json      KL reference, when QDA is enabled
    ├── shortlist.json          QDA shortlist, in prune mode
    └── candidates/<name>--<hash>/
        ├── quantized/          checkpoint (weights deleted by retention unless kept)
        ├── quantization_run.json
        ├── export_repair.json  present when an export repair was applied
        ├── gc_receipt.json     files deleted by retention, with sizes and SHA-256
        ├── result.json
        ├── attempt-<n>.json    one record per attempt
        ├── qda/                KL score, when QDA is enabled
        └── eval/               raw lm_eval / evalscope output and server logs
```

The baseline directory moves to `baseline_cache_dir` when that field is set. See [`ARCHITECTURE.md`](ARCHITECTURE.md) §4 for the identities behind `<key>` and `<hash>`.

### 10.2 Common Failure Modes and Fixes

| Symptom / Error | Root Cause | Resolution |
|---|---|---|
| `inc-quant run` exits with code `20` | `serving.trust_remote_code=True`, advisor `needs_review`, or Tier-3 patch requires explicit approval under `approval_policy="gated"`. | Inspect `<workdir>/pending_approval.json` and run `inc-quant resume --workdir <dir> --approve <approval_id>`. |
| `audit_autoround_export` reports `fused_projection_mismatch` | Manual `candidates[].config.layer_config` assigned mismatched bit-widths or ignore rules across `q_proj`/`k_proj`/`v_proj` or `gate_proj`/`up_proj`. | Align bit-widths across fused sibling projections, or enable `heuristic_repair: true` so `AutoQuantWorkflow` harmonizes them and re-quantizes automatically. |
| `audit_autoround_export` reports `zero_packed_layers` | Every linear layer matched `ignore_layers` or `bits >= 16`, producing an unquantized copy. | Narrow overly broad `ignore_layers` substrings (for example, use `"mlp.gate$"` instead of `"gate"`, which accidentally matches `gate_proj`). |
| vLLM OOM during evaluation or throughput probe | `gpu_memory_utilization` or `max_model_len` exceeds free VRAM on the target GPU. | Lower `serving.gpu_memory_utilization` (e.g., `0.80`) and `serving.max_model_len`, or enable `heuristic_repair: true` for automatic Tier-1 serving backoff. |
| `PreflightCheck("gpu", "failed", ...)` | `nvidia-smi` lists fewer GPUs than `serving.tp_size`, or is not available (non-NVIDIA host). The count includes every GPU on the host; `CUDA_VISIBLE_DEVICES` is not applied. | On NVIDIA hosts, check `nvidia-smi` and `serving.tp_size`. On other accelerators set `preflight_strict: false`. Pin devices with `CUDA_VISIBLE_DEVICES` regardless; vLLM honours it even though preflight does not. |
| `AdvisorError: api_key must not be stored in AdvisorProfile` | Raw secret string placed inside JSON configuration. | Export the key in your shell (`export INC_ADVISOR_API_KEY=...`) and set `"api_key_env": "INC_ADVISOR_API_KEY"`. |


---

## 11. Model-Specific Quantization Recipes & Field Experience

The curated recipe library lives in [`AUTO_QUANT_RECIPES.md`](AUTO_QUANT_RECIPES.md), with the outer-agent workflow in
[`skills/quantization-recipes/SKILL.md`](../skills/quantization-recipes/SKILL.md). It aggregates validated
AutoRound / auto-quant model recipes and field lessons from validated runs and this repository's docs, including dense vs
MoE/fused-expert models, pre-quantized `model_free` handling, mixed precision `layer_config`/`ignore_layers`,
export formats, diffusion/VLM notes, vLLM/compressed-tensors constraints, and evaluation pitfalls.

### 11.1 Quick usage

1. **Load the skill** in your outer coding agent (or read `skills/quantization-recipes/SKILL.md` manually):
   ```bash
   python recipes/quantization/scripts/sync_skills.py --target ~/.claude/skills
   ```
2. **Inspect without loading weights**:
   ```bash
   inc-quant inspect --model <model> --details --output inspection.json
   ```
3. **Consult the recipe library** (`docs/AUTO_QUANT_RECIPES.md` §3 LLM recipes, §4 diffusion/VLM,
   §5 field lessons) and simulate `ignore_layers` + `layer_config` over the real tensor index before
   writing `quant_run_spec.json`. Key traps include `mlp.gate` matching `gate_proj`, fused groups,
   exported `ignore` coverage vs plaintext weights, MXFP8 `N >= 128`, and model-free/static-KV limits.
4. **Author the spec** using explicit `candidates[].config` for mixed precision:
   ```json
   {
     "schema_version": 2,
     "model": "<MODEL>",
     "workdir": "runs/<name>",
     "candidates": [{
       "name": "dense-mxfp4-mixed",
       "config": {
         "scheme": "MXFP4",
         "model_free": true,
         "export_format": "llm_compressor",
         "ignore_layers": ["visual", "lm_head", "embed_tokens", "mtp", "in_proj_a", "in_proj_b"],
         "layer_config": {
           "self_attn": {"bits": 8, "data_type": "mx_fp", "group_size": 32, "act_bits": 8, "act_data_type": "mx_fp", "act_group_size": 32},
           "linear_attn": {"bits": 8, "data_type": "mx_fp", "group_size": 32, "act_bits": 8, "act_data_type": "mx_fp", "act_group_size": 32}
         }
       }
     }],
     "benchmark": {"driver": "lm_eval", "tasks": ["piqa", "hellaswag", "mmlu", "gsm8k"], "runtime": "vllm"},
     "serving": {"tp_size": 1, "max_model_len": 8192, "gpu_memory_utilization": 0.85, "thinking_mode": "auto"},
     "tolerable_loss": 0.02,
     "permissions": {"approval_policy": "gated"}
   }
   ```
5. **Plan/run/verify**: `inc-quant plan` → `inc-quant run` → inspect export audit, do a real vLLM smoke
   load + deterministic generation, then formal evaluation with raw JSON/SHA-256 evidence. Exit code 20
   requires explicit user approval via `inc-quant resume --approve/--reject`.
6. **Record** the structure fingerprint, matcher-simulated precision table, chosen recipe, version pins,
   caveats and validation results in the run report / recipe doc.

### 11.2 Version scope and provenance

- Evidence spans auto-round 0.15–0.17, transformers 5.x and vLLM 0.28–0.34; module names, predefined
  ignore lists, model-free scheme whitelists and kernel constraints are version-specific. Re-verify with
  the installed auto-round source and actual checkpoint headers.
- Commands in `AUTO_QUANT_RECIPES.md` are reference AutoRound invocations for recipe grounding/isolated
  verification; production runs go through `inc-quant` / `AutoQuantWorkflow` (see §1.3 mapping table).
- Published model recipe manifests are documentation references only and are not part of inc-quant's
  runtime recipe store.
