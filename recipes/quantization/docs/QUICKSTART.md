# Quickstart

This guide runs a complete post-training quantization sweep in five steps using `inc-quant`. For full field definitions, QDA pruning, inner advisor setup, and Python API tutorials, see [`USAGE_GUIDE.md`](USAGE_GUIDE.md).

---

## 1. Install

```bash
# Install control plane and CLI
cd neural-compressor/recipes/quantization
python -m pip install -e ".[test]"

# In your GPU execution environment, ensure AutoRound, vLLM, and lm-eval are installed
python -m pip install auto-round vllm lm-eval
```

---

## 2. Inspect the Model (No Weight Download)

Check module families, parameter counts, `< 128` microscaling alignment risks, and Thinking template support:

```bash
inc-quant inspect --model /models/Qwen3-8B --details
```

---

## 3. Write `quant_run_spec.json`

Save the following specification as `quant_run_spec.json`:

```json
{
  "schema_version": 2,
  "model": "/models/Qwen3-8B",
  "workdir": "runs/qwen3-8b-quickstart",
  "schemes": ["MXFP8", "W4A16"],
  "ignore_layers": ["lm_head", "embed_tokens", "mlp.gate$"],
  "export_format": "llm_compressor",
  "candidate_order": "scheme",
  "checkpoint_retention": "best_only",
  "tolerable_loss": 0.02,
  "selection": "balanced",
  "benchmark": {
    "driver": "lm_eval",
    "tasks": ["piqa", "gsm8k"],
    "backend": "vllm",
    "runtime": "vllm",
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.85
  },
  "serving": {
    "tp_size": 1,
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.85,
    "thinking_mode": "auto"
  },
  "performance": {
    "enabled": true,
    "num_prompts": 16,
    "prompt_len": 256,
    "output_len": 128
  },
  "heuristic_repair": true
}
```

- `serving.thinking_mode: "auto"` evaluates both `thinking=on` and `thinking=off` when the model's chat template supports `enable_thinking`, or runs a single standard pass `("on",)` on plain instruct models. Every active mode must stay within `tolerable_loss`.
- `checkpoint_retention: "best_only"` deletes dominated and `FAIL` checkpoint shards immediately during the sweep while preserving all JSON audit and evaluation logs.

---

## 4. Plan and Run

```bash
# Freeze workflow_plan.json and verify GPU, package, and disk preflight checks
CUDA_VISIBLE_DEVICES=0 inc-quant plan --spec quant_run_spec.json

# Run quantization, post-export repair, tensor sanity audit, evaluation, and throughput probing
CUDA_VISIBLE_DEVICES=0 inc-quant run --workdir runs/qwen3-8b-quickstart
```

### Handling Outer-Agent Approval (`exit 20`)

If the run requires a gated permission (for example `serving.trust_remote_code: true` or a verified `git worktree` runtime patch), `inc-quant run` exits with code `20` and writes `runs/qwen3-8b-quickstart/pending_approval.json`. Review the file and resume:

```bash
CUDA_VISIBLE_DEVICES=0 inc-quant resume \
  --workdir runs/qwen3-8b-quickstart \
  --approve <approval_id>
```

---

## 5. Inspect Results

```bash
inc-quant status --workdir runs/qwen3-8b-quickstart
```

Key output artifacts:

- `runs/qwen3-8b-quickstart/workflow_report.json`: overall status, `best_candidate`, `exit_code`, and `reclaimed_bytes`.
- `runs/qwen3-8b-quickstart/sweep/best_recipe.json`: winning quantization config, SHA-256 digests, accuracy delta, and throughput metrics.
- `runs/qwen3-8b-quickstart/sweep/candidates/<winner_id>/quantized/`: ready-to-serve quantized checkpoint.

To re-check a checkpoint's structure later (exit code `0` passed, `1` failed):

```bash
inc-quant audit --checkpoint runs/qwen3-8b-quickstart/sweep/candidates/<winner_id>/quantized
```

---

## Next Steps

- **Drive `inc-quant` from an Outer Coding Agent (Codex, Copilot CLI, Kimi Code, Claude Code):** see [Section 7 of `USAGE_GUIDE.md`](USAGE_GUIDE.md#7-outer-agent-integration-playbook-inc-quant).
- **Configure Self-Hosted LLM Endpoints for Codex, Copilot CLI, Kimi Code, or `openai_http`:** see [Section 8 of `USAGE_GUIDE.md`](USAGE_GUIDE.md#8-configuring-llm-endpoints-and-inner-advisors-codex-copilot_cli-kimi_code-openai_http).
- **Use Python APIs (`AutoQuantWorkflow`, `execute_sweep`, or `AutoRoundConfig`):** see [`examples/`](../examples/README.md) and [Section 9 of `USAGE_GUIDE.md`](USAGE_GUIDE.md#9-python-api-tutorials).
