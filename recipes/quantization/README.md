# Automated Post-Training Quantization Recipes (`inc_auto_quant`)

`inc_auto_quant` provides a deterministic post-training quantization (PTQ) sweep engine and command-line interface (`inc-quant`) for Intel Neural Compressor and AutoRound. It automates header-only model inspection, mixed-precision candidate composition, checkpoint export repair and scale-tensor sanity auditing, optional QDA KL-divergence proxy pruning, formal accuracy evaluation (including Thinking dual-mode models), paired offline vLLM throughput probing, streaming checkpoint garbage collection, and optional LLM-assisted self-healing.

The control plane (`inc_auto_quant`) uses only the Python standard library at import time (`inc_core_required_at_import = false`), while interoperating bidirectionally with `neural_compressor.torch.quantization.AutoRoundConfig`.

---

## Documentation Map

| Document | Scope |
|---|---|
| [`docs/QUICKSTART.md`](docs/QUICKSTART.md) | 10-minute end-to-end walkthrough from installation to selecting a winning checkpoint. |
| [`docs/USAGE_GUIDE.md`](docs/USAGE_GUIDE.md) | Complete step-by-step manual: CLI commands, `QuantRunSpec` reference, Thinking dual-mode, throughput probing, QDA pruning, Outer-Agent playbook (`inc-quant`), LLM endpoint configuration (`codex`, `copilot_cli`, `kimi_code`, `openai_http`), Python APIs, and troubleshooting. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Four-plane system architecture, candidate state machine, 3-tier self-healing loop, SHA-256 identity contracts, and INC core integration boundary. |
| [`docs/REAL_RUN_USAGE_CODEX.md`](docs/REAL_RUN_USAGE_CODEX.md) | Field report from a 20-candidate `Qwen4-35B-A3B` (`MXFP4` / `MXFP8`) run on NVIDIA H200 with vLLM and Codex advisor. |
| [`docs/RELEASE_REPORT.md`](docs/RELEASE_REPORT.md) | Verification matrix, test coverage, fault-handling guarantees, and known boundaries. |
| [`examples/`](examples/README.md) | Ready-to-adapt templates for declarative (`QuantWorkflowEngine`) and composable (`execute_sweep`) Python usage. |

---

## Key Capabilities

- **Header-Only Model Inspection (`inc_auto_quant.inspection`):** Classifies local directories or remote Hugging Face repositories (via HTTP `Range` requests on safetensors headers, zero weight downloads) into module families (`attention`, `routed_experts`, `shared_expert`, `dense_mlp`, `router`, `embedding`, `lm_head`, `vision`, `mtp`, `ple`, `hyper_connection`, `indexer`, `norms`) and flags `< 128` microscaling alignment risks.
- **Funnel Candidate Composition (`inc_auto_quant.candidates`):** Composes scheme policies (`MXFP8`, `FP8-block`, `W8A16`, `W4A16`, `NVFP4`, `MXFP4`, mixed expert/attention policies, AutoScheme) with algorithm recipes (`rtn`, `opt-rtn`, `awq-rtn`, `hmt-awq-rtn`, `auto-round-light`, `auto-round`, `auto-round-v2`), ordered from mildest precision to most aggressive compression.
- **Deterministic Post-Export Repair & Sanity Audit (`inc_auto_quant.export_check`, `inspection`):** Automatically restores stripped multimodal/nested `config.json` fields, fills missing `gate_up_proj` `extra_config` entries, reconciles `model.safetensors.index.json` `total_size`, propagates `chat_template.jinja`, and scans exported checkpoints for zero quantized layers, fused-projection (`qkv_proj`, `gate_up_proj`) scheme mismatches, and `NaN`/`Inf`/all-zero scale tensors before serving.
- **Formal Benchmark & Thinking Dual-Mode Evaluation (`inc_auto_quant.benchmark_evaluator`, `thinking`):** Evaluates checkpoints via `lm_eval` or `evalscope` (reusing a single vLLM OpenAI server across `thinking=on` and `thinking=off` passes) and gates each mode independently against `tolerable_loss` so single-mode regressions are never masked by composite averages.
- **Paired Offline vLLM Throughput Probing (`inc_auto_quant.performance`):** Runs isolated child-process `vllm.LLM.generate` probes with calibrated prompt/decode token counts, baseline caching, `speedup`, `compression_ratio`, and Pareto-safe `"balanced"` selection.
- **Validated QDA KL-Divergence Pruning (`inc_auto_quant.qda`, `prune`):** Supports `off`, `observe`, and fail-closed `prune` modes via external `qda-kl`, with automatic fallback to `full_eval`.
- **Streaming Checkpoint Garbage Collection (`inc_auto_quant.gc`):** Deletes dominated or `NO-GO` weight shards immediately during the sweep (`best_only` by default) while preserving JSON audit/evaluation evidence and `gc_receipt.json`.
- **Outer Approval Boundary & Optional Inner Advisors (`inc_auto_quant.engine`, `advisor`):** Pauses privileged actions (`trust_remote_code`, advisor escalations, `git worktree` patches) with exit code `20` and `pending_approval.json`. Supports optional schema-bound `ArchitectureAdvisor`, `RuntimeEvalAdvisor`, and `SelfHealAdvisor` over OpenAI-compatible HTTP (`DirectOpenAIAdvisor`) or isolated CLI agents (`codex`, `copilot_cli`, `kimi_code`).

---

## Repository Layout

```text
recipes/quantization/
├── inc_auto_quant/           # Core Python package and `inc-quant` CLI implementation
│   └── advisor/              # HTTP & CLI advisor transports, endpoint profiles, ATIF v1.6, Harbor adapter
├── schema/                   # JSON Schema Draft 2020-12 contracts (schema_version = 1)
├── golden/                   # Contract fixture payloads validated against `schema/`
├── skills/                   # Read-only agent skills (`autoround-sweep`, `benchmark-evaluate`, `advisor-*`)
├── scripts/                  # `configure_advisor_endpoint.py` and `sync_skills.py`
├── examples/                 # Declarative workflow and low-level sweep templates
├── docs/                     # Quickstart, step-by-step usage guide, architecture, and release report
├── tests/                    # Contract, unit, and integration test suite
├── capability_matrix.json    # Supported schemes, algorithms, backends, and release contract flags
└── artifact_manifest.json    # Canonical SHA-256 and byte-size ledger for package artifacts
```

---

## Quick CLI Overview

Install the package and inspect `inc-quant` commands:

```bash
cd recipes/quantization
python -m pip install -e ".[test]"
```

```bash
# 1. Inspect model structure and alignment risks without loading weights
inc-quant inspect --model /models/Qwen3-8B --details --output inspection.json

# 2. Validate QuantRunSpec, run preflight checks, and freeze workflow_plan.json
CUDA_VISIBLE_DEVICES=0 inc-quant plan --spec quant_run_spec.json

# 3. Execute quantization, export repair, audit, evaluation, and streaming GC
CUDA_VISIBLE_DEVICES=0 inc-quant run --spec quant_run_spec.json

# 4. If exit code is 20 (pending_approval.json), approve and resume
CUDA_VISIBLE_DEVICES=0 inc-quant resume --workdir runs/qwen3-8b --approve <approval_id>

# 5. Inspect status or reclaim remaining checkpoint shards
inc-quant status --workdir runs/qwen3-8b
inc-quant gc --workdir runs/qwen3-8b --policy best_only
```

For complete `quant_run_spec.json` and `advisor_profile.json` templates, step-by-step workflows, and Python API examples, see [`docs/QUICKSTART.md`](docs/QUICKSTART.md) and [`docs/USAGE_GUIDE.md`](docs/USAGE_GUIDE.md).

---

## Neural Compressor `AutoRoundConfig` Interoperability

Winning recipes produced by `inc-quant` translate directly to and from `neural_compressor.torch.quantization.AutoRoundConfig`:

```python
from neural_compressor.torch.quantization import convert, prepare
from inc_auto_quant import from_inc_autoround_config, to_inc_autoround_config

quant_config = to_inc_autoround_config(
    {
        "scheme": "MXFP4",
        "alg_configs": ["hadamard", "rtn"],
        "layer_config": {"self_attn": {"bits": 8, "data_type": "mx_fp"}},
        "ignore_layers": ["lm_head", "mlp.gate$"],
    },
    output_dir="exports/mxfp4-mixed",
    export_format="llm_compressor",
    reloading=False,
)

model = prepare(model="/models/Qwen3-8B", quant_config=quant_config)
exported_dir = convert(model)

roundtrip_dict = from_inc_autoround_config(quant_config)
```

---

## Validation

Run the CPU contract, unit, and integration suite (no GPU or network access required):

```bash
cd recipes/quantization
pytest -p no:cacheprovider
```

The test suite validates every JSON Schema and golden payload, recomputes `candidate_id` / `plan_id` / `execution_id`, verifies SHA-256 digests in `artifact_manifest.json`, and exercises candidate generation, post-export repair, scale-tensor decoding, Thinking dual-mode gating, throughput selection, streaming GC, and 3-tier self-healing.

