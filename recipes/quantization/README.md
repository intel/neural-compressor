# inc_auto_quant: Agent-driven Automatic Quantization for Neural Compressor

`inc_auto_quant` and its command-line tool `inc-quant` quantize a model with
AutoRound under several candidate configurations, evaluate each candidate
against the unquantized model on a fixed benchmark, and select the checkpoint
that stays within an accuracy tolerance. Every step writes a JSON artifact with
a SHA-256 record, so an interrupted run can be resumed and a finished run can be
audited.

The package imports with the Python standard library only. GPU dependencies
(`torch`, `auto-round`, `vllm`, `lm_eval` or `evalscope`) are needed only for
the stages that use them. A selected candidate converts to and from
`neural_compressor.torch.quantization.AutoRoundConfig`.

## Documentation

| Document | Contents |
|---|---|
| [`docs/QUICKSTART.md`](docs/QUICKSTART.md) | Install, write a run specification, run one sweep, read the result |
| [`docs/USAGE_GUIDE.md`](docs/USAGE_GUIDE.md) | CLI reference, `AutoQuantConfig` fields, thinking modes, throughput, KL proxy pruning, advisors, Python API, troubleshooting |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Components, run sequence, accuracy gate, selection, identities, workdir layout |
| [`docs/ONPAR_QUANTIZATION.md`](docs/ONPAR_QUANTIZATION.md) | Module-for-module on-par quantization guide, per-model recipes and AutoRound/vLLM pitfalls |
| [`docs/AUTO_QUANT_RECIPES.md`](docs/AUTO_QUANT_RECIPES.md) | Model-specific AutoRound/auto-quant recipes, scheme/algorithm/export reference, diffusion/VLM notes and field lessons |
| [`docs/REAL_RUN_USAGE_CODEX.md`](docs/REAL_RUN_USAGE_CODEX.md) | Report of a 20-candidate `Qwen4-35B-A3B` MXFP4/MXFP8 run on H200 |
| [`docs/RELEASE_REPORT.md`](docs/RELEASE_REPORT.md) | Test coverage and known limitations |
| [`examples/`](examples/README.md) | Python examples for `AutoQuantWorkflow` and `execute_sweep` |

## What a run does

| Step | Module | Notes |
|---|---|---|
| Inspect the model | `inspection` | Reads `config.json`, the safetensors index and headers (HTTP range requests for Hub models), never the weights. Groups tensors into module families (attention, routed/shared experts, dense MLP, router, embedding, `lm_head`, vision, MTP, …) and flags dimensions below 128 that break microscaling block sizes. |
| Build candidates | `candidates`, `recipe_catalog` | Explicit candidates, or presets: scheme policies (`mxfp8`, `fp8-block`, `w8a16`, `mxfp4`, `w4a16`, `nvfp4`, mixed expert/attention, AutoScheme) combined with algorithm policies (`rtn`, `opt-rtn`, `awq-rtn`, `auto-round-light`, `auto-round`, `auto-round-v2`, …). |
| Quantize | `backends.autoround` | AutoRound per candidate; the effective arguments are recorded in `quantization_run.json`. |
| Repair and audit the export | `export_check`, `inspection` | Restores dropped `config.json` keys, fixes the index `total_size`, copies `chat_template.jinja`; checks shard coverage, fused-projection scheme consistency and scale tensors for NaN/Inf/zero. |
| KL proxy (optional) | `qda`, `prune` | `observe` records a KL score; `prune` evaluates only a shortlist. |
| Evaluate and gate | `benchmark_evaluator`, `thinking`, `sweep` | `lm_eval` or `evalscope` on vLLM. Relative loss against the cached baseline, checked separately for each thinking mode. |
| Throughput (optional) | `performance` | Paired offline vLLM generation for baseline and candidate. |
| Select | `sweep` | `accuracy`, `accuracy_then_throughput`, `throughput` or `balanced`. |
| Retain checkpoints | `gc` | `best_only` (default), `shortlist_and_best`, `all` or `none`; JSON evidence is always kept. |

Runs are unattended by default. An action that needs a permission
(`trust_remote_code`, a code patch) pauses with exit code 20 under
`approval_policy: gated`, ends the run under `deny`, or proceeds under `auto`.
Optional LLM advisors (OpenAI-compatible HTTP, or the `codex`, `copilot_cli`,
`kimi_code` CLIs) can help classify new architectures and propose repairs. They
are disabled by default and cannot change the benchmark or the gate.

## Install

```bash
cd recipes/quantization
python -m pip install -e ".[test]"       # inc-quant and the test dependencies
inc-quant --version
```

The GPU stages also need `auto-round`, `vllm` and `lm_eval` (or `evalscope`)
in the same environment. `inc-quant plan` records in `preflight.json` whether
`auto-round` and `vllm` are installed. It does not check `lm_eval` or
`evalscope`.

## Commands

```bash
# Model structure and alignment risks, without downloading weights
inc-quant inspect --model Qwen/Qwen3-8B --details --output inspection.json

# Validate the spec, run preflight, freeze <workdir>/workflow_plan.json
CUDA_VISIBLE_DEVICES=0 inc-quant plan --spec quant_run_spec.json

# Execute a planned workdir (or pass --spec to plan and run in one step)
CUDA_VISIBLE_DEVICES=0 inc-quant run --workdir runs/qwen3-8b

# Exit code 20: read <workdir>/pending_approval.json, then approve or reject
CUDA_VISIBLE_DEVICES=0 inc-quant resume --workdir runs/qwen3-8b --approve <approval_id>

# Progress, retention, and a standalone checkpoint check
inc-quant status --workdir runs/qwen3-8b
inc-quant gc --workdir runs/qwen3-8b --policy best_only
inc-quant audit --checkpoint runs/qwen3-8b/sweep/candidates/<id>/quantized
```

| Exit code | Meaning |
|---|---|
| 0 | completed (`audit`: checkpoint passed) |
| 1 | `audit` only: checkpoint failed the audit |
| 2 | error, or run blocked (preflight failed, permission denied) |
| 20 | waiting for approval |

The result is in `<workdir>/workflow_report.json` (status and best candidate),
`<workdir>/sweep/sweep_report.json` (every candidate) and
`<workdir>/sweep/best_recipe.json`. The selected checkpoint is
`<workdir>/sweep/candidates/<id>/quantized/`.

## Using a result with Neural Compressor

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

## Layout

```text
recipes/quantization/
├── inc_auto_quant/         package and CLI; advisor/ holds the advisor transports
├── schema/                 JSON Schema (draft 2020-12) for every artifact, schema_version 1
├── golden/                 example artifacts validated against schema/
├── skills/                 instructions for coding agents that drive inc-quant (including quantization-recipes)
├── scripts/                configure_advisor_endpoint.py, sync_skills.py
├── examples/               Python examples
├── docs/
├── tests/
├── capability_matrix.json  supported schemes, algorithms, export formats
└── artifact_manifest.json  SHA-256 and size of every file in this directory
```

## Tests

```bash
cd recipes/quantization
pytest -p no:cacheprovider
```

The suite needs no GPU and no network. It validates the schemas and golden
files, recomputes the identities, checks `artifact_manifest.json`, and covers
candidate composition, export repair, scale decoding, per-mode gating,
throughput selection, retention and the repair paths.
