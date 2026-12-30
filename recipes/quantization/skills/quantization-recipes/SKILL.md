---
name: quantization-recipes
description: >
  Choose and validate a model-specific AutoRound / inc-quant quantization recipe:
  dense vs MoE schemes, mixed-precision layer_config/ignore_layers, model_free vs
  calibrated tuning, export format, vLLM/compressed-tensors constraints, diffusion
  and multimodal handling, and field-tested fixes. Use before authoring a spec
  for an unfamiliar or large model, or when a quantized checkpoint fails to load
  or drops accuracy.
---

# Quantization Recipes (model-specific knowledge & field experience)

Use this skill to turn a model + target scheme into a **grounded, validated
quantization plan**, then encode that plan as a declarative inc-quant spec.
Full model commands, structure tables, pitfall evidence and the recipe index are
in [`docs/AUTO_QUANT_RECIPES.md`](../../docs/AUTO_QUANT_RECIPES.md); on-par
module alignment is in [`docs/ONPAR_QUANTIZATION.md`](../../docs/ONPAR_QUANTIZATION.md).
Always verify facts against the actual checkpoint headers and installed
auto-round source — historical recipes are templates, not blind copies.

## When to use

- A model is large MoE, fused-expert, hybrid-attention (MLA/DSA/linear-attn),
  multimodal/VLM, diffusion, or already quantized (FP8/MXFP/NVFP4).
- You need to decide `scheme`, `model_free` vs calibrated tuning, `layer_config`,
  `ignore_layers`, `export_format`, mixing experts/attention precision, or
  static FP8 KV/attention.
- A quantized checkpoint fails vLLM loading, has wrong shape/dtype census, or
  accuracy dropped unexpectedly.

## Ground truth (read before emitting any command/spec)

1. **`docs/AUTO_QUANT_RECIPES.md`** — curated recipe library, source-verified
   AutoRound scheme/algorithm/format tables, model-specific commands, diffusion/VLM
   notes, field lessons, validation checklist.
2. **`docs/ONPAR_QUANTIZATION.md`** — on-par module-for-module recipes and
   validated mapping/export/audit guidance.
3. **Installed auto-round source** — do not invent flags. Confirm scheme presets
   (`from auto_round.schemes import PRESET_SCHEMES`), algorithm constraints,
   matcher behavior and export formats in the checkout used by the runner.
4. **Actual checkpoint** — `config.json` + `model.safetensors.index.json` +
   representative safetensors headers; never infer from model name alone.

## Hard rules

- **Never fabricate module names or CLI flags.** Derive every pattern from the
  real tensor index and every flag from the reference/installed source.
- **Analyze without loading weights** for large models; use HTTP Range/local
  headers and collapse `experts.\d+` for counts.
- **Execute production runs through `inc-quant` / `AutoQuantWorkflow`** with a
  declarative spec; direct `auto-round` snippets are reference/verification or
  isolated experiments only. Never build a second quant/eval/retry loop.
- **Never alter tasks, metrics, tolerable_loss, selection or baseline** to force
  a pass. Legitimate accuracy degradation is an outcome, not a repair target.
- **Do not copy ignore lists across schemes** (MXFP8 vs MXFP4 vs INT4) or across
  model families; sensitive-layer ranking and matcher behavior change.
- **Final validation is a real load + smoke generation + formal evaluation**, not
  just a successful quantize/export.

## Procedure

1. **Analyze structure**:
   - `inc-quant inspect --model <model> --details --output inspection.json`
   - `config.json`: architecture, model_type, dtype, layers, MoE fields, attention
     layout (`layer_types`, MLA/DSA/linear-attn), MTP/nextn, vision/audio, PLE,
     hyper-connection, tied embeddings, source `quantization_config`.
   - index + headers: per-expert vs fused 3-D experts (`gate_up_proj`,
     `down_proj`), small-N linears (e.g. N<128), already FP8/MXFP/NVFP4/packed
     tensors, actual router names.
2. **Consult the recipe library**: find the closest family in
   `AUTO_QUANT_RECIPES.md` §3/§4; note version caveats and the **effective**
   precision allocation (not just the nominal default scheme).
3. **Simulate the matcher**: apply `ignore_layers` + `layer_config` + auto-added
   skip patterns over the full tensor-name list. Produce a per-module precision
   table and check:
   - fused groups (`q/k/v/o`, `gate_proj/up_proj`, `in_proj_a/b`) have consistent
     scheme;
   - `mlp.gate` substring does not accidentally ignore `gate_proj` on dense
     models; use anchored `mlp.gate$` for router only;
   - non-`gate` routers (`router`, `router.proj`) and `shared_expert_gate` are
     protected explicitly;
   - plaintext Linears all appear in exported `ignore` (otherwise vLLM builds
     quantized layers → `KeyError '<layer>.weight'`);
   - MXFP8 has no `out_features < 128` layers; W4A16 group 128 divisibility; MX
     g32 divisibility; INT4 Marlin per-TP intermediate alignment where relevant.
4. **Choose scheme/method/format** using the decision table:
   - huge MoE (>~100B, routed experts dominant) → `model_free` RTN (`iters=0`),
     experts MXFP4 (`MXFP4_RCEIL` for fused MoE where supported), protect
     attention/router/shared gate/embed/head/MTP, `AR_MODEL_FREE_SHARD_PARALLELISM=1`;
   - smaller dense/multimodal → calibrated `--iters 200` (nsamples 128,
     seqlen 2048), MXFP4 text MLP with attention/vision BF16; enable_alg_ext if
     accuracy needs it;
   - static FP8 KV/attention → calibrated path (`method: autoround` + rtn/tuning);
     `model_free` + static flags is rejected in auto-round 0.17;
   - pre-quantized source → inspect `quantization_config`; model-free may
     dequantize supported 2-D FP8/MX formats, but native packed MX experts
     (gpt-oss) must use model-load `iters=0`; baseline is source quantized model;
   - export: MXFP4/MXFP8/FP8 → `llm_compressor`; INT4 W4A16 → `auto_round`
     (GPTQ packing); diffusion → `auto_round` for vLLM-Omni, `fake` only
     in-process; SVDQuant→Nunchaku validated only for FLUX.1.
5. **Author the inc-quant spec** (map flags per `AUTO_QUANT_RECIPES.md` §1.3):
   explicit `candidates[0].config` for mixed precision (scheme/layer_config/
   ignore_layers/export_format/model_free/iters/algorithm); `benchmark` +
   `serving` (thinking modes, max_model_len, gpu_memory_utilization, tp_size);
   `permissions` (`trust_remote_code` requires approval).
6. **Validate and execute**:
   - `inc-quant plan --spec quant_run_spec.json` (check preflight GPU/disk/packages);
   - `inc-quant run --workdir <dir>` (exit 20 → inspect `pending_approval.json`,
     ask user, `inc-quant resume --approve/--reject`);
   - check `workflow_report.json`, `sweep_report.json`, `best_recipe.json`,
     export audit/census (config groups vs tensor dtypes, no double prefixes, no
     zero packed layers, scale finite);
   - run vLLM/engine smoke load + deterministic generation (catches N≥128,
     Marlin alignment, config/loader issues before full eval);
   - run formal evaluation with locked protocol + baseline, both thinking modes
     where applicable; report raw JSON/SHA-256 evidence, never terminal tables.
7. **Record recipe & caveats**: save analysis (`analysis.md` style from
   `AUTO_QUANT_RECIPES.md` / `ONPAR_QUANTIZATION.md`), exact command/spec,
   version pins, expected vs observed allocation, pitfalls and validation.
8. **New/day-0 architecture**: follow §5.5 of `AUTO_QUANT_RECIPES.md` — probe
   transformers/vLLM/auto-round registry support, pick the inference carrier,
   run model-free RTN to establish the floor, smoke the quantized checkpoint
   before full evaluation, and check tuning export fidelity (config drift,
   wildcard shard keys, orphan tensors).

## High-signal pitfalls (see §5 of the doc for details)

- **Gate trap**: bare `mlp.gate` matches `mlp.gate_proj`; `.gate.` protects
  `mlp.gate.weight` but not `experts.*.gate_proj`; `router`/`router.proj` needs
  explicit ignore.
- **Export/weights mismatch**: `ignore`/`config_groups` must match every stored
  tensor dtype; mismatch causes vLLM `KeyError: '<layer>.weight'`.
- **Nested config double prefix**: model-load export of composite/VLM configs
  can write `model.language_model.language_model.*` unless
  `--disable_low_cpu_mem_usage`; model_free avoids it.
- **MXFP8 `mm_mxfp8` N≥128**: keep small-N projections (`in_proj_a/b`,
  hyper-connection block weights) BF16.
- **Fused groups**: never mix quantized/BF16 within `gate_up_proj`/QKV/
  `in_proj_ba`; fused expert 3-D tensors must be split before `layer_config`.
- **Model-free limits**: whitelist excludes `MXFP4_RCEIL` in 0.15 lineage;
  static FP8 KV/Attn incompatible; native packed MX experts not dequantized.
- **GLM predefined ignore**: `glm5_next`/`glm_moe_dsa` predefined rules add
  `self_attn`/dense-layer skips that `--ignore_layers` cannot remove; inspect
  matcher + exported census (and avoid unmotivated top-level `first_k_dense_replace`
  fallback).
- **INT4 model-free weak**: use `--asym`/finer group or prefer MXFP4; calibration
  tuning can restore accuracy (Qwen4 PLE lesson).
- **Thinking / eval**: Qwen3.5 thinking-on can tank GSM8K strict-match; disable
  thinking or gate thinking on/off separately; small-sample scores need paired
  significance; lock protocols.
- **Runtime**: CEPH needs `safetensors_load_strategy=prefetch`; vLLM V1 hang at
  TP=1 → `VLLM_ENABLE_V1_MULTIPROCESSING=0`; heterogeneous Gemma-4 per-layer
  head_dim/KV heads; FlashInfer/flash-attn ABI pins; custom architectures may
  silently skip runtime patches (smoke against BF16).

## Deliverables

- `analysis.md` (or recipe section) with: model structure fingerprint, tensor
  inventory, matcher-simulated precision table, chosen scheme/method/format,
  ignore/layer_config rationale, recommended command/spec, caveats, validation
  plan/results.
- A reproducible `quant_run_spec.json` / recipe pin and verified artifacts
  (workflow/sweep reports, export audit, raw eval JSON evidence).

## Example mapping

For a dense multimodal model with small linear-attention projections:
```json
{
  "schema_version": 2,
  "model": "<MODEL>",
  "workdir": "runs/<name>",
  "candidates": [{
    "name": "mxfp4-mixed",
    "config": {
      "scheme": "MXFP4",
      "model_free": true,
      "export_format": "llm_compressor",
      "ignore_layers": "visual,lm_head,embed_tokens,mtp,in_proj_a,in_proj_b",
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
Always replace placeholders with the real model path, verified ignore names and
actual target GPU/topology.
