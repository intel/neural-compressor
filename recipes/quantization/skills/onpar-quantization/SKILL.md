---
name: onpar-quantization
description: >
  Module-for-module on-par quantization against a reference checkpoint:
  inspect reference/source headers, map NVFP4->MXFP4 and FP8->MXFP8, author an
  explicit inc-quant candidate (model_free, exact layer_config/ignore_layers),
  repair and audit the export, then evaluate with lm_eval. Use when the goal is
  to match a reference model's quantized module set (not just a scheme sweep).
---

# On-Par Quantization

You are the launcher and the watcher. `inc-quant` / `AutoQuantWorkflow` does
the work — never build a custom quantization, evaluation, or retry loop outside
it. Never modify `tasks`, `metrics`, `tolerable_loss`, or `selection` to force
a failing candidate to pass.

Full background, per-model recipe JSON and the upstream-pitfall table are in
[`docs/ONPAR_QUANTIZATION.md`](../../docs/ONPAR_QUANTIZATION.md). The generic
sweep contract is in [`skills/autoround-sweep/SKILL.md`](../autoround-sweep/SKILL.md).

## 1. Definition

"On-par" = **the quantized module set matches a reference checkpoint module for
module**, with only the scheme remapped by bit-width class:

| Reference | Target |
|---|---|
| NVFP4 / W4A16_NVFP4 (group 16) | MXFP4 (group 32, E8M0); W4A16 only when the reference layer is weight-only |
| FP8 (block 128×128 / 32×32 / per-tensor) | MXFP8 (group 32, E8M0) |
| Native MXFP4 / MXFP8 | same format, bit-exact passthrough |
| BF16 / F32 | keep (ignore) |

## 2. Determine the reference module set (header-only)

1. Inspect **both** the source model and the reference checkpoint without
   downloading weights:

   ```bash
   inc-quant inspect --model <source>    --details --output <workdir>/inspection_source.json
   inc-quant inspect --model <reference> --details --output <workdir>/inspection_reference.json
   ```

   Hub inspection reads config.json, model.safetensors.index.json and safetensors
   byte headers via HTTP Range. If coverage is partial, inspection marks
   `remote_header_coverage_partial` (needs_review) — inspect a local copy or
   raise `max_remote_headers`; never guess from the model card.

2. Cross-check three sources: `config.json` (`quantization_config`),
   per-layer `quant_algo` (e.g. `NVFP4` vs `W4A16_NVFP4` — weight-only layers
   have no `input_scale`, or vLLM drops it), and actual tensor dtypes/scale
   shapes. A quantized module has a sibling scale (`weight_scale`,
   `weight_scale_inv`, `.scale`) or a low-bit `weight`.
   - NVFP4: `weight` U8 packed + `weight_scale` F8_E4M3 `[out, in/16]`
   - FP8 block: `weight` F8_E4M3 + F32/E8M0 block scale
   - MXFP4: packed weight + U8/E8M0 scale `[out, in/32]`
   - MXFP8: `weight` F8_E4M3 + U8 scale `[out, in/32]`

3. Build the target set by family/count, derive `ignore_layers` as the
   complement of the source index, and confirm the bidirectional diff against
   the reference is **0 missing / 0 extra** before any large download or run.

## 3. Author an explicit on-par candidate

Write `quant_run_spec.json` with an explicit `candidates` entry so exact
`layer_config` / `ignore_layers` are preserved:

```json
{
  "schema_version": 2,
  "model": "<source path or hub id>",
  "workdir": "runs/onpar-<model>",
  "candidates": [
    {
      "name": "onpar-<model>",
      "config": {
        "scheme": "MXFP8",
        "model_free": true,
        "export_format": "llm_compressor",
        "ignore_layers": "<exact ignore list>",
        "layer_config": {
          "ffn.experts": {"bits": 4, "data_type": "mx_fp"}
        }
      },
      "rationale": "Module-for-module on-par with <reference>",
      "eval_args": {},
      "origin": null,
      "proxy_of": null
    }
  ],
  "ignore_layers": [],
  "benchmark": {"driver": "lm_eval", "tasks": ["piqa", "hellaswag", "mmlu", "gsm8k"]},
  "serving": {"tp_size": 4, "max_model_len": 8192},
  "tolerable_loss": null
}
```

Candidate notes (details and examples in the doc):

- `model_free: true` streams through already-quantized source checkpoints.
  Same-format/same-bit targets pass through bit-exact and only normalize scale
  layout; different targets are dequantized to FP32 and RTN re-quantized — note
  which path applies when you write the report. It can also be set at the
  top-level spec for generated candidates (plain-RTN pipelines only).
- `export_format: "llm_compressor"` (compressed-tensors `mixed-precision`) is
  required for model-free MXFP schemes.
- `layer_config` keys may be exact names, substrings, or anchored regexes. An
  **exact full-name key** overrides AutoRound predefined ignore rules
  (`glm5_next` / `glm_moe_dsa` pre-ignore `layers.0-2.mlp`, `weights_proj`,
  `indexer`). Use `"<name>": "BF16"` to keep an already-quantized source module
  in BF16 (plain `ignore_layers` is rejected for quantized source layers).
- `quant_lm_head: true` when the reference quantizes `lm_head`;
  `quant_nontext_module: true` when a vision tower must be quantized;
  `act_bits: 16` (or preset `MXFP4_W4A16`) creates a W4A16 MXFP4 group with
  `input_activations: null` (requires AutoRound with the W4A16 group patch).

## 4. Plan, run and verify

1. `inc-quant plan --spec quant_run_spec.json` and review `inspection.json`,
   `workflow_plan.json` candidate config and preflight.
2. `inc-quant run --workdir <workdir>`. On exit code 20 read
   `pending_approval.json` and ask the user before `inc-quant resume --approve`.
3. Read `workflow_report.json`, `sweep/sweep_report.json`,
   `sweep/best_recipe.json`; never scrape terminal tables.
4. `inc-quant audit --checkpoint <candidate>/quantized` verifies index/shard
   coverage, byte offsets, `total_size`, fused projection consistency, scale
   NaN/Inf/zero, and MXFP **`scale_layout_mismatch`** (scale dtype/shape must
   match the declared `mxfp4-pack-quantized` / `mxfp8-quantized` format — this
   catches block-FP8 passthrough falsely declared as MXFP8).
5. Beyond the automatic audit, check:
   - config targets/ignore use vLLM runtime names (`language_model.model.*`,
     `visual.*`, `RoutedExperts`, `re:.*lm_head.*`, trailing-dot mapping);
   - `Linear` catch-all did not land in the 4-bit group;
   - special runtime paths (DeepSeek-V4 `wo_a` is_bmm, quantized embedding,
     quantized vision tower, DeepSeek-V4.1 `engram.embed.scale` passthrough).

## 5. Evaluation and delivery

- Benchmark through `BenchmarkEvalConfig` / `inc-quant run`: full-sample
  `piqa`, `hellaswag`, `mmlu`, `gsm8k`; gsm8k 5-shot chat template with
  `generation_config: {"max_gen_toks": 2048}` and eval args
  `apply_chat_template`, `fewshot_as_multiturn`, `num_fewshot: 5` (the direct
  lm_eval driver forwards these). Keep baseline and candidate on the same
  host/protocol and compare relative loss.
- Pin the vLLM commit and serving flags via `serving.vllm_recipe_path` when
  available; on-par recipes commonly need `kv_cache_dtype=fp8`,
  `language_model_only`, `reasoning_parser`, or `attention_config` /
  `engram_config` / `kernel_config` (all accepted VllmRecipe serve args).
- Deliver a model card with the module map, counts, `inc-quant` artifacts and
  any vLLM/AutoRound patches in the model directory.

## Prohibited

- Building a second quantization, evaluation, or retry loop outside `inc-quant`
  / `AutoQuantWorkflow` (mini-slice smoke checks must not replace the sweep).
- Modifying `tasks`, `metrics`, `tolerable_loss`, `selection`, or baseline
  scores to make a candidate pass.
- Auto-approving `trust_remote_code` or `sandbox_patch` without explicit user
  confirmation.
- Reporting a `--limit` smoke score or an unvalidated shortlist as a production
  result.
