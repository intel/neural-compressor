# On-Par Quantization: Module-for-Module Alignment with a Reference Checkpoint

This guide captures the on-par quantization workflow and the hard-won AutoRound /
compressed-tensors / vLLM lessons from the DeepSeek-V4-Flash-0731, GLM-5.3-Flash,
Qwen3.6-35B-A3B, Hy4, DeepSeek-V4.1-Flash-1214, GLM-5.3 and
Muse-Glimmer-1.5-30B quantization campaigns.

The companion outer-agent skill is
[`skills/onpar-quantization/SKILL.md`](../skills/onpar-quantization/SKILL.md).
For the generic sweep contract see [`skills/autoround-sweep/SKILL.md`](../skills/autoround-sweep/SKILL.md).

## 1. Definition

"On-par" means **the set of quantized modules matches a reference checkpoint module
for module**, with only the scheme remapped by bit-width class. It does *not* mean
numerically identical weights.

| Reference scheme | Target scheme |
|---|---|
| NVFP4 (W4A4 or W4A16_NVFP4, group 16) | **MXFP4** (E2M1, group 32, E8M0) — W4A4 by default; use a W4A16 group (`act_bits: 16`) when the reference's NVFP4 layers are weight-only |
| FP8 E4M3 (block 128×128, block 32×32 or per-tensor) | **MXFP8** (E4M3, group 32, E8M0) |
| Native MXFP4 / MXFP8 | keep the same format (AutoRound `model_free` passes it through bit-exact) |
| BF16 / F32 | keep BF16 / F32 (`ignore_layers`) |
| FP8 KV cache (`kv_cache_quant_algo: FP8`) | runtime `--kv-cache-dtype fp8` (not a weight scheme) |

## 2. Establish the Reference Module Set (header-only, no weight download)

1. `inc-quant inspect --model <source-or-hub-id> --details --output inspection.json`
   for **both** the source and the reference checkpoint. Inspection reads only
   `config.json`, `model.safetensors.index.json` and safetensors byte headers
   (HTTP `Range` for Hub models). Remote inspection reads up to
   `DEFAULT_MAX_REMOTE_HEADERS` (512) shard headers; larger checkpoints that stop
   early become `needs_review` with `remote_header_coverage_partial`.
2. Cross-check three independent sources. Any one of them can lie:
   - `config.json` (`quantization_config.quantized_layers`, `config_groups`,
     `ignore`/`exclude_modules`, `kv_cache_quant_algo`);
   - per-layer `quant_algo` (e.g. `W4A16_NVFP4` vs `NVFP4` — a config group can say
     4-bit activations while per-layer metadata says weight-only and vLLM drops
     `input_scale`);
   - actual tensors in the safetensors headers:
     - NVFP4: `weight` U8 packed + `weight_scale` F8_E4M3 `[out, in/16]` (+ F32
       `weight_scale_2` / `input_scale`);
     - FP8 block: `weight` F8_E4M3 + `weight_scale` / `weight_scale_inv`
       F32/F8_E8M0 block scale;
     - MXFP4: `weight` I8/U8 packed + `weight_scale` U8/F8_E8M0 `[out, in/32]`;
     - MXFP8: `weight` F8_E4M3 + `weight_scale` U8 `[out, in/32]`.
   A module is quantized if it has a sibling scale tensor (or a low-bit `weight`).
   Model cards are not authoritative: Qwen3.6's card says only MoE linear layers
   are quantized, while the checkpoint also quantizes attention (FP8), shared
   experts and `lm_head` (NVFP4); DeepSeek-V4.1's card misplaced `engram.embed`
   under "kept in BF16" when it is FP8/MXFP8-equivalent passthrough.
3. Build the target module set (by family and count), take the complement of the
   source index as `ignore_layers`, and check the bidirectional diff against the
   reference is **zero** (missing 0 / extra 0). Do this before downloading a
   600 GB source or burning GPU hours.

## 3. Author the on-par candidate

Use an explicit `candidates` entry so the exact `layer_config` / `ignore_layers`
are preserved. `inc-quant` passes the candidate config straight to AutoRound.

```json
{
  "schema_version": 2,
  "model": "/models/DeepSeek-V4.1-Flash-1214",
  "workdir": "runs/dsv41-onpar",
  "candidates": [
    {
      "name": "onpar-dsv41-1214",
      "config": {
        "scheme": "MXFP8",
        "model_free": true,
        "export_format": "llm_compressor",
        "ignore_layers": "vision,aligner,compressor,indexer.weights_proj,indexer.wk,markov_head,confidence_head,ffn.gate,head,embed,norm",
        "layer_config": {
          "ffn.experts": {"bits": 4, "data_type": "mx_fp"}
        }
      },
      "rationale": "On-par with the source FP4/FP8 checkpoint (MXFP4 experts, MXFP8 dense).",
      "eval_args": {},
      "origin": null,
      "proxy_of": null
    }
  ],
  "benchmark": {"driver": "lm_eval", "tasks": ["piqa", "hellaswag", "mmlu", "gsm8k"]},
  "serving": {"tp_size": 4, "max_model_len": 8192},
  "tolerable_loss": null
}
```

Key configuration points:

- **`model_free: true`** lets AutoRound stream through checkpoints that are already
  quantized. When the source format and bit-width equal the target (`FP4→MXFP4`,
  `FP8→MXFP8` in a compatible layout) AutoRound passes weights through bit-exact
  and only normalizes scale layout (e.g. a 32×32 or 128×128 block scale expanded
  per-row to group 32). When the target differs (e.g. a block-FP8 source exported
  as MXFP4/MXFP8), it dequantizes to FP32 and re-quantizes with RTN — record the
  sampling RMSE in the report. `model_free` also works at the top-level spec so
  built-in scheme presets inherit it (only plain-RTN pipelines survive the
  capability probe).
- **`export_format: "llm_compressor"`** (compressed-tensors `mixed-precision`) is
  required for `model_free` MXFP schemes.
- **`ignore_layers`** is merged with AutoRound's predefined ignore rules (union,
  not replacement). `_BLOCK_NAME_TO_IGNORE = ("shared_expert_gate.", ".gate.",
  "embed", "conv")` is a hard skip.
- **`layer_config`** keys can be exact module names, substrings (e.g.
  `"mlp.experts"`) or anchored regexes (`^model\\.layers\\.(?:[3-9])\\.mlp\\.experts\\.`).
  An **exact full-name key** in `layer_config` overrides a predefined ignore rule;
  substring keys do not. This is the escape hatch for architectures such as
  `glm5_next` / `glm_moe_dsa`, where AutoRound pre-ignores
  `layers.0-2.mlp`, `weights_proj` and `indexer`: list the dense MLP layers
  explicitly (MXFP4), and quantized source modules you want to keep BF16 via a
  `layer_config` entry `"<name>": "BF16"` (ignoring an already-quantized source
  module is rejected by AutoRound).
- **`quant_lm_head: true`** quantizes `lm_head` (needed when the reference does).
  With `llm_compressor` this combination is guarded in some AutoRound CLI versions
  and may need the upstream patch/version noted in §7.
- **`quant_nontext_module: true`** is required when a vision tower must be
  quantized; otherwise AutoRound's automatic text-only detection skips it.
- **W4A16 MXFP4 groups**: AutoRound ≥0.18 with the `MXFP4_W4A16` preset (or
  `act_bits: 16` in the layer entry) exports an `input_activations: null` group;
  the disk tensors are identical to W4A4 MXFP4, only the config groups differ.

## 4. Verify the export

`inc-quant run` performs the deterministic export repair and checkpoint audit for
every candidate (`inc-quant audit --checkpoint <dir>` reruns it standalone):

- index/shard coverage, byte offsets, payload size and `metadata.total_size`
  (missing or stale `total_size` is repaired);
- `zero_packed_layers`, fused `q_proj`/`k_proj`/`v_proj` and
  `gate_proj`/`up_proj` scheme and physical-layout consistency;
- scale tensor NaN/Inf/all-zero scan;
- **`scale_layout_mismatch`** for MXFP exports: a `mxfp8-quantized` module must
  have `weight` `F8_E4M3 [out, in]` + `weight_scale` `U8 [out, ceil(in/32)]`; a
  `mxfp4-pack-quantized` module must have `weight_packed` `U8 [out, ceil(in/2)]` +
  `weight_scale` `U8 [out, ceil(in/32)]`. This catches the classic "block-FP8
  source passed through unchanged while the config claims MXFP8" fake
  quantization.

Still check manually / with an advisor after export:

- **Config target namespaces.** AutoRound writes Hugging Face names; vLLM expects
  its runtime names (e.g. GLM-5.3-Flash: `language_model.model.layers.{0,1,2}.mlp.
  {gate_up_proj,down_proj}` + `RoutedExperts` and
  `ignore: ["language_model.model.layers.45.mlp.experts"]`; `lm_head` often needs
  `re:.*lm_head.*` because vLLM registers `model.lm_head`; DSv4.1 VL prefixes
  `language_model.model.layers.*`). Compare the exported targets/ignore with the
  vLLM model class's `hf_to_vllm_mapper` / `packed_modules_mapping`.
- **Mixed-precision fallback group.** AutoRound may assign the largest group
  (usually experts) as `["Linear", "RoutedExperts"]` fallback targets. If the
  `Linear` catch-all lands on the 4-bit group while explicit 8-bit names do not
  cover fused runtime names (`attn.fused_wqa_wkv`, `shared_experts.down_proj`),
  vLLM raises `KeyError: ... .weight`. Keep `Linear` on the default (8-bit) group
  or retarget the checkpoint config.
- **Bespoke runtime paths**: DeepSeek-V4 `wo_a` `is_bmm` CT MXFP8 (needs
  `DeepGemmMxfp8BmmLinearKernel` + skip `fp8_einsum` when `weight_scale` exists
  without `weight_scale_inv`); quantized embeddings (`CompressedTensorsEmbeddingMxfp4`);
  quantized vision tower (`quant_config` wiring + parallel linear + trailing-dot
  CT target mapping); `engram.embed` keeps its source `.scale` key for the
  DeepSeek-V4.1 engram loader (MXFP8-equivalent, do not rename).

## 5. Serve and evaluate

- **Serving** (`serving` / frozen `VllmRecipe.serve_args`): pin the vLLM commit;
  use `kv_cache_dtype: fp8` where the reference declares FP8 KV; pass model
  specific flags via `attention_config`, `engram_config`, `kernel_config`,
  `safetensors_load_strategy`, `block_size`, `disable_custom_all_reduce` (all
  accepted recipe args). Typical vLLM flags in this workflow:
  - DeepSeek-V4.1: `--language-model-only --kv-cache-dtype fp8 --attention-config
    '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}'
    --engram-config '{"cpu_offload":true}'`.
  - Muse-Glimmer (W4A4 + W4A16 MXFP4): `--kernel-config
    '{"linear_backend_per_quant":{"mxfp4_w4a16":"humming"}}'` (Marlin hits
    `cudaErrorUnsupportedPtxVersion` on driver 580 / CUDA 13.0 with torch cu132;
    forcing all mxfp4 to humming degrades W4A4 to FP8 per-token on SM100).
  - Common: `NCCL_NVLS_ENABLE=0`; `CUDA_HOME=<venv>/.../nvidia/cu13`,
    `NVCC_PREPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`,
    `FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer` for FlashInfer JIT;
    `--language-model-only` for text benchmarks on VL checkpoints; `thinking_mode`
    off for reasoning models where the reference protocol requires direct answers.
- **Evaluation** (`benchmark`): full-sample `piqa`, `hellaswag`, `mmlu`, `gsm8k`;
  gsm8k 5-shot with chat template and `max_gen_toks: 2048` (`generation_config`),
  loglikelihood tasks 0-shot. `DirectLmEvalEvaluator` forwards
  `eval_args.apply_chat_template`, `eval_args.fewshot_as_multiturn` and
  `eval_args.num_fewshot` to `lm_eval`. Compare against a same-host, same-protocol
  baseline; report relative loss per task. Never treat a `--limit` smoke score as
  a formal result.

## 6. Recipe library (session-validated)

Examples live in `candidates[0].config`; counts/results are from the original
runs. Always re-validate names against the actual source index before running.

### DeepSeek-V4-Flash-0731 -> `nvidia/DeepSeek-V4-Flash-0731-NVFP4`

Source is a native FP4/FP8 checkpoint (43 layers + 3 MTP); output 167.08 GB,
35,718 quantized (33,024 experts MXFP4 bit-exact + 2,304 MTP experts passthrough +
390 FP8 linears -> MXFP8), ignore 196. 4-task mean 0.8269 vs official 0.8263.

```json
{"scheme": "MXFP8", "model_free": true, "export_format": "llm_compressor",
 "ignore_layers": "compressor,indexer.weights_proj,markov_head,confidence_head,ffn.gate,head",
 "layer_config": {"ffn.experts": {"bits": 4, "data_type": "mx_fp"}}}
```

### GLM-5.3-Flash -> `nvidia/GLM-5.3-Flash-NVFP4`

Source BF16; NVFP4 covers dense MLP `layers.0-2.mlp.*` (9) + routed experts
`layers.3-44.mlp.experts.*` (36,288) -> MXFP4, 36,297 modules with a bidirectional
diff of 0; no FP8 weights in the reference (only KV FP8). Mean 0.8359.
Note: older AutoRound `glm5_next` pre-ignores only `layers.0.mlp` because
`first_k_dense_replace` sits under `text_config`; exact-name `layer_config` keys
rescue it. If the upstream fix is present (pre-ignore covers layers 0-2), add
layers 1-2 to `layer_config` as well.

```json
{"scheme": "MXFP4", "model_free": true, "export_format": "llm_compressor",
 "ignore_layers": "lm_head,embed_tokens,visual,indexer,weights_proj,self_attn,mlp.shared_experts,layers.45,eh_proj,enorm,hnorm,shared_head,norm,A_log,dt_bias,conv1d",
 "layer_config": {
   "model.language_model.layers.0.mlp.gate_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.language_model.layers.0.mlp.up_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.language_model.layers.0.mlp.down_proj": {"bits": 4, "data_type": "mx_fp"}}}
```

### Qwen3.6-35B-A3B -> `nvidia/Qwen3.6-35B-A3B-NVFP4`

NVFP4 reference is mixed: 30,720 routed experts + 120 shared experts + `lm_head`
are weight-only `W4A16_NVFP4`, 130 attention linears are FP8. Modules match
0-diff; best variant was tuning-200 (mean 0.8026) with model-free RTN at 0.8017
vs BF16 0.8148 (gen 2048; the `-0.82 pp` gap vs NVFP4 0.8108 is W4A16 vs W4A4).
Do **not** use AWQ on this Gated-DeltaNet + fused-MoE architecture (mean
0.5136 / 0.5225).

```json
{"scheme": "MXFP8", "model_free": true, "export_format": "llm_compressor",
 "quant_lm_head": true,
 "ignore_layers": "embed_tokens,visual,mtp,mlp.gate,shared_expert_gate,in_proj_a,in_proj_b,conv1d,A_log,dt_bias,norm",
 "layer_config": {
   "mlp.experts": {"bits": 4, "data_type": "mx_fp"},
   "mlp.shared_expert": {"bits": 4, "data_type": "mx_fp"},
   "lm_head": {"bits": 4, "data_type": "mx_fp"}}}
```

### DeepSeek-V4.1-Flash-1214 (on-par with the source FP4/FP8 checkpoint)

47,589 quantized modules: 47,232 experts (main 46,080 + MTP 1,152) MXFP4
passthrough, 355 dense linears MXFP8 (32×32 scale expanded per-row), 2
`engram.embed` passthrough (`.scale` F8_E8M0, 1×32 = MXFP8-equivalent); 198 BF16.
Config targets must keep `Linear` on the 8-bit group (see §4).

```json
{"scheme": "MXFP8", "model_free": true, "export_format": "llm_compressor",
 "ignore_layers": "vision,aligner,compressor,indexer.weights_proj,indexer.wk,markov_head,confidence_head,ffn.gate,head,embed,norm",
 "layer_config": {"ffn.experts": {"bits": 4, "data_type": "mx_fp"}}}
```

### GLM-5.3 -> `RedHatAI/GLM-5.3-MXFP4xFP8`

Source is official block-FP8 (dequant -> RTN); target 59,022 modules = MXFP4
57,609 (dense MLP 9 + routed experts 57,600) + MXFP8 1,413 (self_attn 411 +
shared_experts 225 + layer78 MTP 777); 123 BF16 2D modules; 118,607 keys match
RedHat key for key. `indexer.wq_b` (22) need explicit MXFP8 and `indexer.wk` (22)
explicit `"BF16"` because AutoRound pre-ignores `indexer`.

```json
{"scheme": "MXFP8", "model_free": true, "export_format": "llm_compressor",
 "ignore_layers": "lm_head,embed_tokens,eh_proj",
 "layer_config": {
   "model.layers.0.mlp.gate_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.0.mlp.up_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.0.mlp.down_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.1.mlp.gate_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.1.mlp.up_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.1.mlp.down_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.2.mlp.gate_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.2.mlp.up_proj": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.2.mlp.down_proj": {"bits": 4, "data_type": "mx_fp"},
   "^model\\.layers\\.(?:[3-9]|[1-6][0-9]|7[0-7])\\.mlp\\.experts\\.": {"bits": 4, "data_type": "mx_fp"},
   "model.layers.0.self_attn.indexer.wq_b": {"bits": 8, "data_type": "mx_fp"},
   "model.layers.0.self_attn.indexer.wk": "BF16"}}
```

(Repeat the 22 full-indexer layer ids -- 0,1,2,6,10,14,...,78 -- for `wq_b` MXFP8
and `wk` `"BF16"`, as in the original 54-entry `layer_config.json`.)

### Muse-Glimmer-1.5-30B -> `meta-models/Muse-Glimmer-1.5-30B-NVFP4`

718 reference modules: 156 NVFP4 W4A4 (text MLP) -> MXFP4 W4A4; 312
W4A16_NVFP4 (text attention 260 + vision fc1 50 + `lm_head` + `embed_tokens`) ->
MXFP4 W4A16 (`act_bits: 16` adds `input_activations: null`); 250 MXFP8 (vision
attention + fc2) stay MXFP8. Requires an AutoRound with the MXFP4 W4A16 group
patch; `lm_head` / `embed_tokens` were quantized with the same MXFP4 kernel and
merged into the W4A16 group; `quant_nontext_module: true` keeps the vision tower.

```json
{"scheme": "MXFP4", "model_free": true, "export_format": "llm_compressor",
 "quant_nontext_module": true,
 "ignore_layers": "embed_tokens,layernorm,language_model.norm,vision_tower.layers.\\d+\\.norm\\d+,vision_tower.ln_pre,vision_tower.ln_post,vision_adapter,vision_projection,patch_embedder",
 "layer_config": {
   "^model\\.vision_tower\\.layers\\.\\d+\\.attn\\.(?:q_proj|k_proj|v_proj|proj)$": {"bits": 8, "data_type": "mx_fp", "group_size": 32},
   "^model\\.vision_tower\\.layers\\.\\d+\\.mlp\\.fc2$": {"bits": 8, "data_type": "mx_fp", "group_size": 32},
   "^model\\.language_model\\.layers\\.\\d+\\.self_attn\\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj)$": {"bits": 4, "data_type": "mx_fp", "group_size": 32, "act_bits": 16},
   "^model\\.vision_tower\\.layers\\.\\d+\\.mlp\\.fc1$": {"bits": 4, "data_type": "mx_fp", "group_size": 32, "act_bits": 16}}}
```

### Hy4 (MXFP8 / MXFP4)

`tencent/Hy4-FP8` (CT block-FP8 128×128) -> MXFP8: 59,338 modules (routed experts
59,136 + `o_proj`/`linear_gate` 154 + `dfly_layers.*` 48), 1,376 BF16 ignore.
AutoRound 0.17 required a patch to recognize CT block-FP8 (`weight_scale` F32)
instead of passing it through unchanged. Reusing the same 59,338 module set on
the BF16 source yields MXFP4 (auto-round splits fused 3D experts per `hy_v4_vl`).

## 7. Known upstream issues / patches (from the campaigns)

| Area | Symptom | Workaround / fix |
|---|---|---|
| AutoRound predefined ignore | `glm5_next` only pre-ignores `layers.0.mlp` (`first_k_dense_replace` under `text_config`) | exact `layer_config` keys; upstream fix reads `text_config` too |
| AutoRound predefined ignore | `glm_moe_dsa` pre-ignores `layers.0-2.mlp`, `weights_proj`, `indexer` (union, cannot override with `--ignore_layers`) | exact `layer_config`: dense MLP MXFP4, `indexer.wq_b` MXFP8, `indexer.wk` `"BF16"` |
| AutoRound CT block-FP8 source | source passed through unchanged, config claims MXFP8 (fake quantization) | patch `_dequant_fp8_tensors` / `_detect_fp8_source` to accept `.weight_scale` F32 + `quant_method: compressed-tensors`; validated by `scale_layout_mismatch` audit |
| AutoRound mixed fallback targets | `Linear` catch-all lands in the 4-bit group (largest group) -> vLLM `KeyError ... .weight` | keep `Linear` on the default group or retarget the exported config; newer AutoRound `source_quant_config` handling |
| AutoRound CLI guard | `llm_compressor` + `--quant_lm_head` rejected | version patch, or quantize `lm_head` separately and merge |
| AutoRound index metadata | `metadata.total_size` 0 or missing after `model_free` | `repair_exported_checkpoint` fills exact shard payload bytes |
| vLLM CT target names | HF names (`model.language_model.*`) vs vLLM runtime names; `lm_head` exact name | retarget checkpoint config (`language_model.model.*`, `RoutedExperts`, `re:.*lm_head.*`) |
| vLLM W4A16 MXFP4 | CUDA routes `input_quant=None` back to W4A4 (PR #56803) | patch `_get_scheme_from_parts`: `input_quant is None` -> `CompressedTensorsW4A4Mxfp4(activation_quant_key=None)` |
| vLLM kernels | Marlin `cudaErrorUnsupportedPtxVersion` (driver 580 / torch cu132); SM100 Humming falls back W4A4 `float4e2m1` activations to FP8 per-token | `--kernel-config` per-activation override keys (`mxfp4_w4a16` -> humming, leave `mxfp4` auto -> FlashInfer); `VLLM_STRICT_QUANT_SCHEME=1` to forbid fallback |
| vLLM `wo_a` | CT MXFP8 `weight_scale` (U8 per-32) crashes `fp8_einsum` | treat `is_bmm` CT layers with `DeepGemmMxfp8BmmLinearKernel`; detect by `hasattr(weight_scale) and not hasattr(weight_scale_inv)` |
| vLLM embeddings / vision | CT rejects non-INT quantized embedding; vision tower has no quant_config and uses `nn.Linear` | `CompressedTensorsEmbeddingMxfp4`; pass `quant_config` into vision; parallel linear + trailing-dot CT target mapping |
| Algorithm caveat | AWQ crashes on Qwen3.6 GDN + fused MoE (mean 0.51 vs 0.80) | use model-free RTN or SignRound tuning; `--algorithm awq` alone silently appends RTN |
| Eval protocol | `max_gen_toks=512` truncates gsm8k reasoning (0.9401 -> 0.9560 at 2048) | `generation_config: {"max_gen_toks": 2048}`; gsm8k 5-shot chat template + `fewshot_as_multiturn` |
| Environment | `NCCL NVLS` CUDA 401; FlashInfer JIT `nvcc or ninja missing`; NFS read-only/slow | `NCCL_NVLS_ENABLE=0`; `CUDA_HOME=<venv>/.../nvidia/cu13` + `NVCC_PREPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK` + `FLASHINFER_WORKSPACE_BASE`; stage weights/outputs locally |
