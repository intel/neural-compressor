# Auto-Quant Model Recipes & Field Experience (curated)

> **What this is.** A curated, source-verified library of AutoRound / auto-quant
> model recipes, configuration rules, deployment fixes and field lessons compiled
> from field-tested AutoRound/auto-quant runs and this repository's
> `docs/ONPAR_QUANTIZATION.md`.
>
> **How to use it.** Outer agents should load `skills/quantization-recipes/SKILL.md`
> first; it turns this library into a deterministic analysis → recipe → inc-quant
> workflow. Commands below are **reference AutoRound invocations** used to
> understand and validate a model recipe. The production execution path is always
> `inc-quant` / `AutoQuantWorkflow` with a declarative `quant_run_spec.json`
> (translate the flags into `candidates[].config` / `AutoQuantConfig` fields).
>
> **Version boundary.** Evidence spans auto-round 0.15.0–0.17.0, transformers 5.x,
> and vLLM 0.28–0.34. Module names, predefined ignore lists, model_free scheme
> support and kernel constraints are version-specific. Re-check the installed
> auto-round source and the actual checkpoint headers before reusing a recipe.
> Never invent CLI flags or module names.

---

## 1. Usage: from user request to a grounded recipe

### 1.1 Outer-agent workflow (short form)

1. **Load the skill**: `skills/quantization-recipes/SKILL.md`. Read the relevant
   section of this document and, for on-par targets,
   [`ONPAR_QUANTIZATION.md`](ONPAR_QUANTIZATION.md).
2. **Analyze without weights**:
   ```bash
   inc-quant inspect --model <model> --details --output <workdir>/inspection.json
   ```
   Also read `config.json`, `model.safetensors.index.json` (or the diffusion
   pipeline's `model_index.json` + `transformer/model.safetensors.index.json`)
   and, for key tensors, safetensors headers. Never load multi-B parameters just
   to choose a recipe.
3. **Classify the model**: dense vs MoE; fused 3-D experts vs per-expert; MLA /
   DSA / linear-attention / hybrid; router naming; MTP/nextn; vision/audio
   towers; source already FP8/MXFP/NVFP4; small-N linears; tied embeddings.
4. **Consult the recipe library** (§3/§4) for the closest validated model
   family. Treat historical recipes as templates, not truth.
5. **Simulate the matcher**: apply `ignore_layers` + `layer_config` + auto-added
   patterns over the full tensor-name list and produce a per-module precision
   census. Check fused-group consistency and kernel shape constraints.
6. **Choose scheme, method and export format** (§2): calibrated AutoRound for
   smaller dense models, model-free RTN for >100B/huge MoE, `llm_compressor` for
   MX/FP8, `auto_round` for INT4; check the target serving stack.
7. **Author the inc-quant spec** (`quant_run_spec.json`, explicit candidate if
   mixed precision) → `inc-quant plan` → `inc-quant run` → verify export audit,
   vLLM smoke load + deterministic generation, then formal evaluation. Never
   alter tasks/metrics/tolerable_loss/selection to force a pass.

### 1.2 Quick decision matrix

| Model shape | Default quantization target | Method / size rule | Export |
|---|---|---|---|
| Huge MoE (>100B, routed experts dominant) | routed experts MXFP4 (W4A4); keep attention/router/shared gate/embed/head/MTP BF16 | `model_free` RTN (`iters=0`), `AR_MODEL_FREE_SHARD_PARALLELISM=1` | `llm_compressor` |
| Large MoE with MLA/DSA or hybrid attention | experts MXFP4 (or MXFP4_RCEIL for fused MoE), attention/indexer BF16 | RTN first; calibrated only when headroom exists | `llm_compressor` |
| Dense ≤~30B (text or multimodal) | calibrated MXFP4 text MLP, attention/vision BF16; or MXFP8 | calibrated `iters=200` (`nsamples=128`, `seqlen=2048`), `enable_alg_ext` optional | `llm_compressor` |
| MoE with static FP8 KV / attention | calibrated RTN + `--static_kv_dtype fp8` / attention; model-free incompatible in 0.17 | `method: autoround`, `iters=0` or tuning | `llm_compressor` |
| INT4 deployment (broad hardware) | W4A16 routed experts / MLP; PLE optional | model-free for huge, tuning for accuracy-critical | `auto_round` (GPTQ packing) |
| FP8 per-channel weight + static activation | `FP8_STATIC` | calibrated only; model-free unsupported | `llm_compressor` |
| Diffusion / VLM | transformer/unet only (text encoder + VAE untouched) | calibrated diffusion pipeline; see §4 | `auto_round` for vLLM-Omni; `fake` only in-process; SVDQuant only FLUX.1 |
| On-par with a reference checkpoint | exact module set + MXFP4/MXFP8 mapping | see `ONPAR_QUANTIZATION.md`; `model_free` for native MX sources | `llm_compressor` |

### 1.3 Mapping a recipe to `inc-quant`

| AutoRound reference flag | inc-quant declarative field |
|---|---|
| `--scheme` | `schemes[]` or explicit `candidates[].config.scheme` |
| `--model_free` | `model_free: true` (top-level or candidate config) |
| `--iters`, `--nsamples`, `--seqlen`, `--lr`, `enable_alg_ext` | candidate `config` fields / algorithm presets |
| `--ignore_layers` / `--fp_layers` | `ignore_layers` (top-level or candidate) |
| `--layer_config` | candidate `config.layer_config` |
| `--format llm_compressor / auto_round` | `export_format` |
| `--static_kv_dtype fp8`, attention flags | `serving` / candidate `config` fields |
| `--tasks`, eval backend | `benchmark` (`BenchmarkEvalConfig`) + `serving.thinking_mode` |
| `--device_map`, GPU selection | `CUDA_VISIBLE_DEVICES`, `serving.tp_size` (never leave GPU choice implicit on shared hosts) |

---

## 2. AutoRound configuration quick reference (source-verified)

> Source-verified against the refactored auto-round API (schemes/alg_configs
> driven) and the 0.15–0.17 lineage; see source `auto_round/schemes.py`,
> `cli/parser.py`, `export/formats/`. Re-verify with
> `python -c "from auto_round.schemes import PRESET_SCHEMES; print(...)"` in the
> installed environment.

### 2.1 Common scheme presets

| Scheme | Weights | Activations | Notes |
|---|---|---|---|
| `W4A16` (default) | 4-bit INT, g128, sym | 16-bit | broad hardware support; model-free INT4 can be numerically weak unless `--asym`/finer group |
| `W8A16` / `W3A16` / `W2A16` (G32/G64) | INT g128/g64/g32 | 16-bit | `W2A16` benefits from `enable_alg_ext` |
| `MXFP4` | 4-bit `mx_fp`, g32, E8M0 | 4-bit `mx_fp`, g32, dynamic | OCP MX; exported as `mxfp4-pack-quantized`; inference needs compute capability ≥ 9.0 (H100/B200) or Triton ≥3.4 |
| `MXFP4_RCEIL` | MXFP4 + `mx_fp_rceil` activations | 4-bit | common for MoE, helps vLLM fused-MoE kernels |
| `MXFP8` | 8-bit `mx_fp`, g32, E8M0 | 8-bit `mx_fp`, g32, dynamic | vLLM `mm_mxfp8` requires fused N ≥ 128 |
| `FP8_STATIC` | per-channel FP8 weight | per-tensor static FP8 | requires calibration; model-free unsupported |
| `FP8_BLOCK` | block FP8 weight | — | block sizes 128×128 / 32×32 |
| `NVFP4` | 4-bit, g16 | 4-bit | NVIDIA FP4 (E4M3 scale) |
| `NVFP4+` / `NVFP4_E5M3` | 4-bit, g16, UE5M3 scale, no global scale | 4-bit | **not standard NVFP4**; verify vLLM/compressed-tensors loader support before deployment |
| `MXFP4_W4A16` (AutoRound ≥0.18) | MXFP4 weights, `act_bits: 16` | 16-bit | W4A16 group for weight-only reference layers |
| `AutoScheme` | mixed INT per-layer `target_bits` | 16-bit | automatic bit selection (~4bit / ~3bit averages) |

### 2.2 Algorithms and preprocessors

- **Block quantizers (choose one)**: `rtn` (plain, `iters=0`), `opt_rtn` (imatrix-weighted
  scale/zp search; default when `iters=0`, disable with `--disable_opt_rtn`),
  `auto_round` (SignRound tuning; `--iters 200`; SignRoundV2 via
  `enable_alg_ext`), `quarot` (Python API `rotation_config="quarot"`).
- **Stackable preprocessors**: `awq` (activation-aware smoothing, `nblocks:1`,
  skips MoE experts by default), `hadamard` / `random_hadamard` (rotation;
  transform backend only MXFP4/NVFP4, inplace backend exports `fake` only),
  `svdquant` (low-rank + MXFP4, diffusion-oriented, forces `svdquant_nunchaku`).
- **Constraints**: exactly one block-quantizer; `enable_alg_ext` needs an
  `auto_round` block; `model_free` is calibration-free RTN only; AWQ alone often
  provides little gain on some MoE models (see Qwen4 PLE lesson).

### 2.3 CLI built-in recipes (real coverage may differ from names)

| Recipe | iters | nsamples | lr | Use |
|---|---:|---:|---|---|
| `auto-round` (default) | 200 | 128 | 1/iters | accuracy/cost balance; W4A16/W4A8 |
| `auto-round-best` | 1000 | 512 | 1/iters | best accuracy, 4–5× slower; W2A16 with `enable_alg_ext` |
| `auto-round-light` | 50 | 128 | 5e-3 | 2–3× faster |
| `auto-round-opt-rtn` | 0 | 128 | — | calibration-free with scale/zp search |
| `auto-round-rtn` | 0 | 0 | — | pure RTN, fastest/lowest memory |

> The refactored repo's named recipes do **not** automatically enable
> `enable_alg_ext`; pass it explicitly when chasing MXFP4/W2 accuracy.

### 2.4 `layer_config`, `ignore_layers`, `fp_layers`

- `layer_config` supports full names, substring patterns and regex; entries are
  dicts like `{"bits": 4, "data_type": "mx_fp", "group_size": 32}` (bits ≥ 16
  keeps original precision) or a scheme string such as `"GGUF:Q6_K"`/`"BF16"`.
- `--ignore_layers` and `--fp_layers` are substring/regex matches over runtime
  module names; `fp_layers` is a CLI alias for keeping layers in FP16/BF16.
- **Pattern traps**:
  - `mlp.gate` substring-matches `mlp.gate_proj`: on dense models omit it; to
    protect only a MoE router use an anchored pattern (`mlp.gate$`) or the exact
    runtime name.
  - `.gate.` protects `mlp.gate.weight` but not `experts.0.gate_proj.weight` or
    `shared_expert.gate_proj.weight`; routers named `router` / `router.proj`
    are not protected automatically.
  - vLLM fuses sibling projections (`gate_proj`+`up_proj` → `gate_up_proj`,
    QKV, `in_proj_a`+`in_proj_b` → `in_proj_ba`): quantized/BF16 decisions must
    be consistent within each fused group.
  - AutoRound's `model_free` hard-skips (`.gate.`, `embed`, `conv`,
    `shared_expert_gate.`) take precedence over `layer_config`; never rely on
    quantizing those in model-free mode.
  - `ignore` in the exported quantization config must cover **every** Linear
    stored as plaintext; otherwise vLLM builds it as a quantized layer and fails
    with `KeyError: '<layer>.weight'`.

### 2.5 `model_free` rules and limits

- Whitelisted schemes (auto-round 0.15–0.17 lineage): `W2A16(G32/G64)`,
  `W4A16(_MIXED)`, `W8A16`, `MXFP4`, `MXFP8`, `NVFP4_E5M3`, `BF16`. `MXFP4_RCEIL`
  is **not** accepted in model-free (checked in LongCat analysis).
- `model_free` forces `iters=0`; static FP8 KV/attention requires calibration
  and is rejected alongside explicit `model_free` in auto-round 0.17 (older
  versions silently loaded and calibrated KV). Use calibrated RTN/tuning for
  static flags.
- Source checkpoints already FP8/MXFP/NVFP4 may be auto-dequantized (2-D tensors)
  before re-quantizing; the accuracy baseline is then the source quantized
  checkpoint, not BF16. Native packed MX experts (e.g. gpt-oss `*_blocks` +
  `*_scales`) are **not** handled by model-free — use the model-load path with
  `iters=0` instead; otherwise you can export an inconsistent checkpoint.
- Use `AR_MODEL_FREE_SHARD_PARALLELISM=1` (or a small integer) on huge models to
  avoid host RAM OOM.

### 2.6 Export formats

| Format | Meaning / constraints |
|---|---|
| `llm_compressor` | compressed-tensors (`mxfp4-pack-quantized`, `mxfp8-quantized`, mixed-precision config groups); recommended for MXFP4/MXFP8/FP8 vLLM serving |
| `auto_round` | AutoRound native format; INT4 W4A16/GPTQ packing; used by vLLM-Omni diffusion serving |
| `auto_gptq` / `auto_awq` | INT export formats only; algorithm is still AutoRound |
| `fake` | in-process simulation only; cannot reload; diffusion research only |
| `gguf` / `svdquant_nunchaku` | GGUF targets; SVDQuant+Nunchaku (FLUX.1 only in validated path) |

- Don't cross-use MXFP export flags with INT4 W4A16 (`auto_round` / GPTQ).
- AutoRound may write a scheme-suffixed subdirectory; resolve the actual model
  root containing `config.json` + `model.safetensors.index.json` before serving.

---

## 3. LLM model recipe library

Each recipe below states the model structure, target precision, key flags and
the failure lessons. Refer to `docs/ONPAR_QUANTIZATION.md` §6 for module-for-module
on-par mappings (DeepSeek-V4-Flash-0731, GLM-5.3-Flash, Qwen3.6-35B-A3B,
DeepSeek-V4.1-Flash-1214, GLM-5.3, Muse-Glimmer-1.5-30B, Hy4).

### 3.1 DeepSeek-V4-Flash-0731 (MLA + MoE; native mixed MXFP source)

- **Structure**: native FP4/FP8 checkpoint (43 layers + 3 MTP), MLA attention,
  shared experts, MTP; protect `compressor`, `indexer.weights_proj`, `wo_a`,
  `markov_head`, `confidence_head`.
- **W4A16 model-free** (dequant MXFP → BF16 → RTN INT4 g128; auto_round format):
  ```bash
  AR_MODEL_FREE_SHARD_PARALLELISM=1 auto-round <MODEL> --model_free \
    --scheme W4A16 \
    --ignore_layers "compressor,indexer.weights_proj,markov_head,confidence_head" \
    --layer_config "{'wo_a':{'bits':16}}" \
    --format auto_round --output_dir <OUT>
  ```
- **On-par MXFP4/MXFP8 NVFP4** (session-validated): experts MXFP4 bit-exact
  passthrough + MTP experts passthrough + 390 FP8 linears → MXFP8; ignore 196;
  4-task mean 0.8269 vs official 0.8263. See `ONPAR_QUANTIZATION.md` §6 for
  exact `layer_config`/`ignore_layers`.
- **Lesson**: `wo_a` (tiny output) must stay BF16; native mixed source needs
  model-specific dequant handling; `AR_MODEL_FREE_SHARD_PARALLELISM` controls RAM.

### 3.2 GLM-5.1 (MLA + DSA MoE, 78 layers + 1 MTP)

- **Structure**: `GlmMoeDsaForCausalLM`; 78 layers + MTP layer 78; first 3 dense
  layers (`first_k_dense_replace=3`); 252 routed experts + 1 shared; MLA + DSA
  indexer (`indexer.wk/wq_b/weights_proj`). No `visual`, `linear_attn`, or
  `mlp.shared_expert_gate` — do not copy Qwen ignore lists verbatim.
- **Recommended conservative plan** (experts MXFP4 W4A4; rest MXFP8; attention/
  gate/dense/MTP BF16; optionally ignore `layers.78` for vLLM):
  ```bash
  # Model-free RTN (fast baseline)
  auto-round <MODEL> --model_free --scheme MXFP8 \
    --ignore_layers "lm_head,self_attn,eh_proj,shared_head,enorm,hnorm" \
    --layer_config "{mlp.experts:{bits:4,data_type:mx_fp}}" \
    --format llm_compressor --output_dir <OUT>

  # Calibrated tuning variant (needs ignore mlp.gate for model-load path)
  auto-round <MODEL> --iters 200 --scheme MXFP8 \
    --ignore_layers "lm_head,self_attn,eh_proj,shared_head,enorm,hnorm,indexer,mlp.gate_proj,mlp.up_proj,mlp.down_proj,mlp.gate" \
    --layer_config "{mlp.experts:{bits:4,data_type:mx_fp}}" \
    --format llm_compressor --device_map auto --output_dir <OUT>
  ```
- **Validated details** (`iters=200`): layer 3 has 771/779 layers quantized
  (256 experts × 3 + shared_experts × 3); shared experts remain MXFP8 (not
  overridden by `{mlp.experts:...}`). To make shared experts MXFP4 add
  `mlp.shared_experts:{bits:4,data_type:mx_fp}`.
- **Field bugs**:
  - Multi-GPU auto device map could throw `ZeroDivisionError` when a leading
    dense block has no quantizable layers (self_attn ignored + predefined dense
    ignore); fix empty-block handling or use single GPU / explicit map.
  - PyTorch cuDNN SDPA backend failed to build plans for MLA+DSA head_dim=256;
    disable cuDNN SDPA (`torch.backends.cuda.enable_cudnn_sdp(False)`) to fall
    back to flash/mem-efficient/math.
  - `glm5_next` predefined ignore may only protect layer 0 dense MLP (reads
    `first_k_dense_replace` at wrong config level); verify all leading dense
    layers in census.

### 3.3 GLM-5.3-Flash (multimodal glm5_next, block-FP8 / BF16 sources)

- **Structure**: ~340B/321B params, 46 layers = 3 dense + 42 MoE + 1 MTP;
  hybrid 34 KDA linear-attention + 11 MLA+DSA layers; 288 experts top-8 + 1
  shared; per-expert storage. Source can be native block-FP8 (`weight_block_size
  [128,128]`) — inspect `quantization_config` first.
- **MXFP4-Mixed / MXFP4-on-par** (BF16 source is preferred; FP8 source is a
  reference not ideal for double compression):
  ```bash
  auto-round --model_name <BF16_MODEL> --model_free --scheme MXFP8 \
    --ignore_layers "lm_head,embed_tokens,visual,hc_,indexer,self_attn,mlp.gate.,eh_proj,enorm,hnorm,shared_head,norm,A_log,dt_bias,b_proj,f_a_proj,f_b_proj,g_a_proj,g_b_proj,conv1d" \
    --layer_config '{"mlp.experts":{"bits":4,"data_type":"mx_fp"}}' \
    --format llm_compressor --output_dir <OUT>
  ```
  (Exact on-par NVFP4 recipe is in `ONPAR_QUANTIZATION.md`; source block-FP8
  recipes must be dequantized carefully and audited against the reference.)
- **Critical pitfall — predefined ignore overrides your ignore list**:
  auto-round's `glm5_next` predefined rules add `indexer, layers.0.mlp,
  self_attn, weights_proj` as a union; CLI `--ignore_layers` can only add, never
  remove. The `layers.0.mlp` fallback reads `first_k_dense_replace` from top-level
  config but it lives under `text_config` → only layer 0 dense is protected
  (layers 1, 2 are quantized). Workaround: exact `layer_config` keys for dense
  layers/indexer, or patch registry; audit with predefined rules merged.
- **Pitfall — export config vs vLLM**: exported config can be rejected by vLLM
  due to config/name mismatches; validate a real vLLM smoke load; keep exact
  `layer_config` for `indexer.wq_b`/`wk`/dense layers as in the cookbook.
- **Field lesson**: `--model_free` with block-FP8 CT source once passed weights
  through unchanged while config claimed MXFP8 (fake quantization); verify
  `scale_layout_mismatch` audit and dequant-patch behavior.

### 3.4 LongCat-Flash-Lite-Sparse (~69B MLA+LSA sparse MoE)

- **Structure**: 14 layers, MLA + LSA sparse attention + indexer, 256 routed
  experts/top-12, dense FFN, 3 MTP replicate layers.
- **Recipe** (routed experts MXFP4; default MXFP8 group ends up empty under the
  conservative ignore list — report the **effective** allocation):
  ```bash
  AR_MODEL_FREE_SHARD_PARALLELISM=2 auto-round <MODEL> --model_free \
    --scheme MXFP8 \
    --ignore_layers "lm_head,embed,self_attn,mlps,router,mtp" \
    --layer_config '{mlp.experts:{bits:4,data_type:mx_fp}}' \
    --format llm_compressor --output_dir <OUT>
  ```
- **Lesson**: `MXFP4_RCEIL` was not accepted by model-free in the 0.15 lineage;
  default scheme is only a fallback group—if all non-experts are ignored, the
  final quantized set is experts-only MXFP4. A default-MXFP4 variant produces the
  same actual quantized modules under this ignore list.

### 3.5 Qwen3.8-2.4T-A95B (2.4T MoE, fused 3-D experts)

- **Structure**: BF16, 92 layers, 512 experts top-10, fused 3-D experts
  (`experts.gate_up_proj`, `experts.down_proj`) auto-split by
  `split_fused_expert_tensors`; routed experts ≈96.9% of parameters. MTP 1 layer;
  shared_expert + `mlp.gate`.
- **Recipe** (conservative: default MXFP8, routed experts MXFP4; everything else
  BF16 under ignore; non-experts empty in practice):
  ```bash
  AR_MODEL_FREE_SHARD_PARALLELISM=1 auto-round <MODEL> --model_free \
    --scheme MXFP8 \
    --ignore_layers "self_attn,linear_attn,shared_expert,mlp.gate,mtp" \
    --layer_config "{mlp.experts:{bits:4,data_type:mx_fp}}" \
    --format llm_compressor --output_dir <OUT>
  ```
  For aggressive experts-only MXFP4 use `--scheme MXFP4`; adapt ignore to exact
  tensor names (add `hyper_connection,ple,visual` for Qwen3.8-Flash-Next-like
  variants).
- **Lesson**: split fused experts before `layer_config`; verify post-split names.
  Model-free requires streaming/shard parallelism; calibration is infeasible.

### 3.6 Qwen3.8-27B (dense multimodal qwen3_5, 27.8B)

- **Structure**: 64 layers (48 linear-attention/GDN + 16 full attention), dense
  MLP (no experts), vision tower, `mtp`, small `in_proj_a/b` (N=48).
- **Hard rules**:
  1. Ignore `in_proj_a,in_proj_b`: vLLM fuses them into `in_proj_ba` (N=96);
     MXFP8 `mm_mxfp8` asserts `N >= 128` → engine start crash.
  2. **Never write `mlp.gate`**: dense model `mlp.gate_proj` matches it and 5.7B
     gate_proj is silently skipped.
  3. Use `--format llm_compressor`; `ignore visual,lm_head,embed_tokens,mtp,
     in_proj_a,in_proj_b`.
- **Validated plans**:
  | Plan | Scheme | Precision allocation | Size / result |
  |---|---|---|---|
  | MXFP8-RTN (baseline) | MXFP8 `model_free` | text linears MXFP8; ignore list BF16 | ~30 GB (30 GB / 1.74×); 85 s; vLLM smoke PASS |
  | MXFP4-Mixed (main FP4) | MXFP4 + `layer_config` self_attn/linear_attn=8-bit | MLP MXFP4 (61.6%), attention MXFP8 (26%), BF16 (12.4%) | ~23.4 GB (2.37×), avg 6.53 bit |
  | MXFP4 full (aggressive) | MXFP4 | text linears MXFP4 | ~19.8 GB (2.80×), avg 5.49 bit |
  | Tune if drop > gate | MXFP4 + `--iters 200 --nsamples 128 --seqlen 2048 --enable_alg_ext --gradient_accumulate_steps 8 --batch_size 1 --low_gpu_mem_usage` | same as mixed | use `--disable_torch_compile` fallback; verify config not normalized on export |
  | MXFP4 AWQ-RTN (verified) | MXFP4 + AWQ/opt-RTN (auto-round 0.16.1, vLLM 0.32.1) | 18.95 GB; 54 min; peak VRAM 16.6 GB | piqa .8003 / hellaswag .6138 / mmlu .8072 / gsm8k .9477 |
- **Commands**:
  ```bash
  # MXFP8
  AR_MODEL_FREE_SHARD_PARALLELISM=1 auto-round <MODEL> --model_free --scheme MXFP8 \
    --ignore_layers visual,lm_head,embed_tokens,mtp,in_proj_a,in_proj_b \
    --format llm_compressor --device_map auto --output_dir <OUT>

  # MXFP4-Mixed
  auto-round <MODEL> --model_free --scheme MXFP4 \
    --layer_config '{"self_attn":{"bits":8,"data_type":"mx_fp","group_size":32,"act_bits":8,"act_data_type":"mx_fp","act_group_size":32},"linear_attn":{"bits":8,"data_type":"mx_fp","group_size":32,"act_bits":8,"act_data_type":"mx_fp","act_group_size":32}}' \
    --ignore_layers visual,lm_head,embed_tokens,mtp,in_proj_a,in_proj_b \
    --format llm_compressor --device_map auto --output_dir <OUT>
  ```
- **vLLM KeyError lesson**: if the export config claims a module is quantized
  but tensors are plaintext BF16 (e.g. vision linears missing from `ignore`),
  vLLM builds quantized layers and fails `KeyError: '<layer>.weight'`. Audit
  exported config `ignore`/`config_groups` against every tensor's dtype; ensure
  all unquantized Linears are covered. MTP should be ignored for standard vLLM
  serving.

### 3.7 Qwen3.8-Flash-Next (Qwen4MoE/VL, ~180B, fused experts + Hyper-Connection + PLE)

- **Structure**: 48 layers (12 full attention + 36 linear-attention/GDN),
  DeepSeek-style indexer, 512 experts top-10, `moe_intermediate=640`, shared
  experts, `hyper_connection`, PLE n-grams, MTP, vision. Fused 3-D experts.
- **Validated W4A16 (model-free RTN)**:
  ```bash
  auto-round <MODEL> --scheme W4A16 --model_free \
    --ignore_layers lm_head,embed_tokens,visual,linear_attn,self_attn,hyper_connection,mlp.gate,shared_expert,in_proj_a,in_proj_b,ple,mtp,indexer \
    --device_map auto --format auto_round --output_dir <OUT>
  ```
  mean 0.8819 vs BF16 0.8825 (gate GO); `iters=200` gave 0.8800 (no gain over
  RTN, mmlu −0.95 pp) — don't pay 10 h tuning when RTN is near-lossless.
- **MXFP4-Mixed (reference HF recipe)**: `--scheme MXFP8`
  `--layer_config '{"mlp.experts":{"bits":4,"data_type":"mx_fp"}}'`
  `--ignore_layers visual,lm_head,embed_tokens,mlp.gate,mlp.shared_expert_gate,in_proj_a,in_proj_b,block_inject_weight,ple,mtp,hyper_connection`
  `--format llm_compressor`.
- **Pitfalls**:
  - Do not put `hyper_connection` / tiny gate projections into MXFP8: a historical
    export quantized HC to MXFP8 and vLLM failed with
    `MergedColumnParallelLinear has no attribute data`; keep HC BF16 (only
    lightweight models use `block_inject_weight` N=4).
  - Pure MXFP8 + TP>1 crashed in vLLM MoE scale swizzle; check TP/MoE backend and
    `linear_backend` / kernel constraints (small-N in_proj_a/b N=48, HC N=4).
  - `linear_backend=auto` selects kernels per layer (CuteDSL vs Marlin); record
    actual kernels and precision semantics per layer, not one global label.
  - Qwen4-specific W4A16 PLE recipe requires auto-round/vLLM patches; see §3.12.

### 3.8 Qwen3.6-35B-A3B / Qwen3.5-35B-A3B and Qwen3.5-9B (hybrid GDN + MoE/dense)

- **Structure (35B-A3B)**: VL, 40 layers, 256 experts top-8 + shared expert,
  hybrid linear + full attention, no MTP; fused 3-D experts.
- **Validated MXFP4-Mixed + static FP8 KV** (machine recipe; auto-round 0.17
  rejects explicit model_free + static KV, use calibrated RTN):
  ```bash
  auto-round --model_name <MODEL> --scheme MXFP8 --iters 0 --algorithm rtn \
    --static_kv_dtype fp8 \
    --ignore_layers visual,lm_head,shared_expert_gate \
    --layer_config '{"mlp.experts":{"bits":4,"data_type":"mx_fp"}}' \
    --format llm_compressor --output_dir <OUT> --batch_size 8
  ```
  Gate GO: mean ≈0.8148→0.8090 (−0.57 pp).
- **Lessons**:
  - Never use bare `mlp.gate` on MoE in this family; it hits expert
    `gate_up_proj`. Ignore `shared_expert_gate` explicitly.
  - MXFP4 and MXFP8 ignore lists are not interchangeable: Qwen3.5-35B-A3B
    routed-experts-only MXFP4 kept ~99.53% GSM8K; copying MXFP8 list (quantizing
    shared expert/attention to 4-bit) dropped to 97.48%. Qwen3.5-9B dense with
    4-bit attention dropped ~2.7 pp; keep attention BF16 / quantize dense MLP only.
  - Qwen3.5 default thinking consumes GSM8K generation budget; evaluate with
    `enable_thinking=False` + `reasoning_parser=qwen3` and 5-shot chat template
    (otherwise ~0.91 → ~0.40 unrelated to quantization). Prefer thinking on/off
    as separate gated modes.
  - `MTP` differs between model-load and model-free (model-load may not see
    `mtp.*`; model-free quantizes 776 MTP tensors) — ~0.76 GiB disk difference;
    confirm speculative decoding dtype.

### 3.9 Qwen3.5-397B-A17B & NVFP4+ (AMD Quark comparison)

- AMD Quark MXFP4 variants share numeric format (FP4 g32 E8M0 static
  weights/dynamic activations) and differ mainly in module scope: A `MoE-MXFP4`
  quantizes shared experts; B `MXFP4` leaves shared BF16; C `AttnFP8-V2` adds
  attention FP8, MTP MXFP4, router MXFP4; our `Mixed-CT-AutoRound` keeps
  attention BF16, routed+shared experts quantized (shared in MXFP8), MTP routed
  experts MXFP4.
- **Lessons**:
  - Quark packed format (`quant_method=quark`, reorder) is not byte-identical
    to AutoRound compressed-tensors; numeric equivalence matters, container doesn't.
  - `AttnFP8` means projection linears in FP8, not SDPA/score FP8 or FP8 KV cache.
  - `NVFP4_E5M3` (`nvfp4_v2`) uses UE5M3 block scales and no global scale; vLLM
    compressed-tensors may misroute it as standard NVFP4; verify loader or use
    standard NVFP4. Small-N projections (`in_proj_a/b`) must stay BF16 for MXFP8.

### 3.10 Gemma-4 family (dense 31B vs MoE 26B-A4B)

- **Gemma-4-31B**: dense multimodal BF16 ~31.3B, no MoE; text MLP ~66.5% of
  parameters, attention ~27.1%; vision/embed auto BF16. **Use calibrated
  AutoRound (iters 200), not model-free**:
  ```bash
  auto-round <MODEL> --scheme MXFP4 \
    --fp_layers "lm_head,self_attn,vision,embed" \
    --iters 200 --nsamples 128 --seqlen 2048 \
    --format llm_compressor --output_dir <OUT>
  ```
  Alternative W4A16 + `auto_round` format for generic INT4 runtime. For
  MXFP8 + static FP8 KV/Attn, follow the construction card: calibrated
  `autoround`/`algorithm: rtn`/`iters: 0` (static flags need calibration),
  `AR_DISABLE_META_LOAD=1`, `ignore` matching exported tensors; vLLM TP/PP
  topology and `max_model_len` must match baseline/candidate.
- **Gemma-4-26B-A4B**: MoE, 30 text layers, 128 experts top-8, 25 sliding + 5
  full attention layers; fused 3-D experts expanded to per-expert weights;
  router named `router.proj` (not `mlp.gate`; `.gate.` skip won't catch it);
  `attention_k_eq_v=true` on full-attention layers (no separate `v_proj`).
  Validated ignore for MXFP8 static KV recipe:
  `router,vision_tower,embed_vision,embed_tokens,mlp` (do NOT use
  `multi_modal_projector` — not a key on this checkpoint; `embed_tokens`
  warning is benign). Current static-KV reproduction uses `autoround` +
  `algorithm: rtn` + `iters: 0`; older model_free run relied on old auto-round
  behavior.
- **Marlin alignment**: on SM120, weight-only FP4 Marlin MoE requires
  `intermediate_size_per_partition % 128 == 0`; 704/TP2=352 fails → zero-pad to
  384 and update runtime `moe_config.intermediate_size_per_partition` or choose
  compatible backend/TP.
- **Heterogeneous config**: Gemma-4 `per_layer_config` has per-layer `head_dim`
  and KV heads; vLLM transformers>=5 needs per-layer reading + max head_dim +
  config compatibility; `head_dim`/KV heads must be verified per layer.

### 3.11 NVIDIA Nemotron-3-Nano-30B-A3B (hybrid Mamba2 + MoE + attention)

- **Structure**: 31.58B `nemotron_h`, 52 hybrid layers: Mamba2, routed/shared
  MoE, full attention at layers 5,12,19,26,33,42. Quantize routed/shared experts
  and Mamba `in_proj`/`out_proj` outside attention-adjacent layers; preserve
  attention, router, embeddings/head, and Mamba projections adjacent to
  attention (layers 4,11,...).
- **Validated MXFP8 (+ static FP8 KV) recipe**:
  ```bash
  AR_DISABLE_META_LOAD=1 auto-round <MODEL> --scheme MXFP8 --algorithm rtn --iters 0 \
    --static_kv_dtype fp8 \
    --ignore_layers 'lm_head,backbone.embeddings,mixer.q_proj,mixer.k_proj,mixer.v_proj,mixer.o_proj,mixer.gate,mixer.conv1d,model.layers.4.mixer.in_proj,model.layers.4.mixer.out_proj,model.layers.11.mixer.in_proj,model.layers.11.mixer.out_proj,model.layers.18.mixer.in_proj,model.layers.18.mixer.out_proj,model.layers.25.mixer.in_proj,model.layers.25.mixer.out_proj,model.layers.32.mixer.in_proj,model.layers.32.mixer.out_proj,model.layers.41.mixer.in_proj,model.layers.41.mixer.out_proj' \
    --format llm_compressor --output_dir <OUT>
  ```
- **Verified**: pure MXFP8 weights + BF16 KV: mean 0.7666 vs BF16 0.7660
  (+0.055 pp); MXFP8+FP8KV 0.7663; MXFP8+FP8KV+FP8Attn 0.7675; all 4-task
  drops <0.23 pp. Header audit: 5,968 F8 weights + 5,968 U8 g32 scales.
- **Lesson**: static KV/attention calibration requires `AR_DISABLE_META_LOAD=1`;
  attention-adjacent Mamba projections are sensitive; don't blindly include all
  `mixer.*` in quantization.

### 3.12 Qwen4-35B-A3B W4A16 INT4 experts + PLE (experimental)

- **Structure**: Qwen4MoE with 40 decoder layers, 128 PLE n-gram tables, MTP,
  vision; PLE tables are huge embeddings requiring custom vLLM/auto-round lookup
  patches for INT4 (`autoround_qwen4_moe_ngram_mxfp8.patch`,
  `vllm_qwen4_moe_mxfp8_ple.patch`, `vllm_qwen4_ple_int4.patch`).
- **Config**:
  ```yaml
  scheme: W4A16
  method: model_free
  export_format: auto_round   # INT model_free only accepts auto_round/GPTQ
  ignore_layers: "mtp,self_attn,linear_attn,shared_expert,mlp.gate,shared_expert_gate,hyper_connection,ple.conv1d,ple.key_proj,ple.value_proj,ple.norm_,visual,embed_tokens,lm_head"
  extra_args: ["--disable_torch_compile"]
  ```
  Env: `AR_MODEL_FREE_QUANTIZE_NGRAM_EMBEDDING=1`,
  `VLLM_USE_FLASHINFER_SAMPLER=0`, cu13 lib path for torch cu130.
- **Results (single H200, TP=1)**: 35.64 GB / 94,568 tensors; 4-task mean
  0.7945 vs BF16 0.8016 (−0.71 pp, NO-GO at 1% gate); MMLU −1.0 pp, GSM8K
  −1.82 pp. PLE back to BF16 barely changes mean (0.7926) — loss is from routed
  W4A16 experts, not PLE. **Calibrated `auto_round` 200-iter tuning** on experts
  restored mean 0.8001 (MMLU +0.03 pp, GSM8K 0.00 pp, GO); AWQ+RTN barely improved.
- **Lessons**: INT model_free must use `auto_round` format (not
  `llm_compressor`); PLE whole-ignore skips table tensors without writing
  metadata → use 16-bit `layer_config` for PLE BF16 if needed; tuning export lacks
  tokenizer support files — copy from base before eval; `qwen4_moe` may be
  misdetected as MLLM requiring processor; patch LLM-only list.

### 3.13 Standard Qwen3 family and other HF MXFP4 recipes (survey patterns)

- **Qwen3-235B-A22B / Qwen3-30B-A3B-Instruct-2507**: standard Qwen3 MoE
  (no MLA/MTP/shared expert); routed experts ≈96.6% / ≈95.0% of parameters.
  Experts-only MXFP4 baseline; router `mlp.gate` auto-skipped; attention only
  ~3% of params. HF survey: Qwen3-235B MXFP4 uses `MXFP4_RCEIL` W4A4 g32 with
  `fp_layers=lm_head,mlp.gate,self_attn`; Qwen3-30B-A3B uses `iters=0` and keeps
  self_attn + gate BF16; Kimi-K2.6 MXFP4 RTN keeps
  `shared_experts,self_attn,mlp.gate_proj,mlp.up_proj,mlp.down_proj` → only routed
  experts quantized, 99.54% accuracy retention.
- **Qwen3-32B dense / Qwen3-32B-NVFP4**: dense GQA 64 layers; NVFP4 may quantize
  all attention+MLP while lm_head/embed/norm stay BF16 and KV cache FP8 — check
  whether mixed or full; don't infer from name.
- **Qwen3-8B / Qwen3-1.7B / 0.6B** official dense recipes: `MXFP4`,
  `fp_layers=lm_head,self_attn`, `iters=200`, `low_gpu_mem_usage=True` (or
  `iter=0` RTN for quick tests).
- **Llama-4-Scout (multimodal MoE)**: `--fp_layers
  lm-head,self_attn,router,vision_model,multi_modal_projector,shared_expert`,
  MXFP4, `iters=0`.
- **Muse-Spark-1.2-820B-A42B**: custom Omni, 62 layers, 256 fused experts,
  router named `router` (F32; not protected by `.gate.`); keep `router`,
  `pooler`/unpooler, towers, embed/head BF16; validate custom inference stack —
  in one case MXFP4 MoE loaded/ran but silently skipped post-expert RMSNorm
  patch; must add patch or verify BF16 equivalence. W4A16-1008 historical variant:
  experts INT4 g128, attention/router/tower/embed/head high precision, first/last
  layer experts optional exemption.
- **gpt-oss-20b/120b**: native MXFP4 packed experts (`*_blocks`/`*_scales`) —
  never `--model_free`; use model-load `iters=0` RTN so auto-round dequantizes
  and emits valid compressed-tensors.

---

## 4. Diffusion / VLM multimodal recipes

### 4.1 AutoRound diffusion architecture (source-verified)

- Diffusion uses the unified `AutoRound` entry (`AutoRoundDiffusion` is a
  deprecated alias); detection is via `model_index.json` / `DiffusionPipeline`
  / `model_type=="nextstep"`.
- **Only `pipe.unet` (SD/SDXL) or `pipe.transformer` (DiT: FLUX, SD3, Z-Image,
  Wan)** is quantized; **text encoders (T5/CLIP/Mistral VLM) and VAE are never
  quantized**, only dtype aligned. Multi-transformer pipelines (Wan2.2
  `transformer` + `transformer_2`) quantize each transformer.
- Calibration runs the full diffusion pipeline with hooks (`nsamples ×
  num_inference_steps` forwards, `batch_size=1`); dataset defaults to `coco2014`
  captions TSV (`id+caption`), or `audiocaps` for audio.
- Formats: `fake` cannot reload (research only); `auto_round` exports W4A16/MXFP8
  (and MXFP4 on newer vLLM-Omni) for vLLM-Omni; `svdquant_nunchaku` only for
  FLUX.1 + MXFP4 + Nunchaku (needs nunchaku at inference).

### 4.2 Model notes

- **Z-Image-Turbo** (6B S3-DiT, 8-NFE): well supported via generic path; use
  `--num_inference_steps 8 --guidance_scale 0.0`, `W4A16` or `MXFP8`, `--format
  auto_round` for vLLM-Omni; smoke with `iters=1 nsamples=1`.
  Published `INCModel3` MXFP8 RTN reproduction uses MXFP8/W8A8 on transformer
  blocks; ImageReward tokenizer alias 404 workaround needed in eval
  (`canonical repo + cache alias`); CLIP-IQA scoring varies with prompt-pair
  averaging — record exact metric protocol.
- **FLUX.1-dev**: only fully validated SVDQuant → Nunchaku path (`--algorithm
  svdquant` auto-forces `format=svdquant_nunchaku`); `auto` adapter only matches
  `fluxtransformer`. W4A16 `auto_round` + vLLM-Omni is also validated
  (`vllm-project-org/FLUX.1-dev-AutoRound-w4a16`).
- **FLUX.2-dev / klein-4B / klein-9B**: generic diffusion path theoretically; not
  fully validated in the reference snapshot. Check block class names (FLUX.1
  double-output block registration may not match Flux2), calibration memory
  (32B DiT + 24B Mistral text encoder ≈110 GB+ BF16), SVDQuant adapter rejects
  Flux2 (`flux2transformer` doesn't contain `fluxtransformer`); try klein-4B
  first (`iters=1, nsamples=1, steps=2`).
- **DeepSeek-OCR-2**: VLM, not diffusion; use generic MLLM text-only path (vision
  untouched, processor/chat template compatibility risk) or GGUF export
  (DeepseekOCR2 registered).
- **Wan2.2 / Cosmos3 / SDXL / SD3 / Stable Audio**: supported matrix; W4A16
  auto_round → vLLM-Omni validated for FLUX.1-dev, Wan2.2, GLM-Image, Cosmos3;
  MXFP8 vLLM-Omni validated narrowly; MXFP4 upstream main (PR #5544) added
  bits=4 support (Wan2.1-T2V, FLUX.1-dev XPU path); NVFP4 has no AutoRound
  vLLM-Omni path.
- **MiniMax-H3 DiT / ComfyUI single-file MXFP8**: auto-round model-free
  `_quantize_weight_mxfp` produces compressed-tensors `weight` F8_E4M3 +
  `weight_scale` U8 `[N,K/32]` row-major; ComfyUI expects **cuBLAS
  blocked/swizzled** scale layout (`to_blocked(..., flatten=False)`) and per-module
  `comfy_quant: {"format":"mxfp8"}`; TensorCore MXFP8 needs SM≥10; option
  `full_precision_matrix_mult: true` falls back to dequant+F.linear. Verify
  non-empty weights for all modules, not just layer 0; text-encoder MXFP4
  quantized separately; attention and VAE quantization need separate checks.
- **vLLM-Omni checkpoint requirement**: `quantization_config.quant_method:
  "auto-round"`, correct `bits/group_size/sym/packing_format`, and
  `block_name_to_quantize` mapping (`transformer_blocks,single_transformer_blocks`)
  for runtime module names; `auto_round` W4A16 uses GPTQ-Marlin/XPU kernels.

---

## 5. Field experience & troubleshooting playbook

### 5.1 Structure / matcher / export consistency

- **Never load weights for analysis**; read config + index + headers; collapse
  `experts.\d+` for counts; look for fused 3-D experts, small-N linears,
  already-quantized dtypes.
- **Simulate matcher**: run the actual `should_ignore`/`should_skip`/`resolve_scheme`
  logic over the full tensor list. Verify `experts.*.gate_proj` quantizes,
  `mlp.gate.weight` skips, `shared_expert.gate_proj` behaves per rule, and
  `router.proj` is explicitly ignored.
- **Ignore list coverage audit**: compare exported `quantization_config.ignore`
  / `config_groups.targets` against actual stored dtypes. Plaintext Linear not in
  ignore → vLLM builds quantized layer → `KeyError '<layer>.weight'`. Quantized
  tensor not covered by config_groups → load failure.
- **Composite/nested config** (Qwen3.5/VL text_config): model-load export with
  default `low_cpu_mem_usage=True` can lose `_weight_conversions` and write
  `model.language_model.language_model.*` double prefixes (volume normal but
  quant silently invalid). Use `--disable_low_cpu_mem_usage`; verify zero double
  prefixes and quantized tensors at real names. `model_free` avoids this.
- **Fused groups**: vLLM fuses `gate_proj+up_proj`, QKV, `in_proj_a+b`; keep
  scheme identical across group members. Bare `gate` once caused mixed scheme
  `gate_up_proj` reject; Qwen3.5-35B-A3B same issue silently missed 379 modules.
- **RTN vs tuning invariant**: for Qwen3.8-27B, `iters=0` and `iters=200` had
  identical quantized module set/config/index layout (1695 tensors, 496 quant
  modules, 441 BF16 `.weight`); only numeric weights differed. Don't blame
  "tuning changed structure" for accuracy differences.
- **MTP**: model-load may not see `mtp.*` while model-free quantizes them (776
  tensors, ~0.76 GiB difference in Qwen3.5-35B-A3B); vLLM standard serving graph
  may not load MTP; check speculative decoding dtype if used.
- **Ignore lists are scheme-specific**: re-analyze and run conservative+aggressive
  when switching MXFP8→MXFP4; never copy MXFP8 ignore to MXFP4 (Qwen3.5 lessons).

### 5.2 Kernel / inference / serving constraints

- **MXFP8 N≥128**: vLLM `mm_mxfp8` requires fused output N ≥128; small
  projections (`in_proj_a/b` N=48/32, hyper-connection `block_inject_weight`
  N=4) must remain BF16. `mm_mxfp8` assertion occurs at first forward/profiling
  smoke, not quantization.
- **Marlin MoE alignment**: weight-only FP4 MoE on SM120 requires per-TP
  intermediate size divisible by 128; pad (e.g. 704→384 for TP2) or pick another
  backend/TP.
- **Heterogeneous Gemma-4 config**: per-layer head_dim/KV heads in
  `per_layer_config`; vLLM needs layer-aware read, max head_dim, config
  compatibility flag; check sliding vs full layers.
- **vLLM / FlashInfer / flash-attn environment**:
  Qwen3.8-2.4T-A95B pure-text `Qwen3_5MoeTextConfig` was misread as VL by older
  vLLM → upgrade vLLM nightly; flashinfer cubin version mismatch → set
  `FLASHINFER_DISABLE_VERSION_CHECK=1`; external flash_attn compiled for old
  torch caused ABI undefined symbol after torch 2.13 → uninstall external
  flash_attn; check pip constraints (`nvidia-cudnn-frontend`, `nvtx`).
  Qwen3.8-Flash-Next needs custom vLLM image/transformers 5.16.1; pure MXFP8
  + TP>1 hit MoE scale swizzle crash; W4A16 RTN passed.
- **Network filesystems**: vLLM defaults safetensors prefetch for NFS/Lustre but
  not CEPH; on CEPH set `model_args.safetensors_load_strategy=prefetch`
  (~2227 s → 45–86 s for Qwen3.5-35B-A3B).
- **vLLM V1 lifecycle**: results written but process hangs in EngineCore futex
  wait; TP=1 set `VLLM_ENABLE_V1_MULTIPROCESSING=0`; clean orphan workers by
  process group.
- **Shared GPU race**: during profiling a neighbor frees memory; vLLM may raise
  `Initial free memory X, current free Y (Y>X)`; `gpu_memory_utilization` cannot
  prevent external change. Treat as retryable; lower `max_num_batched_tokens`,
  consider `enforce_eager`; check GPU stability over time.
- **Custom architecture**: successful export ≠ correct inference; Muse-Spark
  MXFP4 loaded/ran but silently skipped post-expert RMSNorm because a runtime
  patch only covered NVFP4. Add equivalent patch or smoke-compare against BF16
  outputs.
- **Static KV/attention**: requires calibration (`AR_DISABLE_META_LOAD=1` for
  some stacks); `model_free` + static flags rejected in auto-round 0.17; verify
  KV/attention scale shapes and `trust_remote_code` permissions.
- **GPTX/Qwen4 PLE**: INT model_free export must use `auto_round`; PLE ngram
  needs env var + vLLM/auto-round patches; tuning export lacks tokenizer files.

### 5.3 Evaluation & benchmark pitfalls

- **Thinking off for GSM8K**: Qwen3.5 default thinking exhausts generation budget
  → strict-match drops ~0.91→0.40; use `enable_thinking=False` +
  `reasoning_parser=qwen3` and fixed 5-shot/chat-template protocol; gate
  thinking=on/off modes independently.
- **Small-sample statistics**: AIME25 30 items SE ≈9 pp; avg@5 reduces decode
  noise (~4 pp) not item-sampling error; GPQA 198 items SE≈2.8 pp. Use paired
  tests (McNemar for lm_eval; aggregate avg@5 then sign/bootstrap for evalscope).
  Score ratio >100% is not proof of improvement; report "no degradation
  detected" without paired significance.
- **Chat template**: Gemma-4 base missing chat template; loose `chat_template.jinja`
  may be ignored due to HF hub negative cache; write canonical template into
  `tokenizer_config.json` (and cache blob if needed), then verify in a fresh
  online process with `tok.chat_template is not None` and `apply_chat_template`.
- **Data loader deps**: `datasets` torch formatter imports
  `torchvision.io.VideoReader` (removed in torchvision 0.26) → calibration fails
  before quantization; pin compatible version or narrow try/except patch; verify
  dummy batch.
- **Long context/harness**: RULER/LongBench/openai_mrcr need endpoint mode and
  explicit max model len (MRCR 131072); check raw JSON evidence and SHA-256,
  never scrape terminal tables.
- **Protocol reproducibility**: lock tasks, metrics, few-shot, temperature,
  baseline, evaluation_id; use eval_mode/serving flags consistently across
  baseline/candidates; small `--limit` smoke is not a formal score.

### 5.4 Environment / memory / approvals

- `AR_MODEL_FREE_SHARD_PARALLELISM=1` (or small) for >1T models; `low_gpu_mem_usage=True`
  saves ~20 GB at 20–30% slowdown; `enable_alg_ext=True` helps MXFP4/W2 at extra
  compute; `gradient_accumulate_steps=8, batch_size=1` for low VRAM.
- Always pin `CUDA_VISIBLE_DEVICES`; check `nvidia-smi` before and during runs;
  never share a busy GPU; conform to approval policy for `trust_remote_code` and
  reviewed patches (exit 20 → `inc-quant resume --approve/--reject`).
- Preserve export/checkpoint audit artifacts (`quantization_run.json`,
  `export_repair.json`, scale census, `eval/` raw JSON) for every candidate.


### 5.5 Day-0 new-architecture playbook (when transformers / vLLM / auto-round may not know the model yet)

1. **Identify who does not support it first** (config.json only, minutes):
   `architectures` + `model_type` are the anchors — names lie (e.g. a model named
   `Flash-Next` can be a new `qwen4_exp`). Probe `transformers`
   (`AutoConfig.for_model(model_type)` / `CONFIG_MAPPING`), vLLM model registry,
   and auto-round's generic Linear/MoE handling. Check exact transformers version
   (new architecture may exist only in latest release/main).
2. **Pick the inference path**: model card / recipes.vllm.ai / vLLM PR search /
   docker tag freshness. Python-only model registration PR may be patched into
   site-packages (keep `.bak` and record patch); PRs touching scheduler/KV/custom
   `.cu` kernels should use a dedicated build or official custom image; prefer
   official custom image when available (don't compile vLLM yourself unless
   necessary).
3. **Quantization path order**: run `model_free` RTN first to establish the
   accuracy floor; only pay for calibrated `iters=200` if RTN leaves measurable
   room. Verify no silent fallback in logs (`falling back to the regular
   AutoRound flow` means model was loaded — check INT model_free format
   compatibility; `llm_compressor` only for MX/NVFP4 lineage).
4. **Day-0 tuning checks**: transformers must recognize model_type; consider
   `--disable_torch_compile` for torch.compile/multi-GPU hook bugs; huge
   embedding tables (e.g. 102 GB PLE) may need single-GPU fit or custom scatter
   handling.
5. **Double-check config by full-index simulation** (mandatory on day-0):
   simulate all ignore/layer_config/auto patterns against every index key;
   protect `lm_head`, embedding, router/gate, `shared_expert` (always active),
   engine-fused layers (hyper_connection) and tiny projections; verify exported
   ignore covers every plaintext Linear.
6. **Environment**: local venv vs local docker vs remote docker are
   interchangeable carriers; with a custom vLLM image do not install PyPI vllm
   inside it (overwrites custom build); pin/add transformers if needed after
   compatibility smoke; forward proxy; map GPUs correctly; `NCCL_NVLS_ENABLE=0`
   where required; long runs use detached process groups.
7. **Validation order (stop at first failure)**: config/registry check → BF16
   single-request vLLM smoke → **quantized checkpoint load smoke + 3
   deterministic generations** → small-limit eval → full benchmark + gate.
   Attention backend × KV dtype × head-dim must be smoke-tested on the real
   GPU: static `supports_combination` can pass while JIT fails (e.g. Gemma-4
   512-dim head + FP8 KV on pre-SM100; TRITON_ATTN rejecting FP8 KV on SM80).
   Never bypass by faking architecture or silently using BF16.
8. **Export fidelity for tuning path**: check config structure drift (e.g.
   full_attention renamed to qwen_sparse_attention), literal wildcard shard keys
   (`shard_*.weight`), duplicate/orphan tensors via index-vs-directory diff;
   sanity-check total size against effective precision allocation.
9. **Record**: append mechanisms/pitfalls to the shared knowledge (this doc /
   fix playbook), pin the validated recipe, keep patches/build manifests with the
   run evidence.

---

## 6. Related references

- [`docs/ONPAR_QUANTIZATION.md`](ONPAR_QUANTIZATION.md): module-for-module on-par
  workflow, reference/export pitfalls and per-model notes.
- [`skills/quantization-recipes/SKILL.md`](../skills/quantization-recipes/SKILL.md):
  outer-agent workflow that turns this library into a grounded inc-quant recipe.
- [`skills/onpar-quantization/SKILL.md`](../skills/onpar-quantization/SKILL.md)
  and [`skills/autoround-sweep/SKILL.md`](../skills/autoround-sweep/SKILL.md):
  the on-par and generic sweep contracts.
- The `inc-quant` CLI and `AutoQuantWorkflow`: the production execution path for
  every recipe described in this document.

---

## 7. Validation checklist (before & after quantization)

1. **Header/structure audit**: `config.json` + index + representative headers;
   classify dense/MoE/VL/diffusion; detect fused experts, small-N layers,
   prequantized sources, MTP/vision/PLE/hyper-connection.
2. **Matcher census**: simulate ignore + layer_config + auto skips; check
   per-module precision table; ensure no fused-group mismatch, no missed
   plaintext Linear, no accidental `gate_proj` ignore; record counts.
3. **Quantization plan**: select scheme/method/export; check group divisibility
   (MX 32, NVFP4 16, INT g128), kernel N constraints (MXFP8 N≥128), static KV
   calibration requirement, model-free whitelist.
4. **Export audit**: verify `config.json` + `quantization_config` coverage vs
   actual tensor dtypes, no double prefixes, no zero packed layers, scales finite
   and correctly shaped; check subdirectory root.
5. **Smoke load**: start target vLLM/engine on quantized checkpoint, verify
   profiling/warmup, deterministic generation, and GPU/TP/backend compatibility.
6. **Evaluation**: run formal evaluation with locked tasks/metrics/serving and
   both thinking modes where applicable; read raw JSON with SHA-256; compare
   paired against baseline; gate `tolerable_loss`; record no-fabrication
   evidence.
7. **Document**: preserve recipe, ignore rationale, version pins, commands,
   warnings, and validation results (use the analysis template in
   `ONPAR_QUANTIZATION.md` style).
