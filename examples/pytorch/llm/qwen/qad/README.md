# QAD (Quantization-Aware Distillation) for Qwen3.5 / Qwen3.8-27B

Reference example for Intel Neural Compressor's composable PyTorch QAT + KD + QAD stack:

- `neural_compressor.torch.quantization`: `FakeQuantConfig`, `QuantSchemeRule`, `prepare_qat`, `QATTrainer`, `QuantizationTrainingArguments`, fused Triton QDQ kernels, and PEFT `QuantLoraLinear`.
- `neural_compressor.torch.distillation`: `DistillationConfig`, `DistillationTrainingArguments`, `KDTrainer`, chunked `TopKLogitsKLLoss` / `LogitsKLLoss`, FSDP2 teacher sharding, and zero-VRAM `teacher_model="self"`.
- `neural_compressor.torch.qad`: `QADTrainingArguments`, `QADTrainer`, and `prepare_qad_model`.
- `neural_compressor.torch.export`: `export_hf_checkpoint` (`export_format="bf16"` and `export_format="compressed_tensors"` real packed `MXFP4` + `FP8` / `MXFP8` / `NVFP4` for direct **vLLM** serving, including multimodal VLM text-tower key remapping).

What the shipped recipes train:

- **Mixed fake quantization** — MXFP4 (`E2M1`, block 32, `E8M0` power-of-two scales) or NVFP4 (`E2M1`, block 16, `E4M3` + global `amax`) for MLP weights and activations, paired with static FP8 `E4M3` (`amax` calibrated natively or loaded from `quantizer_state.json`) for attention & GatedDeltaNet projections;
- **Fused Triton QDQ kernels** — automatically dispatched on GPU (`quant_backend="auto"`), achieving **0-ULP bitwise parity** against PyTorch / ModelOpt CUDA references with **8.9x–21.6x kernel speedups** and **0 B** temporary workspace;
- **Chunked Top-$k$ / Full-vocab KL distillation** — FP32 forward/reverse KL computed over token chunks with `lm_head` chunking (`logits_chunk_size`) so full `[B, S, V]` logits never materialize simultaneously;
- **Full fine-tuning and PEFT LoRA**:
  - **Path B (`lora_merge_before_quant: true`, default)**: $y = Q_w(W + s \cdot BA)\,Q_a(x)$ — deployment-exact adapter merging inside quantization;
  - **Path A (`lora_merge_before_quant: false`)**: $y = Q_w(W)\,Q_a(x) + s \cdot BA\,x$ — compatible with optional `unsloth` models;
  - **Zero-VRAM Self-Teacher (`teacher_placement: self`)**: dynamically disables student LoRA adapters and fake quantizers during the `torch.no_grad()` teacher pass — eliminating the second 54 GiB 27B teacher model entirely;
- **PyTorch FSDP2** (`fsdp_version: 2`) with activation checkpointing, automatic teacher layer sharding (`teacher_placement: shard`), and optional FSDP2 CPU offload (`fsdp_config.cpu_offload: true`) for `< 82 GiB/GPU` 4-card full-parameter 27B QAD;
- **Real packed `compressed-tensors` & BF16 HF export** (`export.py --format compressed_tensors`), preserving multimodal VLM vision weights & processors (`keep_vision=True`) for immediate **vLLM** and `lm_eval` deployment.

## Directory Layout

| Path | Purpose |
|---|---|
| `train.py` | Standard `HfArgumentParser((ModelDataArguments, QADTrainingArguments))` + `--config <yaml>` training script |
| `modeling/qwen35_text_loader.py` | Streams `model.language_model.*` + `lm_head.*` from a Qwen3.5/3.8 VLM checkpoint into standard `Qwen3_5ForCausalLM` (plus optional `unsloth` loader) |
| `data/megatron_indexed_dataset.py` | Memory-mapped Megatron `.bin/.idx` reader, `PackedDataset` (loss-masked padding), and `SyntheticDataset` |
| `recipes/qwen3_8_27b_mxfp4_mlp_fp8_attn_lora.yaml` | Formal 4×GPU RTX Pro 6000 / H200 Path-B LoRA QAD recipe (`seq8192`, `gbs16`, `rank=32`, `warmup=50`, `wd=0.1`) |
| `recipes/qwen3_8_27b_mxfp4_mlp_fp8_attn.yaml` | Formal 8×GPU FSDP2 full-parameter MXFP4+FP8 QAD recipe (`seq8192`, `gbs16`, 4000 steps) |
| `recipes/qwen3_5_27b_mxfp4_fp8_full_fsdp2.yaml` | Full-parameter MXFP4+FP8 QAD recipe (8×GPU FSDP2, `seq8192`, `gbs16`, 4000 steps) |
| `recipes/qwen3_5_27b_mxfp4_fp8_full_cpu_offload.yaml` | Low-memory 4×GPU (`< 82 GiB/GPU`) full-parameter MXFP4+FP8 QAD recipe (FSDP2 `cpu_offload: true` + sharded teacher) |
| `recipes/qwen3_5_27b_mxfp4_fp8_lora_path_b.yaml` | Zero-VRAM `self`-teacher Path-B LoRA QAD recipe (`< 45 GiB/GPU` on 4 GPUs, `seq8192`, `rank=64`, 2000 steps) |
| `recipes/qwen3_5_27b_nvfp4_fp8_full_fsdp2.yaml` | Full-parameter NVFP4+FP8 QAD recipe (8×GPU FSDP2, `seq8192`, `gbs16`, 4000 steps) |
| `prepare_data.py` | Tokenizes an HF chat/text dataset into Megatron `.bin/.idx` shards |
| `calibrate_amax.py` | Single-rank native static `amax` calibration utility writing `quantizer_state.json` |
| `tools/convert_modelopt_amax.py` | Optional offline converter from ModelOpt `.quant_summary.txt` or `.pt` state into `quantizer_state.json` |
| `export.py` | Streaming checkpoint exporter (`--format compressed_tensors` or `--format bf16`) with VLM vision preservation |
| `scripts/smoke_tiny.sh` | 1-GPU tiny-model end-to-end smoke test (calibration + QAD step + metrics) |
| `scripts/run_qad_rtxpro_mxfp4_lora_b.sh` | Formal 4-GPU (`< 35 GiB/GPU` SMI) MXFP4+FP8 Path-B LoRA QAD launcher |
| `scripts/run_qad_rtxpro_mxfp4_full.sh` | Formal 4-GPU (`< 90 GiB/GPU` SMI, `< 81 GiB` PyTorch peak) FSDP2 CPU-offload Full-Parameter QAD launcher |
| `scripts/run_full_8xh200.sh` | 8-GPU pure-GPU FSDP2 Full-Parameter QAD launcher |
| `scripts/run_lora_4xh200.sh` | 4-GPU Path-B LoRA QAD launcher (`rank=64` recipe) |

Library entry points used in `train.py` and `export.py`:

```python
from neural_compressor.torch.quantization import FakeQuantConfig, prepare_qat
from neural_compressor.torch.qad import QADTrainer, QADTrainingArguments, prepare_qad_model
from neural_compressor.torch.export import export_hf_checkpoint
```

## Quick Start

```bash
# 0) Install Neural Compressor (editable) and example dependencies
pip install -e . && pip install -r examples/pytorch/llm/qwen/qad/requirements.txt
# Strongly recommended for Qwen3.5/3.8 48-layer GatedDeltaNet Triton acceleration:
pip install flash-linear-attention

# 1) 1-GPU wiring smoke test (tiny Qwen3.5, synthetic tokens, 2 steps)
CUDA_VISIBLE_DEVICES=0 bash examples/pytorch/llm/qwen/qad/scripts/smoke_tiny.sh

# 2) Prepare Megatron .bin/.idx data & single-rank static FP8 amax JSON
python examples/pytorch/llm/qwen/qad/prepare_data.py \
  --model /path/to/Qwen3.8-27B \
  --dataset nvidia/Nemotron-Cascade-2-SFT-Data --subset chat --split train --field messages \
  --max-samples 150000 --workers 32 \
  --out /path/to/cascade2_150k_tokens

CUDA_VISIBLE_DEVICES=0 python examples/pytorch/llm/qwen/qad/calibrate_amax.py \
  --model /path/to/Qwen3.8-27B \
  --recipe examples/pytorch/llm/qwen/qad/recipes/qwen3_8_27b_mxfp4_mlp_fp8_attn_lora.yaml \
  --data /path/to/cascade2_150k_tokens --samples 128 \
  --out /path/to/quantizer_state.json

# 3A) 4×GPU Path-B LoRA QAD (< 27 GiB PyTorch peak / < 35 GiB SMI, zero-VRAM self-teacher)
QAD_GPUS=0,1,2,3 QAD_ITERS=4000 QAD_SAVE_INTERVAL=1000 \
  QAD_MODEL=/path/to/Qwen3.8-27B QAD_DATA=/path/to/cascade2_150k_tokens \
  QAD_QUANTIZER_STATE=/path/to/quantizer_state.json \
  QAD_OUT=runs/qwen38-27b-mxfp4-qad-lora-b \
  bash examples/pytorch/llm/qwen/qad/scripts/run_qad_rtxpro_mxfp4_lora_b.sh

# 3B) 4×GPU Low-Memory Full-Parameter QAD (80.9 GiB PyTorch peak, FSDP2 CPU offload + sharded teacher)
QAD_GPUS=0,1,2,3 QAD_ITERS=4000 QAD_SAVE_INTERVAL=500 OMP_NUM_THREADS=12 \
  QAD_MODEL=/path/to/Qwen3.8-27B QAD_DATA=/path/to/cascade2_150k_tokens \
  QAD_QUANTIZER_STATE=/path/to/quantizer_state.json \
  QAD_OUT=runs/qwen38-27b-mxfp4-qad-full-4gpu \
  bash examples/pytorch/llm/qwen/qad/scripts/run_qad_rtxpro_mxfp4_full.sh

# 3C) 8×H200 Pure-GPU Full-Parameter QAD (seq8192, gbs16, 4000 steps)
DATA=/path/to/cascade2_150k_tokens QUANTIZER_STATE=/path/to/quantizer_state.json \
  bash examples/pytorch/llm/qwen/qad/scripts/run_full_8xh200.sh
```

Every field in `--config <yaml>` maps directly onto `ModelDataArguments` or `QADTrainingArguments` (`transformers.TrainingArguments` subclass), so any parameter (`--learning_rate`, `--max_steps`, `--quant_backend`, `--kd_temperature`, `--kd_top_k`, `--save_steps`, `--save_only_model`, etc.) can be overridden cleanly on the command line.

## YAML Recipe Format

```yaml
model_name_or_path: Qwen/Qwen3.8-27B
model_dtype: bfloat16
seq_length: 8192

# Quantization (FakeQuantConfig inline dict or preset path)
quant:
  backend: auto              # auto -> fused Triton QDQ on GPU, PyTorch ATen fallback
  config_groups:
    - targets: ['re:.*\.mlp\.(gate_proj|up_proj|down_proj)$']
      weights: {format: mxfp4, dynamic: true}
      input_activations: {format: mxfp4, dynamic: true}
    - targets: ['re:.*\.(self_attn|linear_attn)\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj)$']
      weights: {format: fp8_e4m3, dynamic: false}
      input_activations: {format: fp8_e4m3, dynamic: false}
  ignore: ['lm_head', 're:.*mlp\.gate$']

# Knowledge Distillation (DistillationTrainingArguments)
teacher_placement: shard     # shard (FSDP2) | self (zero-VRAM LoRA) | cuda | cpu
kd_loss_type: topk_kl        # topk_kl | kl | ce
kd_top_k: 4096
kd_temperature: 1.0
kd_reverse_kl: false
kd_loss_weight: 1.0
ce_loss_weight: 0.0
logits_chunk_size: 1024      # bounds peak logit memory on 248k vocabulary

# Standard HuggingFace TrainingArguments + FSDP2
bf16: true
fsdp: "full_shard auto_wrap"
fsdp_config:
  fsdp_version: 2
  reshard_after_forward: true
  activation_checkpointing: true
  cpu_offload: false
```

### Static FP8 `amax` Sources

Static quantizers (`dynamic: false`, such as `fp8_e4m3`) calibrate FP32 `amax` buffers natively without external toolkits:

1. **Native online FSDP2 calibration (`calib_batches`, default)**: `QADTrainer` automatically bypasses dynamic quantizers during calibration, observes static activations across distributed ranks, all-reduces exact `MAX` `amax` buffers, and synchronizes sibling projections fused by vLLM (`q_proj/k_proj/v_proj`, `in_proj_qkv/in_proj_z`, etc.; configurable via `sync_fused_amax`) before step 1 for zero train-to-inference scale mismatch.
2. **Standalone pre-calibration (`calibrate_amax.py`)**: Runs `calibrate_static_amax` over `--samples 128` packed sequences on 1 GPU (matching 4-GPU `calib_batches=32`) with default vLLM fused-sibling `amax` sync and writes lossless `quantizer_state.json` (`amax` + IEEE-754 `amax_hex`), reusable via `--quantizer_state_path`.
3. **Optional ModelOpt import (`tools/convert_modelopt_amax.py`)**: Converts legacy ModelOpt `.quant_summary.txt` or `.pt` state files into `quantizer_state.json` for cross-framework parity experiments.

### LoRA Path B vs. LoRA Path A (`lora_merge_before_quant`)

When `use_lora: true`, `prepare_qad_model` wraps each target PEFT `LoraLinear` into `QuantLoraLinear` (`neural_compressor/torch/algorithms/fake_quant/plugins/peft.py`), which supports two distinct fake-quantization execution orders controlled by `lora_merge_before_quant`:

| Property | **LoRA Path B (Default, Recommended for Merged Export)** | **LoRA Path A (Additive / Unmerged Adapter)** |
|---|---|---|
| YAML / CLI Flag | `lora_merge_before_quant: true` (`quant_order="lora_then_quant"`) | `lora_merge_before_quant: false` (`quant_order="quant_then_lora"`) |
| Forward Formula | $y = Q_o\!\big(Q_w(W_{\text{base}} + (s \cdot B)A)\,Q_a(x) + b\big)$ | $y = Q_o\!\big(Q_w(W_{\text{base}})\,Q_a(x) + b\big) + s \cdot B\big(A(\text{dropout}(x))\big)$ |
| Weight Quantizer $Q_w$ Sees | Merged effective weight $W_{\text{eff}} = W_{\text{base}} + ((s \cdot B) @ A)$ | Frozen base weight $W_{\text{base}}$ only (adapter stays in BF16) |
| Input Seen by LoRA Branch | Fake-quantized activation $Q_a(x)$ | Unquantized high-precision activation $x$ |
| `lora_dropout` Constraint | Must be `0.0` (`> 0` raises `ValueError`; merge is in weight space) | Supports `>= 0.0`; also supports `adapter_names` mixed batches & `--use_unsloth` |
| Fused Triton Kernel | 2D tiled `_fused_lora_mxfp4_qdq_kernel` / `_fused_lora_fp8_static_qdq_kernel` | Base $Q_w(W_{\text{base}})$ uses standard Triton QDQ + separate PEFT GEMMs |
| Target Deployment Mode | **Single merged quantized checkpoint** (`export.py --format compressed_tensors`) | **Quantized base + separate BF16 LoRA adapter** (e.g., vLLM `--enable-lora`) |

Why **Path B (`lora_merge_before_quant: true`)** is the default for QAD:

1. **Zero Train-to-Export Quantization Mismatch**: When deploying a single standalone quantized model (`export.py --format compressed_tensors`), PEFT weights are folded into the base matrix ($W' = W_{\text{base}} + (s \cdot B)A$) and then quantized into packed `MXFP4` (`uint8` + `E8M0` block scales) or `FP8_E4M3`. Under **Path A**, the low-rank delta $s \cdot BA$ is trained in unquantized BF16 outside $Q_w$ and $Q_a$; folding it into $W_{\text{base}}$ only at export time shifts 32-element `MXFP4` `E8M0` exponent boundaries and introduces `E2M1`/`E4M3` rounding errors that the student never saw during training. **Path B** places $(s \cdot B)A$ directly inside $Q_w(\cdot)$ at every forward step—matching ModelOpt `_QuantLoraLinear` / Megatron `MergedLoRALinear` bit-for-bit (`0-ULP` parity) so exported weights match training forward **0-ULP identically**.
2. **Zero-Workspace 2D Tiled Triton LoRA+QDQ Fusion (`FusedLoraQDQFunction`)**: Naively computing $W_{\text{eff}} = W_{\text{base}} + (s \cdot B)A$ materializes a full `[out_features, in_features]` temporary tensor at every linear layer (e.g., `170 MiB` per `[17408, 5120]` BF16 MLP projection) and saves `[O, I]` autograd intermediates. On GPU (`quant.backend: auto`), `QuantLoraLinear` automatically dispatches 2D tiled Triton kernels (`triton_kernels.py`) for dynamic `MXFP4`/`MXFP8` (`in_features % 32 == 0`) and static `FP8_E4M3`, accumulating $(s \cdot B)A$ per `[BLOCK_M, BLOCK_K]` tile in SRAM registers prior to QDQ and saving **only `(lora_A, lora_B)`** for STE backward ($\nabla_A = (s B)^\top \nabla_{W_{\text{eff}}}$, $\nabla_B = (\nabla_{W_{\text{eff}}} A^\top) s$).
3. **Seamless Zero-VRAM `self`-Teacher (`teacher_placement: self`)**: Both Path B and Path A support `teacher_placement: self`. During the `torch.no_grad()` teacher pass, `QADTrainer` temporarily sets `disable_adapters=True` and disables all `TensorQuantizer` modules so the exact unquantized BF16 base model ($y = W_{\text{base}} x + b$) acts as teacher with **0 B** extra model VRAM.

When to switch to **Path A (`--lora_merge_before_quant false`)**:
- You plan to deploy a **shared quantized base model with dynamically hot-swapped BF16 LoRA adapters** at inference time (e.g., multi-tenant vLLM `--enable-lora`), where adapters are **not** merged into the quantized weights;
- You require `lora_dropout > 0.0`, per-sample `adapter_names` routing, or `--use_unsloth true` (`FastLanguageModel` custom LoRA kernels).

```bash
# Default Path B (recommended when exporting a merged MXFP4/FP8 model):
#   lora_merge_before_quant: true (already set in qwen3_*_lora*.yaml)

# Switch to Path A (for unmerged multi-LoRA serving or Unsloth backend):
torchrun --nproc_per_node=4 examples/pytorch/llm/qwen/qad/train.py \
  --config examples/pytorch/llm/qwen/qad/recipes/qwen3_8_27b_mxfp4_mlp_fp8_attn_lora.yaml \
  --lora_merge_before_quant false \
  --data_prefix /path/to/cascade2_150k_tokens --output_dir runs/qwen38-lora-path-a
```

## Training Metrics & Checkpoints

Each `QADTrainer` log step emits:

```text
loss, kd_loss, ce_loss, kd_tokens, learning_rate, grad_norm,
tokens, tokens_per_s, step_s, world_size, recompute,
params_total, params_trainable,
tflops_student, tflops_teacher, tflops_total, tflops_*_per_gpu,
mfu_student, mfu_teacher, mfu_total, peak_basis, peak_gib, alloc_gib
```

Every saved checkpoint writes `quantizer_state.json` (exact IEEE-754 `amax_hex` buffers) and `quant_config.json` alongside `model.safetensors` (or PEFT `adapter_model.safetensors`), enabling deterministic resume and one-command `compressed-tensors` export.

## Export & vLLM Deployment

Export runs in a standalone process with bounded host RAM (~1 shard in memory at a time) and supports both **real packed `compressed-tensors`** (`MXFP4` packed `uint8` + `E8M0` scales for `192` MLP linears and `FP8_E4M3` weights + static weight/activation scales for `208` Attention/GDN linears) and **BF16** (`--format bf16`), automatically transplanting quantized text weights back into the full multimodal VLM directory (`--keep-vision`, `22 GiB`, `5–6` shards, `1,807` keys):

```bash
# 1) Full-parameter checkpoint -> real packed compressed-tensors MXFP4 + FP8 (ready for vLLM!)
CUDA_VISIBLE_DEVICES=0 python examples/pytorch/llm/qwen/qad/export.py \
  --model /path/to/Qwen3.8-27B \
  --format compressed_tensors \
  --checkpoint runs/qwen38-27b-mxfp4-qad-full-4gpu/checkpoint-1500 \
  --out runs/qwen38-27b-mxfp4-qad-full-step1500-hf

# 2) Path-B LoRA checkpoint -> merge s*(B@A) into base weights + real compressed-tensors pack
CUDA_VISIBLE_DEVICES=0 python examples/pytorch/llm/qwen/qad/export.py \
  --model /path/to/Qwen3.8-27B \
  --format compressed_tensors \
  --checkpoint runs/qwen38-27b-mxfp4-qad-lora-b/checkpoint-1000 \
  --out runs/qwen38-27b-mxfp4-qad-lora-b-step1000-hf
```

> **Hardware MXFP4 Evaluation Note (Blackwell `SM100+` / `SM120` vs. Hopper `SM90`):**
> To measure true **W4A4 dynamic MXFP4 + W8A8 static FP8** deployment accuracy, run `vllm` on **NVIDIA Blackwell GPUs (`SM100` / `SM120`, e.g., B200 or RTX PRO 6000 Blackwell)**, where `vllm` dispatches `FlashInferMxFp4LinearKernel` (hardware FP4 Tensor Core GEMM) + `FlashInferFP8ScaledMMLinearKernel`. On Hopper (`SM90`, e.g., H100/H200), `vllm` defaults to `MarlinMxFp4LinearKernel` (**W4A16 weight-only**, bypassing `kMxfp4Dynamic` input activation quantization).

Standard 4-task `lm_eval` commands on Blackwell (`vllm 0.34.0`):

```bash
MODEL_DIR=runs/qwen38-27b-mxfp4-qad-full-step1500-hf
RESULT_DIR=eval_results/qwen38-27b-mxfp4-qad-full-step1500
TP=1   # use TP=1 or TP=4 consistently across all compared checkpoints

# Log-likelihood benchmarks: PIQA (0-shot), HellaSwag (0-shot), MMLU (5-shot)
VLLM_WORKER_MULTIPROC_METHOD=spawn CUDA_VISIBLE_DEVICES=0 lm_eval \
  --model vllm \
  --model_args "pretrained=${MODEL_DIR},tensor_parallel_size=${TP},dtype=bfloat16,max_model_len=8192,gpu_memory_utilization=0.85,add_bos_token=True,language_model_only=True,enforce_eager=True" \
  --tasks piqa,hellaswag,mmlu \
  --batch_size 256 --seed 42 \
  --output_path "${RESULT_DIR}"

# Generative chain-of-thought benchmark: GSM8K (5-shot multiturn chat template)
VLLM_WORKER_MULTIPROC_METHOD=spawn CUDA_VISIBLE_DEVICES=0 lm_eval \
  --model vllm \
  --model_args "pretrained=${MODEL_DIR},tensor_parallel_size=${TP},dtype=bfloat16,max_model_len=8192,gpu_memory_utilization=0.85,add_bos_token=True,language_model_only=True,enforce_eager=True" \
  --tasks gsm8k \
  --apply_chat_template --fewshot_as_multiturn \
  --batch_size 256 --seed 42 \
  --output_path "${RESULT_DIR}"
```

## End-to-End Measured Reproduction Guide (`Qwen3.8-27B`)

All steps, timings, memory footprints, and downstream scores below were measured directly from this repository (`PYTHONPATH=/path/to/neural-compressor`, container base `nvcr.io/nvidia/pytorch:26.01-py3`, `torch 2.10.0+cu128`, `triton 3.6.0`, `transformers 5.2.0`, `peft 0.21.2`, `accelerate 1.13.0`, `compressed-tensors 0.14.0.1`, `flash-linear-attention 0.4.2`) on `Qwen3.8-27B` (`64` hybrid decoder layers: `16` GQA Full-Attention + `48` `GatedDeltaNet` linear-attention layers, `26,895,998,464` text parameters).

### Step 1 — Dataset Tokenization (`prepare_data.py`)

Tokenizes `150,000` conversations from `nvidia/Nemotron-Cascade-2-SFT-Data` (`chat` subset) with `--reasoning-content strip` (default) into Megatron `.bin/.idx` format:

```bash
python examples/pytorch/llm/qwen/qad/prepare_data.py \
  --model /path/to/Qwen3.8-27B \
  --dataset nvidia/Nemotron-Cascade-2-SFT-Data \
  --subset chat --split train --field messages \
  --max-samples 150000 --workers 32 \
  --out /path/to/cascade2_150k_tokens
```

- **Measured output (`242 s` on 32 CPU workers)**: `149,999` non-empty documents (`533,248,566` tokens, `2,133.0 MB`), packed at training time into `110,938` sequences of length `8,192`.
- **Bitwise alignment**: Produces **0-byte MD5 difference** on both `.idx` and `.bin` against Megatron-Bridge `megatron_preprocess_data`.

### Step 2 — Static FP8 `amax` Pre-Calibration (`calibrate_amax.py`)

Calibrates all `416` static `FP8_E4M3` quantizers (`208` weight + `208` input activation across `16 × 4` Full-Attention and `48 × 3` GatedDeltaNet projections; the `192` MLP `MXFP4` linears remain dynamic) over `128` packed `8,192`-token sequences (`1,048,576` tokens):

```bash
CUDA_VISIBLE_DEVICES=0 python examples/pytorch/llm/qwen/qad/calibrate_amax.py \
  --model /path/to/Qwen3.8-27B \
  --recipe examples/pytorch/llm/qwen/qad/recipes/qwen3_8_27b_mxfp4_mlp_fp8_attn_lora.yaml \
  --data /path/to/cascade2_150k_tokens \
  --samples 128 \
  --out /path/to/quantizer_state.json
```

- **Measured runtime**: `~2m 08s` on a single GPU.
- **vLLM fused-projection scale alignment (`--sync-fused-amax`, enabled by default)**: Automatically synchronizes sibling `amax` values (`max`) across `q_proj/k_proj/v_proj` (`16/16` layers) and `in_proj_qkv/in_proj_z` (`48/48` layers) so training fake-quantization scales match vLLM's fused `QKVParallelLinear` / `MergedColumnParallelLinear` inference kernels exactly (`0` scale drift). Both LoRA Path-B and Full-Parameter QAD share the same `quantizer_state.json` (or calibrate online via `--calib_batches 32` across 4 GPUs).

### Step 3 — QAD Training Configurations (LoRA Path-B vs. Full-Parameters)

| Setting | Mode A: 4×GPU LoRA Path-B | Mode B: 4×GPU Full-Param (CPU Offload) | Mode C: 8×GPU Full-Param (Pure GPU) |
|---|---|---|---|
| Recipe | `qwen3_8_27b_mxfp4_mlp_fp8_attn_lora.yaml` | `qwen3_5_27b_mxfp4_fp8_full_cpu_offload.yaml` | `qwen3_8_27b_mxfp4_mlp_fp8_attn.yaml` |
| Launcher | `scripts/run_qad_rtxpro_mxfp4_lora_b.sh` | `scripts/run_qad_rtxpro_mxfp4_full.sh` | `scripts/run_full_8xh200.sh` |
| Trainable Params | `159,383,552` (`0.59%`, `r=32, alpha=32`) | `26,895,998,464` (`100%` text tower) | `26,895,998,464` (`100%` text tower) |
| Quantization | MXFP4 W4A4 MLP + Static FP8 W8A8 Attn/GDN | MXFP4 W4A4 MLP + Static FP8 W8A8 Attn/GDN | MXFP4 W4A4 MLP + Static FP8 W8A8 Attn/GDN |
| Teacher Mode | `self` (`0 GiB` extra VRAM) | `shard` (`12.59 GiB/GPU` BF16 FSDP2) | `shard` (`~6.3 GiB/GPU` BF16 FSDP2) |
| KD Objective | Forward `topk_kl` (`k=4096, T=1.0`, `ce=0.0`) | Forward `topk_kl` (`k=4096, T=1.0`, `ce=0.0`) | Forward `topk_kl` (`k=4096, T=1.0`, `ce=0.0`) |
| Seq / Batch | `8192`, `mbs=1 × accum=4 × 4 GPUs = gbs 16` | `8192`, `mbs=1 × accum=4 × 4 GPUs = gbs 16` | `8192`, `mbs=1 × accum=2 × 8 GPUs = gbs 16` |
| LR Schedule | `2e-4 -> 2e-5` cosine (`warmup=50, wd=0.1`) | `2e-6 -> 2e-7` cosine (`warmup=50, wd=0.1`) | `1e-5 -> 1e-6` cosine (`warmup=50, wd=0.1`) |
| Checkpoint Footprint | `~2.4 GiB` (PEFT adapter + optimizer) | `51 GiB` (`save_only_model: true` BF16) | `51 GiB` (`save_only_model: true` BF16) |

#### Mode A Command — 4×RTX PRO 6000 (`96 GiB`) Path-B LoRA QAD

```bash
# Optional: bind to the local PCIe socket with numactl (e.g., --cpunodebind=0 --membind=0)
QAD_GPUS=0,1,2,3 QAD_ITERS=4000 QAD_SAVE_INTERVAL=1000 QAD_SAVE_TOTAL_LIMIT=4 \
  QAD_MODEL=/path/to/Qwen3.8-27B \
  QAD_DATA=/path/to/cascade2_150k_tokens \
  QAD_QUANTIZER_STATE=/path/to/quantizer_state.json \
  QAD_OUT=runs/inc-qwen38-27b-mxfp4-qad-lora-b \
  bash examples/pytorch/llm/qwen/qad/scripts/run_qad_rtxpro_mxfp4_lora_b.sh
```

#### Mode B Command — 4×H200 (`140 GiB`) / 4×`96 GiB` GPU Low-Memory Full-Parameter QAD

```bash
# Pin 4 ranks to 48 physical cores on the local socket with OMP_NUM_THREADS=12 per rank
QAD_GPUS=4,5,6,7 QAD_ITERS=4000 QAD_SAVE_INTERVAL=500 QAD_SAVE_TOTAL_LIMIT=3 \
  OMP_NUM_THREADS=12 \
  QAD_MODEL=/path/to/Qwen3.8-27B \
  QAD_DATA=/path/to/cascade2_150k_tokens \
  QAD_QUANTIZER_STATE=/path/to/quantizer_state.json \
  QAD_OUT=runs/inc-qwen38-27b-mxfp4-qad-full-h200 \
  bash examples/pytorch/llm/qwen/qad/scripts/run_qad_rtxpro_mxfp4_full.sh
```

### Operational Notes Verified in Production

1. **`save_only_model: true` requires `fsdp_config.state_dict_type: FULL_STATE_DICT`**: Under 4-GPU FSDP2 `CPUOffloadPolicy`, full FP32 optimizer states consume `100.2 GiB × 4 = ~400 GiB` per checkpoint on disk. Setting `save_only_model: true` with `state_dict_type: FULL_STATE_DICT` (already configured in `qwen3_5_27b_mxfp4_fp8_full_cpu_offload.yaml` and `run_qad_rtxpro_mxfp4_full.sh`) streams a self-contained **`51 GiB`** BF16 `model.safetensors` + `quantizer_state.json` + `quant_config.json` without `transformers` raising `ValueError: save_only_model option is not compatible with FSDP state dict type 'SHARDED_STATE_DICT'`.
2. **CPU `AdamW` threading (`OMP_NUM_THREADS=12`) under FSDP2 CPU offload**: `torchrun` defaults `OMP_NUM_THREADS=1`, which serializes CPU `clip_grad_norm_` + `AdamW.step()` across `6.724B` FP32 parameters/rank. Exporting `OMP_NUM_THREADS=12` (4 ranks × 12 threads = 48 physical cores on one NUMA socket) keeps the entire CPU optimizer update at **`~4.68 s/step`**, with `~123 GiB` host RSS per rank (`~492 GiB` total across 4 ranks).
3. **`flash-linear-attention` (`fla`) & `causal-conv1d`**: Installing `flash-linear-attention` activates Triton chunked recurrence across Qwen3.5/3.8's 48 `GatedDeltaNet` layers (avoiding a slow sequential Python fallback). Installing `causal-conv1d` additionally fuses the depthwise `conv1d` in GatedDeltaNet (`~35.9 s/step` vs. `42.05 s/step` on 4×RTX PRO 6000 LoRA-B).
4. **Isomorphic `TP` degree & `gsm8k` stop-sequences during `lm_eval`**:
   - In `vllm 0.34.0`, changing `tensor_parallel_size` from `TP=4` to `TP=1` eliminates 4-way `RowParallelLinear` BF16 `AllReduce` truncation across 128 reductions/token, shifting `Qwen3.8-27B` MXFP4 MMLU by **`+1.96 pt`** (`80.17% -> 82.13%`). Always compare models under the **exact same `TP` degree**.
   - `lm_eval`'s default `gsm8k` task stops generation on `'Question:'`. When Qwen3.8-27B restates `"Question: ..."` inside `<think>...</think>` during `--apply_chat_template --fewshot_as_multiturn`, output is truncated mid-thought (`~0.7–0.9 pt` variance). Overriding `--gen_kwargs until='["</s>","<|im_end|>"]'` eliminates premature `<think>` truncation.

## Measured Benchmark Results (`Qwen3.8-27B`: MXFP4 MLP + Static FP8 Attn/GDN)

### 1. Downstream Accuracy on Hardware MXFP4 (`NVIDIA RTX PRO 6000 Blackwell SM120`, `vllm 0.34.0`)

All quantized models below are packed in `compressed-tensors` (`MXFP4` dynamic W4A4 on `192` MLP projections + static `FP8_E4M3` W8A8 on `208` Attention/GDN projections) and evaluated with hardware FP4 Tensor Cores (`FlashInferMxFp4LinearKernel` + `FlashInferFP8ScaledMMLinearKernel`).

| Model / Method | Eval `TP` | PIQA (0-shot) | HellaSwag (0-shot, `acc_norm`) | MMLU (5-shot) | GSM8K (5-shot, `strict` / `flex`) | LL Avg3 | 4-Task Avg (`strict` / `flex`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-27B BF16 Baseline** | `TP=4` | 81.66% | 82.80% | 83.42% | 97.65% / 97.73% | 82.63% | 86.38% / 86.40% |
| ModelOpt MXFP4 PTQ (no QAD) | `TP=4` | 79.33% | 81.69% | 71.87% | 97.42% / 97.42% | 77.63% | 82.58% / 82.58% |
| AutoRound MXFP4 PTQ (no QAD) | `TP=4` | 80.58% | 81.40% | 75.02% | 97.12% / 97.12% | 79.00% | 83.53% / 83.53% |
| **LoRA Path-B QAD (`4 × RTX PRO 6000`, Step 1000)** | | | | | | | |
| ModelOpt / Megatron `TP=4` LoRA-B (`step-1000`) | `TP=4` | 80.90% | **81.94%** | 79.55% | **97.19%** / **97.19%** | 80.80% | **84.90%** / **84.90%** |
| **INC FSDP2 LoRA-B (`step-1000`, self-teacher)** | `TP=4` | **81.01%** | 81.91% | **80.39%** | 96.21%\* / 96.13%\* | **81.10%** | 84.88% / 84.86% |
| **Full-Parameter QAD (`4 × H200`, `seq=8192, gbs=16`)** | | | | | | | |
| ModelOpt / Megatron `TP=4` Full-FT (`iter-1500`) | `TP=4` | 80.47% | 82.03% | 80.17% | 96.74% / 96.89% | 80.89% | 84.85% / 84.89% |
| ModelOpt / Megatron `TP=4` Full-FT (`iter-1500`, `TP=1` control) | `TP=1` | **81.83%** | 82.00% | 82.13% | **96.74%** / **96.89%** | 81.98% | 85.67% / 85.71% |
| **INC FSDP2 Full-FT (`step-1500`, CPU-offload)** | `TP=1` | 81.34% | **82.33%** | **82.92%** | 96.29% / 96.36% | **82.20%** | **85.72%** / **85.74%** |
| **INC FSDP2 Full-FT (`step-2500`, CPU-offload)** | `TP=1` | 81.72% | 82.01% | 82.45% | 96.36% / **96.89%** | 82.06% | 85.63% / **85.77%** |

*\*Note on GSM8K: Standalone single-task `TP=4` evaluation of INC LoRA-B `step-1000` scores `96.44%`; `10` of the remaining errors stem from `lm_eval`'s `'Question:'` stop-string truncating `<think>` prompt restatements (when evaluated with chat stopwords `["</s>","<|im_end|>"]`, INC and ModelOpt LoRA-B tie at `25/30` on all previously divergent items).*

Key accuracy takeaways:
- **Path-B LoRA QAD (`step-1000`)** recovers **`+8.52 pt` on MMLU** over ModelOpt MXFP4 PTQ (`80.39%` vs. `71.87%`) and **`+5.37 pt`** over AutoRound PTQ (`75.02%`), outperforming ModelOpt Megatron LoRA-B by **`+0.84 pt` on MMLU** and **`+0.30 pt` on 3-task log-likelihood average** (`81.10%` vs. `80.80%`) while using zero extra teacher VRAM.
- **Full-Parameter QAD (`step-1500` & `step-2500`)** recovers **`+11.05 pt` on MMLU** over MXFP4 PTQ (`82.92%` vs. `71.87%`), closing to within **`-0.50 pt` of BF16** (`83.42%`). Under strictly isomorphic `TP=1` evaluation, INC `step-1500` outperforms ModelOpt `iter-1500` by **`+0.79 pt` on MMLU** (`82.92%` vs. `82.13%`), while INC `step-2500` exceeds BF16 on PIQA (`81.72%` vs. `81.66%`) and ties ModelOpt on GSM8K `flex` (`96.89%`, `1278/1319`).

### 2. Training Throughput, Memory Footprint & Kernel Efficiency (`seq=8192, gbs=16`)

| Metric | 4×RTX PRO 6000 (`96 GiB`)<br>ModelOpt `TP=4` LoRA-B | 4×RTX PRO 6000 (`96 GiB`)<br>**INC FSDP2 LoRA-B** | 4×H200 (`140 GiB`)<br>ModelOpt `TP=4` Full-FT | 4×H200 (`140 GiB`)<br>**INC FSDP2 Full-FT** |
|---|---:|---:|---:|---:|
| Parallelism & Teacher | `TP=4` + Dual-Model Teacher | `FSDP2` + `self`-Teacher | `TP=4` + Hybrid CPU/GPU Optim | `FSDP2` CPU-Offload + Sharded Teacher |
| Interconnect Tested | PCIe Gen5 (`SYS`) | PCIe Gen5 (`SYS`) | NVSwitch (`900 GB/s`) | PCIe (`NODE/SYS`) |
| Steady GPU `memory_allocated` | `28.49 GiB` | **`12.99 GiB` (`-54.4%`)** | `76.94 GiB` | **`12.59 GiB` (`-83.6%`)** |
| Peak GPU `max_memory_allocated` | `40.49 GiB` | **`26.95 GiB` (`-33.4%`)** | `83.56 GiB` | **`80.86 GiB` (`-2.70 GiB`)** |
| `nvidia-smi` Steady Process VRAM | `40,707 MiB` | **`34,954 MiB` (`-14.1%`)** | `~95,928 MiB` | **`92,040 MiB` (`-3.8 GiB`)** |
| Host RAM RSS per Rank | `< 15 GiB` | `< 15 GiB` | `~65 GiB` | `~123 GiB` (`100.2 GiB` FP32 tensors) |
| QDQ Kernel Launches / Step | `16,384` (unfused) | **`12,800` (fused 2D LoRA+QDQ)** | `16,384` (`fp4` + `fp8` CUDA) | **`6,400` (`0.75%` of GPU time)** |
| Step Wall Time (`131,072` tok/step) | `73.18 s/step` | **`42.05 s/step` (`1.74×` faster)**\* | `42.78 s/step` (NVSwitch) | `~55.5 s/step` (PCIe + CPU offload) |
| Effective Throughput | `1,791 tok/s` | **`3,117 tok/s`** (`3,651` w/ `causal-conv1d`) | `3,064 tok/s` | `2,360 tok/s` |

*\*With `causal-conv1d` installed alongside `flash-linear-attention`, INC 4×RTX PRO 6000 LoRA Path-B reaches `~35.9 s/step` (`2.04×` faster than ModelOpt).*

## Numerical Parity & Kernel Highlights

- **L1–L4 Numerical Parity vs. ModelOpt / Megatron**:
  - **L1 Operator QDQ**: **0-ULP bitwise identity** across `MXFP4`, `MXFP8`, `NVFP4`, and `FP8_E4M3` (both PyTorch ATen and fused Triton kernels).
  - **L2 Checkpoint / Scale Import**: **0.0 diff** FP32 `amax` preservation across Megatron $\leftrightarrow$ HuggingFace projection splits.
  - **L3 Single-Step & Multi-Step Training**: Steps 1–2 match the formal 8×H200 run (`...1108-0747`) to `< 1e-8` (`0.08816621`, `0.09347378`), and controlled single-step/2-step FSDP2 probes match loss, grad norms, and parameter updates bitwise (`0.0` diff).
  - **L4 Export & Serving**: Packed `compressed-tensors` `MXFP4` + `FP8` checkpoints decompress with **0-ULP exact match** against fake-quantized `Q_w(W)` tensors and load natively in **vLLM V1**.
- **Memory & Kernel Efficiency**:
  - **Fused Triton QDQ**: **8.95x–21.64x** faster than eager PyTorch QDQ on `Qwen3.8-27B` MLP shapes (`[5120, 17408]`, `[17408, 5120]`) with **0 B** temporary workspace, plus dedicated 2D tiled `_fused_lora_mxfp4_qdq_kernel` and `_fused_lora_fp8_static_qdq_kernel` avoiding full `[out, in]` $W + s \cdot BA$ materialization in LoRA Path-B.
  - **4-GPU Low-Memory Full QAD**: `80.86 GiB/GPU` PyTorch peak at `seq8192` via FSDP2 `cpu_offload: true` + layer-sharded GPU teacher (`12.59 GiB/GPU`), fitting comfortably on `4 × 96 GiB` or `4 × 140 GiB` GPUs.
  - **Zero-VRAM Self-Teacher LoRA QAD**: `26.95 GiB/GPU` PyTorch peak (`34.1 GiB` SMI) on 4 GPUs by reusing the student's frozen base weights for teacher inference.
