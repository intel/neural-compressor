# PyTorch Quantization-Aware Training (QAT) and Distillation (QAD)

This document specifies the **Quantization-Aware Training (QAT)**, **Knowledge Distillation (KD)**, and **Quantization-Aware Distillation (QAD)** stack in Intel Neural Compressor (INC) for `MXFP4`, `NVFP4`, `MXFP8`, and `FP8_E4M3` training and `compressed-tensors` deployment across Dense and Mixture-of-Experts (MoE) LLMs, Native Multi-Token Prediction (`mtp.*`) draft heads, Vision-Language Models (VLMs), and Diffusion Transformers (DiTs).

---

## Contents

1. [Overview](#overview)
2. [Quantization Formats, Presets, and Execution Kernels](#quantization-formats-presets-and-execution-kernels)
3. [Quick Start](#quick-start)
4. [Architecture and Optimization Algorithms](#architecture-and-optimization-algorithms)
5. [Native MTP, Multimodal VLM, and Diffusion DiT QAD](#native-mtp-multimodal-vlm-and-diffusion-dit-qad)
6. [Distributed FSDP2 Configurations and Benchmarks](#distributed-fsdp2-configurations-and-benchmarks)
7. [Operational Guidelines and Legacy API Migration](#operational-guidelines-and-legacy-api-migration)
8. [References](#references)

---

## Overview

QAT inserts Straight-Through Estimator (STE) fake-quantization operators (`TensorQuantizer`) on linear and expert GEMM inputs and weights: the forward pass evaluates target quantize-dequantize (`x_qdq = QDQ(x)`), while the backward pass propagates floating-point gradients (`dL/dx = dL/dx_qdq` within clipping bounds) to model parameters and optional learnable scale/clipping parameters. QAD replaces or combines ground-truth cross-entropy with token-level logit KL divergence or feature-level alignment against a full-precision teacher, mitigating accuracy degradation under 4-bit weight-and-activation quantization (`W4A4`).

The PyTorch implementation is organized into four packages built on Hugging Face `transformers`, `peft`, PyTorch FSDP2 (`DTensor`), and `compressed-tensors` export:

| Package | Public Entrypoints | Responsibility |
|---|---|---|
| `neural_compressor.torch.quantization` | `FakeQuantConfig`, `QuantSchemeRule`, `QuantizerConfig`, `prepare_qat`, `QATTrainer`, `QuantizationTrainingArguments`, `calibrate_static_amax`, `QuantLinear`, `QuantLoraLinear`, `QuantFusedMoEExperts` | Regex/type quantization planning, Triton/ATen QDQ ops, distributed static `amax` calibration, PEFT LoRA and 3D MoE module wrappers, supervised QAT |
| `neural_compressor.torch.distillation` | `DistillationConfig`, `DistillationTrainingArguments`, `KDTrainer`, `TopKLogitsKLLoss`, `LogitsKLLoss`, `lk_lambda_topk_loss` | Token-chunked Top-`k` / full-vocab KL, Leviathan-Kalman acceptance loss, FSDP2 teacher sharding (`shard`), LoRA self-distillation (`self`), offline Top-`k` shards |
| `neural_compressor.torch.qad` | `QADTrainer`, `QADTrainingArguments`, `prepare_qad_model`, `MTPQADConfig`, `VLMQADConfig`, `VLMQADTrainer`, `DiffusionQADConfig`, `DiffusionQADTrainer` | Cooperative `KDTrainer + QATTrainer` inheritance for LLMs, Native MTP (`online` and `offline_boost`), VLMs, and Diffusion DiTs |
| `neural_compressor.torch.export` | `export_hf_checkpoint`, `pack_model_to_compressed_tensors` | Shard-streaming weight folding and bit-packing into `compressed-tensors` (`MXFP4`, `MXFP8`, `NVFP4`, `FP8_E4M3`) or `bf16` checkpoints for vLLM |

---

## Quantization Formats, Presets, and Execution Kernels

### Registered Data Formats

`FakeQuantConfig` dispatches per-module weight, input-activation, and output-activation quantizers across five registered format specifications (`neural_compressor/torch/algorithms/fake_quant/formats.py`):

| Format Key | Element Type (Max) | Block Size | Scale Representation | Scaling Mode |
|---|---|---:|---|---|
| `mxfp4` | 4-bit `E2M1` (`6.0`) | 32 | `E8M0` shared exponent: `2^ceil(log2(block_amax / 6.0))` | Dynamic |
| `mxfp8` | 8-bit `E4M3` (`448.0`) | 32 | `E8M0` shared exponent: `2^ceil(log2(block_amax / 448.0))` | Dynamic |
| `nvfp4` | 4-bit `E2M1` (`6.0`) | 16 | Two-level: FP8 `E4M3` block scale + FP32 `global_scale = tensor_amax / (6.0 * 448.0)` | Dynamic |
| `fp8_e4m3` | 8-bit `E4M3` (`448.0`) | Per-tensor | FP32 `amax / 448.0` | Static (`dynamic=False`) or Dynamic (`dynamic=True`) |
| `bf16` | 16-bit `BF16` | — | Identity passthrough | Explicit layer exemption |

Unless overridden, `DEFAULT_IGNORE` excludes `lm_head`, token embeddings (`re:.*embed.*`), and MoE router gates (`re:.*mlp\.(gate|shared_expert_gate)$`).

### `FakeQuantConfig` Presets

Presets can be instantiated in Python or selected in YAML recipes via `quant: {preset: <name>}`:

| Python Constant / Factory | YAML `preset` | Scheme Specification |
|---|---|---|
| `MXFP4_DEFAULT_CFG` / `FakeQuantConfig.mxfp4()` | `mxfp4` | Dynamic W4A4 `mxfp4` on all non-ignored linear and 3D MoE expert layers |
| `MXFP8_DEFAULT_CFG` / `FakeQuantConfig.mxfp8()` | `mxfp8` | Dynamic W8A8 `mxfp8` on all non-ignored linear and 3D MoE expert layers |
| `NVFP4_DEFAULT_CFG` / `FakeQuantConfig.nvfp4()` | `nvfp4` | Dynamic W4A4 `nvfp4` on all non-ignored linear and 3D MoE expert layers |
| `FP8_DEFAULT_CFG` / `FakeQuantConfig.fp8_static()` | `fp8_static` | Static W8A8 `fp8_e4m3` (`dynamic=False`) on all non-ignored linear layers |
| `MXFP4_FP8_HYBRID_CFG` / `FakeQuantConfig.mxfp4_fp8_hybrid()` | `mxfp4_fp8_hybrid` | Dynamic `mxfp4` on MLP and 3D MoE experts; static `fp8_e4m3` on Attention and `GatedDeltaNet` projections |
| `NVFP4_FP8_HYBRID_CFG` / `FakeQuantConfig.nvfp4_fp8_hybrid()` | `nvfp4_fp8_hybrid` | Dynamic `nvfp4` on MLP and 3D MoE experts; static `fp8_e4m3` on Attention and `GatedDeltaNet` projections |
| `FakeQuantConfig.vlm_mxfp4_fp8_hybrid(...)` | `vlm_mxfp4_fp8_hybrid` | LLM `mxfp4_fp8_hybrid` + frozen BF16 ViT (`frozen_vit`) or static `fp8_e4m3` ViT blocks with BF16 merger (`joint_vit_llm`) |
| `FakeQuantConfig.diffusion_mxfp4_fp8_hybrid(...)` | `diffusion_mxfp4_fp8_hybrid` | DiT `mxfp4` FFN + static `fp8_e4m3` self/cross-attention; BF16 patch/time/text embedders and `proj_out` |

### Triton QDQ Kernels and Fused-Projection `amax` Synchronization

- **Single-Pass Triton QDQ (`backend="auto"`)**: On CUDA devices, `TensorQuantizer` dispatches single-pass Triton kernels for `mxfp4`, `mxfp8`, `nvfp4`, and `fp8_e4m3` with 0-ULP parity against the FP32 reference (`div.rn.f32` reciprocal semantics) and zero temporary global-memory allocation (`8.9x–21.6x` speedup over eager ATen QDQ on 27B MLP shapes). CPU execution and non-aligned shapes fall back to chunked PyTorch ATen ops.
- **vLLM Fused-Projection `amax` Sync (`sync_fused_amax=True`)**: Serving runtimes such as vLLM fuse sibling projections (`q_proj/k_proj/v_proj` into `QKVParallelLinear`; `in_proj_qkv/in_proj_z`, `gate_proj/up_proj`, or `w1/w3` into `MergedColumnParallelLinear`) under a single shared per-tensor scale. After `dist.all_reduce(..., ReduceOp.MAX)` calibration, `calibrate_static_amax` and `QATTrainer` / `QADTrainer` assign the groupwise maximum `amax` across each sibling set (`sync_fused_amax=True` by default) so training QDQ scales match fused inference kernels.

---

## Quick Start

### Supervised QAT

Use `prepare_qat` and `QATTrainer` for cross-entropy fine-tuning with automatic distributed static `amax` calibration (`calib_batches`):

```python
from neural_compressor.torch.quantization import (
    FakeQuantConfig,
    QATTrainer,
    QuantizationTrainingArguments,
    QuantSchemeRule,
    prepare_qat,
)

quant_cfg = FakeQuantConfig(
    backend="auto",
    config_groups=[
        QuantSchemeRule(
            targets=[r"re:.*\.mlp\.(gate_proj|up_proj|down_proj)$"],
            weights="mxfp4",
            input_activations="mxfp4",
        ),
        QuantSchemeRule(
            targets=[r"re:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"],
            weights={"format": "fp8_e4m3", "dynamic": False},
            input_activations={"format": "fp8_e4m3", "dynamic": False},
        ),
    ],
)

model = prepare_qat(model, quant_cfg)
trainer = QATTrainer(
    model=model,
    args=QuantizationTrainingArguments(
        output_dir="runs/qat",
        calib_batches=32,
        sync_fused_amax=True,
        bf16=True,
    ),
    train_dataset=train_dataset,
)
trainer.train()
```

Checkpoints saved by `QATTrainer` or `QADTrainer` emit `quantizer_state.json` (storing exact IEEE-754 hex strings `amax_hex` and `lwc_alpha_hex`) and `quant_config.json` alongside model weights or PEFT adapters.

### Knowledge Distillation

`KDTrainer` can run without quantization. It evaluates `lm_head` and FP32 KL divergence (`kd_loss_type="topk_kl"` or `"kl"`) or Leviathan-Kalman loss (`"lk_lambda"`) in sequence chunks of `logits_chunk_size` tokens so full `[batch, seq, vocab]` logit tensors are never allocated at once. Supported teacher modes:

- `teacher_placement="shard"`: wraps an external frozen teacher with layer-wise FSDP2 sharding across ranks (including untied embeddings);
- `teacher_model="self"` (`teacher_placement="self"`): disables student quantizers and LoRA adapters during the `torch.no_grad()` teacher pass, adding 0 B of extra teacher VRAM;
- Offline precomputed Top-`k` teacher shards via `PrecomputedTopKDataset` and `PrecomputedTopKCollator`.

### Quantization-Aware Distillation

`prepare_qad_model` and `QADTrainer` compose fake quantization, optional PEFT LoRA (`QuantLoraLinear` + 3D MoE `QuantFusedMoEExperts`), and chunked distillation:

```python
from neural_compressor.torch.qad import QADTrainer, QADTrainingArguments, prepare_qad_model
from neural_compressor.torch.quantization import FakeQuantConfig

quant_cfg = FakeQuantConfig.mxfp4_fp8_hybrid()

student = prepare_qad_model(
    student,
    quant_cfg,
    lora_config={
        "r": 32,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
    lora_merge_before_quant=True,  # Path B: y = Q_w(W_base + s * B @ A) @ Q_a(x)
)

trainer = QADTrainer(
    model=student,
    teacher_model="self",
    args=QADTrainingArguments(
        output_dir="runs/qad_lora",
        calib_batches=32,
        kd_loss_type="topk_kl",
        kd_top_k=4096,
        kd_loss_weight=1.0,
        ce_loss_weight=0.0,
        logits_chunk_size=1024,
        bf16=True,
    ),
    train_dataset=train_dataset,
)
trainer.train()
```

### Checkpoint Export and vLLM Evaluation

`export_hf_checkpoint` streams safetensors shards in bounded host memory (~1 shard resident), folds optional 2D PEFT LoRA and 3D MoE expert LoRA deltas into base weights, packs `MXFP4` (`uint8` FP4 nibbles + `E8M0` scales), `MXFP8`, `NVFP4`, or `FP8_E4M3` tensors, writes a `compressed-tensors` `quantization_config` block to `config.json`, and copies non-text VLM vision weights when `keep_vision=True`:

```python
from neural_compressor.torch.export import export_hf_checkpoint

export_hf_checkpoint(
    "runs/qad_lora/checkpoint-1000",
    "runs/export-mxfp4-fp8",
    export_format="compressed_tensors",
    base_model_path="/path/to/Qwen3.8-27B",
    keep_vision=True,
)
```

Evaluate the exported directory with vLLM and `lm_eval`:

```bash
lm_eval \
  --model vllm \
  --model_args pretrained=runs/export-mxfp4-fp8,tensor_parallel_size=1,dtype=bfloat16,max_model_len=8192,gpu_memory_utilization=0.85 \
  --tasks piqa,hellaswag,mmlu \
  --batch_size 256
```

---

## Architecture and Optimization Algorithms

### Module Conversion and Quantizer Mechanics

- `prepare_qat(model, quant_config)` compiles a regex/module-type plan (`neural_compressor/torch/algorithms/fake_quant/conversion.py`) and replaces matched `nn.Linear` and fused 3D MoE expert modules in place while sharing existing parameter objects for FSDP2 `DTensor` sharding.
- `QuantLinear` subclasses `nn.Linear` and attaches `weight_quantizer`, `input_quantizer`, and `output_quantizer` (`TensorQuantizer`) slots configured by `ModuleQuantConfig`.
- `TensorQuantizer` executes dynamic block-scaled (`mxfp4`, `mxfp8`, `nvfp4`) or static/dynamic per-tensor (`fp8_e4m3`) QDQ in forward and propagates STE gradients (plus analytic scale/clipping gradients when enabled) in backward.

### LoRA Quantization Order: Path B vs. Path A

When `lora_config` is supplied, `prepare_qad_model` converts PEFT linear layers to `QuantLoraLinear`, supporting two execution orders controlled by `lora_merge_before_quant`:

| Property | Path B (`lora_merge_before_quant=True`, Default) | Path A (`lora_merge_before_quant=False`) |
|---|---|---|
| Forward Equation | `y = Q_o(Q_w(W_base + (s * B) @ A) @ Q_a(x) + b)` | `y = Q_o(Q_w(W_base) @ Q_a(x) + b) + s * B(A(dropout(x)))` |
| `Q_w` Input Tensor | Merged effective weight `W_base + (s * B) @ A` | Frozen `W_base` (low-rank branch remains BF16) |
| CUDA Execution Path | 2D tiled `FusedLoraQDQFunction` (`_fused_lora_mxfp4_qdq_kernel` / `_fused_lora_fp8_static_qdq_kernel`) | Triton QDQ on `W_base` + separate low-rank GEMMs |
| `lora_dropout` Constraint | Must be `0.0` (merge occurs in weight space) | Supports `>= 0.0` and multi-adapter batches |
| Deployment Target | Single merged quantized checkpoint (`export_hf_checkpoint`) | Shared quantized base model + unquantized BF16 LoRA adapters (e.g., vLLM `--enable-lora`) |

- **Export Consistency (Path B)**: Folding `s * B @ A` into `W_base` only after training shifts 32-element `MXFP4` `E8M0` shared exponents. Path B quantizes `W_base + (s * B) @ A` during every forward pass so packed `compressed-tensors` weights match training QDQ with 0-ULP discrepancy.
- **2D Tiled LoRA+QDQ Kernel Fusion**: When `fused_lora_qdq=True`, `format in ("mxfp4", "mxfp8", "fp8_e4m3")`, and `lwc`, `learnable_amax`, and `hadamard_block_size` are disabled, `FusedLoraQDQFunction` accumulates `(s * B) @ A` per `[BLOCK_M, BLOCK_K]` tile in SRAM registers before QDQ. This avoids allocating a full `[out_features, in_features]` merged weight tensor and saves only `(lora_A, lora_B)` for backward. Other format/modifier combinations materialize `W_base + (s * B) @ A` explicitly and pass it through `TensorQuantizer`.

### Scale, Clipping, Initialization, and Rotation Algorithms

| Mechanism | Configuration | Numerical and Export Semantics |
|---|---|---|
| LoftQ SVD Initialization | `use_loftq=True`, `loftq_mode="auto"` | Initializes 2D linear and batched 3D MoE LoRA adapters from the rank-`r` SVD of `W_base - QDQ(W_base)`. When `self_teacher=True` or Path B is enabled, `"auto"` / `"self_teacher_safe"` resolves to `"subspace"` so `W_base` is not mutated in place (preserving unquantized base weights for `teacher_model="self"`); `"residual"` overwrites `W_base` and applies only with an external teacher. |
| Learnable Weight Clipping (LWC) | `lwc=True`, `lwc_init=4.0` | Registers a scalar FP32 parameter `lwc_alpha` (`shape=[1]`) per dynamic weight quantizer. Clips each block (or tensor) to `[-sigmoid(lwc_alpha) * amax, +sigmoid(lwc_alpha) * amax]` before scale computation; persisted in `quantizer_state.json` and applied via `preprocess_weight_for_export` prior to `compressed-tensors` bit-packing. |
| Learnable Static `amax` (LSQ+) | `learnable_amax=True` | Promotes calibrated static per-tensor `fp8_e4m3` (`dynamic=False`) `amax` buffers to trainable FP32 `nn.Parameter([1])` tensors updated via analytic STE scale gradients (`ste_learnable_amax_fake_quant`). |
| Block Hadamard Rotation (RHT) | `hadamard_block_size=32` | Applies matched power-of-two randomized Hadamard transforms `x' = x R`, `W' = W R` (`(x R)(W R)^T = x W^T`) prior to block quantization to disperse channel outliers. Because `compressed-tensors` does not encode runtime activation Hadamard ops, `hadamard_block_size > 1` supports `export_format="bf16"` (QDQ evaluation) only and raises `NotImplementedError` on `export_format="compressed_tensors"`. |

```python
from neural_compressor.torch.qad import prepare_qad_model
from neural_compressor.torch.quantization import FakeQuantConfig

# Compatible with export_format="compressed_tensors" (set hadamard_block_size=32 only for bf16 QDQ workflows)
quant_cfg = FakeQuantConfig.mxfp4_fp8_hybrid(
    lwc=True,
    learnable_amax=True,
)
student = prepare_qad_model(
    student,
    quant_cfg,
    lora_config={"r": 32, "lora_alpha": 32, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    use_loftq=True,
)
```

### 3D Fused Mixture-of-Experts (`QuantFusedMoEExperts`)

MoE models in `transformers >= 5.0` (including `Qwen3-30B-A3B` and `Qwen3.5/3.6-35B-A3B` with up to 256 routed experts) represent expert weights as fused 3D `nn.Parameter` tensors (`gate_up_proj [E, 2*I, H]`, `down_proj [E, H, I]`, or transposed layouts) rather than `nn.ModuleList` linear layers.

- **Grouped GEMM Dispatch**: `prepare_qat` swaps fused expert modules with `QuantFusedMoEExperts`, fake-quantizing active experts and executing token-grouped GEMMs via `F.grouped_mm` without per-expert Python loops or host-device synchronization.
- **3D Expert LoRA (`lora_moe_experts=True`)**: `prepare_qad_model` attaches grouped 3D adapters (`lora_gate_up_A/B`, `lora_down_A/B`) supporting Path B and Path A, batched 3D LoftQ initialization, FSDP2 state gathering (`moe_expert_lora.safetensors`), and streaming per-expert unpacking into `compressed-tensors` keys (`experts.{e}.{gate,up,down}_proj`) during `export_hf_checkpoint`.

---

## Native MTP, Multimodal VLM, and Diffusion DiT QAD

### Native Multi-Token Prediction (`mtp.*`) QAD

Speculative decoding runtimes (such as vLLM EAGLE / Native MTP) execute native `mtp.*` draft heads (`Qwen3.5` / `Qwen3.6` / `Qwen3.8` Dense and MoE). Quantizing the language trunk shifts hidden-state distributions entering `mtp.fc`, reducing draft token acceptance rates unless `mtp.*` adapts to quantized trunk representations.

`MTPQADConfig` (`neural_compressor.torch.qad`) provides two training modes:

1. **Online Co-Distillation (`mode="online"`)**: Jointly optimizes the quantized LLM trunk and `mtp.*` head (`mtp.layers.*` quantized; `mtp.fc` kept in BF16) using hidden states captured from the primary forward pass.
2. **Offline Multi-Step TTT Boost (`mode="offline_boost"`)**: Freezes the quantized LLM trunk and trains `mtp.*` over `mtp_ttt_steps >= 2` autoregressive draft steps with Leviathan-Kalman acceptance loss (`mtp_loss_type="lk_lambda"`), directly minimizing `1 - sum_v min(p_teacher(v), p_student(v))` blended with Top-`k` KL (`mtp_lk_lambda`).

```python
from neural_compressor.torch.qad import MTPQADConfig, QADTrainer, QADTrainingArguments, prepare_qad_model
from neural_compressor.torch.quantization import FakeQuantConfig

mtp_cfg = MTPQADConfig(
    enabled=True,
    mode="offline_boost",  # or "online" for joint trunk + MTP co-distillation
    mtp_loss_type="lk_lambda",
    mtp_lk_lambda=0.5,
    mtp_ttt_steps=3,
    mtp_decay_factor=0.8,
    quantize_mtp_layers=True,
)
quant_cfg = FakeQuantConfig.mxfp4_fp8_hybrid(quantize_mtp=True)

student = prepare_qad_model(
    student,
    quant_cfg,
    mtp_config=mtp_cfg,
    checkpoint_path="/path/to/Qwen3.8-27B",  # Streams mtp.* weights from local directory or HF Hub repo ID
)

trainer = QADTrainer(
    model=student,
    teacher_model=teacher,
    mtp_config=mtp_cfg,
    args=QADTrainingArguments(output_dir="runs/mtp_boost", bf16=True),
    train_dataset=train_dataset,
)
trainer.train()
```

### Multimodal VLM QAD (`VLMQADTrainer`)

`VLMQADConfig`, `prepare_vlm_qad_model`, `VLMQADCollator`, and `VLMQADTrainer` support Dense and 3D MoE VLMs, masking visual placeholder token positions out of text logit KL:

- **Mode A (`mode="frozen_vit"`)**: Freezes `visual.*` and `visual.merger` in BF16 while applying `MXFP4 + FP8` QAD to the language model.
- **Mode B (`mode="joint_vit_llm"`)**: Quantizes `visual.blocks.*` to static `fp8_e4m3` (retaining `patch_embed`, `pos_embed`, and `visual.merger` in BF16) and adds a LayerNorm-normalized cosine + MSE alignment loss (`vision_align_loss_type="cosine_mse"`) on post-merger visual tokens.

```python
from neural_compressor.torch.qad import (
    QADTrainingArguments,
    VLMQADCollator,
    VLMQADConfig,
    VLMQADTrainer,
    prepare_vlm_qad_model,
)

vlm_cfg = VLMQADConfig(
    mode="joint_vit_llm",
    keep_merger_bf16=True,
    train_merger=True,
    vision_align_weight=0.2,
    vision_align_loss_type="cosine_mse",
)

student = prepare_vlm_qad_model(
    student,
    vlm_config=vlm_cfg,
    lora_config={"r": 16, "lora_alpha": 32},
    lwc=True,
    learnable_amax=True,
)

trainer = VLMQADTrainer(
    model=student,
    vlm_config=vlm_cfg,
    teacher_model="self",
    args=QADTrainingArguments(output_dir="runs/vlm_mode_b", calib_batches=16, bf16=True),
    train_dataset=vlm_dataset,
    data_collator=VLMQADCollator(processor=processor),
)
trainer.train()
```

See [`examples/pytorch/vlm/qad`](/examples/pytorch/vlm/qad) for the 4-GPU FSDP2 entrypoint.

### Diffusion Transformer QAD (`DiffusionQADTrainer`)

`DiffusionQADConfig`, `prepare_diffusion_qad_model`, and `DiffusionQADTrainer` support video and image Diffusion / Flow-Matching Transformers (such as `Wan2.1` / `Wan2.2-TI2V-5B-Diffusers`, Flux, and SD3), distilling continuous velocity or noise predictions (`mse`, `huber`, or `cosine_mse`) and optional intermediate block activations under `logit_normal` (with `flow_shift`) or `uniform` timestep sampling:

```python
from neural_compressor.torch.qad import (
    DiffusionQADTrainer,
    DiffusionQADTrainingArguments,
    prepare_diffusion_qad_model,
)
from neural_compressor.torch.quantization import FakeQuantConfig

quant_cfg = FakeQuantConfig.diffusion_mxfp4_fp8_hybrid()
dit_student = prepare_diffusion_qad_model(
    dit_student,
    quant_cfg,
    lora_config={"r": 32, "lora_alpha": 32, "target_modules": ["to_q", "to_k", "to_v", "to_out.0"]},
    lora_merge_before_quant=True,
)

trainer = DiffusionQADTrainer(
    model=dit_student,
    teacher_model="self",
    args=DiffusionQADTrainingArguments(
        output_dir="runs/wan22_qad",
        calib_batches=32,
        prediction_type="flow_matching",
        diffusion_loss_type="mse",
        flow_shift=5.0,
        bf16=True,
    ),
    train_dataset=latent_dataset,
)
trainer.train()
```

See [`examples/pytorch/diffusion/qad`](/examples/pytorch/diffusion/qad) for the `Wan2.2-TI2V-5B` configuration and training script.

---

## Distributed FSDP2 Configurations and Benchmarks

YAML configurations, Megatron `.bin/.idx` tokenization (`prepare_data.py`), single-rank static FP8 calibration (`calibrate_amax.py`), and `accelerate` / `torchrun` launch scripts for Dense (`Qwen3.8-27B`) and 3D MoE (`Qwen3-30B-A3B`, `Qwen3.5/3.6-35B-A3B`) models are located in [`examples/pytorch/llm/qwen/qad`](/examples/pytorch/llm/qwen/qad):

| Training Configuration (`Qwen3.8-27B`, `seq=8192, gbs=16`) | Hardware | Sharding and Teacher Placement | PyTorch Peak VRAM / Rank |
|---|---|---|---:|
| Mode A: Path-B LoRA QAD (`r=32`, `0.59%` trainable params) | 4 × 96 GiB / H200 | FSDP2 + `self` teacher (`0 B` extra teacher VRAM) | 26.95 GiB |
| Mode B: Full-Parameter QAD (`100%` text tower) | 4 × 96 GiB / H200 | FSDP2 `cpu_offload: true` + `shard` teacher | 80.86 GiB |
| Mode C: Full-Parameter QAD (`100%` text tower) | 8 × H200 (140 GiB) | FSDP2 on-GPU + `shard` teacher | ~64 GiB |

### Hardware `MXFP4 + FP8` Benchmark (`Qwen3.8-27B`, NVIDIA Blackwell `SM120`, vLLM)

All quantized checkpoints below are packed to `compressed-tensors` (`MXFP4` dynamic W4A4 on 192 MLP projections + static `FP8_E4M3` W8A8 on 208 Attention/`GatedDeltaNet` projections) and evaluated with vLLM hardware FP4/FP8 Tensor Core kernels (`FlashInferMxFp4LinearKernel` + `FlashInferFP8ScaledMMLinearKernel`):

| Checkpoint / Method | Eval `TP` | PIQA (0-shot) | HellaSwag (`acc_norm`) | MMLU (5-shot) | GSM8K (5-shot, `flex`) | 4-Task Mean |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B BF16 Baseline | `TP=4` | 81.66% | 82.80% | 83.42% | 97.73% | 86.40% |
| MXFP4 PTQ (ModelOpt) | `TP=4` | 79.33% | 81.69% | 71.87% | 97.42% | 82.58% |
| MXFP4 PTQ (AutoRound) | `TP=4` | 80.58% | 81.40% | 75.02% | 97.12% | 83.53% |
| INC FSDP2 LoRA Path-B QAD (`step-1000`, `self` teacher) | `TP=4` | 81.01% | 81.91% | 80.39% | 96.13% | 84.86% |
| INC FSDP2 Full-Parameter QAD (`step-1500`, CPU-offload) | `TP=1` | 81.34% | 82.33% | 82.92% | 96.36% | 85.74% |
| INC FSDP2 Full-Parameter QAD (`step-2500`, CPU-offload) | `TP=1` | 81.72% | 82.01% | 82.45% | 96.89% | 85.77% |

On 5-shot MMLU, Path-B LoRA QAD (`step-1000`) improves over ModelOpt PTQ by `+8.52` points (`80.39%` vs. `71.87%`) and AutoRound PTQ by `+5.37` points (`75.02%`); Full-Parameter QAD (`step-1500`) reaches `82.92%` (`-0.50` points vs. BF16 `83.42%`).

---

## Operational Guidelines and Legacy API Migration

### Training and Evaluation Guidelines

1. **Optimizer and Distillation Hyperparameters**:
   - Path-B LoRA QAD (`r=32` or `r=64`): cosine schedule with peak LR `1e-4`–`2e-4`, `warmup_steps=50`, `weight_decay=0.1`.
   - Full-Parameter QAD: peak LR `2e-6`–`1e-5` to bound weight updates under 4-bit STE gradient noise.
   - Distillation objective: forward Top-`k` KL (`kd_loss_type="topk_kl"`, `kd_top_k=4096`, `ce_loss_weight=0.0`) avoids tail-logit noise and ground-truth distribution mismatch on instruction/chat mixtures.
2. **FSDP2 CPU-Offload Checkpointing and OpenMP Threading**:
   - Under 4-GPU FSDP2 `cpu_offload: true`, set `save_only_model: true` and `fsdp_config.state_dict_type: FULL_STATE_DICT` to write a consolidated BF16 `model.safetensors` (~51 GiB for 27B) rather than ~400 GiB of sharded FP32 optimizer states.
   - `torchrun` defaults `OMP_NUM_THREADS=1`; set `OMP_NUM_THREADS` to `physical_cores_per_socket // nproc_per_node` (e.g., `12`) so host-side `clip_grad_norm_` and CPU `AdamW.step()` parallelize across CPU cores.
3. **Hybrid Linear-Attention Kernels (`Qwen3.5` / `Qwen3.8`)**:
   - Install `flash-linear-attention` and `causal-conv1d` so `GatedDeltaNet` layers dispatch fused Triton recurrence and depthwise convolution kernels instead of PyTorch fallback loops (~2x step throughput).
4. **Hardware W4A4 vs. W4A16 Inference Parity**:
   - Evaluate `MXFP4 + FP8` checkpoints on architectures with native FP4 Tensor Cores (e.g., NVIDIA Blackwell `SM100` / `SM120` in vLLM) to exercise true W4A4 dynamic activation + weight quantization. On Hopper (`SM90`), vLLM dispatches Marlin W4A16 weight-only dequantization, leaving activations in BF16. Keep `tensor_parallel_size` fixed across compared runs, as TP column/row partitioning changes block-32 activation reduction boundaries.

### Legacy `mapping` API Migration

Earlier INC versions configured QAT via `prepare_qat(model, {torch.nn.Linear: "MXFP4"})` (as in [`examples/pytorch/llm/others/qat`](/examples/pytorch/llm/others/qat)) and `neural_compressor.torch.algorithms.qat` (now removed). Passing a `mapping` dict to `prepare_qat` emits a `DeprecationWarning` and translates to `FakeQuantConfig`; pass `FakeQuantConfig` directly in new code:

```python
from neural_compressor.torch.quantization import FakeQuantConfig, prepare_qat

# Replaces deprecated: prepare_qat(model, {torch.nn.Linear: "MXFP4"})
model = prepare_qat(model, FakeQuantConfig.mxfp4())
```

---

## References

- Intel Neural Compressor: [intel/neural-compressor](https://github.com/intel/neural-compressor)
- Dense/MoE LLM and Native MTP QAD (`Qwen3` / `Qwen3.5` / `Qwen3.6` / `Qwen3.8`): [`examples/pytorch/llm/qwen/qad`](/examples/pytorch/llm/qwen/qad)
- Multimodal VLM QAD (`frozen_vit` and `joint_vit_llm`): [`examples/pytorch/vlm/qad`](/examples/pytorch/vlm/qad)
- Diffusion Transformer QAD (`Wan2.2-TI2V-5B`): [`examples/pytorch/diffusion/qad`](/examples/pytorch/diffusion/qad)
- Legacy Llama QAT Example: [`examples/pytorch/llm/others/qat`](/examples/pytorch/llm/others/qat)
- AutoRound: [intel/auto-round](https://github.com/intel/auto-round)
