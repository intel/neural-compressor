# Copyright (c) 2025 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Multimodal VLM QAD (Mode A Frozen-ViT & Mode B Joint ViT FP8 + MoE + MTP)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from torch.utils.data import Dataset
from transformers import (
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeConfig,
    Qwen3_5MoeForConditionalGeneration,
)

from neural_compressor.torch.algorithms.fake_quant import QuantLoraLinear, TensorQuantizer
from neural_compressor.torch.algorithms.fake_quant.plugins.moe import QuantFusedMoEExperts
from neural_compressor.torch.algorithms.fake_quant.trainer import unwrap_model
from neural_compressor.torch.distillation import DistillationConfig
from neural_compressor.torch.export import export_hf_checkpoint
from neural_compressor.torch.qad import (
    MTPQADConfig,
    QADTrainingArguments,
    VLMQADCollator,
    VLMQADConfig,
    VLMQADTrainer,
    prepare_vlm_qad_model,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="VLM Qwen3.5 GatedDeltaNet requires CUDA")


def _build_tiny_dense_vlm() -> Qwen3_5ForConditionalGeneration:
    cfg = Qwen3_5Config(
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "tie_word_embeddings": False,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 104,  # intentionally NOT divisible by 32 (mirrors real 4304)
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
        },
        image_token_id=240,
        video_token_id=241,
        vision_start_token_id=242,
        vision_end_token_id=243,
        tie_word_embeddings=False,
    )
    torch.manual_seed(42)
    return Qwen3_5ForConditionalGeneration(cfg).to(dtype=torch.bfloat16)


def _build_tiny_moe_vlm() -> Qwen3_5MoeForConditionalGeneration:
    cfg = Qwen3_5MoeConfig(
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "tie_word_embeddings": False,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 104,  # NOT divisible by 32 -> tests FP8 ViT tolerance
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
        },
        image_token_id=240,
        video_token_id=241,
        vision_start_token_id=242,
        vision_end_token_id=243,
        tie_word_embeddings=False,
    )
    cfg.text_config._experts_implementation = "grouped_mm"
    torch.manual_seed(99)
    return Qwen3_5MoeForConditionalGeneration(cfg).to(dtype=torch.bfloat16)


class _SyntheticMultimodalDataset(Dataset):
    """Variable-resolution synthetic VLM dataset exercising VLMQADCollator & ViT+Merger+LLM."""

    def __init__(self, n: int = 8) -> None:
        self.samples = []
        g = torch.Generator().manual_seed(1234)
        patch_dim = 3 * 2 * 16 * 16  # in_channels * temporal_patch_size * patch_size^2 = 1536
        for i in range(n):
            # Alternate (1, 4, 4) -> 16 patches -> 4 merged tokens and (1, 4, 6) -> 24 patches -> 6 merged tokens
            h_grid, w_grid = (4, 4) if (i % 2 == 0) else (4, 6)
            num_patches = h_grid * w_grid
            num_img_tokens = num_patches // 4
            text_prefix = torch.randint(10, 200, (3,), generator=g, dtype=torch.long)
            text_suffix = torch.randint(10, 200, (10 + (i % 3),), generator=g, dtype=torch.long)
            img_span = torch.tensor([242] + [240] * num_img_tokens + [243], dtype=torch.long)
            input_ids = torch.cat([text_prefix, img_span, text_suffix], dim=0)
            mm_types = torch.zeros_like(input_ids, dtype=torch.long)
            mm_types[len(text_prefix) + 1 : len(text_prefix) + 1 + num_img_tokens] = 1
            pixel_values = torch.randn((num_patches, patch_dim), generator=g, dtype=torch.float32)
            image_grid_thw = torch.tensor([[1, h_grid, w_grid]], dtype=torch.long)
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": torch.ones_like(input_ids, dtype=torch.long),
                    "mm_token_type_ids": mm_types,
                    "pixel_values": pixel_values,
                    "image_grid_thw": image_grid_thw,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def test_vlm_mode_a_frozen_vit_dense_qad_and_export(tmp_path: Path) -> None:
    student = _build_tiny_dense_vlm()
    vlm_cfg = VLMQADConfig(mode="frozen_vit")

    vis_before = {k: v.detach().clone() for k, v in student.model.visual.state_dict().items()}

    student = prepare_vlm_qad_model(
        student,
        vlm_cfg,
        lora_config={"r": 4, "lora_alpha": 8, "bias": "none"},
        use_loftq=True,
        lwc=True,
        learnable_amax=True,
        fused_lora_qdq=True,
    )

    core_vis = student.base_model.model.model.visual
    assert not any(isinstance(m, TensorQuantizer) for m in core_vis.modules()), "Mode A must not quantize ViT!"
    assert all(not p.requires_grad for p in core_vis.parameters()), "Mode A must freeze all ViT parameters!"
    assert isinstance(
        student.base_model.model.model.language_model.layers[0].mlp.gate_proj, QuantLoraLinear
    ), "LLM MLP must use QuantLoraLinear!"

    args = QADTrainingArguments(
        output_dir=str(tmp_path / "run_mode_a"),
        max_steps=2,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        calib_batches=2,
    )
    distill_cfg = DistillationConfig(teacher="self", loss="lk_lambda", top_k=16)

    llm_lora_b = student.base_model.model.model.language_model.layers[0].mlp.gate_proj.lora_B["default"].weight
    lora_b_init = llm_lora_b.detach().cpu().clone()

    trainer = VLMQADTrainer(
        model=student,
        args=args,
        vlm_config=vlm_cfg,
        teacher_model="self",
        distill_config=distill_cfg,
        train_dataset=_SyntheticMultimodalDataset(n=6),
        data_collator=VLMQADCollator(pad_token_id=0),
    )
    # Verify placeholder vision tokens are zeroed out in loss_mask
    sample_batch = VLMQADCollator(pad_token_id=0)(
        [_SyntheticMultimodalDataset(n=2)[0], _SyntheticMultimodalDataset(n=2)[1]]
    )
    mask = trainer._build_vlm_loss_mask(
        unwrap_model(trainer.model), {k: v.to(trainer.args.device) for k, v in sample_batch.items()}
    )
    img_positions = sample_batch["input_ids"].to(mask.device) == 240
    assert (mask[img_positions] == 0).all(), "Vision placeholder tokens (<|image_pad|>) must have loss_mask == 0!"

    trainer.train()

    assert not torch.equal(lora_b_init, llm_lora_b.detach().cpu()), "LLM LoRA B must update during Mode A VLM QAD!"
    for k, v_after in student.base_model.model.model.visual.state_dict().items():
        assert torch.equal(vis_before[k], v_after.detach().cpu()), f"Frozen ViT parameter {k} mutated in Mode A!"

    export_dir = tmp_path / "export_mode_a"
    export_hf_checkpoint(
        unwrap_model(trainer.model),
        export_dir,
        export_format="compressed_tensors",
        quant_config=trainer.quant_config,
        keep_vision=True,
    )

    cfg_out = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    assert "vision_config" in cfg_out and "text_config" in cfg_out
    assert "quantization_config" in cfg_out
    assert "model.visual.blocks.0.attn.qkv" in cfg_out["quantization_config"]["ignore"]

    with safe_open(str(export_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert "model.visual.blocks.0.attn.qkv.weight" in keys
        assert f.get_tensor("model.visual.blocks.0.attn.qkv.weight").dtype == torch.bfloat16
        assert "model.language_model.layers.0.mlp.gate_proj.weight_packed" in keys
        assert "model.language_model.layers.1.self_attn.q_proj.input_scale" in keys


def test_vlm_mode_b_joint_vit_fp8_moe_qad_with_visual_alignment_and_mtp(tmp_path: Path) -> None:
    student = _build_tiny_moe_vlm()
    vlm_cfg = VLMQADConfig(
        mode="joint_vit_llm",
        keep_merger_bf16=True,
        train_merger=True,
        vision_align_weight=0.25,
        vision_align_loss_type="cosine_mse",
    )
    mtp_cfg = MTPQADConfig(
        enabled=True,
        mode="online",
        mtp_loss_weight=0.2,
        quantize_mtp_layers=True,
    )

    patch_w_before = student.model.visual.patch_embed.proj.weight.detach().clone()

    student = prepare_vlm_qad_model(
        student,
        vlm_cfg,
        lora_config={"r": 4, "lora_alpha": 8, "bias": "none"},
        mtp_config=mtp_cfg,
        lwc=True,
        learnable_amax=True,
        fused_lora_qdq=True,
    )

    core = student.base_model.model
    vis_qkv = core.model.visual.blocks[0].attn.qkv
    vis_fc2 = core.model.visual.blocks[0].mlp.linear_fc2  # in_features=104 (not divisible by 32)
    merger_fc1 = core.model.visual.merger.linear_fc1
    llm_experts = core.model.language_model.layers[0].mlp.experts
    mtp_experts = core.mtp.layers[0].mlp.experts

    assert isinstance(vis_qkv, QuantLoraLinear) and vis_qkv.weight_quantizer.format.name == "fp8_e4m3"
    assert isinstance(vis_fc2, QuantLoraLinear) and vis_fc2.weight_quantizer.format.name == "fp8_e4m3"
    assert not isinstance(merger_fc1, QuantLoraLinear) and hasattr(
        merger_fc1, "lora_A"
    ), "Mode B with keep_merger_bf16=True must keep merger unquantized in BF16 while attaching LoRA!"
    assert isinstance(llm_experts, QuantFusedMoEExperts) and llm_experts.has_lora
    assert isinstance(mtp_experts, QuantFusedMoEExperts) and mtp_experts.has_lora

    args = QADTrainingArguments(
        output_dir=str(tmp_path / "run_mode_b"),
        max_steps=2,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        calib_batches=2,
    )
    distill_cfg = DistillationConfig(teacher="self", loss="lk_lambda", top_k=16)

    trainer = VLMQADTrainer(
        model=student,
        args=args,
        vlm_config=vlm_cfg,
        teacher_model="self",
        distill_config=distill_cfg,
        mtp_config=mtp_cfg,
        train_dataset=_SyntheticMultimodalDataset(n=6),
        data_collator=VLMQADCollator(pad_token_id=0),
    )
    trainer.train()

    assert "vision_align_loss" in trainer._last_loss_parts
    assert "vision_cos_sim" in trainer._last_loss_parts
    assert trainer._last_loss_parts["vision_cos_sim"] > 0.5
    assert "mtp_loss" in trainer._last_loss_parts
    assert "mtp_accept_rate" in trainer._last_loss_parts

    # Verify gradients updated ViT FP8 LoRA, Merger BF16 LoRA, LLM 3D MoE LoRA, and MTP 3D MoE LoRA
    assert vis_qkv.lora_B["default"].weight.abs().sum().item() > 0.0
    assert merger_fc1.lora_B["default"].weight.abs().sum().item() > 0.0
    assert llm_experts.lora_gate_up_B.abs().sum().item() > 0.0
    assert mtp_experts.lora_gate_up_B.abs().sum().item() > 0.0
    assert torch.equal(patch_w_before, core.model.visual.patch_embed.proj.weight.detach().cpu())

    export_dir = tmp_path / "export_mode_b"
    export_hf_checkpoint(
        unwrap_model(trainer.model),
        export_dir,
        export_format="compressed_tensors",
        quant_config=trainer.quant_config,
        keep_vision=True,
    )

    cfg_out = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    q_cfg_out = cfg_out["quantization_config"]
    assert "model.visual.merger.linear_fc1" in q_cfg_out["ignore"]

    with safe_open(str(export_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        # Vision blocks exported as W8A8 float-quantized FP8
        assert "model.visual.blocks.0.attn.qkv.weight" in keys
        assert f.get_tensor("model.visual.blocks.0.attn.qkv.weight").dtype == torch.float8_e4m3fn
        assert "model.visual.blocks.0.attn.qkv.input_scale" in keys
        # Merger exported in BF16 with LoRA cleanly merged (no .base_layer leak!)
        assert "model.visual.merger.linear_fc1.weight" in keys
        assert f.get_tensor("model.visual.merger.linear_fc1.weight").dtype == torch.bfloat16
        assert not any(".base_layer." in k or ".lora_" in k for k in keys)
        # LLM & MTP 3D MoE experts exploded to per-expert MXFP4 packed weights
        assert "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed" in keys
        assert "mtp.layers.0.mlp.experts.0.gate_proj.weight_packed" in keys


def test_vlm_collator_unpadded_attention_mask_and_quant_config_propagation(tmp_path: Path) -> None:
    # 1) VLMQADCollator must pad missing attention_mask with 0 for shorter sequences
    collator = VLMQADCollator(pad_token_id=0)
    batch = collator(
        [
            {"input_ids": torch.tensor([11, 12, 13, 14, 15])},
            {"input_ids": torch.tensor([21, 22])},
        ]
    )
    assert torch.equal(batch["attention_mask"][0], torch.tensor([1, 1, 1, 1, 1]))
    assert torch.equal(batch["attention_mask"][1], torch.tensor([1, 1, 0, 0, 0]))
    assert torch.equal(batch["input_ids"][1], torch.tensor([21, 22, 0, 0, 0]))

    # 2) prepare_qad_model attaches quant_config on PEFT-wrapped model and VLMQADTrainer preserves it
    from neural_compressor.torch.algorithms.fake_quant import FakeQuantConfig
    from neural_compressor.torch.qad import prepare_qad_model

    student = _build_tiny_dense_vlm()
    custom_qcfg = FakeQuantConfig.vlm_mxfp4_fp8_hybrid(quantize_vision=False, lwc=True)
    wrapped = prepare_qad_model(
        student,
        custom_qcfg,
        lora_config={"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj"], "bias": "none"},
    )
    assert getattr(wrapped, "quant_config", None) is custom_qcfg
    args = QADTrainingArguments(
        output_dir=str(tmp_path / "vlm_qcfg_prop"),
        max_steps=1,
        per_device_train_batch_size=1,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = VLMQADTrainer(
        model=wrapped,
        args=args,
        vlm_config=VLMQADConfig(mode="joint_vit_llm"),  # Different mode, must NOT overwrite wrapped.quant_config
        teacher_model="self",
        distill_config=DistillationConfig(teacher="self"),
        train_dataset=_SyntheticMultimodalDataset(n=2),
        data_collator=collator,
    )
    assert trainer.quant_config is custom_qcfg

    # 3) train_vlm_qad.ProceduralVLMDataset must raise ValueError if max_text_tokens cuts into vision span
    import importlib.util
    import sys

    vlm_script = Path(__file__).resolve().parents[3] / "examples/pytorch/vlm/qad/train_vlm_qad.py"
    spec = importlib.util.spec_from_file_location("train_vlm_qad", vlm_script)
    assert spec is not None and spec.loader is not None
    vlm_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = vlm_mod
    try:
        spec.loader.exec_module(vlm_mod)
    finally:
        sys.modules.pop(spec.name, None)

    class _MockProc:
        image_token_id = 240
        vision_end_token_id = 241

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "mock"

        def __call__(self, text, images, return_tensors="pt"):
            # 2 prefix + 4 vision + 1 vision_end + 5 text = 12 tokens; vis_end = 7
            ids = torch.tensor([[10, 11, 240, 240, 240, 240, 241, 30, 31, 32, 33, 34]], dtype=torch.long)
            mm = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
            return {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": mm,
                "pixel_values": torch.randn(4, 16),
                "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
            }

    with pytest.raises(ValueError, match="visual placeholder span"):
        vlm_mod.ProceduralVLMDataset(_MockProc(), num_samples=1, image_size=64, max_text_tokens=6)
    ok_ds = vlm_mod.ProceduralVLMDataset(_MockProc(), num_samples=1, image_size=64, max_text_tokens=10)
    assert ok_ds[0]["input_ids"].shape[0] == 10
