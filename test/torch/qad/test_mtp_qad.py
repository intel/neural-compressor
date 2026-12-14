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
"""Unit tests for Phase-2 Native Multi-Token Prediction (MTP) QAD (Dense + 3D MoE + Export)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

from neural_compressor.torch.algorithms.fake_quant import (
    FakeQuantConfig,
    QuantizerConfig,
    QuantLinear,
    QuantSchemeRule,
    TensorQuantizer,
    unwrap_model,
)
from neural_compressor.torch.export import export_hf_checkpoint
from neural_compressor.torch.qad import (
    DistillationConfig,
    MTPQADConfig,
    QADTrainer,
    QADTrainingArguments,
    Qwen35NativeMTPModule,
    attach_native_mtp,
    prepare_qad_model,
)


class _TinySeqDataset(Dataset):
    def __init__(self, n: int = 8, seq_len: int = 16, vocab_size: int = 96):
        g = torch.Generator().manual_seed(2026)
        self.ids = torch.randint(4, vocab_size, (n, seq_len), generator=g)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = self.ids[idx]
        return {"input_ids": x, "attention_mask": torch.ones_like(x), "labels": x.clone()}


def _build_mxfp4_fp8_recipe(*, lwc: bool = False, learnable_amax: bool = False) -> FakeQuantConfig:
    return FakeQuantConfig(
        config_groups=[
            QuantSchemeRule(
                targets=["Linear"],
                weights=QuantizerConfig(format="mxfp4", dynamic=True, lwc=lwc),
                input_activations=QuantizerConfig(format="mxfp8", dynamic=True),
            ),
            QuantSchemeRule(
                targets=[r"re:.*(self_attn|linear_attn)\..*"],
                weights=QuantizerConfig(format="fp8_e4m3", dynamic=False, lwc=lwc),
                input_activations=QuantizerConfig(
                    format="fp8_e4m3",
                    dynamic=False,
                    learnable_amax=learnable_amax,
                ),
            ),
        ],
        ignore=[
            "lm_head",
            r"re:.*embed_tokens.*",
            r"re:.*\.mlp\.gate$",
            r"re:.*\.mlp\.shared_expert_gate$",
            r"re:.*linear_attn\.conv1d.*",
            r"re:^mtp\..*",
        ],
    )


def _tiny_dense_model(dtype: torch.dtype = torch.bfloat16) -> Qwen3_5ForCausalLM:
    cfg = Qwen3_5TextConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        mtp_num_hidden_layers=1,
    )
    return Qwen3_5ForCausalLM(cfg).to(dtype=dtype)


def _tiny_moe_model(dtype: torch.dtype = torch.bfloat16) -> Qwen3_5MoeForCausalLM:
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        mtp_num_hidden_layers=1,
    )
    return Qwen3_5MoeForCausalLM(cfg).to(dtype=dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Qwen3.5 Native MTP QAD tests")
def test_dense_online_mtp_qad_with_loftq_lwc_and_vlm_export(tmp_path: Path):
    torch.manual_seed(42)
    base_vlm_dir = tmp_path / "fake_base_vlm"
    base_vlm_dir.mkdir(parents=True)

    student = _tiny_dense_model(dtype=torch.bfloat16).cuda()
    # Build synthetic base VLM safetensors containing visual.* + mtp.* + language_model.*
    ref_mtp = Qwen35NativeMTPModule(student.config).to(dtype=torch.bfloat16)
    with torch.no_grad():
        ref_mtp.fc.weight.fill_(0.015625)
    vlm_tensors = {
        f"model.language_model.{k[len('model.'):]}": v.cpu()
        for k, v in student.state_dict().items()
        if k.startswith("model.")
    }
    vlm_tensors["lm_head.weight"] = student.lm_head.weight.detach().cpu()
    vlm_tensors["model.visual.patch_embed.proj.weight"] = torch.randn(16, 3, 2, 16, 16, dtype=torch.bfloat16)
    for k, v in ref_mtp.state_dict().items():
        vlm_tensors[f"mtp.{k}"] = v.detach().cpu()
    save_file(vlm_tensors, str(base_vlm_dir / "model.safetensors"))
    (base_vlm_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": student.config.to_dict(),
                "vision_config": {"hidden_size": 64},
            }
        ),
        encoding="utf-8",
    )

    quant_cfg = _build_mxfp4_fp8_recipe(lwc=True, learnable_amax=True)
    mtp_cfg = MTPQADConfig(
        enabled=True,
        mode="online",
        mtp_loss_weight=0.4,
        mtp_loss_type="lk_lambda",
        mtp_lk_lambda=0.25,
        mtp_top_k=16,
        mtp_ttt_steps=1,
        mix_hidden_states=True,
        quantize_mtp_layers=True,
    )
    lora_cfg = {
        "r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }

    student = prepare_qad_model(
        student,
        quant_cfg,
        lora_config=lora_cfg,
        lora_merge_before_quant=True,
        fused_lora_qdq=True,
        use_loftq=True,
        self_teacher=True,
        mtp_config=mtp_cfg,
        checkpoint_path=base_vlm_dir,
    )

    # Verify mtp.fc stayed unquantized while mtp.layers.0 got QuantLoraLinear + static FP8 / MXFP4
    core = student.base_model.model
    assert hasattr(core, "mtp")
    assert not isinstance(core.mtp.fc, QuantLinear)
    assert torch.allclose(core.mtp.fc.weight.float().cpu(), torch.full_like(core.mtp.fc.weight.float().cpu(), 0.015625))

    args = QADTrainingArguments(
        output_dir=str(tmp_path / "out_online"),
        max_steps=2,
        per_device_train_batch_size=2,
        learning_rate=5e-4,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        calib_batches=2,
        seq_length=16,
    )
    distill_cfg = DistillationConfig(
        teacher="self",
        loss="lk_lambda",
        lk_lambda=0.2,
        top_k=16,
        temperature=1.0,
        kd_weight=1.0,
        ce_weight=0.0,
    )
    ds = _TinySeqDataset(n=8, seq_len=16, vocab_size=96)
    trainer = QADTrainer(
        model=student,
        args=args,
        teacher_model="self",
        distill_config=distill_cfg,
        quant_config=quant_cfg,
        mtp_config=mtp_cfg,
        train_dataset=ds,
    )
    trainer.train()

    # Check MTP static FP8 input quantizers were calibrated and metrics logged
    mtp_q_in = core.mtp.layers[0].self_attn.q_proj.input_quantizer
    assert isinstance(mtp_q_in, TensorQuantizer) and mtp_q_in.has_calibrated_amax
    assert "mtp_loss" in trainer._last_loss_parts
    assert "mtp_accept_rate" in trainer._last_loss_parts
    assert trainer._last_loss_parts["mtp_loss"] > 0.0

    # Export to compressed-tensors VLM and verify top-level mtp.* + preserved model.visual.*
    export_dir = tmp_path / "export_vlm_mtp"
    export_hf_checkpoint(
        unwrap_model(trainer.model),
        export_dir,
        export_format="compressed_tensors",
        quant_config=quant_cfg,
        base_model_path=base_vlm_dir,
        keep_vision=True,
    )
    exported_tensors = load_file(str(export_dir / "model.safetensors"))
    assert "model.visual.patch_embed.proj.weight" in exported_tensors
    assert "mtp.fc.weight" in exported_tensors
    assert "mtp.layers.0.mlp.gate_proj.weight_packed" in exported_tensors
    assert "mtp.layers.0.self_attn.q_proj.input_scale" in exported_tensors
    exported_cfg = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    q_ignore = exported_cfg["quantization_config"]["ignore"]
    assert "re:.*mtp.*" not in q_ignore
    assert "mtp.fc" in q_ignore


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 3D MoE Offline-Boost MTP QAD test")
def test_moe_offline_boost_multistep_ttt_mtp_qad(tmp_path: Path):
    torch.manual_seed(99)
    student = _tiny_moe_model(dtype=torch.bfloat16).cuda()
    attach_native_mtp(student)

    quant_cfg = _build_mxfp4_fp8_recipe(lwc=False, learnable_amax=False)
    mtp_cfg = MTPQADConfig(
        enabled=True,
        mode="offline_boost",
        mtp_loss_type="lk_lambda",
        mtp_lk_lambda=0.3,
        mtp_top_k=16,
        mtp_ttt_steps=2,
        mtp_decay_factor=0.8,
        quantize_mtp_layers=True,
    )
    lora_cfg = {
        "r": 4,
        "lora_alpha": 8,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    student = prepare_qad_model(
        student,
        quant_cfg,
        lora_config=lora_cfg,
        lora_merge_before_quant=True,
        lora_moe_experts=True,
        mtp_config=mtp_cfg,
    )

    # Snapshot a backbone LoRA tensor to prove backbone stays 100% frozen during offline_boost
    backbone_lora_b = (
        student.base_model.model.model.layers[1].self_attn.q_proj.lora_B["default"].weight.detach().clone()
    )
    mtp_moe_lora_b_before = student.base_model.model.mtp.layers[0].mlp.experts.lora_gate_up_B.detach().clone()

    args = QADTrainingArguments(
        output_dir=str(tmp_path / "out_offline_boost"),
        max_steps=2,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        calib_batches=2,
        seq_length=16,
    )
    distill_cfg = DistillationConfig(teacher="self", loss="lk_lambda", top_k=16)
    trainer = QADTrainer(
        model=student,
        args=args,
        teacher_model="self",
        distill_config=distill_cfg,
        quant_config=quant_cfg,
        mtp_config=mtp_cfg,
        train_dataset=_TinySeqDataset(n=8, seq_len=16, vocab_size=96),
    )
    trainer.train()

    backbone_lora_b_after = student.base_model.model.model.layers[1].self_attn.q_proj.lora_B["default"].weight
    mtp_moe_lora_b_after = student.base_model.model.mtp.layers[0].mlp.experts.lora_gate_up_B
    assert torch.equal(backbone_lora_b, backbone_lora_b_after), "Backbone LoRA must remain frozen in offline_boost!"
    assert not torch.equal(
        mtp_moe_lora_b_before, mtp_moe_lora_b_after
    ), "3D MoE MTP LoRA must update across multi-step TTT offline_boost!"
    assert "mtp_step2_loss" in trainer._last_loss_parts

    # Verify 3D MoE MTP exports per-expert packed MXFP4 tensors under mtp.layers.0.mlp.experts.{e}.*
    export_dir = tmp_path / "export_moe_mtp"
    export_hf_checkpoint(
        unwrap_model(trainer.model),
        export_dir,
        export_format="compressed_tensors",
        quant_config=quant_cfg,
        keep_vision=False,
    )
    exported_tensors = load_file(str(export_dir / "model.safetensors"))
    assert "mtp.layers.0.mlp.experts.0.gate_proj.weight_packed" in exported_tensors
    assert "mtp.layers.0.mlp.experts.3.down_proj.weight_packed" in exported_tensors


def test_attach_native_mtp_initializes_rope_and_moe_experts(tmp_path: Path):
    """Regression test: ``meta -> to_empty('cpu')`` RoPE buffers and fresh 3D MoE experts must be finite."""
    from safetensors.torch import save_file

    # 1. Fresh MoE MTP without checkpoint weights: Qwen3_5MoeExperts uses torch.empty() in HF __init__
    moe_student = _tiny_moe_model(dtype=torch.float32)
    mtp_fresh = attach_native_mtp(moe_student, checkpoint_path=None)
    for pname in ("gate_up_proj", "down_proj"):
        p = getattr(mtp_fresh.layers[0].mlp.experts, pname)
        assert torch.isfinite(p).all(), f"Fresh MoE MTP {pname} contains non-finite values!"
        assert 0.001 < float(p.std().item()) < 0.2, f"Fresh MoE MTP {pname} was not initialized cleanly!"

    # 2. Checkpoint-streamed MTP via meta -> to_empty("cpu"): non-persistent rotary_emb buffers must be rebuilt
    ckpt_dir = tmp_path / "mtp_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mtp_tensors = {f"mtp.{k}": v.detach().clone() for k, v in mtp_fresh.state_dict().items()}
    save_file(mtp_tensors, str(ckpt_dir / "model.safetensors"))

    moe_student_2 = _tiny_moe_model(dtype=torch.float32)
    mtp_loaded = attach_native_mtp(moe_student_2, checkpoint_path=ckpt_dir)
    inv_freq = mtp_loaded.rotary_emb.inv_freq
    assert torch.isfinite(inv_freq).all()
    assert torch.isclose(inv_freq[0].float(), torch.tensor(1.0), atol=1e-5)

    # Corrupt inv_freq with NaN and verify _ensure_rope_on_device self-heals on forward
    mtp_loaded.rotary_emb.inv_freq.fill_(float("nan"))
    h = torch.randn(1, 4, moe_student_2.config.hidden_size)
    e = torch.randn(1, 4, moe_student_2.config.hidden_size)
    out = mtp_loaded(h, e)
    assert torch.isfinite(out).all()
    assert torch.isfinite(mtp_loaded.rotary_emb.inv_freq).all()


def test_mtp_multistep_position_offset_ce_only_online_and_hub_resolve(tmp_path: Path, monkeypatch):
    import copy

    from neural_compressor.torch.qad.mtp import _resolve_mtp_checkpoint_root, compute_mtp_qad_loss

    # 1) Online MTP with loss="ce" and kd_weight=0.0 must still run teacher forward and compute mtp_loss
    use_cuda = torch.cuda.is_available()
    ce_student = _tiny_dense_model(dtype=torch.float32)
    mtp_mod = attach_native_mtp(ce_student)
    if use_cuda:
        ce_student = ce_student.cuda()
    ce_args = QADTrainingArguments(
        output_dir=str(tmp_path / "mtp_ce_only"),
        max_steps=1,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        use_cpu=not use_cuda,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        calib_batches=0,
        seq_length=8,
    )
    ce_trainer = QADTrainer(
        model=ce_student,
        args=ce_args,
        teacher_model=copy.deepcopy(ce_student),
        distill_config=DistillationConfig(loss="ce", kd_weight=0.0, ce_weight=1.0),
        mtp_config=MTPQADConfig(enabled=True, mode="online", mtp_loss_weight=0.3, quantize_mtp_layers=False),
        train_dataset=_TinySeqDataset(n=4, seq_len=8, vocab_size=96),
    )
    ce_trainer.train()
    assert "mtp_loss" in ce_trainer._last_loss_parts

    # 2) Multi-step TTT position_ids must advance by offset=ttt_step (matching vLLM Qwen3_5MTP)
    recorded_pos: list[torch.Tensor] = []
    orig_fwd = mtp_mod.forward

    def _spy_fwd(*args, **kwargs):
        pos = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
        assert pos is not None
        recorded_pos.append(pos.detach().cpu().clone())
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(mtp_mod, "forward", _spy_fwd)
    dev = next(ce_student.parameters()).device
    seq_len = 8
    input_ids = torch.randint(0, 64, (1, seq_len), device=dev)
    pos_ids = torch.arange(100, 100 + seq_len, device=dev).unsqueeze(0)
    s_h = torch.randn(1, seq_len, ce_student.config.hidden_size, device=dev, requires_grad=True)
    t_h = torch.randn(1, seq_len, ce_student.config.hidden_size, device=dev)
    cfg_2step = MTPQADConfig(enabled=True, mode="online", mtp_ttt_steps=2, mtp_loss_type="kl")
    loss, _ = compute_mtp_qad_loss(
        trainer=ce_trainer,
        model=ce_student,
        student_hidden=s_h,
        teacher_hidden=t_h,
        input_ids=input_ids,
        attention_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], device=dev),
        position_ids=pos_ids,
        loss_mask=torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], device=dev),
        mtp_config=cfg_2step,
    )
    assert torch.isfinite(loss)
    assert len(recorded_pos) == 2
    assert torch.equal(recorded_pos[0], pos_ids.cpu()[:, 0:7])
    assert torch.equal(recorded_pos[1], pos_ids.cpu()[:, 1:7])

    # 3) _resolve_mtp_checkpoint_root fetches only mtp.* shards when given a Hub repo_id
    hub_cache = tmp_path / "hub_cache"
    hub_cache.mkdir(parents=True)
    idx_path = hub_cache / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.weight": "model-00001-of-00002.safetensors",
                    "mtp.fc.weight": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    shard2 = hub_cache / "model-00002-of-00002.safetensors"
    shard2.write_bytes(b"mock")
    requested_patterns: list[list[str]] = []

    import huggingface_hub

    def _fake_hf_download(repo_id: str, filename: str):
        p = hub_cache / filename
        if not p.exists():
            raise FileNotFoundError(filename)
        return str(p)

    def _fake_snapshot_download(repo_id: str, allow_patterns=None, **kwargs):
        requested_patterns.append(list(allow_patterns or []))
        return str(hub_cache)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    resolved = _resolve_mtp_checkpoint_root("Qwen/Mock-Qwen3.5-MTP")
    assert resolved == hub_cache
    assert requested_patterns == [["model.safetensors.index.json", "model-00002-of-00002.safetensors"]]
