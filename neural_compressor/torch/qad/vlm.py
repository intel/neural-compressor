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
"""Multimodal Vision-Language Model (VLM) Quantization-Aware Distillation (QAD).

Supports two complementary multimodal QAD paradigms for Qwen3.5 / Qwen3.6 / Qwen3.8
(both Dense ``Qwen3_5ForConditionalGeneration`` and 3D MoE ``Qwen3_5MoeForConditionalGeneration``):

* **Mode A (``mode="frozen_vit"``)**:
  Keeps the Vision Tower (``model.visual``: ``patch_embed``, ``pos_embed``, ``blocks``, ``merger``)
  frozen in BF16 while training the quantized Language Model (MXFP4 MLP/MoE + Static FP8 Attention)
  conditioned on authentic multimodal visual tokens.
* **Mode B (``mode="joint_vit_llm"``)**:
  Jointly quantizes and distills Vision Transformer blocks (Static FP8 E4M3 across all
  ``visual.blocks.{i}.{attn,mlp}`` layers, keeping ``patch_embed``, ``pos_embed``, and optionally
  ``visual.merger`` in BF16) together with the MXFP4+FP8 Language Model, adding a zero-extra-forward
  cross-modal visual token alignment objective (cosine + normalized MSE on post-merger visual tokens).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_compressor.torch.algorithms.fake_quant import FakeQuantConfig
from neural_compressor.torch.distillation import DistillationConfig
from neural_compressor.torch.distillation.trainer import _core_pretrained_model, _unwrap_model
from neural_compressor.torch.utils import logger

from .mtp import MTPQADConfig
from .trainer import QADTrainer, prepare_qad_model

VLMQADMode = Literal["frozen_vit", "joint_vit_llm"]
VisionAlignLossType = Literal["cosine", "mse", "cosine_mse"]


@dataclass
class VLMQADConfig:
    """Configuration for Multimodal Vision-Language Model QAD."""

    mode: VLMQADMode = "frozen_vit"
    keep_merger_bf16: bool = True
    train_merger: bool = True
    vision_align_weight: float = 0.2
    vision_align_loss_type: VisionAlignLossType = "cosine_mse"
    mask_vision_placeholder_tokens: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("frozen_vit", "joint_vit_llm"):
            raise ValueError(f"VLMQADConfig.mode must be 'frozen_vit' or 'joint_vit_llm', got {self.mode!r}")
        if self.vision_align_loss_type not in ("cosine", "mse", "cosine_mse"):
            raise ValueError(
                "VLMQADConfig.vision_align_loss_type must be 'cosine', 'mse', or 'cosine_mse', "
                f"got {self.vision_align_loss_type!r}"
            )
        if self.vision_align_weight < 0.0:
            raise ValueError(f"vision_align_weight must be >= 0, got {self.vision_align_weight}")


def locate_visual_module(model: nn.Module) -> Optional[nn.Module]:
    """Locate the vision encoder ``nn.Module`` (e.g. ``core.model.visual`` or ``core.visual``)."""
    core = _core_pretrained_model(model)
    inner = getattr(core, "model", None)
    if isinstance(inner, nn.Module) and isinstance(getattr(inner, "visual", None), nn.Module):
        return inner.visual
    if isinstance(getattr(core, "visual", None), nn.Module):
        return core.visual
    return None


def locate_visual_merger(model: nn.Module) -> Optional[nn.Module]:
    """Locate the vision-to-LLM patch merger ``nn.Module`` (falling back to ``visual`` if absent)."""
    visual = locate_visual_module(model)
    if visual is None:
        return None
    merger = getattr(visual, "merger", None)
    return merger if isinstance(merger, nn.Module) else visual


def build_vlm_quant_config(
    vlm_config: Optional[VLMQADConfig] = None,
    *,
    quantize_mtp: bool = False,
    fp8_router: bool = False,
    lwc: bool = False,
    learnable_amax: bool = False,
    hadamard_block_size: Optional[int] = None,
    quantizer_state_path: Optional[Union[str, Path]] = None,
    backend: str = "auto",
) -> FakeQuantConfig:
    """Build :class:`FakeQuantConfig` for Mode A (``frozen_vit``) or Mode B (``joint_vit_llm``)."""
    cfg = vlm_config or VLMQADConfig()
    return FakeQuantConfig.vlm_mxfp4_fp8_hybrid(
        quantizer_state_path=quantizer_state_path,
        quantize_vision=(cfg.mode == "joint_vit_llm"),
        keep_merger_bf16=cfg.keep_merger_bf16,
        quantize_mtp=quantize_mtp,
        fp8_router=fp8_router,
        lwc=lwc,
        learnable_amax=learnable_amax,
        hadamard_block_size=hadamard_block_size,
        backend=backend,  # type: ignore[arg-type]
    )


def build_vlm_lora_target_regex(vlm_config: Optional[VLMQADConfig] = None) -> str:
    """Build an exact ``LoraConfig.target_modules`` regex avoiding ``Conv3d`` ``patch_embed.proj``."""
    cfg = vlm_config or VLMQADConfig()
    branches = [
        r"self_attn\.(q|k|v|o)_proj",
        r"mlp\.(gate|up|down)_proj",
        r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)",
    ]
    if cfg.mode == "joint_vit_llm":
        branches.append(r"visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])")
        if cfg.train_merger:
            branches.append(r"visual\.merger\.linear_fc[12]")
    return rf".*({'|'.join(branches)})$"


def configure_vlm_trainable_parameters(model: nn.Module, vlm_config: VLMQADConfig) -> dict[str, int]:
    """Configure Vision / Merger / LLM trainable flags for Mode A vs Mode B."""
    visual = locate_visual_module(model)
    if visual is None:
        return {"vision_trainable": 0, "llm_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}

    has_lora = any("lora_" in n for n, _ in model.named_parameters())

    if vlm_config.mode == "frozen_vit":
        visual.requires_grad_(False)
        visual.eval()
    else:
        for attr in ("patch_embed", "pos_embed", "rotary_pos_emb"):
            sub = getattr(visual, attr, None)
            if isinstance(sub, nn.Module):
                sub.requires_grad_(False)
        merger = getattr(visual, "merger", None)
        if not has_lora:
            blocks = getattr(visual, "blocks", None)
            if isinstance(blocks, nn.Module):
                blocks.requires_grad_(True)
            if isinstance(merger, nn.Module):
                merger.requires_grad_(bool(vlm_config.train_merger))
        elif isinstance(merger, nn.Module) and not vlm_config.train_merger:
            merger.requires_grad_(False)

    vis_param_ids = {id(p) for p in visual.parameters()}
    vis_trainable = sum(p.numel() for p in visual.parameters() if p.requires_grad)
    llm_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in vis_param_ids)
    logger.info(
        f"[VLM-QAD] mode={vlm_config.mode}: vision_trainable={vis_trainable:,}, llm_trainable={llm_trainable:,}"
    )
    return {"vision_trainable": vis_trainable, "llm_trainable": llm_trainable}


def prepare_vlm_qad_model(
    model: nn.Module,
    vlm_config: Optional[VLMQADConfig] = None,
    quant_config: Optional[FakeQuantConfig] = None,
    *,
    lora_config: Optional[Union[Any, Mapping[str, Any]]] = None,
    lora_merge_before_quant: bool = True,
    lora_moe_experts: bool = True,
    fused_lora_qdq: bool = True,
    use_loftq: bool = False,
    loftq_mode: str = "auto",
    self_teacher: bool = True,
    mtp_config: Optional[MTPQADConfig] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    lwc: bool = False,
    learnable_amax: bool = False,
    hadamard_block_size: Optional[int] = None,
) -> nn.Module:
    """Prepare a Multimodal VLM (Dense or 3D MoE) for Mode A or Mode B QAD."""
    v_cfg = vlm_config or VLMQADConfig()
    q_cfg = quant_config or build_vlm_quant_config(
        v_cfg,
        quantize_mtp=bool(mtp_config and mtp_config.enabled and mtp_config.quantize_mtp_layers),
        lwc=lwc,
        learnable_amax=learnable_amax,
        hadamard_block_size=hadamard_block_size,
    )

    resolved_lora: Optional[Union[Any, dict[str, Any]]] = None
    if lora_config is not None:
        if isinstance(lora_config, Mapping):
            resolved_lora = dict(lora_config)
            resolved_lora.setdefault("target_modules", build_vlm_lora_target_regex(v_cfg))
        else:
            resolved_lora = lora_config

    model = prepare_qad_model(
        model,
        q_cfg,
        lora_config=resolved_lora,
        lora_merge_before_quant=lora_merge_before_quant,
        lora_moe_experts=lora_moe_experts,
        fused_lora_qdq=fused_lora_qdq,
        use_loftq=use_loftq,
        loftq_mode=loftq_mode,
        self_teacher=self_teacher,
        mtp_config=mtp_config,
        checkpoint_path=checkpoint_path,
    )
    configure_vlm_trainable_parameters(model, v_cfg)
    if mtp_config is not None and mtp_config.enabled and mtp_config.mode == "offline_boost":
        from .mtp import configure_mtp_trainable_parameters

        configure_mtp_trainable_parameters(model, mtp_config)
    return model


def compute_visual_alignment_loss(
    student_vis: torch.Tensor,
    teacher_vis: torch.Tensor,
    *,
    loss_type: VisionAlignLossType = "cosine_mse",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute cross-modal visual token feature alignment loss on post-merger visual tokens."""
    if isinstance(student_vis, (tuple, list)):
        student_vis = torch.cat([t.reshape(-1, t.shape[-1]) for t in student_vis], dim=0)
    if isinstance(teacher_vis, (tuple, list)):
        teacher_vis = torch.cat([t.reshape(-1, t.shape[-1]) for t in teacher_vis], dim=0)
    if hasattr(student_vis, "pooler_output") and student_vis.pooler_output is not None:
        po = student_vis.pooler_output
        student_vis = torch.cat(list(po), dim=0) if isinstance(po, (tuple, list)) else po
    if hasattr(teacher_vis, "pooler_output") and teacher_vis.pooler_output is not None:
        po = teacher_vis.pooler_output
        teacher_vis = torch.cat(list(po), dim=0) if isinstance(po, (tuple, list)) else po

    s_f = student_vis.reshape(-1, student_vis.shape[-1]).float()
    t_f = teacher_vis.detach().to(device=s_f.device, dtype=torch.float32).reshape(-1, student_vis.shape[-1])

    cos_sim = F.cosine_similarity(s_f, t_f, dim=-1, eps=1e-6).mean()
    cos_loss = 1.0 - cos_sim
    s_norm = F.layer_norm(s_f, (s_f.shape[-1],))
    t_norm = F.layer_norm(t_f, (t_f.shape[-1],))
    mse_loss = F.mse_loss(s_norm, t_norm)

    if loss_type == "cosine":
        loss = cos_loss
    elif loss_type == "mse":
        loss = mse_loss
    else:
        loss = cos_loss + 0.5 * mse_loss

    return loss, {
        "vision_align_loss": float(loss.detach().item()),
        "vision_cos_sim": float(cos_sim.detach().item()),
    }


def _pad_1d_or_2d(tensors: Sequence[torch.Tensor], pad_value: Union[int, float]) -> torch.Tensor:
    seqs = [t.squeeze(0) if t.ndim == 2 and t.shape[0] == 1 else t for t in tensors]
    max_len = max(int(s.shape[-1]) for s in seqs)
    out = seqs[0].new_full((len(seqs), max_len), pad_value)
    for idx, s in enumerate(seqs):
        out[idx, : s.shape[-1]] = s
    return out


class VLMQADCollator:
    """Data collator for Qwen-VL / Qwen3.5 / Qwen3.8 multimodal QAD batches.

    * Pads sequence tensors (``input_ids``, ``attention_mask``, ``mm_token_type_ids``,
      ``labels``, ``loss_mask``) on the right along sequence dim.
    * Concatenates variable-resolution ``pixel_values`` and ``image_grid_thw`` (and video
      equivalents) along ``dim=0`` as expected by HuggingFace Vision-Language models.
    * Optionally invokes ``processor`` on raw ``{"messages", "images"}`` items.
    """

    def __init__(self, processor: Any = None, *, pad_token_id: int = 0) -> None:
        self.processor = processor
        if processor is not None and hasattr(processor, "tokenizer"):
            tok_pad = getattr(processor.tokenizer, "pad_token_id", None)
            if tok_pad is not None:
                pad_token_id = int(tok_pad)
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not features:
            return {}

        if "input_ids" not in features[0] and self.processor is not None:
            texts: list[str] = []
            images: list[Any] = []
            for item in features:
                if "text" in item:
                    texts.append(str(item["text"]))
                elif "messages" in item:
                    texts.append(
                        self.processor.apply_chat_template(
                            item["messages"], tokenize=False, add_generation_prompt=False
                        )
                    )
                else:
                    raise ValueError("Raw VLM item must contain 'input_ids', 'text', or 'messages'.")
                if "images" in item and item["images"] is not None:
                    imgs = item["images"]
                    images.extend(imgs if isinstance(imgs, (list, tuple)) else [imgs])
                elif "image" in item and item["image"] is not None:
                    images.append(item["image"])
            proc_kwargs: dict[str, Any] = {"text": texts, "padding": True, "return_tensors": "pt"}
            if images:
                proc_kwargs["images"] = images
            return dict(self.processor(**proc_kwargs))

        batch: dict[str, Any] = {}
        seq_pad_spec: tuple[tuple[str, Union[int, float]], ...] = (
            ("input_ids", self.pad_token_id),
            ("attention_mask", 0),
            ("mm_token_type_ids", 0),
            ("labels", -100),
            ("loss_mask", 0.0),
        )
        for key, pad_val in seq_pad_spec:
            if key in features[0] and features[0][key] is not None:
                vals = [f[key] if isinstance(f[key], torch.Tensor) else torch.tensor(f[key]) for f in features]
                batch[key] = _pad_1d_or_2d(vals, pad_val)

        if "attention_mask" not in batch and "input_ids" in batch:
            raw_id_seqs = [
                f["input_ids"] if isinstance(f["input_ids"], torch.Tensor) else torch.tensor(f["input_ids"])
                for f in features
            ]
            attn_vals = [torch.ones_like(seq, dtype=torch.long) for seq in raw_id_seqs]
            batch["attention_mask"] = _pad_1d_or_2d(attn_vals, 0)

        for cat_key, reshape_3 in (
            ("pixel_values", False),
            ("image_grid_thw", True),
            ("pixel_values_videos", False),
            ("video_grid_thw", True),
        ):
            items = [f[cat_key] for f in features if cat_key in f and f[cat_key] is not None]
            if items:
                tensors = [t if isinstance(t, torch.Tensor) else torch.tensor(t) for t in items]
                if reshape_3:
                    tensors = [t.reshape(-1, 3).to(dtype=torch.long) for t in tensors]
                batch[cat_key] = torch.cat(tensors, dim=0)

        return batch


class VLMQADTrainer(QADTrainer):
    """Multimodal VLM QAD Trainer supporting Frozen-ViT (Mode A) and Joint ViT+LLM (Mode B)."""

    def __init__(
        self,
        model: Union[nn.Module, Any] = None,
        args: Any = None,
        *pos_args,
        vlm_config: Optional[VLMQADConfig] = None,
        teacher_model: Optional[Union[nn.Module, str]] = None,
        teacher: Optional[Union[nn.Module, str]] = None,
        distill_config: Optional[DistillationConfig] = None,
        quant_config: Optional[FakeQuantConfig] = None,
        mtp_config: Optional[MTPQADConfig] = None,
        **kwargs,
    ) -> None:
        self.vlm_config: VLMQADConfig = vlm_config or VLMQADConfig()
        if quant_config is None and isinstance(model, nn.Module):
            quant_config = getattr(model, "quant_config", None) or getattr(_unwrap_model(model), "quant_config", None)
        if quant_config is None and model is not None:
            quant_config = build_vlm_quant_config(
                self.vlm_config,
                quantize_mtp=bool(mtp_config and mtp_config.enabled and mtp_config.quantize_mtp_layers),
            )
        if "data_collator" not in kwargs or kwargs["data_collator"] is None:
            kwargs["data_collator"] = VLMQADCollator()

        super().__init__(
            model=model,
            args=args,
            *pos_args,
            teacher_model=teacher_model,
            teacher=teacher,
            distill_config=distill_config,
            quant_config=quant_config,
            mtp_config=mtp_config,
            **kwargs,
        )
        if self.model is not None:
            configure_vlm_trainable_parameters(_unwrap_model(self.model), self.vlm_config)

    def _build_vlm_loss_mask(self, model: nn.Module, inputs: Mapping[str, Any]) -> torch.Tensor:
        input_ids: torch.Tensor = inputs["input_ids"]
        attn: Optional[torch.Tensor] = inputs.get("attention_mask")
        base_mask: Optional[torch.Tensor] = inputs.get("loss_mask")
        if base_mask is None:
            mask = attn.to(dtype=torch.float32) if attn is not None else torch.ones_like(input_ids, dtype=torch.float32)
        else:
            mask = base_mask.to(device=input_ids.device, dtype=torch.float32).clone()

        if not self.vlm_config.mask_vision_placeholder_tokens:
            return mask

        filtered = mask.clone()
        mm_types = inputs.get("mm_token_type_ids")
        if isinstance(mm_types, torch.Tensor):
            filtered = filtered * (mm_types.to(device=input_ids.device) == 0).to(dtype=torch.float32)

        core = _core_pretrained_model(model)
        cfg = getattr(core, "config", None)
        for attr in ("image_token_id", "video_token_id", "vision_start_token_id"):
            tok_id = getattr(cfg, attr, None)
            if tok_id is not None:
                filtered = filtered * (input_ids != int(tok_id)).to(dtype=torch.float32)

        # Guard against degenerate synthetic sequences with zero text target slots
        if filtered[:, 1:].sum() > 0:
            return filtered
        return mask

    def compute_loss(self, model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, **kwargs):
        if self.vlm_config.mode == "frozen_vit":
            vis = locate_visual_module(model)
            if vis is not None and vis.training:
                vis.eval()

        local_inputs = dict(inputs)
        local_inputs["loss_mask"] = self._build_vlm_loss_mask(model, local_inputs)

        use_vis_align = (
            self.vlm_config.mode == "joint_vit_llm"
            and self.vlm_config.vision_align_weight > 0.0
            and local_inputs.get("pixel_values") is not None
            and (self.self_teacher or self.teacher is not None)
        )
        if not use_vis_align:
            return super().compute_loss(model, local_inputs, return_outputs=return_outputs, **kwargs)

        captured_teacher: list[torch.Tensor] = []
        captured_student: list[torch.Tensor] = []
        handles: list[Any] = []

        student_hook_target = locate_visual_merger(model)
        if student_hook_target is None:
            return super().compute_loss(model, local_inputs, return_outputs=return_outputs, **kwargs)

        if self.self_teacher:
            # In self-teacher mode, KDTrainer executes the teacher forward pass first under
            # `_self_teacher_context` (`torch.no_grad()`), then the student forward pass.
            def _shared_hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                tensor = output[0] if isinstance(output, tuple) else output
                if not torch.is_grad_enabled() and len(captured_teacher) == 0:
                    captured_teacher.append(tensor.detach())
                else:
                    captured_student.append(tensor)

            handles.append(student_hook_target.register_forward_hook(_shared_hook))
        elif self.teacher is not None:
            teacher_hook_target = locate_visual_merger(self.teacher)
            if teacher_hook_target is None:
                return super().compute_loss(model, local_inputs, return_outputs=return_outputs, **kwargs)

            def _t_hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                tensor = output[0] if isinstance(output, tuple) else output
                captured_teacher.append(tensor.detach())

            def _s_hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                tensor = output[0] if isinstance(output, tuple) else output
                captured_student.append(tensor)

            handles.append(teacher_hook_target.register_forward_hook(_t_hook))
            handles.append(student_hook_target.register_forward_hook(_s_hook))

        prev_force = bool(getattr(self, "_force_teacher_forward", False))
        self._force_teacher_forward = True
        try:
            base_out = super().compute_loss(model, local_inputs, return_outputs=return_outputs, **kwargs)
        finally:
            self._force_teacher_forward = prev_force
            for h in handles:
                h.remove()

        loss, outputs = base_out if return_outputs else (base_out, None)
        if captured_student and captured_teacher:
            vis_loss, vis_metrics = compute_visual_alignment_loss(
                captured_student[-1],
                captured_teacher[-1],
                loss_type=self.vlm_config.vision_align_loss_type,
            )
            loss = loss + float(self.vlm_config.vision_align_weight) * vis_loss
            self._last_loss_parts.update(vis_metrics)
            if return_outputs and isinstance(outputs, dict):
                outputs.update(vis_metrics)
                outputs["loss"] = loss

        return (loss, outputs) if return_outputs else loss


__all__ = [
    "VLMQADCollator",
    "VLMQADConfig",
    "VLMQADTrainer",
    "build_vlm_lora_target_regex",
    "build_vlm_quant_config",
    "compute_visual_alignment_loss",
    "configure_vlm_trainable_parameters",
    "locate_visual_merger",
    "locate_visual_module",
    "prepare_vlm_qad_model",
]
