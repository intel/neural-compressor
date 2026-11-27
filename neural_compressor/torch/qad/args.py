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
"""QADTrainingArguments combining QuantizationTrainingArguments and DistillationTrainingArguments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from neural_compressor.torch.algorithms.fake_quant import FakeQuantConfig
from neural_compressor.torch.algorithms.fake_quant.trainer import QuantizationTrainingArguments
from neural_compressor.torch.distillation.config import DistillationConfig, DistillationTrainingArguments

from .mtp import MTPQADConfig


@dataclass
class QADTrainingArguments(DistillationTrainingArguments, QuantizationTrainingArguments):
    """Unified HuggingFace ``TrainingArguments`` for Quantization-Aware Distillation (QAD).

    Inherits all ``transformers.TrainingArguments`` flags (FSDP2, DeepSpeed, gradient
    checkpointing, ``bf16``, ``lr_scheduler_type``, etc.) plus quantization and distillation
    CLI options so standard ``HfArgumentParser`` YAML/CLI workflows work out of the box.
    """

    seq_length: int = field(
        default=8192,
        metadata={"help": "Sequence length per sample used for packing/dataset loading and throughput reporting."},
    )
    export_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Optional directory to export inference checkpoint after training."},
    )
    export_format: str = field(
        default="compressed_tensors",
        metadata={"help": "Inference export format ('compressed_tensors' or 'bf16_qdq')."},
    )
    stop_after_steps: int = field(
        default=0,
        metadata={"help": "Optional early stop step count while keeping full max_steps LR schedule."},
    )
    grad_debug: bool = field(
        default=False,
        metadata={"help": "Enable GradDebugCallback to inspect non-finite gradients before optimizer step."},
    )

    # Phase-2 Optimization Algorithms & Fused Kernels
    use_loftq: bool = field(
        default=False,
        metadata={"help": "Initialize LoRA adapters with LoftQ SVD residual initialization."},
    )
    loftq_mode: str = field(
        default="auto",
        metadata={"help": "LoftQ mode ('auto', 'self_teacher_safe', or 'residual')."},
    )
    fused_lora_qdq: bool = field(
        default=True,
        metadata={"help": "Use fused LoRA-Merge + Triton QDQ custom autograd kernel for 2D Path-B QuantLoraLinear."},
    )
    lwc: bool = field(
        default=False,
        metadata={"help": "Override recipe weight quantizers to enable Learnable Weight Clipping (LWC)."},
    )
    lwc_init: float = field(
        default=4.0,
        metadata={"help": "Initial logit value for LWC clipping parameter alpha (sigmoid(4.0) ~= 0.982)."},
    )
    learnable_amax: bool = field(
        default=False,
        metadata={"help": "Override recipe static activation quantizers to enable LSQ+ learnable amax."},
    )
    hadamard_block_size: int = field(
        default=0,
        metadata={"help": "Override recipe quantizers to apply Block-Hadamard outlier rotation (e.g. 32)."},
    )

    # Phase-2 Native MTP QAD
    enable_mtp_qad: bool = field(
        default=False,
        metadata={"help": "Attach and train Native Multi-Token Prediction (MTP) head during QAD."},
    )
    mtp_mode: str = field(
        default="online",
        metadata={
            "help": "MTP QAD mode: 'online' (joint Backbone + MTP) or 'offline_boost' (frozen quantized backbone + MTP TTT)."
        },
    )
    mtp_loss_weight: float = field(
        default=0.3,
        metadata={"help": "Relative weight of Native MTP distillation loss."},
    )
    mtp_loss_type: str = field(
        default="lk_lambda",
        metadata={"help": "MTP loss type ('topk_kl', 'lk_lambda', 'kl', or 'ce')."},
    )
    mtp_lk_lambda: float = field(
        default=0.2,
        metadata={"help": "Weight of Leviathan-Kalman acceptance rate loss inside 'lk_lambda' MTP loss."},
    )
    mtp_ttt_steps: int = field(
        default=1,
        metadata={
            "help": "Number of Training-Time Test (TTT) auto-regressive MTP steps (>=1; >=2 recommended for offline_boost)."
        },
    )
    mtp_decay_factor: float = field(
        default=0.8,
        metadata={"help": "Exponential step decay factor across multi-step TTT MTP steps."},
    )
    mtp_mix_hidden_states: bool = field(
        default=False,
        metadata={"help": "Mix teacher and student backbone hidden states cleanly during early online MTP steps."},
    )
    mtp_detach_backbone_hidden: bool = field(
        default=False,
        metadata={"help": "Detach student backbone hidden states before feeding Native MTP module."},
    )
    quantize_mtp_layers: bool = field(
        default=True,
        metadata={"help": "Quantize mtp.layers.* while keeping mtp.fc in BF16."},
    )

    def build_distill_config(self) -> DistillationConfig:
        """Build a :class:`DistillationConfig` from these CLI training arguments."""
        return DistillationConfig(
            teacher=self.teacher_model_name_or_path,
            loss=self.kd_loss_type,
            top_k=self.kd_top_k,
            temperature=self.kd_temperature,
            reverse=self.kd_reverse_kl,
            lk_lambda=self.kd_lk_lambda,
            kd_weight=self.kd_loss_weight,
            ce_weight=self.ce_loss_weight,
            chunk_size=self.logits_chunk_size,
            teacher_device=self.teacher_placement,
        )

    def build_mtp_config(self) -> Optional[MTPQADConfig]:
        """Build an :class:`MTPQADConfig` if ``enable_mtp_qad`` is enabled."""
        if not self.enable_mtp_qad:
            return None
        return MTPQADConfig(
            enabled=True,
            mode=self.mtp_mode,  # type: ignore[arg-type]
            mtp_loss_weight=self.mtp_loss_weight,
            mtp_loss_type=self.mtp_loss_type,  # type: ignore[arg-type]
            mtp_top_k=self.kd_top_k,
            mtp_temperature=self.kd_temperature,
            mtp_reverse_kl=self.kd_reverse_kl,
            mtp_lk_lambda=self.mtp_lk_lambda,
            mtp_ttt_steps=self.mtp_ttt_steps,
            mtp_decay_factor=self.mtp_decay_factor,
            mix_hidden_states=self.mtp_mix_hidden_states,
            detach_backbone_hidden=self.mtp_detach_backbone_hidden,
            quantize_mtp_layers=self.quantize_mtp_layers,
        )

    def apply_algo_overrides(self, cfg: FakeQuantConfig) -> FakeQuantConfig:
        """Apply optional CLI overrides (``lwc``, ``learnable_amax``, ``hadamard_block_size``) onto ``cfg``."""
        from neural_compressor.torch.algorithms.fake_quant.config import QuantizerConfig

        for rule in cfg.config_groups:
            w_cfg = QuantizerConfig.coerce(rule.weights, default_backend=cfg.backend)
            i_cfg = QuantizerConfig.coerce(rule.input_activations, default_backend=cfg.backend)
            if w_cfg.enabled and w_cfg.dynamic and self.lwc:
                w_cfg.lwc = True
                w_cfg.lwc_init = float(self.lwc_init)
            if w_cfg.enabled and not w_cfg.dynamic and self.learnable_amax:
                w_cfg.learnable_amax = True
            if i_cfg.enabled and not i_cfg.dynamic and self.learnable_amax:
                i_cfg.learnable_amax = True
            if self.hadamard_block_size > 0:
                if (
                    w_cfg.enabled
                    and i_cfg.enabled
                    and (w_cfg.format.block_size is not None or i_cfg.format.block_size is not None)
                ):
                    w_cfg.hadamard_block_size = int(self.hadamard_block_size)
                    i_cfg.hadamard_block_size = int(self.hadamard_block_size)
            rule.weights = w_cfg
            rule.input_activations = i_cfg
        return cfg

    def build_quant_config(self) -> Optional[FakeQuantConfig]:
        """Load :class:`FakeQuantConfig` if ``quant_recipe`` is specified."""
        if not self.quant_recipe:
            return None
        if self.quant_recipe.endswith(".json"):
            cfg = FakeQuantConfig.from_json_file(self.quant_recipe)
        else:
            cfg = FakeQuantConfig.from_yaml(self.quant_recipe)
        if self.quant_backend and self.quant_backend != "auto":
            cfg.backend = self.quant_backend  # type: ignore[assignment]
        return self.apply_algo_overrides(cfg)


__all__ = ["QADTrainingArguments"]
