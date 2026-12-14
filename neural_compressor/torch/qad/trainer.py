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
"""QADTrainer composing KDTrainer + QATTrainer via cooperative multiple inheritance."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn

from neural_compressor.torch.algorithms.fake_quant import (
    FakeQuantConfig,
    QuantFusedMoEExperts,
    TensorQuantizer,
    apply_loftq_init,
    attach_moe_expert_lora,
    convert_peft_lora_to_quant_lora,
    ensure_peft_torchao_compat,
    register_peft_quant_modules,
)
from neural_compressor.torch.algorithms.fake_quant.trainer import (
    QATTrainer,
    ensure_peft_gradient_checkpointing_delegation,
    is_peft_model,
    unwrap_model,
)
from neural_compressor.torch.distillation import DistillationConfig, KDTrainer
from neural_compressor.torch.distillation.trainer import _self_teacher_context
from neural_compressor.torch.quantization.quantize import prepare_qat

from .args import QADTrainingArguments
from .mtp import (
    MTPQADConfig,
    attach_native_mtp,
    compute_mtp_qad_loss,
    configure_mtp_trainable_parameters,
    ensure_mtp_quant_config,
)
from .utils import device_hardware_name, memory_report, param_counts, reset_peak_memory, tflops_and_mfu


def prepare_qad_model(
    model: nn.Module,
    quant_config: FakeQuantConfig,
    *,
    lora_config: Optional[Any] = None,
    lora_merge_before_quant: bool = True,
    lora_moe_experts: bool = True,
    fused_lora_qdq: bool = True,
    use_loftq: bool = False,
    loftq_mode: str = "auto",
    self_teacher: bool = True,
    mtp_config: Optional[MTPQADConfig] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> nn.Module:
    """Prepare ``model`` for QAD by attaching Native MTP (optional), fake-quantizers, and PEFT LoRA.

    Args:
        model: Standard ``transformers.PreTrainedModel`` (or ``PeftModel``).
        quant_config: :class:`FakeQuantConfig` describing weight and activation fake-quantization.
        lora_config: Optional ``peft.LoraConfig`` instance or ``dict`` of ``LoraConfig`` kwargs.
        lora_merge_before_quant: When ``True`` (Path-B, recommended for inference export parity),
            quantizes ``W + s * B @ A`` before weight fake-quantization.
        lora_moe_experts: When ``True`` and ``lora_config`` is provided, also attaches 3D grouped
            LoRA adapters to any :class:`QuantFusedMoEExperts` modules in ``model``.
        fused_lora_qdq: Use custom autograd Fused LoRA-Merge + Triton QDQ on 2D Path-B modules.
        use_loftq: Initialize LoRA adapters via LoftQ SVD residual initialization.
        loftq_mode: ``"auto"`` (uses ``"self_teacher_safe"`` when ``self_teacher=True``, else
            ``"residual"``), ``"self_teacher_safe"``, or ``"residual"``.
        self_teacher: Whether training uses zero-VRAM ``teacher_model="self"``.
        mtp_config: Optional :class:`MTPQADConfig` for Native Multi-Token Prediction QAD.
        checkpoint_path: Optional base checkpoint directory/file to stream ``mtp.*`` weights from.
    """
    if mtp_config is not None and mtp_config.enabled:
        attach_native_mtp(model, checkpoint_path=checkpoint_path)
        ensure_mtp_quant_config(quant_config, mtp_config)

    if not any(isinstance(m, TensorQuantizer) for m in model.modules()):
        prepare_qat(model, quant_config)
    if lora_config is not None:
        from peft import LoraConfig, get_peft_model

        ensure_peft_torchao_compat()
        register_peft_quant_modules()
        peft_cfg = lora_config if isinstance(lora_config, LoraConfig) else LoraConfig(**dict(lora_config))
        model = get_peft_model(model, peft_cfg)
        quant_order = "lora_then_quant" if lora_merge_before_quant else "quant_then_lora"
        convert_peft_lora_to_quant_lora(
            model,
            quant_order=quant_order,
            fused_lora_qdq=fused_lora_qdq,
        )
        if lora_moe_experts:
            attach_moe_expert_lora(
                model,
                r=int(peft_cfg.r),
                lora_alpha=float(peft_cfg.lora_alpha),
                use_rslora=bool(getattr(peft_cfg, "use_rslora", False)),
                quant_order=quant_order,
            )
        if use_loftq:
            if loftq_mode in ("auto", "self_teacher_safe"):
                resolved_loftq_mode = "subspace" if (self_teacher or lora_merge_before_quant) else "residual"
            else:
                resolved_loftq_mode = loftq_mode
            apply_loftq_init(model, mode=resolved_loftq_mode)  # type: ignore[arg-type]
        ensure_peft_gradient_checkpointing_delegation(model)

    if mtp_config is not None and mtp_config.enabled:
        configure_mtp_trainable_parameters(model, mtp_config)
    model.quant_config = quant_config  # type: ignore[attr-defined]
    return model


class QADTrainer(KDTrainer, QATTrainer):
    """Unified Quantization-Aware Distillation Trainer composing :class:`KDTrainer` and :class:`QATTrainer`.

    MRO: ``QADTrainer -> KDTrainer -> QATTrainer -> transformers.Trainer``
    * ``KDTrainer.compute_loss`` provides chunked zero-logit-allocation Top-K KL / Full KL / LK-Lambda /
      Hybrid CE across online external teacher, zero-VRAM LoRA ``teacher_model="self"``, and offline Top-K shards.
    * ``QATTrainer`` provides ``prepare_qat``, automatic static ``amax`` calibration, FSDP2 + PEFT
      checkpoint gathering, and lossless ``quantizer_state.json`` + ``quant_config.json`` persistence.
    * Optional :class:`MTPQADConfig` enables Online joint Backbone+MTP co-distillation or Offline
      frozen-quantized-backbone multi-step TTT MTP boost.
    """

    def __init__(
        self,
        model: Union[nn.Module, Any] = None,
        args: Any = None,
        *pos_args,
        teacher_model: Optional[Union[nn.Module, str]] = None,
        teacher: Optional[Union[nn.Module, str]] = None,
        distill_config: Optional[DistillationConfig] = None,
        quant_config: Optional[FakeQuantConfig] = None,
        mtp_config: Optional[MTPQADConfig] = None,
        calib_batches: Optional[int] = None,
        quantizer_state_path: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> None:
        if distill_config is None and isinstance(args, QADTrainingArguments):
            distill_config = args.build_distill_config()
        if distill_config is None:
            raise ValueError("QADTrainer requires `distill_config` or `QADTrainingArguments`.")

        if quant_config is None and isinstance(model, nn.Module):
            quant_config = getattr(model, "quant_config", None) or getattr(unwrap_model(model), "quant_config", None)
        if quant_config is None and isinstance(args, QADTrainingArguments):
            quant_config = args.build_quant_config()
        if mtp_config is None and isinstance(args, QADTrainingArguments):
            mtp_config = args.build_mtp_config()
        if calib_batches is None:
            calib_batches = int(getattr(args, "calib_batches", 0) or 0)
        if quantizer_state_path is None:
            quantizer_state_path = getattr(args, "quantizer_state_path", None)

        self.mtp_config: Optional[MTPQADConfig] = mtp_config if (mtp_config and mtp_config.enabled) else None
        self._retain_hidden_for_aux = bool(self.mtp_config is not None and self.mtp_config.mode == "online")
        self._last_student_hidden: Optional[torch.Tensor] = None
        self._last_teacher_hidden: Optional[torch.Tensor] = None

        if self.mtp_config is not None and model is not None:
            base = unwrap_model(model)
            from neural_compressor.torch.distillation.trainer import _core_pretrained_model

            core = _core_pretrained_model(base)
            if getattr(core, "mtp", None) is None:
                attach_native_mtp(base)
            if quant_config is not None:
                ensure_mtp_quant_config(quant_config, self.mtp_config)

        self._last_log_time = time.time()
        self._last_log_step = 0
        self._tokens_since_last_log = 0
        self._peak_reset = False

        super().__init__(
            model=model,
            args=args,
            *pos_args,
            teacher_model=teacher_model,
            teacher=teacher,
            distill_config=distill_config,
            quant_config=quant_config,
            calib_batches=calib_batches,
            quantizer_state_path=quantizer_state_path,
            **kwargs,
        )
        unwrapped_model = unwrap_model(self.model) if model is not None else None
        if self.mtp_config is not None and unwrapped_model is not None:
            configure_mtp_trainable_parameters(unwrapped_model, self.mtp_config)
        has_moe_lora = unwrapped_model is not None and any(
            isinstance(m, QuantFusedMoEExperts) and m.has_lora for m in unwrapped_model.modules()
        )
        self.mode = (
            "lora" if (unwrapped_model is not None and (is_peft_model(unwrapped_model) or has_moe_lora)) else "full"
        )

    def _compute_offline_boost_mtp_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
    ):
        assert self.mtp_config is not None
        input_ids: torch.Tensor = inputs["input_ids"]
        attention_mask: Optional[torch.Tensor] = inputs.get("attention_mask")
        position_ids: Optional[torch.Tensor] = inputs.get("position_ids")
        loss_mask_in: Optional[torch.Tensor] = inputs.get("loss_mask")
        if loss_mask_in is None:
            loss_mask = (
                attention_mask.to(dtype=torch.float32)
                if attention_mask is not None
                else torch.ones_like(input_ids, dtype=torch.float32)
            )
        else:
            loss_mask = loss_mask_in.to(device=input_ids.device, dtype=torch.float32)
        offline_vals: Optional[torch.Tensor] = inputs.get("teacher_topk_values")
        offline_idx: Optional[torch.Tensor] = inputs.get("teacher_topk_indices")
        has_offline_topk = offline_vals is not None and offline_idx is not None

        extra_kwargs = self._extract_extra_model_kwargs(inputs, input_ids.device)
        with torch.no_grad():
            # Student backbone runs WITH fake-quantizers enabled so MTP adapts to real quantized hidden states!
            student_hidden = self._extract_last_hidden_state(
                model, input_ids, attention_mask, position_ids, extra_kwargs
            )
            teacher_hidden: Optional[torch.Tensor] = None
            if not has_offline_topk:
                if self.self_teacher:
                    with _self_teacher_context(model):
                        teacher_hidden = self._extract_last_hidden_state(
                            model, input_ids, attention_mask, position_ids, extra_kwargs
                        )
                elif self.teacher is not None:
                    if self.distill.teacher_device == "cpu":
                        t_ids = input_ids.cpu()
                        t_attn = attention_mask.cpu() if attention_mask is not None else None
                        t_pos = position_ids.cpu() if position_ids is not None else None
                        t_extra = self._extract_extra_model_kwargs(inputs, torch.device("cpu"))
                    else:
                        t_ids, t_attn, t_pos = input_ids, attention_mask, position_ids
                        t_extra = extra_kwargs
                    teacher_hidden = self._extract_last_hidden_state(self.teacher, t_ids, t_attn, t_pos, t_extra)
                else:
                    raise ValueError(
                        "Offline-boost MTP QAD requires `teacher_model` (`nn.Module` or `'self'`) "
                        "or offline Top-K shards (`teacher_topk_values`, `teacher_topk_indices`)."
                    )

        mtp_loss, mtp_metrics = compute_mtp_qad_loss(
            trainer=self,
            model=model,
            student_hidden=student_hidden.detach(),
            teacher_hidden=teacher_hidden,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            loss_mask=loss_mask,
            mtp_config=self.mtp_config,
            chunk_size=self.distill.chunk_size or input_ids.shape[1],
            offline_vals=offline_vals,
            offline_idx=offline_idx,
        )
        self._last_loss_parts = dict(mtp_metrics)
        return (mtp_loss, {"loss": mtp_loss, **mtp_metrics}) if return_outputs else mtp_loss

    def compute_loss(self, model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, **kwargs):
        if model.training and "input_ids" in inputs:
            self._tokens_since_last_log += int(inputs["input_ids"].numel())

        if self.mtp_config is None or not self.mtp_config.enabled:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        if self.mtp_config.mode == "offline_boost":
            return self._compute_offline_boost_mtp_loss(model, inputs, return_outputs=return_outputs)

        # Online Joint Backbone + Native MTP QAD
        base_out = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        backbone_loss, outputs = base_out if return_outputs else (base_out, None)
        student_hidden = self._last_student_hidden
        teacher_hidden = self._last_teacher_hidden
        self._last_student_hidden = None
        self._last_teacher_hidden = None
        assert student_hidden is not None

        input_ids = inputs["input_ids"]
        attn = inputs.get("attention_mask")
        loss_mask_in = inputs.get("loss_mask")
        if loss_mask_in is None:
            loss_mask = (
                attn.to(dtype=torch.float32) if attn is not None else torch.ones_like(input_ids, dtype=torch.float32)
            )
        else:
            loss_mask = loss_mask_in.to(device=input_ids.device, dtype=torch.float32)

        mtp_term, mtp_metrics = compute_mtp_qad_loss(
            trainer=self,
            model=model,
            student_hidden=student_hidden,
            teacher_hidden=teacher_hidden,
            input_ids=input_ids,
            attention_mask=attn,
            position_ids=inputs.get("position_ids"),
            loss_mask=loss_mask,
            mtp_config=self.mtp_config,
            chunk_size=self.distill.chunk_size or input_ids.shape[1],
            offline_vals=inputs.get("teacher_topk_values"),
            offline_idx=inputs.get("teacher_topk_indices"),
        )
        total_loss = backbone_loss + mtp_term
        self._last_loss_parts.update(mtp_metrics)
        self._last_loss_parts["backbone_loss"] = float(backbone_loss.detach())
        if return_outputs:
            if isinstance(outputs, dict):
                outputs.update(mtp_metrics)
                outputs["loss"] = total_loss
            return total_loss, outputs
        return total_loss

    def training_step(self, *args, **kwargs):
        if not self._peak_reset:
            reset_peak_memory(self.args.device)
            self._last_log_time = time.time()
            self._peak_reset = True
        return super().training_step(*args, **kwargs)

    def log(self, logs: dict[str, Any], start_time: Optional[float] = None) -> None:
        now = time.time()
        step = int(self.state.global_step)
        delta = step - self._last_log_step
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        device = self.args.device
        device_name = device_hardware_name(device)
        if delta > 0:
            if self._tokens_since_last_log > 0:
                tokens = self._tokens_since_last_log * world
            else:
                seq = int(getattr(self.args, "seq_length", 0) or 0)
                tokens = (
                    delta * self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps * world * seq
                )
            seconds = max(now - self._last_log_time, 1e-9)
            counts = param_counts(unwrap_model(self.model))
            if self.self_teacher:
                teacher_params = max(counts["params_total"] - counts["params_trainable"], 0)
            elif self.teacher is not None:
                teacher_params = param_counts(unwrap_model(self.teacher))["params_total"]
            else:
                teacher_params = 0
            perf = tflops_and_mfu(
                tokens=tokens,
                step_seconds=seconds,
                params=counts["params_total"],
                mode=self.mode,
                teacher_params=teacher_params,
                device_name=device_name,
                world_size=world,
                recompute=bool(
                    self.args.gradient_checkpointing
                    or (self.args.fsdp_config or {}).get("activation_checkpointing", False)
                ),
            )
            logs.update(
                {
                    "tokens": float(tokens),
                    "tokens_per_s": tokens / seconds,
                    "step_s": seconds / delta,
                    **counts,
                    **{key: value for key, value in perf.items() if value is not None},
                }
            )
            self._tokens_since_last_log = 0
        memory = memory_report(device)
        logs["peak_gib"] = memory["peak"] / (1024**3)
        logs["alloc_gib"] = memory["allocated"] / (1024**3)
        logs.update(self._last_loss_parts)
        self._last_log_time, self._last_log_step = now, step
        super().log(logs, start_time=start_time)


__all__ = ["QADTrainer", "prepare_qad_model"]
