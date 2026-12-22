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
"""Multimodal VLM QAD entry point for Qwen3.5 / Qwen3.6 / Qwen3.8 (Dense & 3D MoE).

Supports:
* **Mode A (`--vlm_mode frozen_vit`)**: Frozen BF16 Vision Tower + Merger, MXFP4+FP8 LLM QAD.
* **Mode B (`--vlm_mode joint_vit_llm`)**: Joint Static FP8 Vision Blocks + BF16 Merger +
  MXFP4+FP8 LLM QAD + Cross-Modal Visual Feature Alignment (`cosine_mse`).
* Optional Phase-2 algorithms (`--use_loftq`, `--lwc`, `--learnable_amax`, `--fused_lora_qdq`,
  `--hadamard_block_size`) and Native Multi-Token Prediction (`--enable_mtp`).

Example 4x GPU FSDP2 invocation:
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \\
        examples/pytorch/vlm/qad/train_vlm_qad.py \\
        --model_name_or_path /home/kaokaolv/models/Qwen3.8-27B \\
        --vlm_mode joint_vit_llm --use_lora --lora_r 16 --lora_alpha 32 \\
        --use_loftq --lwc --learnable_amax --vision_align_weight 0.2 \\
        --synthetic_samples 32 --max_steps 10 --per_device_train_batch_size 1 \\
        --fsdp "full_shard auto_wrap" --output_dir /tmp/vlm_qwen38_27b_mode_b
"""

from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoProcessor, HfArgumentParser

from neural_compressor.torch.algorithms.fake_quant.trainer import unwrap_model
from neural_compressor.torch.export import export_hf_checkpoint
from neural_compressor.torch.qad import (
    QADTrainingArguments,
    StopAfterSteps,
    VLMQADCollator,
    VLMQADConfig,
    VLMQADTrainer,
    decoder_layer_class_names,
    prepare_vlm_qad_model,
)


@dataclass
class VLMModelDataArguments:
    """CLI parameters for Multimodal VLM QAD."""

    model_name_or_path: str = field(
        default="/home/kaokaolv/models/Qwen3.8-27B",
        metadata={"help": "Path or HF ID of a Qwen3.5 / Qwen3.6 / Qwen3.8 VLM checkpoint."},
    )
    model_dtype: str = field(
        default="bfloat16",
        metadata={"help": "Parameter dtype ('bfloat16', 'float16', or 'float32')."},
    )
    vlm_mode: str = field(
        default="frozen_vit",
        metadata={"help": "VLM QAD mode: 'frozen_vit' (Mode A) or 'joint_vit_llm' (Mode B)."},
    )
    keep_merger_bf16: bool = field(
        default=True,
        metadata={"help": "Keep visual.merger linear projections in BF16 during Mode B."},
    )
    train_merger: bool = field(
        default=True,
        metadata={"help": "Train visual.merger parameters/LoRA during Mode B."},
    )
    vision_align_weight: float = field(
        default=0.2,
        metadata={"help": "Weight for post-merger visual token feature alignment loss in Mode B."},
    )
    vision_align_loss_type: str = field(
        default="cosine_mse",
        metadata={"help": "Visual feature alignment loss: 'cosine', 'mse', or 'cosine_mse'."},
    )
    jsonl_data_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional JSONL file with {'messages': ..., 'images': [...]} VLM conversations."},
    )
    synthetic_samples: int = field(
        default=32,
        metadata={"help": "Number of deterministic procedural visual-reasoning samples when jsonl_data_path is unset."},
    )
    image_size: int = field(
        default=128,
        metadata={"help": "Procedural image resolution (multiple of 32 for patch_size=16, spatial_merge_size=2)."},
    )
    use_lora: bool = field(
        default=True,
        metadata={"help": "Enable PEFT LoRA + 3D MoE LoRA for zero-VRAM self-teacher VLM QAD."},
    )
    lora_r: int = field(default=16, metadata={"help": "LoRA rank r."})
    lora_alpha: int = field(default=32, metadata={"help": "LoRA scaling alpha."})
    lora_dropout: float = field(default=0.0, metadata={"help": "LoRA dropout."})
    export_after_train: bool = field(
        default=True,
        metadata={"help": "Export full VLM checkpoint (compressed-tensors or bf16) to <output_dir>/exported."},
    )


def _render_procedural_chart_image(idx: int, size: int = 128) -> tuple[Image.Image, str, str]:
    """Generate a deterministic geometric/bar-chart image + grounded VQA prompt & answer."""
    palettes = [
        ((240, 245, 252), (46, 112, 201), (222, 82, 70), "blue", "red"),
        ((250, 246, 238), (44, 158, 105), (230, 148, 36), "green", "orange"),
        ((244, 242, 250), (122, 74, 196), (48, 162, 184), "purple", "teal"),
        ((246, 248, 244), (198, 62, 112), (72, 116, 56), "magenta", "olive"),
    ]
    bg, c1, c2, name1, name2 = palettes[idx % len(palettes)]
    img = Image.new("RGB", (size, size), color=bg)
    draw = ImageDraw.Draw(img)

    h1 = int(size * (0.35 + 0.45 * (((idx * 7 + 3) % 11) / 10.0)))
    h2 = int(size * (0.25 + 0.55 * (((idx * 5 + 8) % 11) / 10.0)))
    w_bar = max(12, size // 5)
    x1 = size // 5
    x2 = size - x1 - w_bar
    draw.rectangle([x1, size - h1 - 8, x1 + w_bar, size - 8], fill=c1, outline=(30, 30, 30))
    draw.rectangle([x2, size - h2 - 8, x2 + w_bar, size - 8], fill=c2, outline=(30, 30, 30))
    for g_y in range(16, size - 8, max(16, size // 4)):
        draw.line([(8, g_y), (size - 8, g_y)], fill=(195, 200, 208), width=1)

    taller = name1 if h1 >= h2 else name2
    ratio = round(max(h1, h2) / max(min(h1, h2), 1), 2)
    question = (
        f"Inspect the two vertical bars ({name1} on the left and {name2} on the right). "
        "Which bar is taller, and what is the approximate height ratio between the taller and shorter bar?"
    )
    answer = (
        f"In the chart, the {name1} bar on the left has pixel height {h1} and the {name2} bar on the right "
        f"has pixel height {h2}. Therefore, the {taller} bar is taller with a height ratio of approximately {ratio}:1."
    )
    return img, question, answer


def _find_vision_span_end(item: dict[str, torch.Tensor], processor: Any) -> int:
    """Return 1-past-the-end token index of the visual placeholder span (including vision_end if present)."""
    vis_end = 0
    input_ids = item["input_ids"]
    if "mm_token_type_ids" in item:
        nz = (item["mm_token_type_ids"] != 0).nonzero(as_tuple=False)
        if nz.numel() > 0:
            vis_end = max(vis_end, int(nz[-1].item()) + 1)
    tok = getattr(processor, "tokenizer", None)
    for obj in (processor, tok):
        if obj is None:
            continue
        for attr in ("image_token_id", "vision_end_token_id"):
            tid = getattr(obj, attr, None)
            if isinstance(tid, int) and tid >= 0:
                hits = (input_ids == tid).nonzero(as_tuple=False)
                if hits.numel() > 0:
                    vis_end = max(vis_end, int(hits[-1].item()) + 1)
    if vis_end < input_ids.shape[0] and tok is not None:
        ve_id = getattr(tok, "vision_end_token_id", None) or getattr(processor, "vision_end_token_id", None)
        if isinstance(ve_id, int) and int(input_ids[vis_end].item()) == ve_id:
            vis_end += 1
    return vis_end


class ProceduralVLMDataset(Dataset):
    """Deterministic pre-tokenized image+text VQA dataset exercising ViT + Merger + LLM."""

    def __init__(
        self, processor: Any, num_samples: int = 32, image_size: int = 128, max_text_tokens: int = 256
    ) -> None:
        self.items: list[dict[str, torch.Tensor]] = []
        aligned_size = max(32, int(math.ceil(image_size / 32.0) * 32))
        for i in range(num_samples):
            img, question, answer = _render_procedural_chart_image(i, size=aligned_size)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": question},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": answer}],
                },
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            encoded = processor(text=[text], images=[img], return_tensors="pt")
            item: dict[str, torch.Tensor] = {
                "input_ids": encoded["input_ids"][0],
                "attention_mask": encoded["attention_mask"][0],
                "pixel_values": encoded["pixel_values"],
                "image_grid_thw": encoded["image_grid_thw"],
            }
            if "mm_token_type_ids" in encoded:
                item["mm_token_type_ids"] = encoded["mm_token_type_ids"][0]
            if item["input_ids"].shape[0] > max_text_tokens:
                vis_end = _find_vision_span_end(item, processor)
                if max_text_tokens <= vis_end:
                    raise ValueError(
                        f"max_text_tokens={max_text_tokens} cuts into or leaves zero text tokens after the "
                        f"visual placeholder span (vis_end={vis_end}); increase --seq_length or reduce --image_size."
                    )
                item["input_ids"] = item["input_ids"][:max_text_tokens]
                item["attention_mask"] = item["attention_mask"][:max_text_tokens]
                if "mm_token_type_ids" in item:
                    item["mm_token_type_ids"] = item["mm_token_type_ids"][:max_text_tokens]
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


class JsonlVLMDataset(Dataset):
    """JSONL multimodal conversation dataset (`{'messages': [...], 'images': ['path.png']}`)."""

    def __init__(self, jsonl_path: str, processor: Any) -> None:
        self.processor = processor
        root = Path(jsonl_path).resolve().parent
        self.records: list[dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    rec["_root"] = root
                    self.records.append(rec)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        imgs = []
        for p in rec.get("images", []):
            img_path = Path(p) if Path(p).is_absolute() else (rec["_root"] / p)
            imgs.append(Image.open(img_path).convert("RGB"))
        text = self.processor.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False)
        enc = self.processor(text=[text], images=imgs or None, return_tensors="pt")
        out: dict[str, torch.Tensor] = {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
        }
        if "mm_token_type_ids" in enc:
            out["mm_token_type_ids"] = enc["mm_token_type_ids"][0]
        if "pixel_values" in enc:
            out["pixel_values"] = enc["pixel_values"]
            out["image_grid_thw"] = enc["image_grid_thw"]
        return out


def _resolve_vlm_checkpoint_dir(path: str) -> Path:
    local = Path(path)
    if local.exists():
        return local
    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        repo_id=path,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "chat_template*"],
    )
    return Path(snap)


def load_qwen_vlm(path: str, *, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Memory-bounded shard-by-shard VLM loader supporting Dense Qwen3.5/3.8 and 3D MoE Qwen3.6."""
    from safetensors import safe_open

    root = _resolve_vlm_checkpoint_dir(path)
    cfg = AutoConfig.from_pretrained(str(root))
    text_cfg = getattr(cfg, "text_config", cfg)
    model_type = str(getattr(cfg, "model_type", ""))
    is_moe = "moe" in model_type or int(getattr(text_cfg, "num_experts", 0) or 0) > 0

    if is_moe:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration as VLMCls

        text_cfg._experts_implementation = "grouped_mm"
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration as VLMCls

    with torch.device("meta"):
        model = VLMCls(cfg)
    model = model.to_empty(device="cpu")

    index_file = root / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(
            {
                root / shard_name
                for key, shard_name in weight_map.items()
                if key.startswith("model.visual.")
                or key.startswith("model.language_model.")
                or key.startswith("lm_head.")
            }
        )
    else:
        shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found under {root} (resolved from {path!r}).")

    loaded_keys: set[str] = set()
    for shard in shards:
        shard_state: dict[str, torch.Tensor] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if (
                    key.startswith("model.visual.")
                    or key.startswith("model.language_model.")
                    or key.startswith("lm_head.")
                ):
                    t = handle.get_tensor(key)
                    shard_state[key] = t.to(dtype) if t.is_floating_point() else t
                    loaded_keys.add(key)
        if shard_state:
            model.load_state_dict(shard_state, strict=False, assign=True)
        del shard_state
        gc.collect()

    for param in model.parameters():
        param._is_hf_initialized = True
    for name, buf in model.named_buffers():
        if name in loaded_keys:
            buf._is_hf_initialized = True
    model.initialize_weights()
    return model


def run_vlm_training(argv: Optional[list[str]] = None) -> VLMQADTrainer:
    parser = HfArgumentParser((VLMModelDataArguments, QADTrainingArguments))
    vlm_args, training_args = parser.parse_args_into_dataclasses(argv)
    training_args.remove_unused_columns = False
    if not training_args.report_to:
        training_args.report_to = []

    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        if world > 1 and not dist.is_initialized():
            dist.init_process_group("nccl")

    dtype_map = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[vlm_args.model_dtype.lower()]

    student = load_qwen_vlm(vlm_args.model_name_or_path, dtype=dtype)

    if training_args.fsdp and isinstance(training_args.fsdp_config, dict):
        fsdp_ver = training_args.fsdp_config.pop("fsdp_version", None)
        training_args.fsdp_config.setdefault("version", int(fsdp_ver) if fsdp_ver is not None else 2)
        training_args.fsdp_config.setdefault("reshard_after_forward", True)
        if not training_args.gradient_checkpointing:
            training_args.fsdp_config.setdefault("activation_checkpointing", True)
        if not training_args.fsdp_config.get("transformer_layer_cls_to_wrap"):
            layer_cls = [c for c in decoder_layer_class_names(student) if "Vision" not in c]
            if layer_cls:
                training_args.fsdp_config["transformer_layer_cls_to_wrap"] = layer_cls
        if hasattr(training_args, "_process_fsdp_args"):
            training_args.fsdp_plugin_args = training_args._process_fsdp_args()

    vlm_cfg = VLMQADConfig(
        mode=vlm_args.vlm_mode,  # type: ignore[arg-type]
        keep_merger_bf16=vlm_args.keep_merger_bf16,
        train_merger=vlm_args.train_merger,
        vision_align_weight=vlm_args.vision_align_weight if vlm_args.vlm_mode == "joint_vit_llm" else 0.0,
        vision_align_loss_type=vlm_args.vision_align_loss_type,  # type: ignore[arg-type]
    )
    mtp_cfg = training_args.build_mtp_config()
    distill_cfg = training_args.build_distill_config()

    need_online_teacher = (
        (distill_cfg.loss != "ce" and distill_cfg.kd_weight > 0.0)
        or bool(mtp_cfg and mtp_cfg.enabled)
        or (vlm_cfg.mode == "joint_vit_llm" and vlm_cfg.vision_align_weight > 0.0)
    )
    use_self_teacher = bool(
        vlm_args.use_lora
        and (
            distill_cfg.teacher == "self"
            or (training_args.teacher_model_name_or_path in (None, "self") and distill_cfg.teacher_device == "self")
        )
    )
    if not need_online_teacher:
        teacher_model: Any = None
    elif use_self_teacher:
        teacher_model = "self"
    else:
        teacher_path = (
            training_args.teacher_model_name_or_path
            if training_args.teacher_model_name_or_path not in (None, "", "self")
            else vlm_args.model_name_or_path
        )
        teacher_model = load_qwen_vlm(teacher_path, dtype=dtype)

    lora_cfg = (
        {
            "r": vlm_args.lora_r,
            "lora_alpha": vlm_args.lora_alpha,
            "lora_dropout": vlm_args.lora_dropout,
            "bias": "none",
        }
        if vlm_args.use_lora
        else None
    )

    resolved_base_dir = _resolve_vlm_checkpoint_dir(vlm_args.model_name_or_path)
    hadamard_bs = int(training_args.hadamard_block_size) if int(training_args.hadamard_block_size) > 0 else None
    student = prepare_vlm_qad_model(
        student,
        vlm_cfg,
        lora_config=lora_cfg,
        lora_merge_before_quant=training_args.lora_merge_before_quant,
        fused_lora_qdq=training_args.fused_lora_qdq,
        use_loftq=training_args.use_loftq,
        loftq_mode=training_args.loftq_mode,
        self_teacher=use_self_teacher,
        mtp_config=mtp_cfg,
        checkpoint_path=resolved_base_dir,
        lwc=training_args.lwc,
        learnable_amax=training_args.learnable_amax,
        hadamard_block_size=hadamard_bs,
    )

    processor = AutoProcessor.from_pretrained(str(resolved_base_dir))
    if vlm_args.jsonl_data_path:
        dataset: Dataset = JsonlVLMDataset(vlm_args.jsonl_data_path, processor)
    else:
        dataset = ProceduralVLMDataset(
            processor,
            num_samples=vlm_args.synthetic_samples,
            image_size=vlm_args.image_size,
            max_text_tokens=int(training_args.seq_length or 512),
        )

    if int(training_args.calib_batches or 0) <= 0:
        training_args.calib_batches = 4

    callbacks = []
    if training_args.stop_after_steps and training_args.stop_after_steps > 0:
        callbacks.append(StopAfterSteps(training_args.stop_after_steps))

    trainer = VLMQADTrainer(
        model=student,
        args=training_args,
        vlm_config=vlm_cfg,
        teacher_model=teacher_model,
        distill_config=distill_cfg,
        mtp_config=mtp_cfg,
        train_dataset=dataset,
        data_collator=VLMQADCollator(processor=processor),
        callbacks=callbacks,
    )
    trainer.train()

    if vlm_args.export_after_train and training_args.export_format != "none":
        export_fmt = "bf16" if training_args.export_format == "bf16_qdq" else "compressed_tensors"
        export_dir = Path(training_args.output_dir) / "exported"
        export_hf_checkpoint(
            unwrap_model(trainer.model),
            export_dir,
            export_format=export_fmt,  # type: ignore[arg-type]
            quant_config=trainer.quant_config,
            base_model_path=resolved_base_dir,
            keep_vision=True,
        )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    return trainer


if __name__ == "__main__":
    run_vlm_training()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
