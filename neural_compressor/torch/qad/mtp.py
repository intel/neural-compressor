# Copyright (c) 2026 Intel Corporation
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
"""Native Multi-Token Prediction (MTP) QAD module, loader, and co-distillation / boost losses.

Supports:
* Exact HuggingFace / vLLM ``Qwen3_5MTP`` & ``Qwen3_5MoeMTP`` architecture (zero-centered
  ``Qwen3_5RMSNorm`` ``pre_fc_norm_embedding`` + ``pre_fc_norm_hidden``, BF16 ``mtp.fc``,
  ``full_attention`` ``mtp.layers.0`` Dense or 256-expert 3D MoE + ``shared_expert``, and ``mtp.norm``).
* **Mode 1 — Online Joint Backbone + MTP Co-Distillation** (``mode="online"``): trains the
  quantized backbone and quantized MTP head jointly in one loop so quantized backbone hidden
  states and the MTP drafter co-adapt simultaneously.
* **Mode 2 — Offline Frozen-Quantized-Backbone MTP Boost** (``mode="offline_boost"``): freezes
  the fake-quantized student backbone (keeping its quantizers active so MTP observes true
  quantized hidden states) and trains only ``model.mtp`` with optional multi-step speculative
  Training-Time-Test (``mtp_ttt_steps >= 1``) rollouts and Leviathan-Kalman ``lk_lambda`` loss.
"""

from __future__ import annotations

import copy
import gc
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn

from neural_compressor.torch.algorithms.fake_quant import FakeQuantConfig
from neural_compressor.torch.distillation.losses import (
    full_vocab_kl,
    lk_lambda_from_topk,
    lk_lambda_topk_loss,
    topk_kl,
    topk_kl_from_topk,
)
from neural_compressor.torch.distillation.trainer import (
    _core_pretrained_model,
    _self_teacher_context,
    _unwrap_model,
)
from neural_compressor.torch.utils import logger

MTPMode = Literal["online", "offline_boost"]
MTPLossType = Literal["lk_lambda", "topk_kl", "kl"]


@dataclass
class MTPQADConfig:
    """Configuration for Native Multi-Token Prediction (MTP) Quantization-Aware Distillation."""

    enabled: bool = False
    mode: MTPMode = "online"
    mtp_loss_weight: float = 0.5
    mtp_loss_type: MTPLossType = "lk_lambda"
    mtp_lk_lambda: float = 0.5
    mtp_top_k: int = 4096
    mtp_temperature: float = 1.0
    mtp_reverse_kl: bool = False
    mtp_ttt_steps: int = 1
    mtp_decay_factor: float = 0.8
    mix_hidden_states: bool = False
    detach_backbone_hidden: bool = False
    quantize_mtp_layers: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("online", "offline_boost"):
            raise ValueError(f"MTPQADConfig.mode must be 'online' or 'offline_boost', got {self.mode!r}")
        if self.mtp_loss_type not in ("lk_lambda", "topk_kl", "kl"):
            raise ValueError(
                f"MTPQADConfig.mtp_loss_type must be 'lk_lambda', 'topk_kl', or 'kl', got {self.mtp_loss_type!r}"
            )
        if self.mtp_ttt_steps < 1:
            raise ValueError(f"mtp_ttt_steps must be >= 1, got {self.mtp_ttt_steps}")
        if self.mtp_top_k <= 0:
            raise ValueError(f"mtp_top_k must be > 0, got {self.mtp_top_k}")
        if self.mtp_temperature <= 0:
            raise ValueError(f"mtp_temperature must be > 0, got {self.mtp_temperature}")


def _resolve_qwen35_mtp_classes(text_config: Any):
    """Return ``(DecoderLayerCls, RMSNormCls, RotaryEmbCls, create_causal_mask, is_moe)``."""
    num_experts = int(getattr(text_config, "num_experts", 0) or 0)
    model_type = str(getattr(text_config, "model_type", ""))
    is_moe = num_experts > 0 or "moe" in model_type
    if is_moe:
        mod = importlib.import_module("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
        return (
            mod.Qwen3_5MoeDecoderLayer,
            mod.Qwen3_5MoeRMSNorm,
            mod.Qwen3_5MoeTextRotaryEmbedding,
            mod.create_causal_mask,
            True,
        )
    mod = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    return (
        mod.Qwen3_5DecoderLayer,
        mod.Qwen3_5RMSNorm,
        mod.Qwen3_5TextRotaryEmbedding,
        mod.create_causal_mask,
        False,
    )


def _format_qwen35_positions(
    position_ids: Optional[torch.Tensor],
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(text_position_ids [B, S], mrope_position_ids [3, B, S])`` matching ``Qwen3_5TextModel``."""
    if position_ids is None:
        base = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).expand(4, batch_size, seq_len)
        return base[0], base[1:]
    if position_ids.ndim == 2:
        pos4 = position_ids.to(device=device, dtype=torch.long).unsqueeze(0).expand(4, batch_size, seq_len)
        return pos4[0], pos4[1:]
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        pos4 = position_ids.to(device=device, dtype=torch.long)
        return pos4[0], pos4[1:]
    if position_ids.ndim == 3 and position_ids.shape[0] == 3:
        pos3 = position_ids.to(device=device, dtype=torch.long)
        return pos3[0], pos3
    raise ValueError(f"Unsupported position_ids shape for Qwen35NativeMTPModule: {tuple(position_ids.shape)}")


class Qwen35NativeMTPModule(nn.Module):
    """Native ``mtp.*`` predictor matching HuggingFace checkpoints and ``vllm/qwen3_5_mtp.py``."""

    def __init__(self, config: Any, *, num_mtp_layers: Optional[int] = None) -> None:
        super().__init__()
        text_cfg = getattr(config, "text_config", None) or config
        DecoderLayerCls, RMSNormCls, RotaryEmbCls, create_causal_mask, is_moe = _resolve_qwen35_mtp_classes(text_cfg)

        self.is_moe = is_moe
        self._create_causal_mask = create_causal_mask
        self.hidden_size = int(text_cfg.hidden_size)
        self.num_mtp_layers = int(
            num_mtp_layers if num_mtp_layers is not None else (getattr(text_cfg, "mtp_num_hidden_layers", 1) or 1)
        )
        eps = float(getattr(text_cfg, "rms_norm_eps", 1e-6))

        mtp_cfg = copy.deepcopy(text_cfg)
        mtp_cfg.num_hidden_layers = self.num_mtp_layers
        mtp_cfg.layer_types = ["full_attention"] * self.num_mtp_layers
        if is_moe:
            mtp_cfg._experts_implementation = "grouped_mm"
        if getattr(mtp_cfg, "_attn_implementation", None) is None:
            mtp_cfg._attn_implementation = "sdpa"
        self.mtp_config = mtp_cfg

        self.fc = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False)
        self.pre_fc_norm_embedding = RMSNormCls(self.hidden_size, eps=eps)
        self.pre_fc_norm_hidden = RMSNormCls(self.hidden_size, eps=eps)
        self.layers = nn.ModuleList([DecoderLayerCls(mtp_cfg, idx) for idx in range(self.num_mtp_layers)])
        self.norm = RMSNormCls(self.hidden_size, eps=eps)
        self.rotary_emb = RotaryEmbCls(config=mtp_cfg)

        if not self.fc.weight.is_meta:
            std = float(getattr(mtp_cfg, "initializer_range", 0.02))
            for mod in self.layers.modules():
                for pname in ("gate_up_proj", "down_proj"):
                    param = getattr(mod, pname, None)
                    if isinstance(param, nn.Parameter) and param.ndim == 3:
                        nn.init.normal_(param, mean=0.0, std=std)

    def _reinit_rotary_emb(self, device: torch.device) -> None:
        """Deterministically rebuild ``rotary_emb`` buffers (e.g. after ``meta -> to_empty``)."""
        _, _, RotaryEmbCls, _, _ = _resolve_qwen35_mtp_classes(self.mtp_config)
        self.rotary_emb = RotaryEmbCls(config=self.mtp_config).to(device=device)

    def _ensure_rope_on_device(self, device: torch.device) -> None:
        inv_freq = getattr(self.rotary_emb, "inv_freq", None)
        if inv_freq is None or inv_freq.is_meta or not torch.isfinite(inv_freq).all():
            self._reinit_rotary_emb(device)
            return
        if inv_freq.device != device:
            self.rotary_emb = self.rotary_emb.to(device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if inputs_embeds.shape[:2] != hidden_states.shape[:2]:
            raise ValueError(
                f"MTP inputs_embeds {tuple(inputs_embeds.shape)} and hidden_states {tuple(hidden_states.shape)} "
                "must match along (batch, seq_len)."
            )
        ref_w = getattr(self.fc, "weight", None)
        if isinstance(ref_w, torch.Tensor) and ref_w.is_floating_point() and not hasattr(ref_w, "full_tensor"):
            target_dtype = ref_w.dtype
            if inputs_embeds.dtype != target_dtype:
                inputs_embeds = inputs_embeds.to(dtype=target_dtype)
            if hidden_states.dtype != target_dtype:
                hidden_states = hidden_states.to(dtype=target_dtype)
        elif inputs_embeds.dtype != hidden_states.dtype:
            inputs_embeds = inputs_embeds.to(dtype=hidden_states.dtype)

        normed_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        normed_hidden = self.pre_fc_norm_hidden(hidden_states)
        x = self.fc(torch.cat([normed_embeds, normed_hidden], dim=-1))

        bsz, seq_len, _ = x.shape
        self._ensure_rope_on_device(x.device)
        text_pos, mrope_pos = _format_qwen35_positions(position_ids, bsz, seq_len, x.device)
        pos_emb = self.rotary_emb(x, mrope_pos)
        causal_mask = self._create_causal_mask(
            config=self.mtp_config,
            inputs_embeds=x,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=text_pos,
        )

        layer = self.layers[int(spec_step_idx) % self.num_mtp_layers]
        out = layer(
            x,
            position_embeddings=pos_emb,
            attention_mask=causal_mask,
            position_ids=text_pos,
            past_key_values=None,
            use_cache=False,
        )
        if isinstance(out, tuple):
            out = out[0]
        return self.norm(out)


def _looks_like_hf_repo_id(path_or_repo: Union[str, Path]) -> bool:
    if not isinstance(path_or_repo, str):
        return False
    s = path_or_repo.strip()
    if not s or s.startswith(("/", "./", "../", "~")) or s.endswith(".safetensors"):
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(p) for p in parts)


def _resolve_mtp_checkpoint_root(checkpoint_path: Optional[Union[str, Path]]) -> Optional[Path]:
    """Resolve a local path or HuggingFace Hub repo ID containing ``mtp.*`` weights."""
    if checkpoint_path is None:
        return None
    local = Path(checkpoint_path)
    if local.exists():
        return local
    if not _looks_like_hf_repo_id(checkpoint_path):
        return None
    repo_id = str(checkpoint_path).strip()
    try:
        from huggingface_hub import hf_hub_download, snapshot_download

        try:
            idx_local = Path(
                hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json")  # nosec B615
            )
            wmap = json.loads(idx_local.read_text(encoding="utf-8")).get("weight_map", {})
            mtp_shard_names = sorted({s for k, s in wmap.items() if k.startswith("mtp.")})
            if not mtp_shard_names:
                return idx_local.parent
            snap_dir = snapshot_download(  # nosec B615
                repo_id=repo_id,
                allow_patterns=["model.safetensors.index.json", *mtp_shard_names],
            )
            return Path(snap_dir)
        except Exception:
            snap_dir = snapshot_download(  # nosec B615
                repo_id=repo_id,
                allow_patterns=["model.safetensors.index.json", "*.safetensors"],
            )
            return Path(snap_dir)
    except Exception as exc:
        logger.warning(f"[MTP] Could not resolve Hub checkpoint {repo_id!r} for MTP weights: {exc}")
        return None


def has_mtp_weights_in_checkpoint(checkpoint_path: Union[str, Path]) -> bool:
    """Return True if ``checkpoint_path`` (local path or HF Hub repo ID) contains ``mtp.*`` keys."""
    from safetensors import safe_open

    root = _resolve_mtp_checkpoint_root(checkpoint_path)
    if root is None or not root.exists():
        return False
    idx_file = root / "model.safetensors.index.json"
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        return any(k.startswith("mtp.") for k in wmap)
    shards = [root] if root.is_file() else sorted(root.glob("*.safetensors"))
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            if any(k.startswith("mtp.") for k in handle.keys()):
                return True
    return False


def attach_native_mtp(
    model: nn.Module,
    checkpoint_path: Optional[Union[str, Path]] = None,
    *,
    dtype: Optional[torch.dtype] = None,
    strict: bool = True,
) -> Qwen35NativeMTPModule:
    """Attach :class:`Qwen35NativeMTPModule` at ``core_model.mtp`` and stream ``mtp.*`` weights if present."""
    from safetensors import safe_open

    core = _core_pretrained_model(model)
    existing = getattr(core, "mtp", None)
    if isinstance(existing, Qwen35NativeMTPModule):
        return existing

    sample_param = next(core.parameters(), None)
    resolved_dtype = dtype or (sample_param.dtype if sample_param is not None else torch.bfloat16)
    target_device = (
        sample_param.device if (sample_param is not None and not sample_param.is_meta) else torch.device("cpu")
    )

    ckpt_root = _resolve_mtp_checkpoint_root(checkpoint_path)
    has_ckpt_mtp = ckpt_root is not None and has_mtp_weights_in_checkpoint(ckpt_root)

    if has_ckpt_mtp:
        assert ckpt_root is not None
        with torch.device("meta"):
            mtp_mod = Qwen35NativeMTPModule(core.config)
        mtp_mod = mtp_mod.to_empty(device="cpu")

        idx_file = ckpt_root / "model.safetensors.index.json"
        if idx_file.is_file():
            wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            mtp_shards = sorted({ckpt_root / s for k, s in wmap.items() if k.startswith("mtp.")})
        else:
            mtp_shards = [ckpt_root] if ckpt_root.is_file() else sorted(ckpt_root.glob("*.safetensors"))

        mtp_state: dict[str, torch.Tensor] = {}
        for shard in mtp_shards:
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key.startswith("mtp."):
                        sub_key = key[len("mtp.") :]
                        tensor = handle.get_tensor(key)
                        if tensor.is_floating_point():
                            tensor = tensor.to(dtype=resolved_dtype)
                        mtp_state[sub_key] = tensor
        missing, unexpected = mtp_mod.load_state_dict(mtp_state, strict=strict, assign=True)
        if missing or unexpected:
            logger.warning(f"[MTP] load_state_dict missing={missing}, unexpected={unexpected}")
        del mtp_state
        gc.collect()
        mtp_mod._reinit_rotary_emb(torch.device("cpu"))
        for p in mtp_mod.parameters():
            p._is_hf_initialized = True
        if target_device.type != "cpu":
            mtp_mod = mtp_mod.to(device=target_device)
    else:
        mtp_mod = Qwen35NativeMTPModule(core.config).to(device=target_device, dtype=resolved_dtype)

    core.mtp = mtp_mod
    # Ensure FSDP2 / Accelerate auto-wrap sees the MTP decoder layer class if needed
    layer_cls_name = type(mtp_mod.layers[0]).__name__
    no_split = getattr(core, "_no_split_modules", None)
    if isinstance(no_split, list) and layer_cls_name not in no_split:
        no_split.append(layer_cls_name)

    logger.info(
        f"[MTP] Attached Qwen35NativeMTPModule (is_moe={mtp_mod.is_moe}, layers={mtp_mod.num_mtp_layers}, "
        f"loaded_from_ckpt={has_ckpt_mtp})"
    )
    return mtp_mod


def ensure_mtp_quant_config(quant_config: FakeQuantConfig, mtp_config: MTPQADConfig) -> FakeQuantConfig:
    """Enforce vLLM/ModelOpt MTP quantization rules on ``quant_config`` in-place.

    * ``mtp.fc`` is ALWAYS kept in BF16 (``re:.*mtp\\.fc.*`` in ``ignore``).
    * When ``mtp_config.quantize_mtp_layers`` is True, removes broad ``mtp`` ignore patterns so
      ``mtp.layers.0.*`` receives the exact same MXFP4+FP8 scheme as backbone layers.
    """
    broad_mtp_ignores = {"re:^mtp\\..*", "re:.*mtp.*", "mtp"}
    if mtp_config.quantize_mtp_layers:
        quant_config.ignore = [p for p in quant_config.ignore if p not in broad_mtp_ignores]
        quant_config.quantize_mtp = True
    else:
        if "re:.*mtp\\..*" not in quant_config.ignore and "re:^mtp\\..*" not in quant_config.ignore:
            quant_config.ignore.append("re:.*mtp\\..*")
    if "re:.*mtp\\.fc.*" not in quant_config.ignore:
        quant_config.ignore.append("re:.*mtp\\.fc.*")
    return quant_config


def configure_mtp_trainable_parameters(model: nn.Module, mtp_config: MTPQADConfig) -> dict[str, int]:
    """Configure parameter ``requires_grad`` flags for ``online`` vs ``offline_boost`` MTP QAD."""
    if not mtp_config.enabled:
        return {"mtp_trainable": 0, "backbone_trainable": 0}

    has_mtp_lora = any((".mtp." in f".{n}") and ("lora_" in n) for n, _ in model.named_parameters())
    mtp_trainable = 0
    backbone_trainable = 0

    for name, param in model.named_parameters():
        dotted = f".{name}"
        in_mtp = ".mtp." in dotted
        if mtp_config.mode == "offline_boost":
            if not in_mtp:
                param.requires_grad_(False)
                continue
            if has_mtp_lora:
                keep = ("lora_" in name) or name.endswith(".amax") or name.endswith(".lwc_alpha")
                param.requires_grad_(keep)
            else:
                param.requires_grad_(param.is_floating_point())
        if param.requires_grad:
            if in_mtp:
                mtp_trainable += param.numel()
            else:
                backbone_trainable += param.numel()

    logger.info(
        f"[MTP] mode={mtp_config.mode}: mtp_trainable={mtp_trainable:,}, backbone_trainable={backbone_trainable:,}"
    )
    return {"mtp_trainable": mtp_trainable, "backbone_trainable": backbone_trainable}


def _module_has_sharded_params(mod: Optional[nn.Module]) -> bool:
    if mod is None:
        return False
    for p in mod.parameters():
        if hasattr(p, "full_tensor") or hasattr(p, "ds_id"):
            return True
    return False


def run_mtp_step(
    wrapped_model: nn.Module,
    hidden_states: torch.Tensor,
    next_input_ids: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    spec_step_idx: int = 0,
    next_inputs_embeds: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute one step of ``core.mtp`` safely across single-GPU, DDP, and FSDP2 ``DTensor`` sharding."""
    core = _core_pretrained_model(wrapped_model)
    mtp_mod = getattr(core, "mtp", None)
    if not isinstance(mtp_mod, nn.Module):
        raise RuntimeError(f"{type(core).__name__} has no attached `.mtp` module; call `attach_native_mtp()` first.")

    embed_tokens = core.get_input_embeddings() if hasattr(core, "get_input_embeddings") else None
    needs_redirect = _module_has_sharded_params(mtp_mod) or (
        next_inputs_embeds is None and _module_has_sharded_params(embed_tokens)
    )

    def _compute(h_in: torch.Tensor, ids_in: torch.Tensor) -> torch.Tensor:
        if next_inputs_embeds is not None:
            emb = next_inputs_embeds
        else:
            if embed_tokens is None:
                raise RuntimeError(f"Cannot locate input embeddings on {type(core).__name__} for MTP.")
            with torch.no_grad():
                emb = embed_tokens(ids_in)
        return mtp_mod(
            h_in,
            emb,
            attention_mask=attention_mask,
            position_ids=position_ids,
            spec_step_idx=spec_step_idx,
        )

    if not needs_redirect:
        return _compute(hidden_states, next_input_ids)

    inner = _unwrap_model(wrapped_model)
    orig_forward = inner.forward

    def _redirected_forward(*args, **kwargs):
        h_arg = args[0] if len(args) >= 1 else kwargs.get("input_ids", hidden_states)
        ids_arg = args[1] if len(args) >= 2 else kwargs.get("attention_mask", next_input_ids)
        return _compute(h_arg, ids_arg)

    inner.forward = _redirected_forward  # type: ignore[method-assign]
    try:
        return wrapped_model(hidden_states, next_input_ids)
    finally:
        inner.forward = orig_forward  # type: ignore[method-assign]


def _slice_positions_for_length(
    position_ids: Optional[torch.Tensor],
    length: int,
    *,
    offset: int = 0,
) -> Optional[torch.Tensor]:
    if position_ids is None:
        return None
    if position_ids.ndim == 2:
        return position_ids[:, offset : offset + length]
    if position_ids.ndim == 3:
        return position_ids[:, :, offset : offset + length]
    return None


def compute_mtp_qad_loss(
    *,
    trainer: Any,
    model: nn.Module,
    student_hidden: torch.Tensor,
    teacher_hidden: Optional[torch.Tensor],
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    loss_mask: torch.Tensor,
    mtp_config: MTPQADConfig,
    chunk_size: int = 1024,
    offline_vals: Optional[torch.Tensor] = None,
    offline_idx: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute chunked Native MTP distillation loss + speculative acceptance metrics."""
    seq_len = int(input_ids.shape[1])
    max_ttt = min(int(mtp_config.mtp_ttt_steps), max(0, seq_len - 1))
    if max_ttt <= 0:
        zero = input_ids.new_zeros((), dtype=torch.float32)
        return zero, {"mtp_loss": 0.0, "mtp_top1_acc": 0.0, "mtp_accept_rate": 0.0}

    has_offline = offline_vals is not None and offline_idx is not None
    is_dist = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if is_dist else 1

    detach_h = bool(mtp_config.detach_backbone_hidden or mtp_config.mode == "offline_boost")
    base_h = student_hidden.detach() if detach_h else student_hidden

    total_mtp_term = input_ids.new_zeros((), dtype=torch.float32)
    weighted_loss_logged = 0.0
    step0_acc_logged = 0.0
    step0_alpha_logged = 0.0

    step_losses_logged: dict[str, float] = {}
    prev_mtp_hidden: Optional[torch.Tensor] = None

    for ttt_step in range(max_ttt):
        valid_len = seq_len - 1 - ttt_step
        if valid_len <= 0:
            break

        if ttt_step == 0:
            h_in = base_h[:, :valid_len, :]
        else:
            assert prev_mtp_hidden is not None
            rolled = prev_mtp_hidden[:, :-1, :]
            if mtp_config.mix_hidden_states and model.training:
                gt_slice = base_h[:, ttt_step : ttt_step + valid_len, :]
                bsz = rolled.shape[0]
                num_replace = max(1, valid_len // (2**ttt_step + 1))
                rand_idx = torch.rand(bsz, valid_len, device=rolled.device).argsort(dim=1)[:, :num_replace]
                mixed = gt_slice.clone()
                batch_idx = torch.arange(bsz, device=rolled.device)[:, None]
                mixed[batch_idx, rand_idx] = rolled[batch_idx, rand_idx]
                h_in = mixed
            else:
                h_in = rolled

        next_ids = input_ids[:, 1 + ttt_step : 1 + ttt_step + valid_len]
        if attention_mask is not None:
            attn_h = attention_mask[:, ttt_step : ttt_step + valid_len]
            attn_next = attention_mask[:, 1 + ttt_step : 1 + ttt_step + valid_len]
            attn_slice = attn_h * attn_next
        else:
            attn_slice = None
        if position_ids is not None:
            pos_slice = _slice_positions_for_length(position_ids, valid_len, offset=ttt_step)
        elif ttt_step > 0:
            pos_slice = (
                torch.arange(ttt_step, ttt_step + valid_len, device=input_ids.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(input_ids.shape[0], valid_len)
            )
        else:
            pos_slice = None
        target_mask = loss_mask[:, 1 + ttt_step : 1 + ttt_step + valid_len]

        mtp_hidden = run_mtp_step(
            model,
            h_in,
            next_ids,
            attention_mask=attn_slice,
            position_ids=pos_slice,
            spec_step_idx=ttt_step,
        )
        prev_mtp_hidden = mtp_hidden

        step_chunk = chunk_size if chunk_size and chunk_size > 0 else valid_len
        local_loss_sum = input_ids.new_zeros((), dtype=torch.float32)
        local_tokens = target_mask.sum().float()
        local_correct = input_ids.new_zeros((), dtype=torch.float32)
        local_alpha_sum = input_ids.new_zeros((), dtype=torch.float32)

        for start in range(0, valid_len, step_chunk):
            end = min(start + step_chunk, valid_len)
            s_logits = trainer._project_hidden_chunk(model, mtp_hidden[:, start:end])
            m_chunk = target_mask[:, start:end]

            t_start = 1 + ttt_step + start
            t_end = 1 + ttt_step + end

            if has_offline:
                assert offline_vals is not None and offline_idx is not None
                t_vals = offline_vals[:, t_start:t_end].to(device=s_logits.device)
                t_idx = offline_idx[:, t_start:t_end].to(device=s_logits.device, dtype=torch.long)
                s_vals = torch.gather(s_logits, dim=-1, index=t_idx)
                if mtp_config.mtp_loss_type == "lk_lambda":
                    tok_loss, tok_alpha = lk_lambda_from_topk(
                        s_vals,
                        t_vals,
                        temperature=mtp_config.mtp_temperature,
                        reverse=mtp_config.mtp_reverse_kl,
                        lk_lambda=mtp_config.mtp_lk_lambda,
                    )
                else:
                    s_kl, t_kl = (t_vals, s_vals) if mtp_config.mtp_reverse_kl else (s_vals, t_vals)
                    tok_loss = topk_kl_from_topk(s_kl, t_kl, temperature=mtp_config.mtp_temperature)
                    with torch.no_grad():
                        _, tok_alpha = lk_lambda_from_topk(
                            s_vals, t_vals, temperature=mtp_config.mtp_temperature, lk_lambda=0.0
                        )
                with torch.no_grad():
                    t_top1 = t_idx[..., 0]
                    s_top1 = s_logits.detach().argmax(dim=-1)
                    local_correct = local_correct + ((s_top1 == t_top1).float() * m_chunk).sum()
                    local_alpha_sum = local_alpha_sum + (tok_alpha.detach() * m_chunk).sum()
            else:
                assert teacher_hidden is not None
                with torch.no_grad():
                    if trainer.self_teacher:
                        with _self_teacher_context(model):
                            t_logits = trainer._project_hidden_chunk(model, teacher_hidden[:, t_start:t_end])
                    else:
                        assert trainer.teacher is not None
                        t_logits = trainer._project_hidden_chunk(trainer.teacher, teacher_hidden[:, t_start:t_end])
                    t_logits = t_logits.to(device=s_logits.device)

                eff_k = min(mtp_config.mtp_top_k, s_logits.shape[-1])
                if mtp_config.mtp_loss_type == "kl":
                    tok_loss = full_vocab_kl(
                        s_logits,
                        t_logits,
                        temperature=mtp_config.mtp_temperature,
                        reverse=mtp_config.mtp_reverse_kl,
                    )
                    with torch.no_grad():
                        _, tok_alpha = lk_lambda_topk_loss(
                            s_logits.detach(),
                            t_logits,
                            k=eff_k,
                            temperature=mtp_config.mtp_temperature,
                            lk_lambda=0.0,
                        )
                elif mtp_config.mtp_loss_type == "lk_lambda":
                    tok_loss, tok_alpha = lk_lambda_topk_loss(
                        s_logits,
                        t_logits,
                        k=eff_k,
                        temperature=mtp_config.mtp_temperature,
                        reverse=mtp_config.mtp_reverse_kl,
                        lk_lambda=mtp_config.mtp_lk_lambda,
                    )
                else:
                    tok_loss = topk_kl(
                        s_logits,
                        t_logits,
                        k=eff_k,
                        temperature=mtp_config.mtp_temperature,
                        reverse=mtp_config.mtp_reverse_kl,
                    )
                    with torch.no_grad():
                        _, tok_alpha = lk_lambda_topk_loss(
                            s_logits.detach(),
                            t_logits,
                            k=eff_k,
                            temperature=mtp_config.mtp_temperature,
                            lk_lambda=0.0,
                        )

                with torch.no_grad():
                    t_top1 = t_logits.argmax(dim=-1)
                    s_top1 = s_logits.detach().argmax(dim=-1)
                    local_correct = local_correct + ((s_top1 == t_top1).float() * m_chunk).sum()
                    local_alpha_sum = local_alpha_sum + (tok_alpha.detach() * m_chunk).sum()

            local_loss_sum = local_loss_sum + (tok_loss * m_chunk).sum()

        global_tokens = local_tokens.clone()
        if is_dist:
            dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
        denom = global_tokens.clamp_min(1.0)
        decay = float(mtp_config.mtp_decay_factor) ** ttt_step
        step_term = (world_size * local_loss_sum / denom) * decay * float(mtp_config.mtp_loss_weight)
        total_mtp_term = total_mtp_term + step_term

        local_denom = max(float(local_tokens.detach()), 1.0)
        raw_step_loss = float(local_loss_sum.detach()) / local_denom
        step_losses_logged[f"mtp_step{ttt_step + 1}_loss"] = raw_step_loss
        weighted_loss_logged += raw_step_loss * decay
        if ttt_step == 0:
            step0_acc_logged = float(local_correct.detach()) / local_denom
            step0_alpha_logged = float(local_alpha_sum.detach()) / local_denom

    metrics = {
        "mtp_loss": weighted_loss_logged,
        "mtp_top1_acc": step0_acc_logged,
        "mtp_accept_rate": step0_alpha_logged,
        **step_losses_logged,
    }
    return total_mtp_term, metrics


__all__ = [
    "MTPMode",
    "MTPLossType",
    "MTPQADConfig",
    "Qwen35NativeMTPModule",
    "attach_native_mtp",
    "compute_mtp_qad_loss",
    "configure_mtp_trainable_parameters",
    "ensure_mtp_quant_config",
    "has_mtp_weights_in_checkpoint",
    "run_mtp_step",
]
