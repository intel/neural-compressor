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
"""Stateful ``TensorQuantizer`` module for QAT, QAD, and PTQ simulation."""

from __future__ import annotations

import contextlib
from typing import Iterator, Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn

from .config import QuantizerConfig
from .formats import QuantFormat
from .functional import (
    QuantBackendName,
    fake_quant_dynamic,
    fake_quant_fp8_static_amax,
    resolve_quant_backend,
    ste_fake_quant,
    ste_learnable_amax_fake_quant,
)
from .hadamard import apply_block_hadamard


class TensorQuantizer(nn.Module):
    """Per-slot (weight / input / output) fake-quantizer module.

    Guarantees:

    * ``amax`` buffer is strictly maintained in ``torch.float32`` even if ``model.to(torch.bfloat16)``
      or ``model.half()`` is called on an ancestor module.
    * When ``x.requires_grad`` is ``False`` (e.g. frozen base weights under LoRA or teacher/eval runs),
      QDQ executes directly under ``torch.no_grad()`` without building autograd nodes.
    * When ``x.requires_grad`` is ``True``, :func:`ste_fake_quant` applies an identity STE backward
      with zero saved tensors.
    """

    amax: Optional[torch.Tensor]
    lwc_alpha: Optional[nn.Parameter]

    def __init__(self, config: Optional[QuantizerConfig] = None) -> None:
        super().__init__()
        self.config: QuantizerConfig = config if config is not None else QuantizerConfig(enabled=False)
        self.format: QuantFormat = self.config.format
        self._dynamic: bool = self.config.dynamic
        self._enabled: bool = self.config.enabled and self.format.name != "bf16"
        self._calibrating: bool = False
        self.observer: str = self.config.observer
        self.backend: QuantBackendName = self.config.backend
        self.learnable_amax: bool = bool(getattr(self.config, "learnable_amax", False)) and not self._dynamic
        self.lwc: bool = bool(getattr(self.config, "lwc", False)) and self._dynamic and self._enabled
        self.lwc_init: float = float(getattr(self.config, "lwc_init", 4.0))
        self.hadamard_block_size: Optional[int] = getattr(self.config, "hadamard_block_size", None)
        self._calib_running_amax: Optional[torch.Tensor] = None

        if self.learnable_amax:
            init_val = float(self.config.amax) if self.config.amax is not None else 1.0
            self.amax = nn.Parameter(torch.tensor([init_val], dtype=torch.float32), requires_grad=True)
            self._amax_calibrated: bool = self.config.amax is not None
        else:
            init_amax = (
                torch.tensor(float(self.config.amax), dtype=torch.float32) if self.config.amax is not None else None
            )
            self.register_buffer("amax", init_amax, persistent=True)
            self._amax_calibrated = init_amax is not None

        if self.lwc:
            self.lwc_alpha = nn.Parameter(torch.tensor([self.lwc_init], dtype=torch.float32), requires_grad=True)
        else:
            self.register_parameter("lwc_alpha", None)

    # ------------------------------------------------------------------
    # State properties & controls
    # ------------------------------------------------------------------

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @is_enabled.setter
    def is_enabled(self, value: bool) -> None:
        self._enabled = bool(value) and self.format.name != "bf16"

    @property
    def enabled(self) -> bool:
        """Alias for :attr:`is_enabled`."""
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self.is_enabled = value

    @property
    def is_dynamic(self) -> bool:
        return self._dynamic

    @property
    def scheme(self) -> str:
        return "dynamic" if self._dynamic else "static"

    @property
    def is_calibrating(self) -> bool:
        return self._calibrating

    @is_calibrating.setter
    def is_calibrating(self, value: bool) -> None:
        self._calibrating = bool(value)

    @property
    def calibrating(self) -> bool:
        """Alias for :attr:`is_calibrating`."""
        return self._calibrating

    @calibrating.setter
    def calibrating(self, value: bool) -> None:
        self.is_calibrating = value

    def enable_quant(self) -> None:
        self.is_enabled = True

    def disable_quant(self) -> None:
        self.is_enabled = False

    def enable_calib(self) -> None:
        if not self._dynamic and self._enabled:
            self._calibrating = True

    def disable_calib(self) -> None:
        self._calibrating = False
        if self._calib_running_amax is not None:
            self.set_amax(self._calib_running_amax)

    @property
    def has_calibrated_amax(self) -> bool:
        """Return True when a static ``amax`` has been calibrated or explicitly initialized."""
        if self.learnable_amax:
            return self.amax is not None and (self._amax_calibrated or self._calib_running_amax is not None)
        return self.amax is not None

    def reset_amax(self) -> None:
        self._amax_calibrated = False
        self._calib_running_amax = None
        if not self.learnable_amax:
            self.amax = None

    @torch.no_grad()
    def set_amax(self, value: Union[float, torch.Tensor]) -> None:
        target_shape = (1,) if self.learnable_amax else ()
        if isinstance(value, torch.Tensor):
            device = self.amax.device if self.amax is not None else value.device
            val_t = value.detach().to(device=device, dtype=torch.float32).reshape(target_shape).clone()
        else:
            device = self.amax.device if self.amax is not None else torch.device("cpu")
            val_t = torch.tensor(float(value), dtype=torch.float32, device=device).reshape(target_shape)
        if (val_t < 0).any():
            raise ValueError(f"amax must be non-negative, got {float(val_t.reshape(()))}")
        if self.learnable_amax:
            if isinstance(self.amax, nn.Parameter):
                detached_amax = self.amax.detach()
                local_dst = detached_amax.to_local() if hasattr(detached_amax, "to_local") else self.amax.data
                if local_dst.numel() > 0:
                    local_dst.copy_(val_t.to(device=local_dst.device, dtype=local_dst.dtype).reshape_as(local_dst))
            else:
                self.amax = nn.Parameter(val_t, requires_grad=True)
        else:
            self.amax = val_t
        if self._calibrating:
            self._calib_running_amax = val_t.detach().reshape(()).clone()
        else:
            self._calib_running_amax = None
        self._amax_calibrated = True

    @property
    def can_fuse_lora_qdq(self) -> bool:
        """Return True when this quantizer can be fused directly into Triton LoRA+QDQ."""
        return (
            self._enabled
            and not self._calibrating
            and not self.lwc
            and not self.learnable_amax
            and self.hadamard_block_size is None
            and self.format.name in ("mxfp4", "mxfp8", "fp8_e4m3")
        )

    def can_fuse_lora_qdq_on(self, device: torch.device) -> bool:
        return self.can_fuse_lora_qdq and resolve_quant_backend(device, self.backend) == "triton"

    def finalize(self) -> None:
        """Exit calibration mode and verify static quantizers hold a valid ``amax``."""
        self._calibrating = False
        if self._enabled and not self._dynamic and not self.has_calibrated_amax:
            raise RuntimeError(f"Static TensorQuantizer ({self.format.name}) was finalized without a calibrated amax.")

    # ------------------------------------------------------------------
    # Precision & checkpoint invariants
    # ------------------------------------------------------------------

    def _apply(self, fn):
        amax_fp32_snap = (
            self.amax.detach().clone() if (self.amax is not None and not hasattr(self.amax, "full_tensor")) else None
        )
        lwc_fp32_snap = (
            self.lwc_alpha.detach().clone()
            if (self.lwc_alpha is not None and not hasattr(self.lwc_alpha, "full_tensor"))
            else None
        )
        super()._apply(fn)
        if amax_fp32_snap is not None and self.amax is not None:
            if isinstance(self.amax, nn.Parameter):
                if self.amax.dtype != torch.float32 and not hasattr(self.amax, "full_tensor"):
                    self.amax.data = amax_fp32_snap.to(device=self.amax.device, dtype=torch.float32)
            else:
                self.amax = amax_fp32_snap.to(device=self.amax.device, dtype=torch.float32)
        if lwc_fp32_snap is not None and self.lwc_alpha is not None:
            if self.lwc_alpha.dtype != torch.float32 and not hasattr(self.lwc_alpha, "full_tensor"):
                self.lwc_alpha.data = lwc_fp32_snap.to(device=self.lwc_alpha.device, dtype=torch.float32)
        return self

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        amax_key = f"{prefix}amax"
        if amax_key in state_dict and state_dict[amax_key] is not None:
            src = state_dict[amax_key]
            if self.learnable_amax:
                state_dict[amax_key] = src.reshape((1,)).to(torch.float32)
                self._amax_calibrated = True
            elif self.amax is None:
                self.amax = torch.empty_like(src, dtype=torch.float32)
                self._amax_calibrated = True
            else:
                self._amax_calibrated = True
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if self.amax is not None and not hasattr(self.amax, "full_tensor") and self.amax.dtype != torch.float32:
            if isinstance(self.amax, nn.Parameter):
                self.amax.data = self.amax.data.to(torch.float32)
            else:
                self.amax = self.amax.to(torch.float32)

    # ------------------------------------------------------------------
    # Observation & Forward
    # ------------------------------------------------------------------

    @torch.no_grad()
    def observe(self, x: torch.Tensor) -> None:
        """Update running ``amax`` from ``x`` without affecting autograd."""
        local_x = x.detach().to_local() if hasattr(x, "to_local") else x.detach()
        if local_x.numel() == 0:
            cur = torch.zeros((), dtype=torch.float32, device=local_x.device)
        else:
            if self.hadamard_block_size is not None and self.hadamard_block_size > 1:
                local_x = apply_block_hadamard(local_x, self.hadamard_block_size)
            cur = local_x.abs().amax().to(dtype=torch.float32)
        if self._calib_running_amax is None:
            self._calib_running_amax = cur.clone()
        else:
            if self._calib_running_amax.device != cur.device:
                self._calib_running_amax = self._calib_running_amax.to(device=cur.device, dtype=torch.float32)
            torch.maximum(self._calib_running_amax, cur, out=self._calib_running_amax)
        if self.learnable_amax:
            assert self.amax is not None
            detached_amax = self.amax.detach()
            dst = detached_amax.to_local() if hasattr(detached_amax, "to_local") else self.amax.data
            if not hasattr(self.amax, "to_local") and dst.device != cur.device:
                self.amax.data = self.amax.data.to(device=cur.device, dtype=torch.float32)
                dst = self.amax.data
            if dst.numel() > 0:
                cur_cast = self._calib_running_amax.to(device=dst.device, dtype=dst.dtype).reshape_as(dst)
                dst.copy_(cur_cast)
            self._amax_calibrated = True
        else:
            self.amax = self._calib_running_amax.clone()
            self._amax_calibrated = True

    @torch.no_grad()
    def sync_amax_across_distributed(self, group: Optional[dist.ProcessGroup] = None) -> None:
        """All-reduce ``amax`` with ``ReduceOp.MAX`` across ranks when distributed is active."""
        if not self.has_calibrated_amax or self.amax is None or not dist.is_available() or not dist.is_initialized():
            return
        backend = dist.get_backend(group)
        if isinstance(self.amax, nn.Parameter):
            detached_amax = self.amax.detach()
            local_dst = detached_amax.to_local() if hasattr(detached_amax, "to_local") else self.amax.data
            work_device = (
                torch.device("cuda", torch.cuda.current_device())
                if backend == "nccl" and torch.cuda.is_available()
                else local_dst.device
            )
            if self._calib_running_amax is not None:
                val = self._calib_running_amax.detach().to(device=work_device, dtype=torch.float32).reshape(())
            elif local_dst.numel() > 0:
                val = local_dst.detach().to(device=work_device, dtype=torch.float32).reshape(())
            else:
                val = torch.zeros((), device=work_device, dtype=torch.float32)
            dist.all_reduce(val, op=dist.ReduceOp.MAX, group=group)
            self._calib_running_amax = val.clone()
            if local_dst.numel() > 0:
                local_dst.copy_(val.to(device=local_dst.device, dtype=local_dst.dtype).reshape_as(local_dst))
            self._amax_calibrated = True
            return
        orig_device = self.amax.device
        work_tensor = self.amax
        if backend == "nccl" and orig_device.type != "cuda" and torch.cuda.is_available():
            work_tensor = self.amax.cuda()
        dist.all_reduce(work_tensor, op=dist.ReduceOp.MAX, group=group)
        if work_tensor is not self.amax:
            self.amax = work_tensor.to(device=orig_device, dtype=torch.float32)
        self._calib_running_amax = self.amax.clone()

    def _apply_lwc(self, x: torch.Tensor) -> torch.Tensor:
        if not self.lwc or self.lwc_alpha is None or x.numel() == 0:
            return x
        raw_alpha = self.lwc_alpha.full_tensor() if hasattr(self.lwc_alpha, "full_tensor") else self.lwc_alpha
        alpha = raw_alpha.to(device=x.device, dtype=torch.float32)
        gamma = torch.sigmoid(alpha)
        bsize = self.format.block_size
        if bsize is not None:
            blocks = x.float().reshape(-1, bsize)
            b_amax = blocks.detach().abs().amax(dim=-1, keepdim=True)
            bound = gamma * b_amax
            clipped = torch.minimum(torch.maximum(blocks, -bound), bound)
            return clipped.reshape(x.shape).to(x.dtype)
        t_amax = x.detach().float().abs().amax()
        bound = gamma * t_amax
        xf = x.float()
        return torch.minimum(torch.maximum(xf, -bound), bound).to(x.dtype)

    @torch.no_grad()
    def preprocess_weight_for_export(self, weight: torch.Tensor) -> torch.Tensor:
        """Apply learned Hadamard rotation and/or LWC clipping prior to cold-path bit-packing."""
        if not self._enabled or self.format.name == "bf16":
            return weight
        out = weight
        if self.hadamard_block_size is not None and self.hadamard_block_size > 1:
            out = apply_block_hadamard(out, self.hadamard_block_size)
        if self.lwc and self._dynamic and self.lwc_alpha is not None:
            out = self._apply_lwc(out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._enabled or self.format.name == "bf16":
            return x
        if self._calibrating:
            if not self._dynamic:
                self.observe(x)
            return x
        if not self._dynamic and not self.has_calibrated_amax:
            raise RuntimeError(
                f"Static TensorQuantizer ({self.format.name}) has no calibrated amax; "
                "run calibrate_static_amax() or provide quantizer_state_path."
            )
        if self.hadamard_block_size is not None and self.hadamard_block_size > 1:
            x = apply_block_hadamard(x, self.hadamard_block_size)
        if self.lwc and self._dynamic:
            x = self._apply_lwc(x)

        eff_amax = (
            self.amax.full_tensor() if (self.amax is not None and hasattr(self.amax, "full_tensor")) else self.amax
        )
        amax_needs_grad = (
            not self._dynamic
            and self.learnable_amax
            and eff_amax is not None
            and bool(getattr(eff_amax, "requires_grad", False))
        )
        if torch.is_grad_enabled() and amax_needs_grad:
            assert eff_amax is not None
            return ste_learnable_amax_fake_quant(x, self.format, eff_amax, backend=self.backend)

        if not torch.is_grad_enabled() or not x.requires_grad:
            if self._dynamic:
                return fake_quant_dynamic(x, self.format, backend=self.backend)
            assert eff_amax is not None
            return fake_quant_fp8_static_amax(x, eff_amax, backend=self.backend)
        return ste_fake_quant(
            x,
            self.format,
            eff_amax,
            dynamic=self._dynamic,
            backend=self.backend,
        )

    def extra_repr(self) -> str:
        if not self._enabled or self.format.name == "bf16":
            return "disabled"
        parts = [f"format={self.format.name}", f"scheme={self.scheme}"]
        if self.format.block_size is not None:
            parts.append(f"block_size={self.format.block_size}")
        if not self._dynamic:
            if self.amax is None:
                amax_str = "uncalibrated"
            elif hasattr(self.amax, "full_tensor"):
                amax_str = "sharded"
            else:
                amax_str = f"{float(self.amax.detach().reshape(()).cpu()):.6g}"
            parts.append(f"amax={amax_str}")
            if self.learnable_amax:
                parts.append("learnable_amax=True")
        if self.lwc and self.lwc_alpha is not None:
            parts.append(f"lwc_gamma={float(torch.sigmoid(self.lwc_alpha.detach()).reshape(()).cpu()):.4f}")
        if self.hadamard_block_size is not None:
            parts.append(f"hadamard={self.hadamard_block_size}")
        if self._calibrating:
            parts.append("calibrating=True")
        return ", ".join(parts)


@contextlib.contextmanager
def disable_fake_quant(model: nn.Module) -> Iterator[None]:
    """Temporarily disable all :class:`TensorQuantizer` modules inside ``model``."""
    saved: list[tuple[TensorQuantizer, bool]] = []
    for mod in model.modules():
        if isinstance(mod, TensorQuantizer):
            saved.append((mod, mod.is_enabled))
            mod.is_enabled = False
    try:
        yield
    finally:
        for mod, prev in saved:
            mod.is_enabled = prev


__all__ = ["TensorQuantizer", "disable_fake_quant"]
