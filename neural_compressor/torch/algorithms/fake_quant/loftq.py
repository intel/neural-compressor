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
"""Self-Teacher-safe LoftQ / Principal-Residual SVD LoRA Initialization for 2D & 3D MoE QAD.

Unlike classic LoftQ (which mutates ``W_base <- Q(W_float - B @ A)`` and would corrupt
``teacher="self"`` float passes), this implementation leaves ``W_base`` 100% untouched:

* **Path-A (``quant_order="quant_then_lora"`` / ``mode="residual"``)**:
  Computes the quantization error :math:`E = W_{\\text{float}} - \\text{QDQ}(W_{\\text{float}})` and sets
  :math:`B_0 = U_r \\sqrt{\\Sigma_r / s},\\; A_0 = \\sqrt{\\Sigma_r / s} V_r^\\top` via truncated SVD so
  :math:`\\|\\text{QDQ}(W_{\\text{float}}) + s B_0 A_0 - W_{\\text{float}}\\|_F` is minimized immediately at Step 0.
* **Path-B (``quant_order="lora_then_quant"`` / ``mode="subspace"``)**:
  Initializes :math:`A_0` to the orthonormal top-:math:`r` right singular vectors :math:`V_r^\\top` of
  :math:`E = W_{\\text{float}} - \\text{QDQ}(W_{\\text{float}})` while keeping :math:`B_0 = 0`, so Step 0 starts
  at exact PTQ parity while Step 1's gradient :math:`\\nabla_B L = (\\nabla_W L) V_r` updates directly along
  the principal quantization-error singular subspace instead of random Gaussian directions.

Supports both 2D :class:`QuantLoraLinear` and 3D fused :class:`QuantFusedMoEExperts`.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

from .plugins.moe import QuantFusedMoEExperts
from .plugins.peft import QuantLoraLinear
from .tensor_quantizer import TensorQuantizer

LoftQMode = Literal["auto", "subspace", "residual"]


def _work_device_for_svd(t: torch.Tensor) -> torch.device:
    if t.device.type != "cpu":
        return t.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return t.device


def _truncated_svd_factors(
    residual_2d: torch.Tensor,
    rank: int,
    *,
    oversample: int = 8,
    niter: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-``rank`` ``(U, S, Vh)`` of 2D FP32 ``residual_2d`` using fast low-rank SVD."""
    out_dim, in_dim = residual_2d.shape
    eff_r = min(rank, out_dim, in_dim)
    rf = residual_2d.float()
    if max(out_dim, in_dim) <= 256 or eff_r * 2 >= min(out_dim, in_dim):
        u, s, vh = torch.linalg.svd(rf, full_matrices=False)
        return u[:, :eff_r], s[:eff_r], vh[:eff_r, :]
    q = min(eff_r + oversample, min(out_dim, in_dim))
    u, s, v = torch.svd_lowrank(rf, q=q, niter=niter)
    return u[:, :eff_r], s[:eff_r], v[:, :eff_r].transpose(-1, -2).contiguous()


def _batched_truncated_svd_3d(
    residual_3d: torch.Tensor,
    rank: int,
    *,
    oversample: int = 8,
    niter: int = 2,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched randomized subspace SVD over ``[E, Out, In]`` returning ``(U, S, Vh)`` in milliseconds."""
    num_e, out_dim, in_dim = residual_3d.shape
    eff_r = min(rank, out_dim, in_dim)
    rf = residual_3d.float()
    if max(out_dim, in_dim) <= 256 or eff_r * 2 >= min(out_dim, in_dim):
        u, s, vh = torch.linalg.svd(rf, full_matrices=False)
        return u[:, :, :eff_r], s[:, :eff_r], vh[:, :eff_r, :]

    q = min(eff_r + oversample, out_dim, in_dim)
    gen = torch.Generator(device=rf.device)
    gen.manual_seed(seed)
    omega = torch.randn((num_e, in_dim, q), dtype=torch.float32, device=rf.device, generator=gen)
    y = torch.bmm(rf, omega)
    q_mat, _ = torch.linalg.qr(y)
    rt = rf.transpose(1, 2)
    for _ in range(niter):
        z_mat, _ = torch.linalg.qr(torch.bmm(rt, q_mat))
        q_mat, _ = torch.linalg.qr(torch.bmm(rf, z_mat))
    b_proj = torch.bmm(q_mat.transpose(1, 2), rf)
    ub, s, vh = torch.linalg.svd(b_proj, full_matrices=False)
    u = torch.bmm(q_mat, ub)
    return u[:, :, :eff_r], s[:, :eff_r], vh[:, :eff_r, :].contiguous()


def _quantize_weight_detached(weight: torch.Tensor, quantizer: TensorQuantizer) -> torch.Tensor:
    if not quantizer.is_enabled:
        return weight
    if not quantizer.is_dynamic and not quantizer.has_calibrated_amax:
        # Temporarily estimate weight amax from weight tensor if called prior to static calibration.
        tmp_amax = weight.detach().abs().amax().to(dtype=torch.float32)
        from .functional import fake_quant_fp8_static_amax

        return fake_quant_fp8_static_amax(weight, tmp_amax, backend=quantizer.backend)
    if quantizer.is_dynamic and not quantizer.lwc and quantizer.hadamard_block_size is None:
        from .functional import fake_quant_dynamic

        return fake_quant_dynamic(weight, quantizer.format, backend=quantizer.backend)
    with torch.no_grad():
        return quantizer(weight)


@torch.no_grad()
def _init_2d_lora_pair(
    weight: torch.Tensor,
    quantizer: TensorQuantizer,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    *,
    resolved_mode: Literal["subspace", "residual"],
    seed: int = 42,
) -> float:
    """Initialize ``(lora_a [r, in], lora_b [out, r])`` from ``W - QDQ(W)``; return residual norm ratio."""
    work_dev = _work_device_for_svd(weight)
    w_work = weight.to(device=work_dev) if weight.device != work_dev else weight
    q_w = _quantize_weight_detached(w_work, quantizer)
    err = w_work.float() - q_w.float()
    err_norm = float(err.norm().item())
    rank = lora_a.shape[0]
    if err_norm == 0.0:
        return 0.0

    torch.manual_seed(seed)
    u, s, vh = _truncated_svd_factors(err, rank)
    eff_r = u.shape[1]

    if resolved_mode == "residual":
        safe_scale = max(abs(float(scaling)), 1e-8)
        root_s = torch.sqrt(s.clamp_min(0.0) / safe_scale)
        b_new = torch.zeros(lora_b.shape, dtype=torch.float32, device=work_dev)
        a_new = torch.zeros(lora_a.shape, dtype=torch.float32, device=work_dev)
        b_new[:, :eff_r] = u * root_s.unsqueeze(0)
        if float(scaling) < 0:
            b_new = -b_new
        a_new[:eff_r, :] = root_s.unsqueeze(1) * vh
        b_cast = b_new.to(dtype=lora_b.dtype)
        a_cast = a_new.to(dtype=lora_a.dtype)
        approx = err - (scaling * (b_cast.float() @ a_cast.float()))
        ratio = float(approx.norm().item()) / max(err_norm, 1e-12)
        lora_b.copy_(b_cast.to(device=lora_b.device))
        lora_a.copy_(a_cast.to(device=lora_a.device))
        return ratio

    # mode == "subspace": orthonormal principal right-singular directions in A, exact zero in B.
    a_new = torch.zeros(lora_a.shape, dtype=torch.float32, device=work_dev)
    a_new[:eff_r, :] = vh
    lora_a.copy_(a_new.to(device=lora_a.device, dtype=lora_a.dtype))
    lora_b.zero_()
    captured = float(s.pow(2).sum().sqrt().item()) / max(err_norm, 1e-12)
    return max(0.0, 1.0 - captured)


@torch.no_grad()
def _init_3d_moe_lora_pair(
    weight_3d: torch.Tensor,
    quantizer: TensorQuantizer,
    lora_a_3d: torch.Tensor,
    lora_b_3d: torch.Tensor,
    scaling: float,
    *,
    is_transposed: bool,
    resolved_mode: Literal["subspace", "residual"],
    seed: int = 42,
) -> list[float]:
    """Vectorized batched 3D LoftQ SVD initialization across all ``E`` experts simultaneously."""
    work_dev = _work_device_for_svd(weight_3d)
    w_work = weight_3d.to(device=work_dev) if weight_3d.device != work_dev else weight_3d
    q_w = _quantize_weight_detached(w_work, quantizer)
    err = w_work.float() - q_w.float()
    if is_transposed:
        err = err.transpose(1, 2).contiguous()

    num_e = err.shape[0]
    rank = lora_a_3d.shape[1]
    err_norms = err.flatten(1).norm(dim=1)
    if float(err_norms.max().item()) == 0.0:
        return [0.0] * num_e

    u, s, vh = _batched_truncated_svd_3d(err, rank, seed=seed)
    eff_r = u.shape[2]

    if resolved_mode == "residual":
        safe_scale = max(abs(float(scaling)), 1e-8)
        root_s = torch.sqrt(s.clamp_min(0.0) / safe_scale)
        b_new = torch.zeros(lora_b_3d.shape, dtype=torch.float32, device=work_dev)
        a_new = torch.zeros(lora_a_3d.shape, dtype=torch.float32, device=work_dev)
        b_new[:, :, :eff_r] = u * root_s.unsqueeze(1)
        if float(scaling) < 0:
            b_new = -b_new
        a_new[:, :eff_r, :] = root_s.unsqueeze(2) * vh
        b_cast = b_new.to(dtype=lora_b_3d.dtype)
        a_cast = a_new.to(dtype=lora_a_3d.dtype)
        approx = err - float(scaling) * torch.bmm(b_cast.float(), a_cast.float())
        rem_norms = approx.flatten(1).norm(dim=1)
        ratios = (rem_norms / err_norms.clamp_min(1e-12)).cpu().tolist()
        lora_b_3d.copy_(b_cast.to(device=lora_b_3d.device))
        lora_a_3d.copy_(a_cast.to(device=lora_a_3d.device))
        return [float(r) for r in ratios]

    a_new = torch.zeros(lora_a_3d.shape, dtype=torch.float32, device=work_dev)
    a_new[:, :eff_r, :] = vh
    lora_a_3d.copy_(a_new.to(device=lora_a_3d.device, dtype=lora_a_3d.dtype))
    lora_b_3d.zero_()
    captured = s.pow(2).sum(dim=1).sqrt() / err_norms.clamp_min(1e-12)
    return [max(0.0, 1.0 - float(c)) for c in captured.cpu().tolist()]


@torch.no_grad()
def apply_loftq_init(
    model: nn.Module,
    *,
    mode: LoftQMode = "auto",
    seed: int = 42,
) -> dict[str, float | int]:
    """Apply self-teacher-safe LoftQ / Principal-Residual SVD initialization across ``model``.

    Args:
        model: Prepared QAD model containing :class:`QuantLoraLinear` and/or :class:`QuantFusedMoEExperts`.
        mode: ``"auto"`` selects ``"residual"`` on Path-A (``quant_then_lora``) and ``"subspace"`` on
            Path-B (``lora_then_quant``); ``"residual"`` or ``"subspace"`` forces that strategy.
        seed: Deterministic RNG seed for randomized low-rank SVD.

    Returns:
        Summary dictionary ``{"initialized_2d": int, "initialized_3d_experts": int, "mean_residual_ratio": float}``.
    """
    if mode not in ("auto", "subspace", "residual"):
        raise ValueError(f"Unknown LoftQ mode {mode!r}; expected 'auto', 'subspace', or 'residual'.")

    count_2d = 0
    count_3d = 0
    ratios: list[float] = []

    for mod in model.modules():
        if isinstance(mod, QuantLoraLinear):
            resolved: Literal["subspace", "residual"] = (
                ("residual" if mod.quant_order == "quant_then_lora" else "subspace") if mode == "auto" else mode
            )
            base_w = mod.base_layer.weight
            if getattr(mod, "fan_in_fan_out", False):
                base_w = base_w.T
            for adapter in mod.active_adapters:
                if adapter not in mod.lora_A:
                    continue
                ratio = _init_2d_lora_pair(
                    base_w,
                    mod.weight_quantizer,
                    mod.lora_A[adapter].weight,
                    mod.lora_B[adapter].weight,
                    float(mod.scaling[adapter]),
                    resolved_mode=resolved,
                    seed=seed + count_2d,
                )
                ratios.append(ratio)
                count_2d += 1
        elif isinstance(mod, QuantFusedMoEExperts) and mod.has_lora:
            resolved_moe: Literal["subspace", "residual"] = (
                ("residual" if mod.quant_order == "quant_then_lora" else "subspace") if mode == "auto" else mode
            )
            assert mod.lora_gate_up_A is not None and mod.lora_gate_up_B is not None
            assert mod.lora_down_A is not None and mod.lora_down_B is not None
            gu_w = mod.gate_up_proj if mod.has_gate else mod.up_proj
            assert gu_w is not None
            r1_list = _init_3d_moe_lora_pair(
                gu_w,
                mod.gate_up_weight_quantizer,
                mod.lora_gate_up_A,
                mod.lora_gate_up_B,
                float(mod.lora_scaling),
                is_transposed=mod.is_transposed,
                resolved_mode=resolved_moe,
                seed=seed + count_3d * 2,
            )
            r2_list = _init_3d_moe_lora_pair(
                mod.down_proj,
                mod.down_weight_quantizer,
                mod.lora_down_A,
                mod.lora_down_B,
                float(mod.lora_scaling),
                is_transposed=mod.is_transposed,
                resolved_mode=resolved_moe,
                seed=seed + count_3d * 2 + 1,
            )
            ratios.extend(r1_list)
            ratios.extend(r2_list)
            count_3d += mod.num_experts

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mean_ratio = sum(ratios) / len(ratios) if ratios else 1.0
    return {
        "initialized_2d": count_2d,
        "initialized_3d_experts": count_3d,
        "mean_residual_ratio": float(mean_ratio),
    }


__all__ = ["LoftQMode", "apply_loftq_init"]
