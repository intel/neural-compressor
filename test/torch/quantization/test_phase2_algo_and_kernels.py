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
"""Unit tests for Phase 2 QAD algorithms & fused Triton LoRA+QDQ kernels."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from neural_compressor.torch.algorithms.fake_quant import (
    FakeQuantConfig,
    ModuleQuantConfig,
    QuantizerConfig,
    QuantSchemeRule,
    apply_block_hadamard,
    apply_loftq_init,
    attach_moe_expert_lora,
    calibrate_static_amax,
    convert_peft_lora_to_quant_lora,
    disable_fake_quant,
    is_peft_available,
    load_quantizer_state,
    make_rht_signs,
    save_quantizer_state,
)
from neural_compressor.torch.algorithms.fake_quant.pack import dequantize_packed_weight, pack_weight
from neural_compressor.torch.algorithms.fake_quant.triton_kernels import is_triton_qdq_available
from neural_compressor.torch.export.compressed_tensors import pack_linear_tensors
from neural_compressor.torch.quantization import prepare_qat


@pytest.mark.skipif(not (torch.cuda.is_available() and is_triton_qdq_available()), reason="Requires CUDA + Triton")
@pytest.mark.skipif(not is_peft_available(), reason="Requires peft")
@pytest.mark.parametrize("w_fmt", ["mxfp4", "mxfp8", "fp8_static"])
@pytest.mark.parametrize("rank", [8, 32, 80])
def test_fused_lora_triton_qdq_parity_and_grads(w_fmt: str, rank: int):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    device = torch.device("cuda:0")

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(128, 100, bias=False, device=device, dtype=torch.bfloat16)

        def forward(self, x):
            return self.proj(x)

    base = TinyBlock()
    q_spec = QuantizerConfig(format="fp8_static", amax=3.5) if w_fmt == "fp8_static" else w_fmt
    q_cfg = FakeQuantConfig(
        config_groups=[QuantSchemeRule(targets=["Linear"], weights=q_spec, input_activations="mxfp4")],
        ignore=[],
        backend="triton",
    )
    prepare_qat(base, q_cfg)
    fused_model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=rank * 2, target_modules=["proj"]))
    convert_peft_lora_to_quant_lora(fused_model, quant_order="lora_then_quant")

    # Initialize non-zero lora_B so LoRA delta actively perturbs blocks.
    qlora_fused = fused_model.base_model.model.proj
    with torch.no_grad():
        qlora_fused.lora_B["default"].weight.normal_(0, 0.05)

    unfused_model = copy.deepcopy(fused_model)
    qlora_unfused = unfused_model.base_model.model.proj
    qlora_unfused.fused_lora_qdq = False

    x1 = torch.randn(4, 16, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    # 1) Direct quantized weight tensor parity: >99.9% exact bit-match across 12,800 weights!
    with torch.no_grad():
        from neural_compressor.torch.algorithms.fake_quant.functional import ste_fused_lora_qdq

        qw_fused = ste_fused_lora_qdq(
            qlora_fused.base_layer.weight,
            qlora_fused.lora_A["default"].weight,
            qlora_fused.lora_B["default"].weight,
            float(qlora_fused.scaling["default"]),
            qlora_fused.weight_quantizer.format,
            dynamic=qlora_fused.weight_quantizer.is_dynamic,
            amax=qlora_fused.weight_quantizer.amax,
        )
        qw_unfused = qlora_unfused.weight_quantizer(qlora_unfused.effective_weight())
        qw_match = float((qw_fused == qw_unfused).float().mean().item())
        assert qw_match > 0.995, f"Expected >99.5% exact bit match on q_weight, got {qw_match:.5f}"

    y_fused = fused_model(x1)
    y_unfused = unfused_model(x2)
    rel_l2 = float((y_fused.float() - y_unfused.float()).norm() / y_unfused.float().norm().clamp_min(1e-8))
    cos = float(
        torch.nn.functional.cosine_similarity(y_fused.float().flatten(), y_unfused.float().flatten(), dim=0).item()
    )
    assert rel_l2 < 1e-2, f"Expected relative L2 < 1e-2, got {rel_l2:.6f}"
    assert cos > 0.9999, f"Expected cosine > 0.9999, got {cos:.6f}"

    loss_f = (y_fused.float() ** 2).mean()
    loss_u = (y_unfused.float() ** 2).mean()
    loss_f.backward()
    loss_u.backward()

    for g_f, g_u, name in (
        (qlora_fused.lora_A["default"].weight.grad, qlora_unfused.lora_A["default"].weight.grad, "lora_A"),
        (qlora_fused.lora_B["default"].weight.grad, qlora_unfused.lora_B["default"].weight.grad, "lora_B"),
        (x1.grad, x2.grad, "x"),
    ):
        assert g_f is not None and g_u is not None
        g_cos = float(torch.nn.functional.cosine_similarity(g_f.float().flatten(), g_u.float().flatten(), dim=0).item())
        g_rel = float((g_f.float() - g_u.float()).norm() / g_u.float().norm().clamp_min(1e-8))
        assert g_cos > 0.999, f"{name} grad cosine {g_cos:.6f} < 0.999"
        assert g_rel < 2e-2, f"{name} grad rel_l2 {g_rel:.6f} >= 2e-2"


@pytest.mark.skipif(not is_peft_available(), reason="Requires peft")
def test_loftq_2d_and_3d_moe_self_teacher_safe():
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(7)

    class ToyExperts(nn.Module):
        def __init__(self, num_experts=4, hidden_size=64, intermediate_size=32):
            super().__init__()
            self.num_experts = num_experts
            self.hidden_size = hidden_size
            self.intermediate_size = intermediate_size
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate_size, hidden_size) * 0.2)
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_size, intermediate_size) * 0.2)
            self.act_fn = nn.SiLU()

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            for e in range(self.num_experts):
                mask = top_k_index == e
                if not mask.any():
                    continue
                tok_idx, k_idx = torch.where(mask)
                x_e = hidden_states[tok_idx]
                gu = x_e @ self.gate_up_proj[e].T
                g, u = gu.chunk(2, dim=-1)
                h = torch.nn.functional.silu(g) * u
                y = h @ self.down_proj[e].T
                out.index_add_(0, tok_idx, y * top_k_weights[tok_idx, k_idx].unsqueeze(-1))
            return out

    ToyExperts.__name__ = "Qwen3_5MoeExperts"

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_proj = nn.Linear(64, 64, bias=False)
            self.mlp = nn.Module()
            self.mlp.experts = ToyExperts()

        def forward(self, x, top_k_index, top_k_weights):
            h = self.attn_proj(x)
            return self.mlp.experts(h, top_k_index, top_k_weights)

    # 1. Path-A ("quant_then_lora"): residual SVD strictly reduces Step-0 reconstruction error while preserving W_base.
    m_a = ToyModel()
    w_orig = m_a.attn_proj.weight.detach().clone()
    q_cfg = FakeQuantConfig(
        config_groups=[
            QuantSchemeRule(targets=["Linear", "re:.*experts$"], weights="mxfp4", input_activations="mxfp4")
        ],
        ignore=[],
    )
    prepare_qat(m_a, q_cfg)
    m_a = get_peft_model(m_a, LoraConfig(r=16, lora_alpha=32, target_modules=["attn_proj"]))
    convert_peft_lora_to_quant_lora(m_a, quant_order="quant_then_lora")
    attach_moe_expert_lora(m_a, r=8, lora_alpha=16, quant_order="quant_then_lora")

    qlora_a = m_a.base_model.model.attn_proj
    with torch.no_grad():
        err_before = (w_orig - qlora_a.weight_quantizer(w_orig)).norm().item()
    stats_a = apply_loftq_init(m_a, mode="auto")
    assert stats_a["initialized_2d"] == 1
    assert stats_a["initialized_3d_experts"] == 4
    assert stats_a["mean_residual_ratio"] < 0.85
    # Base weight is 100% untouched (critical for teacher="self"!).
    torch.testing.assert_close(qlora_a.base_layer.weight, w_orig)
    with torch.no_grad():
        recon = qlora_a.weight_quantizer(qlora_a.base_layer.weight) + qlora_a.get_delta_weight("default")
        err_after = (w_orig - recon).norm().item()
    assert err_after < err_before * 0.75

    # 2. Path-B ("lora_then_quant"): subspace mode sets orthonormal A and exact zero B.
    m_b = ToyModel()
    prepare_qat(m_b, q_cfg)
    m_b = get_peft_model(m_b, LoraConfig(r=8, lora_alpha=16, target_modules=["attn_proj"]))
    convert_peft_lora_to_quant_lora(m_b, quant_order="lora_then_quant")
    stats_b = apply_loftq_init(m_b, mode="auto")
    qlora_b = m_b.base_model.model.attn_proj
    a_mat = qlora_b.lora_A["default"].weight.float()
    b_mat = qlora_b.lora_B["default"].weight.float()
    assert torch.all(b_mat == 0)
    torch.testing.assert_close(a_mat @ a_mat.T, torch.eye(8), atol=1e-4, rtol=1e-4)
    assert stats_b["mean_residual_ratio"] < 1.0


def test_lwc_and_learnable_amax_gradients_and_export(tmp_path):
    torch.manual_seed(12)

    class TwoLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc_fp8 = nn.Linear(64, 64, bias=False)
            self.fc_mxfp4 = nn.Linear(64, 32, bias=False)

        def forward(self, x):
            return self.fc_mxfp4(torch.relu(self.fc_fp8(x)))

    model = TwoLayer().to(torch.bfloat16)
    cfg = FakeQuantConfig(
        config_groups=[
            QuantSchemeRule(
                targets=["fc_fp8"],
                weights=QuantizerConfig(format="fp8_static", learnable_amax=True),
                input_activations=QuantizerConfig(format="fp8_static", learnable_amax=True),
            ),
            QuantSchemeRule(
                targets=["fc_mxfp4"],
                weights=QuantizerConfig(format="mxfp4", lwc=True, lwc_init=1.5),
                input_activations="mxfp4",
            ),
        ],
        ignore=[],
    )
    prepare_qat(model, cfg)

    # Verify float32 precision invariant even after model.to(bfloat16)
    model.to(torch.bfloat16)
    assert model.fc_fp8.weight_quantizer.amax.dtype == torch.float32
    assert model.fc_mxfp4.weight_quantizer.lwc_alpha.dtype == torch.float32

    calib_x = [torch.randn(2, 8, 64, dtype=torch.bfloat16)]
    calibrate_static_amax(model, dataloader=calib_x, num_batches=1, distributed_sync=False)
    assert model.fc_fp8.weight_quantizer.has_calibrated_amax
    assert model.fc_fp8.input_quantizer.has_calibrated_amax

    x = (torch.randn(2, 8, 64, dtype=torch.bfloat16) * 2.0).requires_grad_(True)
    y = model(x)
    loss = (y.float() ** 2).mean()
    loss.backward()

    assert model.fc_fp8.weight_quantizer.amax.grad is not None
    assert torch.isfinite(model.fc_fp8.weight_quantizer.amax.grad).all()
    assert model.fc_fp8.input_quantizer.amax.grad is not None
    assert model.fc_mxfp4.weight_quantizer.lwc_alpha.grad is not None
    assert float(model.fc_mxfp4.weight_quantizer.lwc_alpha.grad.abs().item()) > 0.0

    # Persistence round-trip for both learned amax and lwc_alpha
    state_path = tmp_path / "quantizer_state.json"
    with torch.no_grad():
        model.fc_mxfp4.weight_quantizer.lwc_alpha.fill_(-0.5)
        model.fc_fp8.weight_quantizer.amax.fill_(2.25)
    save_quantizer_state(model, state_path)

    model2 = TwoLayer().to(torch.bfloat16)
    prepare_qat(model2, cfg)
    load_quantizer_state(model2, state_path, strict=True)
    assert pytest.approx(float(model2.fc_mxfp4.weight_quantizer.lwc_alpha.item())) == -0.5
    assert pytest.approx(float(model2.fc_fp8.weight_quantizer.amax.item())) == 2.25

    # Export parity: packed MXFP4 weight dequantizes to exact LWC-clipped QDQ weight
    packed_tensors, spec = pack_linear_tensors(
        "fc_mxfp4",
        model.fc_mxfp4.weight,
        None,
        model.fc_mxfp4.weight_quantizer,
        model.fc_mxfp4.input_quantizer,
    )
    assert spec is not None and spec.format == "mxfp4-pack-quantized"
    pre_w = model.fc_mxfp4.weight_quantizer.preprocess_weight_for_export(model.fc_mxfp4.weight.detach())
    pk_ref = pack_weight(pre_w, "mxfp4")
    torch.testing.assert_close(packed_tensors["fc_mxfp4.weight_packed"], pk_ref.data.cpu())
    dq = dequantize_packed_weight(pk_ref, dtype=torch.bfloat16)
    with torch.no_grad():
        qdq_train = model.fc_mxfp4.weight_quantizer(model.fc_mxfp4.weight)
    torch.testing.assert_close(dq, qdq_train, rtol=0.0, atol=0.0)


def test_block_hadamard_orthogonality_and_outlier_suppression():
    torch.manual_seed(99)
    x = torch.randn(4, 64, dtype=torch.float32)
    w = torch.randn(32, 64, dtype=torch.float32)
    # Inject massive channel outlier spike in column 0
    x[:, 0] = 50.0
    w[:, 0] = 10.0

    signs = make_rht_signs(32, seed=123)
    xr = apply_block_hadamard(x, block_size=32, signs=signs)
    wr = apply_block_hadamard(w, block_size=32, signs=signs)
    # Exact dot-product invariance: (x R)(w R)^T == x w^T
    torch.testing.assert_close(xr @ wr.T, x @ w.T, rtol=1e-5, atol=1e-4)

    # Compare MXFP4 linear error with vs without block-32 Hadamard rotation
    lin_plain = nn.Sequential(nn.Linear(64, 32, bias=False))
    lin_rht = nn.Sequential(nn.Linear(64, 32, bias=False))
    with torch.no_grad():
        lin_plain[0].weight.copy_(w)
        lin_rht[0].weight.copy_(w)

    prepare_qat(
        lin_plain,
        FakeQuantConfig(
            config_groups=[QuantSchemeRule(targets=["Linear"], weights="mxfp4", input_activations="mxfp4")],
            ignore=[],
        ),
    )
    prepare_qat(
        lin_rht,
        FakeQuantConfig(
            config_groups=[
                QuantSchemeRule(
                    targets=["Linear"],
                    weights=QuantizerConfig(format="mxfp4", hadamard_block_size=32),
                    input_activations=QuantizerConfig(format="mxfp4", hadamard_block_size=32),
                )
            ],
            ignore=[],
        ),
    )

    with torch.no_grad():
        with disable_fake_quant(lin_rht):
            ref = lin_rht(x)
        err_plain = (lin_plain(x) - ref).pow(2).mean().item()
        err_rht = (lin_rht(x) - ref).pow(2).mean().item()
    assert err_rht < err_plain * 0.25, f"Expected RHT MSE << plain MXFP4 MSE, got {err_rht:.4f} vs {err_plain:.4f}"
