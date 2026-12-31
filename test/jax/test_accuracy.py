#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Accuracy-focused tests for JAX quantization on specific model architectures.
Tests 2-layer model with known behaviors and data patterns.

Key FP8 quantization insights:
- FP8_E5M2 has discrete representable values (not continuous scaling)
- Each quantize->dequantize (QDQ) step introduces rounding to nearest FP8 value
- Cumulative precision loss through multiple QDQ operations
- Scale factors determine the range mapping to FP8's limited precision
"""

from functools import reduce

import jax
import keras
import pytest
from jax import numpy as jnp
from jax_test_utility import compute_expected_qdq_dense_output

from neural_compressor.jax import DynamicQuantConfig, StaticQuantConfig, quantize_model
from neural_compressor.jax.utils.utility import dtype_mapping

_fp8_dtypes = ["fp8_e4m3", "fp8_e5m2"]
_int_dtypes = ["int8"]
# Valid (weight_dtype, activation_dtype) pairs:
# all fp8 cross-combinations + same-dtype integer pairs
_dtype_pairs = [(f1, f2) for f1 in _fp8_dtypes for f2 in _fp8_dtypes] + [(i, i) for i in _int_dtypes]


@pytest.fixture(scope="module")
def use_onednn_custom_calls():
    """Return True if XLA uses oneDNN custom calls underneath."""
    x = jnp.ones((512, 512), jnp.float32)
    hlo = jax.jit(jnp.matmul).lower(x, x).compile().as_text()
    return "__onednn$" in hlo


@pytest.fixture(scope="module")
def use_excess_precision():
    """Return True if XLA drops a lossy f32 -> bf16 -> f32 round trip (excess precision)."""
    x = jnp.float32(1 + 2**-10)  # not representable in bf16 (8-bit mantissa), rounds to 1.0
    y = jax.jit(lambda v: v.astype(jnp.bfloat16).astype(jnp.float32))(x)
    return bool(y == x)


def _read_value(var_or_array, is_const):
    """Return numeric value whether variable has `.value` or is a plain array."""
    return var_or_array if is_const else var_or_array.value


@pytest.mark.parametrize(
    "config_cls,dtype,batch,pruned",
    [
        (DynamicQuantConfig, "fp8_e4m3", [[1, -1, 0.5, -0.25], [-0.5, 1, -1, 0.25]], True),
        (StaticQuantConfig, "fp8_e5m2", [[0.0] * 4] * 2, False),
        (DynamicQuantConfig, "int8", [[-1.25] * 4] * 2, False),
    ],
    ids=["zero_channel", "zero_batch", "constant_batch"],
)
@pytest.mark.smoke_test
def test_dense_degenerate_ranges(config_cls, dtype, batch, pruned):
    inputs = keras.Input(shape=(4,))
    model = keras.Model(inputs, keras.layers.Dense(3)(inputs))
    kernel = jnp.array([[1, 1, -0.5], [0.2, 0.5, 1], [-0.1, -1, 0.25], [0.3, 0.25, 0.5]])
    if pruned:
        kernel = kernel.at[:, 0].set(0)
    model.set_weights([kernel, jnp.array([0.25, -0.5, 0.75])])
    batch = jnp.array(batch)
    expected = model(batch)

    config = config_cls(weight_dtype=dtype, activation_dtype=dtype, weight_scale_granularity="per_channel")
    calibrate = (lambda m: m(batch)) if config_cls is StaticQuantConfig else None
    q_model = quantize_model(model, config, calibrate)
    actual = jax.jit(q_model)(batch)
    assert jnp.allclose(actual, expected, rtol=0, atol=0.01 if dtype == "int8" else 0)


@pytest.mark.parametrize("dynamic", [False, True], ids=["dynamic=False", "dynamic=True"])
@pytest.mark.parametrize("const_vars", [False, True], ids=["const_vars=False", "const_vars=True"])
@pytest.mark.parametrize(
    "weight_scale_granularity", ["per_tensor", "per_channel"], ids=["granularity=per_tensor", "granularity=per_channel"]
)
@pytest.mark.parametrize("inplace", [False, True], ids=["inplace=False", "inplace=True"])
@pytest.mark.parametrize("model_dtype", ["float32", "bfloat16"], ids=["model_dtype=float32", "model_dtype=bfloat16"])
@pytest.mark.parametrize(
    "weight_dtype,activation_dtype",
    _dtype_pairs,
    ids=[f"weight_dtype={w}-activation_dtype={a}" for w, a in _dtype_pairs],
)
@pytest.mark.smoke_test
def test_simple_linear_model_accuracy(
    dynamic,
    const_vars,
    weight_scale_granularity,
    inplace,
    model_dtype,
    weight_dtype,
    activation_dtype,
    use_onednn_custom_calls,
    use_excess_precision,
):
    """Test accuracy on a simple linear model."""
    if weight_dtype != activation_dtype:
        pytest.skip("Different weight and activation quantization data formats are not supported yet.")

    # Build model
    model_dtype_jnp = jnp.dtype(model_dtype)
    model = keras.Sequential(
        [
            keras.Input(shape=(9,)),
            keras.layers.Dense(4, activation="linear", use_bias=False, dtype=model_dtype_jnp),
            keras.layers.Dense(2, activation="linear", use_bias=False, dtype=model_dtype_jnp),
        ]
    )

    # Set weights
    all_weights = []
    for i, layer in enumerate(model.layers):
        kernel = layer.get_weights()[0]  # These dense layers only have kernel weights
        shape = kernel.shape
        num_values = reduce(lambda x, y: x * y, shape)
        weights = jnp.linspace(-1, 1, num_values) + 0.1 * (i + 1)
        weights = weights.reshape(shape)
        layer.set_weights((weights,))
        all_weights.append(weights)

    # Prepare inputs and calibration set
    test_input = jnp.array(
        [1.0, 2.0, 2.0, 0.0, -1.0, -3.0, 0.5, 0.5, float(jnp.finfo("float8_e5m2").max + 100)]
    ).reshape(1, 9)
    calib_tensor = jnp.arange(1, 10).reshape((1, 9))

    def calib_function(model):
        _ = model(calib_tensor)

    # Create quantization config
    if dynamic:
        config = DynamicQuantConfig(
            weight_dtype=weight_dtype,
            activation_dtype=activation_dtype,
            weight_scale_granularity=weight_scale_granularity,
            const_scale=const_vars,
            const_weight=const_vars,
        )
        q_model = quantize_model(model, config, inplace=inplace)
    else:
        config = StaticQuantConfig(
            weight_dtype=weight_dtype,
            activation_dtype=activation_dtype,
            weight_scale_granularity=weight_scale_granularity,
            const_scale=const_vars,
            const_weight=const_vars,
        )
        q_model = quantize_model(model, config, calib_function, inplace=inplace)

    # Calculate expected outputs and scales
    expected_output, expected_activation_scales, expected_weight_scales = compute_expected_qdq_dense_output(
        test_input,
        calib_tensor,
        all_weights,
        dtype_mapping[weight_dtype],
        dtype_mapping[activation_dtype],
        dynamic,
        model_dtype,
        weight_scale_granularity,
        use_onednn_custom_calls,
        use_excess_precision,
    )

    # Run inference
    quantized_output = jax.jit(q_model)(test_input)

    # Compare results with expectations
    assert jnp.allclose(
        quantized_output, expected_output, rtol=1e-5
    ), f"Quantized output mismatch: expected {expected_output}, got {quantized_output}"

    for i, (q_layer, exp_w_scale) in enumerate(zip(q_model.layers, expected_weight_scales)):
        w_scale_val = _read_value(q_layer.w_scale, const_vars)
        assert jnp.allclose(
            jnp.array(w_scale_val), jnp.array(exp_w_scale), rtol=1e-5
        ), f"Weight scale mismatch at layer {i}: expected {exp_w_scale}, got {w_scale_val}"

    if not dynamic:
        for i, (q_layer, exp_a_scale) in enumerate(zip(q_model.layers, expected_activation_scales)):
            a_scale_val = _read_value(q_layer.a_scale, const_vars)
            assert jnp.allclose(
                jnp.array(a_scale_val), jnp.array(exp_a_scale), rtol=1e-5
            ), f"Activation scale mismatch at layer {i}: expected {exp_a_scale}, got {a_scale_val}"
