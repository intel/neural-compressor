JAX
=====

- [Introduction](#introduction)
- [Quantization API](#quantization-api)
- [Common Configuration](#common-configuration)
- [Dynamic Quantization](#dynamic-quantization)
- [Post-Training Static Quantization](#post-training-static-quantization)
- [Examples](#examples)
- [Backend and Device](#backend-and-device)


## Introduction

`neural_compressor.jax` provides an API for applying quantization to Keras models such as ViT and Gemma3.
Since only JAX is supported as the Keras backend, the environment variable `KERAS_BACKEND` should be set to `jax`.
The following 8-bit data types are supported for weights and activations:

| dtype | Description |
|---|---|
| `fp8_e4m3` (default) | FP8 E4M3 (`ml_dtypes.float8_e4m3fn`) |
| `fp8_e5m2` | FP8 E5M2 (`ml_dtypes.float8_e5m2`) |
| `fp8` | FP8 E4M3 with IEEE-style special values (`ml_dtypes.float8_e4m3`) |
| `int8` | 8-bit integer |

Mixing floating-point and integer dtypes (e.g. `fp8` weights with `int8` activations) is not supported.

Quantized models can be saved and loaded using standard Keras APIs
([save_model](https://keras.io/api/models/model_saving_apis/model_saving_and_loading/#savemodel-function) and
[load_model](https://keras.io/api/models/model_saving_apis/model_saving_and_loading/#loadmodel-function))
or Keras Hub APIs
([save_to_preset](https://keras.io/keras_hub/api/base_classes/task/#savetopreset-method) and
[from_preset](https://keras.io/keras_hub/api/base_classes/task/#frompreset-method)).
This approach allows users to take advantage of pre-quantized models with minimal code change - just add one line:
```python
import neural_compressor.jax
```

Quantization was developed primarily to improve the performance of Keras models on Intel® Xeon® processors,
but it can potentially be used on other platforms as well.

## Quantization API

```python
def quantize_model(
    model: keras.Model,
    quant_config: JaxBaseConfig,
    calib_function: Callable = None,
    inplace: bool = True
):
    """Return a quantized Keras model according to the given configuration.

    Args:
        model:          FP32/BF16 Keras model to be quantized.
        quant_config:   Quantization configuration, a single config (`StaticQuantConfig` or `DynamicQuantConfig`)
                        or a composable config created with `config1 + config2`.
        calib_function: Function used for model calibration, required for static quantization.
        inplace:        When True, the original model is modified in-place and should not be used
                        afterward. When False, a copy of the original model is quantized.

    Returns:
        The quantized model.
    """
```

Complete usage example: [helloworld.py](../../examples/jax/keras/helloworld.py)

## Common Configuration

`StaticQuantConfig` and `DynamicQuantConfig` share the following parameters:

| Parameter | Default | Description |
|---|---|---|
| `weight_dtype` | `"fp8_e4m3"` | Data type of the weights, see the dtype table above. |
| `activation_dtype` | `"fp8_e4m3"` | Data type of the activations, see the dtype table above. |
| `weight_scale_granularity` | `"per_tensor"` | `"per_tensor"` or `"per_channel"` weight scales. |
| `const_scale` | `False` | Use constant scale factors for quantization. |
| `const_weight` | `False` | Use constant quantized weights. |
| `dot_product_attention_enable` | `False` | Allow quantized attention layers to use the fused dot-product-attention path. |
| `white_list` | `"*"` | Layers to quantize: layer classes, class names or path regexes. |
| `exclude_list` | `None` | Layer class names or path regexes to skip. |

Configs can be combined to apply different settings to different layers, e.g.
`StaticQuantConfig() + StaticQuantConfig(weight_dtype="fp8_e5m2", white_list=[r"decoder_block_0/"])`.

## Dynamic Quantization

Weights are quantized offline, while activation scales are computed on the fly during inference, so no calibration
data is needed:

```python
from neural_compressor.jax import DynamicQuantConfig, quantize_model

config = DynamicQuantConfig(weight_dtype="fp8_e4m3", activation_dtype="fp8_e4m3")
qmodel = quantize_model(model, config)
```

## Post-Training Static Quantization

The maximum absolute values of weights and activations are collected offline using a *calibration* dataset.
This dataset should be representative of the data distribution expected during inference.
The calibration process runs on the original FP32/BF16 model and records tensor distributions for scale calculations.
Typically, preparing several dozen samples is sufficient for calibration.

```python
from neural_compressor.jax import StaticQuantConfig, quantize_model


def calib_function(model):
    for batch in calibration_data:
        model(batch)


config = StaticQuantConfig(weight_dtype="fp8_e4m3", activation_dtype="fp8_e4m3")
qmodel = quantize_model(model, config, calib_function)
```

### SmoothQuant

[SmoothQuant](https://arxiv.org/abs/2211.10438) moves activation outliers into the weights before static quantization,
which makes per-tensor activation scales more accurate. Enable it on `StaticQuantConfig`:

```python
config = StaticQuantConfig(
    weight_dtype="fp8_e4m3",
    activation_dtype="fp8_e4m3",
    smooth_quant=True,  # default False
    smooth_quant_alpha=0.5,  # migration strength in [0, 1]
)
qmodel = quantize_model(model, config, calib_function)
```

or in a JSON config: `{"quantization_type": "static_quant", "config": {..., "smooth_quant": true, "smooth_quant_alpha": 0.5}}`.

The calibration function runs twice: first to collect per-input-channel activation ranges, then for the usual static
calibration on the smoothed model. For each group of linear layers that read the same input, the factors
`s = max|x|^alpha / max|W|^(1 - alpha)` (clipped to [0.01, 100]) multiply the weight input channels, and `1 / s` is
folded into the layer that produces the input. No operation is added, so the quantized model has the same layers,
kernels and speed as without SmoothQuant. The smoothing is part of the saved weights; the SmoothQuant options are
stored with the model like the other options (loading does not smooth or calibrate again).

SmoothQuant can be enabled for part of the model with a composable config, e.g.
`StaticQuantConfig() + StaticQuantConfig(smooth_quant=True, white_list=[r"decoder_block_0/"])`. Projections that read the
same input share one smoothing factor, so a group is smoothed only if all of its quantized projections enable
SmoothQuant with the same `smooth_quant_alpha`; otherwise it is skipped with a warning.

Supported blocks (`SMOOTH_RULES` in `neural_compressor/jax/algorithms/smooth_quant.py`):

| Block | Smoothed inputs | Folded into |
|---|---|---|
| keras-hub `Gemma3DecoderBlock` | q/k/v projections | `pre_attention_norm` |
| | gate / up projections | `pre_ffw_norm` |
| | down projection | up projection output channels |
| | attention output projection | value projection output channels (shared by the query heads of a kv head) |

SmoothQuant is applied to `Gemma3CausalLM` models only; for other models a warning is logged and the model is
quantized without it.

SmoothQuant increases the accuracy of static quantization: for example, for Gemma3-4B-instruct with fp8 e4m3 and
per-tensor weight scales, BoolQ accuracy goes from 81.07% to 82.14% with `smooth_quant_alpha=0.5`.

## Examples

Examples of how to quantize a model and use a pre-quantized model can be found below.

- Usage examples shown on simple Keras model:
  - [Simple model](../../examples/jax/keras/simple_model/README.md)
- Examples of quantizing real Keras models using Neural Compressor
  - [Gemma3](../../examples/jax/keras/gemma/README.md)
  - [ViT](../../examples/jax/keras/vit/README.md)

## Backend and Device

Although Intel® Neural Compressor can run on any platform supporting 8-bit floating point with Keras using the JAX backend,
performance improvements from quantization will be visible on Intel® Xeon® processors
(with AMX-FP8 extension) with JAX version [v0.10](https://github.com/jax-ml/jax/releases/tag/jax-v0.10.0) or later
(see the full [JAX releases](https://github.com/jax-ml/jax/releases) page).
