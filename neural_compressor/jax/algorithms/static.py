"""Static quantization algorithm entry point for JAX models."""

# Copyright (c) 2025-2026 Intel Corporation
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

from typing import Callable, Optional, OrderedDict, Union

import keras
from keras_hub.models import Gemma3CausalLM

from neural_compressor.common import logger
from neural_compressor.common.utils import STATIC_QUANT
from neural_compressor.jax.algorithms.smooth_quant import apply_smooth_quant
from neural_compressor.jax.quantization.config import JaxBaseConfig
from neural_compressor.jax.quantization.layers_static import static_quant_mapping
from neural_compressor.jax.utils import register_algo
from neural_compressor.jax.utils.utility import (
    dtype_mapping,
    iterate_over_layers,
)


@register_algo(name=STATIC_QUANT)
def static_quantize(
    model: keras.Model,
    configs_mapping: Optional[OrderedDict[Union[str, str], OrderedDict[str, JaxBaseConfig]]] = None,
    calib_function: Callable = None,
) -> keras.Model:
    """Quantize model using Static quantization algorithm.

    Args:
        model (keras.Model): JAX model to be quantized.
        configs_mapping (Optional[OrderedDict[Union[str, str], OrderedDict[str, BaseConfig]]]): Mapping of configurations
            for the algorithm.
        calib_function (Optional[Callable]): Calibration function used to collect activation statistics.

    Returns:
        keras.Model: The model with quantized layers.
    """

    if calib_function is None:
        raise ValueError("Calibration function must be provided for static quantization.")

    # Build set of layer paths that this algorithm should process
    layer_configs = {op_path: cfg for (op_path, _op_type), cfg in configs_mapping.items() if cfg.name == STATIC_QUANT}

    qmodel = model

    # SmoothQuant runs first, on the unquantized model: it calibrates per-channel activation ranges and folds the
    # smoothing factors into the weights, so the static calibration below sees the smoothed activations. Each group of
    # projections sharing an input uses the settings of its layers' configs. Only Gemma3 is supported: other models
    # get a warning, without searching the model or an extra calibration pass.
    if any(getattr(cfg, "smooth_quant", False) for cfg in layer_configs.values()):
        if isinstance(qmodel, Gemma3CausalLM):

            def layer_settings(layer):
                cfg = layer_configs.get(layer.path if layer.path else layer.name)
                return None if cfg is None else (bool(cfg.smooth_quant), cfg.smooth_quant_alpha)

            apply_smooth_quant(qmodel, calib_function, layer_settings=layer_settings)
        else:
            logger.warning(
                "SmoothQuant is supported for Gemma3CausalLM models only, not %s; it is skipped.",
                type(qmodel).__name__,
            )

    for layer in qmodel._flatten_layers():
        layer_id = layer.path if layer.path else layer.name
        if layer_id not in layer_configs:
            continue
        config = layer_configs[layer_id]
        weight_dtype = dtype_mapping[config.weight_dtype]
        activation_dtype = dtype_mapping[config.activation_dtype]
        static_quant_mapping[layer.__class__].prepare(
            layer,
            weight_dtype,
            activation_dtype,
            config.const_scale,
            config.const_weight,
            config.weight_scale_granularity,
            config.dot_product_attention_enable,
        )
        layer.add_observers()

    calib_function(qmodel)
    _record_calibration_counts(qmodel)

    operations = [
        lambda layer: layer.add_variables(),
        lambda layer: layer.convert(),
        lambda layer: layer.post_quantization_cleanup(),
    ]
    iterate_over_layers(qmodel, operations, filter_function=lambda c: c in static_quant_mapping.values())

    return qmodel


def _record_calibration_counts(model):
    """Store the calibration amount seen by the first observer as ``model._inc_calibration_counts``.

    Every observed activation sees each calibration forward pass once, so the first calibrated observer is
    representative. Used for the quantization recipe saved with the model.
    """
    counts = None
    for layer in model._flatten_layers():
        if hasattr(layer, "get_calibration_counts"):
            c = layer.get_calibration_counts()
            if c["num_batches"] > 0:
                counts = c
                break
    object.__setattr__(model, "_inc_calibration_counts", counts)
