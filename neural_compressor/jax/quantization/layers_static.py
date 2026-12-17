"""Static quantized layer implementations for JAX-backed Keras models."""

# Copyright (c) 2025-2026 Intel Corporation
#
# Portions of this code are derived from:
# - Keras (https://github.com/keras-team/keras)
# - Keras-hub, Copyright 2024, KerasHub authors (https://github.com/keras-team/keras-hub)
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


import jax
import keras
import keras.layers
import keras_hub.layers
import numpy as np
from jax import numpy as jnp
from keras import ops
from keras.src.backend.common.masking import set_keras_mask
from keras_hub.src.models.gemma3.gemma3_attention import CachedGemma3Attention
from keras_hub.src.models.gemma3.gemma3_vision_encoder import Gemma3VisionAttention
from keras_hub.src.models.gemma4.gemma4_decoder_block import Gemma4TextDecoderBlock
from keras_hub.src.vllm.context import get_vllm_context

from neural_compressor.common import logger
from neural_compressor.jax.quantization.saving import SaveableLayerMixin
from neural_compressor.jax.utils.utility import (
    calculate_w_scale_shape,
    get_dequantize_fun,
    get_q_params,
    get_quantize_fun,
    is_fp8_kv_cache_enabled_by_env,
    verify_api,
)

static_quant_mapping = {}


def register_static_quantized_layer(clso):
    """Register quantized layer class for an original layer class.

    Args:
        clso (type): Original layer class to map to a quantized implementation.

    Returns:
        Callable: Decorator that registers the quantized class.
    """

    def decorator(cls):
        """Attach the quantized class to the static mapping.

        Args:
            cls (type): Quantized layer class to register.

        Returns:
            type: The same class, for decorator chaining.
        """
        static_quant_mapping[clso] = cls
        return cls

    return decorator


class MinMaxObserver(keras.layers.Layer):
    """Observer that tracks running min/max values for calibration."""

    def __init__(self, *args, **kwargs):
        """Initialize the min/max observer layer.

        Args:
            *args: Positional arguments for the base layer.
            **kwargs: Keyword arguments for the base layer.

        Returns:
            None: Initializes the observer layer.
        """
        super().__init__(*args, **kwargs, name="min_max")
        # Track running min/max as non-trainable weights
        self.min_val = self.add_weight(
            shape=(),
            initializer=keras.initializers.Constant(np.inf),
            trainable=False,
            name="min_val",
            dtype=self.compute_dtype,
        )
        self.max_val = self.add_weight(
            shape=(),
            initializer=keras.initializers.Constant(-np.inf),
            trainable=False,
            name="max_val",
            dtype=self.compute_dtype,
        )
        self.supports_masking = True

    def call(self, inputs, mask=None):
        """Update min/max statistics during calibration.

        Args:
            inputs (jnp.ndarray): Input tensor to observe.
            mask (Optional[jnp.ndarray]): Optional mask to ignore padded elements.

        Returns:
            jnp.ndarray: The original inputs for passthrough.
        """
        if 0 not in inputs.shape:
            if mask is not None:
                # Expand mask to match input dimensions if needed
                if len(mask.shape) < len(inputs.shape):
                    for _ in range(len(inputs.shape) - len(mask.shape)):
                        mask = ops.expand_dims(mask, axis=-1)
                # Apply mask to exclude masked positions
                masked_inputs_min = ops.where(mask, inputs, jnp.array(float("inf"), dtype=inputs.dtype))
                masked_inputs_max = ops.where(mask, inputs, jnp.array(float("-inf"), dtype=inputs.dtype))
                batch_min = keras.ops.min(masked_inputs_min)
                batch_max = keras.ops.max(masked_inputs_max)
            else:
                batch_min = keras.ops.min(inputs)
                batch_max = keras.ops.max(inputs)

            self.min_val.assign(keras.ops.minimum(self.min_val, batch_min))
            self.max_val.assign(keras.ops.maximum(self.max_val, batch_max))
        return inputs

    def build(self, input_shape):
        """Override build with no additional variables.

        Args:
            input_shape (Tuple[int, ...]): Input shape for the layer.

        Returns:
            None: No additional variables are created.
        """
        pass

    def get_calibrated_range(self):
        """Return the calibrated min/max range as a tensor.

        Returns:
            jnp.ndarray: Tensor containing min and max values.
        """
        return ops.array((self.min_val, self.max_val))

    def is_calibrated(self):
        """Check if the observer has valid calibration data.

        Returns:
            bool: True if calibrated, False if min (and internally max) are still at initial values.
        """
        return not (jnp.isinf(self.min_val.value).any())


class AbsMaxObserver(keras.layers.Layer):
    """Observer that tracks the running maximum absolute value for calibration."""

    def __init__(self, *args, **kwargs):
        """Initialize the absolute-max observer layer.

        Args:
            *args: Positional arguments for the base layer.
            **kwargs: Keyword arguments for the base layer.

        Returns:
            None: Initializes the observer layer.
        """
        super().__init__(*args, **kwargs, name="abs_max")
        # Track running maximum absolute value as a non-trainable weight
        self.max_abs_val = self.add_weight(
            shape=(),
            initializer=keras.initializers.Constant(-np.inf),
            trainable=False,
            name="max_abs_val",
            dtype=self.compute_dtype,
        )
        self.supports_masking = True

    def call(self, inputs, mask=None):
        """Update the maximum absolute value statistic during calibration.

        Args:
            inputs (jnp.ndarray): Input tensor to observe.
            mask (Optional[jnp.ndarray]): Optional mask to ignore padded elements.

        Returns:
            jnp.ndarray: The original inputs for passthrough.
        """
        if 0 not in inputs.shape:
            if mask is not None:
                # Expand mask to match input dimensions if needed
                if len(mask.shape) < len(inputs.shape):
                    for _ in range(len(inputs.shape) - len(mask.shape)):
                        mask = ops.expand_dims(mask, axis=-1)
                # Apply mask to exclude masked positions
                masked_inputs = ops.where(mask, ops.abs(inputs), jnp.array(float("-inf"), dtype=inputs.dtype))
                batch_max_abs = keras.ops.max(masked_inputs)
            else:
                batch_max_abs = keras.ops.max(ops.abs(inputs))

            self.max_abs_val.assign(keras.ops.maximum(self.max_abs_val, batch_max_abs))
        return inputs

    def build(self, input_shape):
        """Override build with no additional variables.

        Args:
            input_shape (Tuple[int, ...]): Input shape for the layer.

        Returns:
            None: No additional variables are created.
        """
        pass

    def get_calibrated_range(self):
        """Return the calibrated maximum absolute value.

        Returns:
            jnp.ndarray: Tensor containing the maximum absolute value.
        """
        return ops.array((self.max_abs_val,))

    def is_calibrated(self):
        """Check if the observer has valid calibration data.

        Returns:
            bool: True if calibrated, False if the max abs value is still at its initial value.
        """
        return not (jnp.isinf(self.max_abs_val.value).any())


def get_activation_observer(activation_dtype, asymmetric, dtype_policy):
    """Select the appropriate activation observer for a quantization scheme.

    Args:
        activation_dtype (jnp.dtype): Activation dtype used for quantization.
        asymmetric (bool): Whether asymmetric quantization is used.
        dtype_policy (keras.DTypePolicy): dtype policy for the observer layer.

    Returns:
        keras.layers.Layer: An instance of MinMaxObserver or AbsMaxObserver.
    """
    if asymmetric and jnp.issubdtype(activation_dtype, jnp.integer):
        return MinMaxObserver(dtype=dtype_policy)
    return AbsMaxObserver(dtype=dtype_policy)


class StaticQDQLayer(SaveableLayerMixin, keras.layers.Layer):
    """Layer that applies static quantize-dequantize to activations."""

    def __init__(
        self,
        name,
        activation_dtype,
        dtype="float32",
        asymmetric=False,
        const_scale=False,
        fixed_range=None,
    ):
        """Initialize the static QDQ helper layer.

        Args:
            name (str): Layer name.
            activation_dtype (jnp.dtype): Activation dtype used for quantization.
            dtype (str | keras.DTypePolicy): dtype for the layer - see keras.layers.Layer API for details.
            asymmetric (bool): Whether to use asymmetric quantization.
            const_scale (bool): Whether to use constant scales.
            fixed_range (Optional[Tuple[float, float]]): If provided, use this (min, max) range
                instead of collecting calibration data via observers.

        Returns:
            None: Initializes the layer instance.
        """
        super().__init__(name=name, dtype=dtype)
        self._is_quantized = None
        self.activation_dtype = activation_dtype
        self._is_asymmetric = asymmetric
        self.supports_masking = True
        self.const_scale = const_scale
        self.fixed_range = fixed_range
        if fixed_range is not None:
            self.call = self._passthrough
            self.call_q = self._passthrough
            self.call_dq = self._passthrough
        if const_scale:
            self._const_variables = ["a_scale"]
            if asymmetric:
                self._const_variables.append("a_zero_point")
        else:
            self._const_variables = []

    def add_observers(self):
        """Attach observer layers for calibration.

        Skipped when fixed_range is set, as no calibration data is needed.

        Returns:
            None: Adds observer layers.
        """
        if self.fixed_range is not None:
            return
        self._tracker.unlock()
        self.input_observer = get_activation_observer(self.activation_dtype, self._is_asymmetric, self.dtype_policy)
        self._tracker.lock()

    def add_variables(self):
        """Create quantization variables for activations.

        Returns:
            None: Initializes quantization variables.
        """
        self._tracker.unlock()
        if self._is_asymmetric:
            self.a_zero_point = self.add_weight(
                name="a_zero_point",
                shape=(1,),
                initializer="zeros",
                trainable=False,
                autocast=False,
                dtype=jnp.int32,
            )
        self.a_scale = self.add_weight(
            name="a_scale",
            shape=(1,),
            initializer="zeros",
            trainable=False,
            autocast=False,
            dtype=self.compute_dtype,
        )
        self.quantize = get_quantize_fun(dtype=self.activation_dtype, asymmetric=self._is_asymmetric)
        self.dequantize = get_dequantize_fun(dtype=self.compute_dtype, asymmetric=self._is_asymmetric)
        self._tracker.lock()

    def convert(self):
        """Compute activation scale and finalize static quantization.

        Uses fixed_range if set, otherwise reads from the calibration observer.

        Returns:
            None: Updates activation scale variables.
        """
        self._tracker.unlock()
        if self.fixed_range is not None:
            arange = ops.array(self.fixed_range)
        else:
            arange = self.input_observer.get_calibrated_range()
        a_scale, a_zero_point = get_q_params(
            arange, self.activation_dtype, self.compute_dtype, asymmetric=self._is_asymmetric
        )
        if jnp.isinf(a_scale).any().item():
            logger.warning(
                f"Activation scale is inf for layer {self._path}. This may be caused by missing calibration data. "
                "Please make sure to run calibration with representative dataset."
            )
            self._is_quantized = False
            self._tracker.lock()
            return
        self.a_scale.assign(a_scale)
        if self._is_asymmetric:
            self.a_zero_point.assign(a_zero_point)
        self._is_quantized = True
        self._tracker.lock()

    def post_quantization_cleanup(self):
        """Remove observers and finalize quantized call path.

        Returns:
            None: Cleans up observers and sets quantized call.
        """
        if self._is_quantized is None:
            return

        self._tracker.unlock()
        if self._is_quantized:
            self._setup_quantized_ops()

            # convert variables to attributes (const) if needed
            if not hasattr(self, "model_is_during_load"):
                for name in self._const_variables:
                    var = getattr(self, name)
                    value = jnp.array(var.value)
                    self._non_trainable_variables[:] = [v for v in self._non_trainable_variables if v is not var]
                    delattr(self, name)
                    setattr(self, name, value)
        else:
            self.call = self._passthrough
            self.call_q = self._passthrough
            self.call_dq = self._passthrough

            attrs_to_remove = ["a_scale"]
            if self._is_asymmetric:
                attrs_to_remove.append("a_zero_point")
            for attr_name in attrs_to_remove:
                if hasattr(self, attr_name):
                    self._non_trainable_variables[:] = [
                        v for v in self._non_trainable_variables if v is not getattr(self, attr_name)
                    ]
                    delattr(self, attr_name)
            # All variables which names are stored in _const_variables are deleted in above loop
            # so _const_variables can be cleared
            self._const_variables.clear()

        if hasattr(self, "_layers") and hasattr(self, "input_observer"):
            if self.input_observer in self._layers:
                self._layers.remove(self.input_observer)
                del self.input_observer

        self._tracker.lock()

    def call(self, inputs, mask=None):
        """Run calibration observer on inputs.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Observed inputs.
        """
        x = self.input_observer(inputs, mask=mask)
        return x

    def call_q(self, inputs, mask=None):
        """Q-side of split QDQ: observe inputs during calibration.

        During calibration, runs the observer on inputs.
        After post_quantization_cleanup, this is reassigned to quantize-only.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Observed inputs (unchanged values during calibration).
        """
        x = self.input_observer(inputs, mask=mask)
        return x

    def call_dq(self, inputs, mask=None):
        """DQ-side of split QDQ: passthrough during calibration.

        During calibration, passes inputs through unchanged.
        After post_quantization_cleanup, this is reassigned to dequantize-only.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Unmodified inputs.
        """
        return inputs

    def _call_q_quantized(self, inputs, mask=None):
        """Quantize-only using pre-computed scale (inference path).

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Quantized tensor.
        """
        params = self.take_scale()
        return self.quantize(inputs, *params)

    def _call_dq_quantized(self, inputs, mask=None):
        """Dequantize-only using pre-computed scale (inference path).

        Note:
            ``call_q`` must be called first, as it performs calibration
            and computes the scale required by this method.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Dequantized tensor.
        """
        params = self.take_scale()
        return self.dequantize(inputs, *params)

    def _passthrough(self, x, *args, **kwargs):
        """No-op passthrough. Used for disabled quantize/dequantize steps and as call_passthrough.

        Args:
            x (jnp.ndarray): Input tensor.
            *args: Ignored positional params (e.g. scale, zero_point).
            **kwargs: Ignored keyword params (e.g. mask).

        Returns:
            jnp.ndarray: Unmodified input.
        """
        return x

    def _setup_quantized_ops(self):
        """Set up take_scale and reassign call, call_q, call_dq for inference.

        Returns:
            None: Sets self.take_scale, self.call, self.call_q, self.call_dq.
        """
        if self._is_asymmetric and self.const_scale:
            self.take_scale = lambda: (self.a_scale, self.a_zero_point)
        elif self._is_asymmetric:
            self.take_scale = lambda: (self.a_scale.value, self.a_zero_point.value)
        elif self.const_scale:
            self.take_scale = lambda: (self.a_scale,)
        else:
            self.take_scale = lambda: (self.a_scale.value,)
        self.call = self.call_quantized
        self.call_q = self._call_q_quantized
        self.call_dq = self._call_dq_quantized

    def call_quantized(self, inputs, mask=None):
        """Apply quantization pipeline to inputs.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Processed tensor.
        """
        params = self.take_scale()
        x = self.quantize(inputs, *params)
        x = self.dequantize(x, *params)
        return x


class QStaticDenseMixin(SaveableLayerMixin):
    """Mixin that adds static quantization to dense-like layers."""

    @classmethod
    def prepare(
        cls,
        orig,
        weight_dtype,
        activation_dtype,
        const_scale,
        const_weight,
        w_quant_granularity,
        dot_product_attention_enable,
    ):
        """Convert a dense-like layer instance for static quantization.

        Args:
            orig (keras.layers.Layer): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): Whether to use constant scales.
            const_weight (bool): Whether to use constant weight.
            w_quant_granularity (str): Whether to use per_channel or per_tensor quantization for weights
            dot_product_attention_enable (bool): ignored, included for API consistency.

        Returns:
            keras.layers.Layer: The updated layer instance.
        """
        orig._tracker.unlock()
        orig.__class__ = cls
        orig._is_quantized = None
        orig.weight_dtype = weight_dtype
        orig.activation_dtype = activation_dtype
        orig.const_scale = const_scale
        orig.const_weight = const_weight
        orig.w_quant_granularity = w_quant_granularity
        orig._is_int8 = jnp.issubdtype(activation_dtype, jnp.integer)
        orig.kernel_shape = orig.kernel.shape
        if const_scale:
            orig._const_variables = ["a_scale", "w_scale"]
            if orig._is_int8:
                orig._const_variables.append("a_zero_point")
        else:
            orig._const_variables = []
        if const_weight:
            orig._const_variables.append("_kernel_quant")
        orig._tracker.lock()
        return orig

    def add_observers(self):
        """Attach observer layers for calibration.

        Returns:
            None: Adds observer layers.
        """
        self._tracker.unlock()
        self.input_observer = get_activation_observer(self.activation_dtype, self._is_int8, self.dtype_policy)
        self._tracker.lock()

    def add_variables(self):
        """Create quantization variables for activations and weights.

        Returns:
            None: Initializes quantization variables.
        """
        self._tracker.unlock()
        if self._is_int8:
            self.a_zero_point = self.add_weight(
                name="a_zero_point",
                shape=(1,),
                initializer="zeros",
                trainable=False,
                autocast=False,
                dtype=jnp.int32,
            )
        self.a_scale = self.add_weight(
            name="a_scale",
            shape=(1,),
            initializer="zeros",
            trainable=False,
            autocast=False,
            dtype=self.compute_dtype,
        )

        self.w_quant_axis = self._derive_w_quant_axis() if self.w_quant_granularity == "per_channel" else None
        if hasattr(self, "model_is_during_load"):
            w_scale_shape = calculate_w_scale_shape(self.kernel.shape, self.w_quant_axis)
        else:
            w_scale, _ = get_q_params(
                self.kernel, self.weight_dtype, self.compute_dtype, asymmetric=False, axis=self.w_quant_axis
            )
            w_scale_shape = w_scale.shape
            wquantfun = get_quantize_fun(dtype=self.weight_dtype, asymmetric=False)
            _kernel_quant = wquantfun(self.kernel, w_scale, axis=self.w_quant_axis)

        self.w_scale = self.add_weight(
            name="w_scale",
            shape=w_scale_shape,
            initializer="zeros",
            trainable=False,
            autocast=False,
            dtype=self.compute_dtype,
        )
        self._kernel_quant = self.add_weight(
            name="_kernel_quant",
            shape=self.kernel_shape,
            initializer="zeros",
            trainable=False,
            dtype=self.weight_dtype,
            autocast=False,
        )

        if not hasattr(self, "model_is_during_load"):
            self.w_scale.assign(w_scale)
            self._kernel_quant.assign(_kernel_quant)

        self.aquantfun = get_quantize_fun(dtype=self.activation_dtype, asymmetric=self._is_int8)
        self.adequantfun = get_dequantize_fun(dtype=self.compute_dtype, asymmetric=self._is_int8)
        self.wdequantfun = get_dequantize_fun(dtype=self.compute_dtype, asymmetric=False)

        self._tracker.lock()

    def convert(self):
        """Compute activation scale and zero pointc.

        Returns:
            None: Updates quantization variables with calibrated values.
        """
        self._tracker.unlock()

        arange = self.input_observer.get_calibrated_range()
        a_scale, a_zero_point = get_q_params(
            arange, self.activation_dtype, self.compute_dtype, asymmetric=self._is_int8
        )
        if jnp.isinf(a_scale).any().item():
            logger.warning(
                f"Activation scale is inf for layer {self._path}. This may be caused by missing calibration data. "
                "Please make sure to run calibration with representative dataset."
            )
            self._is_quantized = False
            self._tracker.lock()
            return
        self.a_scale.assign(a_scale)
        if self._is_int8:
            self.a_zero_point.assign(a_zero_point)

        self._is_quantized = True
        self._tracker.lock()

    def post_quantization_cleanup(self):
        """Finalize static quantization and drop unused weights.

        Returns:
            None: Cleans up observers and original weights.
        """
        if self._is_quantized is None:
            return

        self._tracker.unlock()
        if self._is_quantized:
            self.call = self.call_int8 if self._is_int8 else self.call_fp8

            self._trainable_variables.remove(self._kernel)
            del self._kernel

            # convert variables to attributes (const) if needed
            if not hasattr(self, "model_is_during_load"):
                for name in self._const_variables:
                    var = getattr(self, name)
                    value = jnp.array(var.value)
                    self._non_trainable_variables[:] = [v for v in self._non_trainable_variables if v is not var]
                    delattr(self, name)
                    setattr(self, name, value)
        else:
            self.call = super().call

            attrs_to_remove = ["a_scale", "w_scale", "_kernel_quant"]
            if self._is_int8:
                attrs_to_remove.append("a_zero_point")
            for attr_name in attrs_to_remove:
                if hasattr(self, attr_name):
                    self._non_trainable_variables[:] = [
                        v for v in self._non_trainable_variables if v is not getattr(self, attr_name)
                    ]
                    delattr(self, attr_name)
            # All variables which names are stored in _const_variables are deleted in above loop
            # so _const_variables can be cleared
            self._const_variables.clear()

        if hasattr(self, "_layers") and hasattr(self, "input_observer"):
            if self.input_observer in self._layers:
                self._layers.remove(self.input_observer)
                del self.input_observer
        self._tracker.lock()

    @property
    def kernel(self):
        """Return the dequantized kernel tensor.

        Returns:
            jnp.ndarray: Dequantized kernel tensor.
        """
        if self._is_quantized:
            if self.const_weight:
                _kernel_quant = self._kernel_quant
            else:
                _kernel_quant = self._kernel_quant.value
            if self.const_scale:
                w_scale = self.w_scale
            else:
                w_scale = self.w_scale.value
            _kernel_quant = self.wdequantfun(_kernel_quant, w_scale, axis=self.w_quant_axis)
            return _kernel_quant
        return ops.convert_to_tensor(super().kernel)

    def call(self, inputs, training=None):
        """Run calibration observer before the dense computation.

        Args:
            inputs (jnp.ndarray): Input tensor.
            training (Optional[bool]): Training mode flag.

        Returns:
            jnp.ndarray: Layer output tensor.
        """
        x = self.input_observer(inputs)
        x = super().call(x, training=training)
        return x

    def call_fp8(self, inputs, training=None):
        """Apply FP8 quantize-dequantize before dense computation.

        Args:
            inputs (jnp.ndarray): Input tensor.
            training (Optional[bool]): Training mode flag.

        Returns:
            jnp.ndarray: Layer output tensor.
        """
        if self.const_scale:
            a_scale = self.a_scale
        else:
            a_scale = self.a_scale.value
        x = self.aquantfun(inputs, a_scale)
        x = self.adequantfun(x, a_scale)
        x = super().call(x, training=training)
        return x

    def call_int8(self, inputs, training=None):
        """Apply int8 quantize-dequantize before dense computation.

        Args:
            inputs (jnp.ndarray): Input tensor.
            training (Optional[bool]): Training mode flag.

        Returns:
            jnp.ndarray: Layer output tensor.
        """
        if self.const_scale:
            a_scale = self.a_scale
            a_zero_point = self.a_zero_point
        else:
            a_scale = self.a_scale.value
            a_zero_point = self.a_zero_point.value
        x = self.aquantfun(inputs, a_scale, a_zero_point)
        x = self.adequantfun(x, a_scale, a_zero_point)
        x = super().call(x, training=training)
        return x


@register_static_quantized_layer(keras.layers.Dense)
class QStaticDense(QStaticDenseMixin, keras.layers.Dense):
    """Statically quantized Dense layer."""

    def _derive_w_quant_axis(self):
        return (0,)


verify_api(keras.layers.Dense, QStaticDense, "call")


@register_static_quantized_layer(keras.layers.EinsumDense)
class QStaticEinsumDense(QStaticDenseMixin, keras.layers.EinsumDense):
    """Statically quantized EinsumDense layer."""

    def _derive_w_quant_axis(self):
        self._set_quantization_info()
        return tuple(int(a) for a in self._kernel_reduced_axes)


verify_api(keras.layers.EinsumDense, QStaticEinsumDense, "call")


class QStaticConv2DMixin(QStaticDenseMixin, keras.layers.Conv2D):
    """Mixin that adds static quantization to Conv2D layers."""

    def call(self, inputs):
        """Run calibration observer before the dense computation.

        Args:
            inputs (jnp.ndarray): Input tensor.

        Returns:
            jnp.ndarray: Layer output tensor.
        """
        x = self.input_observer(inputs)
        x = super(QStaticDenseMixin, self).call(x)
        return x

    def call_fp8(self, inputs):
        """Apply FP8 quantize-dequantize before dense computation.

        Args:
            inputs (jnp.ndarray): Input tensor.

        Returns:
            jnp.ndarray: Layer output tensor.
        """
        if self.const_scale:
            a_scale = self.a_scale
        else:
            a_scale = self.a_scale.value
        x = self.aquantfun(inputs, a_scale)
        x = self.adequantfun(x, a_scale)
        x = super(QStaticDenseMixin, self).call(x)
        return x

    def call_int8(self, inputs):
        """Apply int8 quantize-dequantize before dense computation.

        Args:
            inputs (jnp.ndarray): Input tensor.

        Returns:
            jnp.ndarray: Layer output tensor.
        """
        if self.const_scale:
            a_scale = self.a_scale
            a_zero_point = self.a_zero_point
        else:
            a_scale = self.a_scale.value
            a_zero_point = self.a_zero_point.value
        x = self.aquantfun(inputs, a_scale, a_zero_point)
        x = self.adequantfun(x, a_scale, a_zero_point)
        x = super(QStaticDenseMixin, self).call(x)
        return x


@register_static_quantized_layer(keras.layers.Conv2D)
class QStaticConv2d(QStaticConv2DMixin, keras.layers.Conv2D):
    """Statically quantized Conv2D layer."""

    def _derive_w_quant_axis(self):
        return tuple(i for i in range(self._kernel.ndim - 1))


verify_api(keras.layers.Conv2D, QStaticConv2d, "call")


@register_static_quantized_layer(keras.layers.MultiHeadAttention)
class QStaticMultiHeadAttention(SaveableLayerMixin, keras.layers.MultiHeadAttention):
    """Statically quantized MultiHeadAttention layer."""

    @classmethod
    def prepare(
        cls,
        orig,
        weight_dtype,
        activation_dtype,
        const_scale,
        const_weight,
        w_quant_granularity,
        dot_product_attention_enable,
    ):
        """Convert a MultiHeadAttention instance for static quantization.

        Args:
            orig (keras.layers.MultiHeadAttention): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): Whether to use constant scales.
            const_weight (bool): ignored, included for API consistency.
            w_quant_granularity (str): ignored, included for API consistency.
            dot_product_attention_enable (bool): Whether attention may route through the fused
                dot-product-attention op; when False the fallback einsum path is always used.

        Returns:
            keras.layers.MultiHeadAttention: Updated layer instance.
        """
        orig._tracker.unlock()
        orig.__class__ = cls
        orig.dot_product_attention_enable = dot_product_attention_enable
        orig._is_int8 = jnp.issubdtype(activation_dtype, jnp.integer)
        orig.q_qdq = StaticQDQLayer("q_qdq", activation_dtype, orig.dtype_policy, orig._is_int8, const_scale)
        # f_qdq is used for quantize/dequantize of query tensor on fallback path (without using dot_product_attention)
        orig.f_qdq = StaticQDQLayer("f_qdq", activation_dtype, orig.dtype_policy, orig._is_int8, const_scale)
        orig.k_qdq = StaticQDQLayer("k_qdq", activation_dtype, orig.dtype_policy, orig._is_int8, const_scale)
        orig.a_qdq = StaticQDQLayer(
            "a_qdq", activation_dtype, orig.dtype_policy, orig._is_int8, const_scale, fixed_range=(0.0, 1.0)
        )
        orig.v_qdq = StaticQDQLayer("v_qdq", activation_dtype, orig.dtype_policy, orig._is_int8, const_scale)
        orig._is_quantized = None
        orig._tracker.lock()
        return orig

    def add_observers(self):
        """Attach observer layers for calibration.

        Returns:
            None: Adds observer layers.
        """
        self.q_qdq.add_observers()
        self.f_qdq.add_observers()
        self.k_qdq.add_observers()
        self.a_qdq.add_observers()
        self.v_qdq.add_observers()

    def add_variables(self):
        """Create quantization variables for activation QDQ.

        Returns:
            None: Initializes QDQ helper variables.
        """
        self.q_qdq.add_variables()
        self.f_qdq.add_variables()
        self.k_qdq.add_variables()
        self.a_qdq.add_variables()
        self.v_qdq.add_variables()

    def convert(self):
        """Compute activation calibration values for QDQ helpers.

        Returns:
            None: Updates QDQ helpers with calibrated values.
        """
        if self.q_qdq.input_observer.is_calibrated():
            self.q_qdq.convert()
            if not self.f_qdq.input_observer.is_calibrated():
                # Calculate the scale for query in the fallback path
                # from the dot product attention path used in calibration
                self.f_qdq.a_scale.assign(self.q_qdq.a_scale * self._inverse_sqrt_key_dim)
                if self.f_qdq._is_asymmetric:
                    self.f_qdq.a_zero_point.assign(jnp.array(self.q_qdq.a_zero_point.value))
                self.f_qdq._is_quantized = True
            else:
                self.f_qdq.convert()
        else:
            self.f_qdq.convert()
            # Calculate the scale for query for dot product attention path
            # from the fallback path used in calibration
            self.q_qdq.a_scale.assign(self.f_qdq.a_scale / self._inverse_sqrt_key_dim)
            if self.q_qdq._is_asymmetric:
                self.q_qdq.a_zero_point.assign(jnp.array(self.f_qdq.a_zero_point.value))
            self.q_qdq._is_quantized = True

        self.k_qdq.convert()
        self.a_qdq.convert()
        self.v_qdq.convert()

    def post_quantization_cleanup(self):
        """Finalize static quantization and mark the layer as quantized.

        Returns:
            None: Cleans up observers and marks quantized state.
        """
        self._tracker.unlock()
        self.q_qdq.post_quantization_cleanup()
        self.f_qdq.post_quantization_cleanup()
        self.k_qdq.post_quantization_cleanup()
        self.a_qdq.post_quantization_cleanup()
        self.v_qdq.post_quantization_cleanup()
        self._is_quantized = True
        self._tracker.lock()

    # fmt: off
    def _compute_attention(
        self,
        query,
        key,
        value,
        attention_mask=None,
        training=None,
        return_attention_scores=False,
        use_causal_mask=False,
    ):
        """Applies Dot-product attention with query, key, value tensors.

        This function defines the computation inside `call` with projected
        multi-head Q, K, V inputs. Users can override this function for
        customized attention implementation.

        Args:
            query: Projected query tensor of shape `(B, T, N, key_dim)`.
            key: Projected key tensor of shape `(B, S, N, key_dim)`.
            value: Projected value tensor of shape `(B, S, N, value_dim)`.
            attention_mask: a boolean mask of shape `(B, T, S)`, that prevents
                attention to certain positions. It is generally not needed if
                the `query` and `value` (and/or `key`) are masked.
            training: Python boolean indicating whether the layer should behave
                in training mode (adding dropout) or in inference mode (doing
                nothing).
            use_causal_mask: Boolean. When True and `attention_mask` is None,
                routes through the backend's native causal kernel via
                `dot_product_attention(is_causal=True)`. This skips
                materializing an explicit [T, S] mask tensor and enables
                torch's causal-only flash kernel.

        Returns:
          attention_output: Multi-headed outputs of attention computation.
          attention_scores: Multi-headed attention weights.
        """
        # Check for flash attention constraints
        if self._flash_attention and return_attention_scores:
            raise ValueError(
                "Returning attention scores is not supported when flash "
                "attention is enabled. Please disable flash attention to access"
                " attention scores."
            )

        # Determine whether to use dot-product attention
        use_dot_product_attention = self.dot_product_attention_enable and not (
            self._dropout > 0.0
            or return_attention_scores
            or (len(query.shape) != 4)
        )

        if use_dot_product_attention:
            if use_causal_mask and attention_mask is None:
                # Skip materializing the [T, S] mask and let the backend
                # use its native causal kernel.
                query = self.q_qdq(query)
                key = self.k_qdq(key)
                value = self.v_qdq(value)
                attention_output = ops.dot_product_attention(
                    query=query,
                    key=key,
                    value=value,
                    bias=None,
                    mask=None,
                    scale=self._inverse_sqrt_key_dim,
                    is_causal=True,
                    flash_attention=self._flash_attention,
                )
                return attention_output, None
            if attention_mask is not None:
                # Ensure attention_mask has the correct shape for broadcasting
                # Expected shape: [batch_size, num_heads, query_seq_len,
                # key_seq_len].
                mask_expansion_axis = -len(self._attention_axes) * 2 - 1
                len_attention_scores_shape = 4  # Only accepts 4D inputs
                for _ in range(
                    len_attention_scores_shape - len(attention_mask.shape)
                ):
                    attention_mask = ops.expand_dims(
                        attention_mask, axis=mask_expansion_axis
                    )
                attention_mask = ops.cast(attention_mask, dtype="bool")
            # Directly compute the attention output using dot-product attention
            query = self.q_qdq(query)
            key = self.k_qdq(key)
            value = self.v_qdq(value)
            attention_output = ops.dot_product_attention(
                query=query,
                key=key,
                value=value,
                bias=None,
                mask=attention_mask,
                scale=self._inverse_sqrt_key_dim,
                is_causal=use_causal_mask,
                flash_attention=self._flash_attention,
            )
            return attention_output, None

        # Default behavior without flash attention, with explicit attention
        # scores. We skipped the fused is_causal kernel above, so build the
        # causal mask here. `call` drops attention_mask when causal is the
        # only mask source, expecting that kernel to run, and this path never
        # sees the is_causal flag otherwise. When an explicit mask is also
        # present, combine the two so neither constraint is lost.
        if use_causal_mask:
            causal_mask = self._compute_causal_mask(query, value)
            attention_mask = (
                causal_mask
                if attention_mask is None
                else ops.logical_and(
                    ops.cast(attention_mask, "bool"), causal_mask
                )
            )
        query = ops.multiply(
            query, ops.cast(self._inverse_sqrt_key_dim, query.dtype)
        )

        # Take the dot product between "query" and "key" to get the raw
        # attention scores.
        key = self.k_qdq(key)
        query = self.f_qdq(query)
        attention_scores = ops.einsum(self._dot_product_equation, key, query)

        # Apply the mask using the custom masked softmax
        attention_scores = self._masked_softmax(
            attention_scores, attention_mask
        )

        # Apply dropout to the attention scores if needed
        if self._dropout > 0.0:
            final_attn_scores = self._dropout_layer(
                attention_scores, training=training
            )
        else:
            final_attn_scores = attention_scores

        # `context_layer` = [B, T, N, H]
        final_attn_scores = self.a_qdq(final_attn_scores)
        value = self.v_qdq(value)
        attention_output = ops.einsum(
            self._combine_equation, final_attn_scores, value
        )
        return attention_output, attention_scores
    # fmt: on


verify_api(keras.layers.MultiHeadAttention, QStaticMultiHeadAttention, "_compute_attention")


@register_static_quantized_layer(CachedGemma3Attention)
class QStaticCachedGemma3Attention(SaveableLayerMixin, CachedGemma3Attention):
    """Statically quantized CachedGemma3Attention layer."""

    def can_use_fp8_kv_cache(self) -> bool:
        """Return whether both K/V helpers can store quantized FP8 values."""
        return self._use_fp8_cache and self.k_qdq._is_quantized is True and self.v_qdq._is_quantized is True

    def _to_cache(self, x):
        """Store FP8 K/V bits as uint8: Keras only autocasts floating-point inputs, so the cache stays 1 byte."""
        return jax.lax.bitcast_convert_type(x, jnp.uint8)

    def _from_cache(self, x):
        """View a uint8 cache as FP8 again (same bits)."""
        if x.dtype == jnp.uint8:
            return jax.lax.bitcast_convert_type(x, self.activation_dtype)
        return x

    def _prepare_k_for_attention(self, key):
        if self.can_use_fp8_kv_cache():
            return self.k_qdq.call_dq(self._from_cache(key))
        return self.k_qdq(key)

    def _prepare_v_for_attention(self, value):
        if self.can_use_fp8_kv_cache():
            return self.v_qdq.call_dq(self._from_cache(value))
        return self.v_qdq(value)

    @classmethod
    def prepare(
        cls,
        orig,
        weight_dtype,
        activation_dtype,
        const_scale,
        const_weight,
        w_quant_granularity,
        dot_product_attention_enable,
    ):
        """Convert a CachedGemma3Attention instance for static quantization.

        Args:
            orig (CachedGemma3Attention): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): Whether to use constant scales.
            const_weight (bool): ignored, included for API consistency.
            w_quant_granularity (str): ignored, included for API consistency.
            dot_product_attention_enable (bool): Whether attention may route through the fused
                dot-product-attention op; when False the fallback einsum path is always used.

        Returns:
            CachedGemma3Attention: Updated layer instance.
        """
        orig._tracker.unlock()
        orig.__class__ = cls
        orig.activation_dtype = activation_dtype
        orig.dot_product_attention_enable = dot_product_attention_enable
        orig._use_fp8_cache = is_fp8_kv_cache_enabled_by_env() and (
            jnp.issubdtype(activation_dtype, jnp.floating) and jnp.dtype(activation_dtype).itemsize == 1
        )
        orig.q_qdq = StaticQDQLayer("q_qdq", activation_dtype, orig.dtype_policy, False, const_scale)
        orig.k_qdq = StaticQDQLayer("k_qdq", activation_dtype, orig.dtype_policy, False, const_scale)
        orig.attention_softmax_qdq = StaticQDQLayer(
            "attention_softmax_qdq", activation_dtype, orig.dtype_policy, False, const_scale, fixed_range=(0.0, 1.0)
        )
        orig.v_qdq = StaticQDQLayer("v_qdq", activation_dtype, orig.dtype_policy, False, const_scale)
        orig._is_quantized = None
        orig._tracker.lock()
        return orig

    def add_observers(self):
        """Attach observer layers for calibration.

        Returns:
            None: Adds observer layers.
        """
        self.q_qdq.add_observers()
        self.k_qdq.add_observers()
        self.attention_softmax_qdq.add_observers()
        self.v_qdq.add_observers()

    def add_variables(self):
        """Create quantization variables for activation QDQ.

        Returns:
            None: Initializes QDQ helper variables.
        """
        self.q_qdq.add_variables()
        self.k_qdq.add_variables()
        self.attention_softmax_qdq.add_variables()
        self.v_qdq.add_variables()

    def convert(self):
        """Compute activation calibration values for QDQ helpers.

        Returns:
            None: Updates QDQ helpers with calibrated values.
        """
        self.q_qdq.convert()
        self.k_qdq.convert()
        self.attention_softmax_qdq.convert()
        self.v_qdq.convert()

    def post_quantization_cleanup(self):
        """Finalize static quantization and mark the layer as quantized.

        Returns:
            None: Cleans up observers and marks quantized state.
        """
        self._tracker.unlock()
        self.q_qdq.post_quantization_cleanup()
        self.k_qdq.post_quantization_cleanup()
        self.attention_softmax_qdq.post_quantization_cleanup()
        self.v_qdq.post_quantization_cleanup()
        self._is_quantized = True
        self._tracker.lock()

    # fmt: off
    def _compute_attention(
        self,
        q,
        k,
        v,
        attention_mask,
        training=False,
        cache_update_index=0,
    ):
        if self.query_head_dim_normalize:
            query_normalization = 1 / np.sqrt(self.head_dim)
        else:
            query_normalization = 1 / np.sqrt(
                self.hidden_dim // self.num_query_heads
            )

        if self.use_sliding_window_attention and attention_mask is not None:
            attention_mask = self._mask_sliding_window(
                attention_mask,
                cache_update_index=cache_update_index,
            )

        if self.dot_product_attention_enable and self._use_fused_attention_op():
            if attention_mask is not None:
                attention_mask = ops.expand_dims(attention_mask, axis=1)
                attention_mask = ops.cast(attention_mask, dtype="bool")
            # Only pass soft cap if needed as not all keras versions support.
            if self.logit_soft_cap:
                kwargs = {"attn_logits_soft_cap": self.logit_soft_cap}
            else:
                kwargs = {}
            q = self.q_qdq(q)
            k = self._prepare_k_for_attention(k)
            v = self._prepare_v_for_attention(v)
            return ops.dot_product_attention(
                query=q,
                key=k,
                value=v,
                mask=attention_mask,
                scale=query_normalization,
                **kwargs,
            )

        q *= ops.cast(query_normalization, dtype=q.dtype)
        q_shape = ops.shape(q)
        q = ops.reshape(
            q,
            (
                *q_shape[:-2],
                self.num_key_value_heads,
                self.num_query_heads // self.num_key_value_heads,
                q_shape[-1],
            ),
        )
        b, q_len, _, _, h = ops.shape(q)

        # Fallback to standard attention if flash attention is disabled
        q = self.q_qdq(q)
        k = self._prepare_k_for_attention(k)
        attention_logits = ops.einsum("btkgh,bskh->bkgts", q, k)
        if self.logit_soft_cap is not None:
            attention_logits = ops.divide(
                attention_logits, self.logit_soft_cap
            )
            attention_logits = ops.multiply(
                ops.tanh(attention_logits), self.logit_soft_cap
            )

        if attention_mask is not None:
            attention_mask = attention_mask[:, None, None, :, :]

        # orig_dtype = attention_logits.dtype
        attention_softmax = self.softmax(attention_logits, mask=attention_mask)
        # attention_softmax = ops.cast(attention_softmax, orig_dtype)

        if self.dropout:
            attention_softmax = self.dropout_layer(
                attention_softmax, training=training
            )

        attention_softmax = self.attention_softmax_qdq(attention_softmax)
        v = self._prepare_v_for_attention(v)
        results = ops.einsum("bkgts,bskh->btkgh", attention_softmax, v)
        return ops.reshape(results, (b, q_len, self.num_query_heads, h))
    # fmt: on

    # fmt: off
    def call(
        self,
        x,
        attention_mask=None,
        cache=None,
        cache_update_index=0,
        cache_update_mask=None,
        training=False,
    ):
        # Preserve the original vLLM route, and use FP8 caching when calibrated.
        # Calibration data are collected in _compute_attention, which uses exactly
        # the same k and v tensors as used here in this call.

        # Route to vLLM paged attention while serving on TPU; otherwise the
        # original dense path below runs unchanged.
        vllm_context = get_vllm_context()
        if (
            vllm_context is not None
            and vllm_context.paged_attention_func is not None
        ):
            return self._compute_vllm_attention(x, cache, vllm_context)

        if not self.can_use_fp8_kv_cache():
            return super().call(
                x,
                attention_mask=attention_mask,
                cache=cache,
                cache_update_index=cache_update_index,
                cache_update_mask=cache_update_mask,
                training=training,
            )

        query = self.query_dense(x)

        if self.use_query_key_norm:
            query = self.query_norm(query)

        query = self._apply_rope(query, cache_update_index)

        if cache is not None:
            key_cache, value_cache = cache
            key_update = self.key_dense(x)

            if self.use_query_key_norm:
                key_update = self.key_norm(key_update)

            key_update = self._apply_rope(key_update, cache_update_index)
            value_update = self.value_dense(x)

            # Quantize key/value updates to FP8 before writing to cache
            key_update = self._to_cache(self.k_qdq.call_q(key_update))
            value_update = self._to_cache(self.v_qdq.call_q(value_update))

            # Update cache. Note that the cache is updated only if the
            # corresponding `cache_update_mask` value is True. This is to
            # ensure that we don't update the cache at indices corresponding to
            # the prompt. For Gemma3, in particular, this is useful because
            # image tokens have bidirectional attention. During generation,
            # if we have uneven inputs during generation, we might end up having
            # causal attention between image tokens, which is incorrect. To
            # avoid this, bidirectional attention is taken care of during
            # the prefill step, and during generation, the cache is not updated
            # for the prompt. The shape of `cache_update_mask` is
            # `(bsz, seq_len)`, where `seq_len` is 1 when we are generating
            # token-by-token.
            start = [0, cache_update_index, 0, 0]
            if cache_update_mask is not None:
                cache_update_mask = ops.expand_dims(
                    ops.expand_dims(cache_update_mask, axis=-1),
                    axis=-1,
                )
                key_original = ops.slice(
                    key_cache, start, ops.shape(key_update)
                )
                value_original = ops.slice(
                    value_cache, start, ops.shape(value_update)
                )

                key_update = ops.where(
                    cache_update_mask,
                    key_update,
                    key_original,
                )
                value_update = ops.where(
                    cache_update_mask,
                    value_update,
                    value_original,
                )

            key = ops.slice_update(key_cache, start, key_update)
            value = ops.slice_update(value_cache, start, value_update)
            cache = (key, value)

            # Key/value stay FP8 here; they are dequantized once in _compute_attention,
            # right before the attention op.
        else:
            key = self.key_dense(x)

            if self.use_query_key_norm:
                key = self.key_norm(key)

            key = self._apply_rope(key, cache_update_index)
            value = self.value_dense(x)

            # Quantize to FP8 so _compute_attention runs the same single dequant before the op.
            key = self._to_cache(self.k_qdq.call_q(key))
            value = self._to_cache(self.v_qdq.call_q(value))

        attention_vec = self._compute_attention(
            query,
            key,
            value,
            attention_mask,
            training=training,
            cache_update_index=cache_update_index,
        )

        # Wipe attn vec if there are no attended tokens.
        no_attended_tokens = ops.all(
            ops.equal(attention_mask, 0), axis=-1, keepdims=True
        )[..., None]
        attention_vec = ops.where(
            no_attended_tokens, ops.zeros_like(attention_vec), attention_vec
        )

        attention_output = self.output_dense(attention_vec)

        if cache is not None:
            return attention_output, cache
        return attention_output
    # fmt: on


verify_api(CachedGemma3Attention, QStaticCachedGemma3Attention, "_compute_attention")
verify_api(CachedGemma3Attention, QStaticCachedGemma3Attention, "call")


@register_static_quantized_layer(Gemma3VisionAttention)
class QStaticGemma3VisionAttention(SaveableLayerMixin, Gemma3VisionAttention):
    """Statically quantized Gemma3VisionAttention layer."""

    @classmethod
    def prepare(
        cls,
        orig,
        weight_dtype,
        activation_dtype,
        const_scale,
        const_weight,
        w_quant_granularity,
        dot_product_attention_enable,
    ):
        """Convert a Gemma3VisionAttention instance for static quantization.

        Args:
            orig (Gemma3VisionAttention): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): Whether to use constant scales.
            const_weight (bool): ignored, included for API consistency.
            w_quant_granularity (str): ignored, included for API consistency.
            dot_product_attention_enable (bool): ignored, included for API consistency.

        Returns:
            Gemma3VisionAttention: Updated layer instance.
        """
        orig._tracker.unlock()
        orig.__class__ = cls
        orig.query_qdq = StaticQDQLayer("query_qdq", activation_dtype, orig.dtype_policy, False, const_scale)
        orig.key_qdq = StaticQDQLayer("key_qdq", activation_dtype, orig.dtype_policy, False, const_scale)
        orig.dropout_attention_probs_qdq = StaticQDQLayer(
            "dropout_attention_probs_qdq", activation_dtype, orig.dtype_policy, False, const_scale
        )
        orig.value_qdq = StaticQDQLayer("value_qdq", activation_dtype, orig.dtype_policy, False, const_scale)
        orig._is_quantized = None
        orig._tracker.lock()
        return orig

    def add_observers(self):
        """Attach observer layers for calibration.

        Returns:
            None: Adds observer layers.
        """
        self.query_qdq.add_observers()
        self.key_qdq.add_observers()
        self.dropout_attention_probs_qdq.add_observers()
        self.value_qdq.add_observers()

    def add_variables(self):
        """Create quantization variables for activation QDQ.

        Returns:
            None: Initializes QDQ helper variables.
        """
        self.query_qdq.add_variables()
        self.key_qdq.add_variables()
        self.dropout_attention_probs_qdq.add_variables()
        self.value_qdq.add_variables()

    def convert(self):
        """Compute activation calibration values for QDQ helpers.

        Returns:
            None: Updates QDQ helpers with calibrated values.
        """
        self.query_qdq.convert()
        self.key_qdq.convert()
        self.dropout_attention_probs_qdq.convert()
        self.value_qdq.convert()

    def post_quantization_cleanup(self):
        """Finalize static quantization and mark the layer as quantized.

        Returns:
            None: Cleans up observers and marks quantized state.
        """
        self._tracker.unlock()
        self.query_qdq.post_quantization_cleanup()
        self.key_qdq.post_quantization_cleanup()
        self.dropout_attention_probs_qdq.post_quantization_cleanup()
        self.value_qdq.post_quantization_cleanup()
        self._is_quantized = True
        self._tracker.lock()

    def call(
        self,
        x,
        attention_mask=None,
        return_attention_scores=None,
        training=False,
    ):
        """Compute vision attention with static activation quantization.

        Args:
            x (jnp.ndarray): Input tensor.
            attention_mask (Optional[jnp.ndarray]): Optional attention mask.
            return_attention_scores (Optional[bool]): Whether to return attention scores.
            training (bool): Training mode flag.

        Returns:
            Tuple[jnp.ndarray, jnp.ndarray]: Attention output and attention probabilities.
        """
        batch_size = ops.shape(x)[0]
        mixed_query_layer = self.query_proj(inputs=x)
        mixed_key_layer = self.key_proj(inputs=x)
        mixed_value_layer = self.value_proj(inputs=x)
        query_layer = self._transpose_for_scores(mixed_query_layer, batch_size)
        key_layer = self._transpose_for_scores(mixed_key_layer, batch_size)
        value_layer = self._transpose_for_scores(mixed_value_layer, batch_size)

        # Scaled dot product between key and query = raw attention scores.
        key_layer_transposed = ops.transpose(key_layer, axes=[0, 1, 3, 2])
        query_layer = self.query_qdq(query_layer)
        key_layer_transposed = self.key_qdq(key_layer_transposed)
        attention_scores = ops.matmul(query_layer, key_layer_transposed)
        dk = ops.cast(ops.sqrt(self.head_dim), dtype=attention_scores.dtype)
        attention_scores = ops.divide(attention_scores, dk)  # (batch_size, num_heads, seq_len_q, seq_len_k)

        if attention_mask is not None:
            # Apply the attention mask (precomputed for all layers in the
            # call() function)
            attention_scores = ops.add(attention_scores, attention_mask)

        # Normalize the attention scores to probabilities.
        attention_probs = ops.softmax(attention_scores, axis=-1)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        dropout_attention_probs = self.dropout_layer(inputs=attention_probs, training=training)

        dropout_attention_probs = self.dropout_attention_probs_qdq(dropout_attention_probs)
        value_layer = self.value_qdq(value_layer)
        attn_output = ops.matmul(dropout_attention_probs, value_layer)
        attn_output = ops.transpose(attn_output, axes=[0, 2, 1, 3])

        # (batch_size, seq_len_q, hidden_dim)
        seq_len_q = ops.shape(attn_output)[1]
        attn_output = ops.reshape(attn_output, (batch_size, seq_len_q, self.hidden_dim))

        attn_output = self.out_proj(attn_output, training=training)
        return (attn_output, attention_probs)


verify_api(Gemma3VisionAttention, QStaticGemma3VisionAttention, "call")


@register_static_quantized_layer(keras.layers.ReversibleEmbedding)
@register_static_quantized_layer(keras_hub.layers.ReversibleEmbedding)
class QStaticReversibleEmbedding(SaveableLayerMixin, keras.layers.ReversibleEmbedding):
    """Statically quantized ReversibleEmbedding layer."""

    def _derive_w_quant_axis(self):
        return (0,)

    @classmethod
    def prepare(
        cls,
        orig,
        weight_dtype,
        activation_dtype,
        const_scale,
        const_weight,
        w_quant_granularity,
        dot_product_attention_enable,
    ):
        """Convert a ReversibleEmbedding instance for static quantization.

        Args:
            orig (keras.layers.ReversibleEmbedding): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): Whether to use constant scales.
            const_weight (bool): Whether to use constant weight.
            w_quant_granularity (str): Whether to use per_channel or per_tensor quantization for weights
            dot_product_attention_enable (bool): ignored, included for API consistency.

        Returns:
            keras.layers.ReversibleEmbedding: Updated layer instance.
        """
        orig._tracker.unlock()
        orig.__class__ = cls
        orig._is_quantized = None
        orig.weight_dtype = weight_dtype
        orig.activation_dtype = activation_dtype
        orig._is_int8 = jnp.issubdtype(activation_dtype, jnp.integer)
        orig.const_scale = const_scale
        orig.const_weight = const_weight
        orig.w_quant_granularity = w_quant_granularity
        orig.inputs_qdq = StaticQDQLayer(
            "inputs_qdq", activation_dtype, orig.dtype_policy, orig._is_int8, orig.const_scale
        )
        if const_scale:
            orig._const_variables = ["w_scale"]
        else:
            orig._const_variables = []
        if const_weight:
            orig._const_variables.append("_kernel_quant")
        orig._tracker.lock()
        return orig

    def add_observers(self):
        """Attach observer layers for calibration.

        Returns:
            None: Adds observer layers.
        """
        self.inputs_qdq.add_observers()

    def add_variables(self):
        """Create quantization variables for activations and embedding weights.

        Returns:
            None: Initializes quantization variables.
        """
        self._tracker.unlock()
        self.inputs_qdq.add_variables()

        self.w_quant_axis = self._derive_w_quant_axis() if self.w_quant_granularity == "per_channel" else None
        if hasattr(self, "model_is_during_load"):
            reverse_embeddings_shape = tuple(reversed(self.embeddings.shape))
            w_scale_shape = calculate_w_scale_shape(reverse_embeddings_shape, self.w_quant_axis)
        else:
            if self.tie_weights:
                reverse_embeddings = ops.transpose(self.embeddings.value)
            else:
                reverse_embeddings = self.reverse_embeddings.value
            w_scale, _ = get_q_params(
                reverse_embeddings,
                self.weight_dtype,
                self.compute_dtype,
                asymmetric=False,
                axis=self.w_quant_axis,
            )
            w_scale_shape = w_scale.shape
            wquantfun = get_quantize_fun(dtype=self.weight_dtype, asymmetric=False)
            _kernel_quant = wquantfun(reverse_embeddings, w_scale, axis=self.w_quant_axis)
            reverse_embeddings_shape = reverse_embeddings.shape

        self.w_scale = self.add_weight(
            name="w_scale",
            shape=w_scale_shape,
            initializer="zeros",
            trainable=False,
            autocast=False,
            dtype=self.compute_dtype,
        )
        self._kernel_quant = self.add_weight(
            name="_kernel_quant",
            shape=reverse_embeddings_shape,
            initializer="zeros",
            trainable=False,
            autocast=False,
            dtype=self.weight_dtype,
        )

        if not hasattr(self, "model_is_during_load"):
            self.w_scale.assign(w_scale)
            self._kernel_quant.assign(_kernel_quant)

        self.wdequantfun = get_dequantize_fun(dtype=self.compute_dtype, asymmetric=False)

        self._tracker.lock()

    def convert(self):
        """Compute activation calibration values for QDQ helpers, set quantization status flag.

        Returns:
            None: Updates quantization variables with calibrated values.
        """
        self._tracker.unlock()

        self.inputs_qdq.convert()
        if not self.inputs_qdq._is_quantized:
            self._is_quantized = False
            self._tracker.lock()
            return

        self._is_quantized = True
        self._tracker.lock()

    def post_quantization_cleanup(self):
        """Finalize static quantization and replace weights with cached constants.

        Returns:
            None: Cleans up observers and finalizes quantized state.
        """
        if self._is_quantized is None:
            return

        self._tracker.unlock()
        self.inputs_qdq.post_quantization_cleanup()
        if self._is_quantized:
            self.call = self.call_quantized

            if hasattr(self, "reverse_embeddings"):
                self._trainable_variables.remove(self.reverse_embeddings)
                del self.reverse_embeddings

            # convert variables to attributes (const) if needed
            if not hasattr(self, "model_is_during_load"):
                for name in self._const_variables:
                    if hasattr(self, name):
                        var = getattr(self, name)
                        value = jnp.array(var.value)
                        self._non_trainable_variables[:] = [v for v in self._non_trainable_variables if v is not var]
                        delattr(self, name)
                        setattr(self, name, value)
        else:
            self.call = super().call

            attrs_to_remove = ["w_scale", "_kernel_quant"]
            for attr_name in attrs_to_remove:
                if hasattr(self, attr_name):
                    self._non_trainable_variables[:] = [
                        v for v in self._non_trainable_variables if v is not getattr(self, attr_name)
                    ]
                    delattr(self, attr_name)
            # All variables which names are stored in _const_variables are deleted in above loop
            # so _const_variables can be cleared
            self._const_variables.clear()

        if hasattr(self, "_layers") and hasattr(self, "input_observer"):
            if self.input_observer in self._layers:
                self._layers.remove(self.input_observer)
                del self.input_observer

        self._tracker.lock()

    def call(self, inputs, reverse=False):
        if reverse:
            inputs = self.inputs_qdq(inputs)
        return super().call(inputs, reverse=reverse)

    def call_quantized(self, inputs, reverse=False):
        """Compute forward or reverse embedding with static quantization.

        Args:
            inputs (jnp.ndarray): Input tensor.
            reverse (bool): Whether to compute the reverse embedding.

        Returns:
            jnp.ndarray: Embedded outputs or logits.
        """
        if reverse:
            if self.const_weight:
                kernel = self._kernel_quant
                w_scale = self.w_scale
            else:
                kernel = self._kernel_quant.value
                w_scale = self.w_scale.value

            if self.reverse_dtype is not None:
                inputs = ops.cast(inputs, self.reverse_dtype)
                kernel = ops.cast(kernel, self.reverse_dtype)
            inputs = self.inputs_qdq(inputs)
            kernel = self.wdequantfun(kernel, w_scale, axis=self.w_quant_axis)
            logits = ops.matmul(inputs, kernel)
            # Optionally soft-cap logits.
            if self.logit_soft_cap is not None:
                soft_cap = self.logit_soft_cap
                logits = ops.tanh(logits / soft_cap) * soft_cap
            return logits

        result = super(keras.layers.ReversibleEmbedding, self).call(inputs)
        mask = super(keras.layers.ReversibleEmbedding, self).compute_mask(inputs)
        if mask is not None:
            set_keras_mask(result, mask)
        return result


verify_api(keras.layers.ReversibleEmbedding, QStaticReversibleEmbedding, "call")


@register_static_quantized_layer(Gemma4TextDecoderBlock)
class QStaticGemma4TextDecoderBlock(SaveableLayerMixin, Gemma4TextDecoderBlock):
    """Override call() for Gemma4TextDecoderBlock because upstream version bypasses call()
    methods for underlying EinsumDense layers by calling matmul directly."""

    @classmethod
    def prepare(
        cls,
        orig,
        weight_dtype,
        activation_dtype,
        const_scale,
        const_weight,
        w_quant_granularity,
        dot_product_attention_enable,
    ):
        orig._tracker.unlock()
        orig.__class__ = cls
        orig._is_quantized = None
        orig._tracker.lock()
        return orig

    def add_observers(self):
        pass

    def add_variables(self):
        pass

    def convert(self):
        pass

    def post_quantization_cleanup(self):
        pass

    def call(
        self,
        x,
        padding_mask=None,
        vision_mask=None,
        cache=None,
        cache_update_index=0,
        cache_update_mask=None,
        per_layer_input=None,
        shared_kv=None,
        positions=None,
        attention_mask=None,
    ):
        # Clamp float16 to avoid overflow.
        is_float16 = keras.backend.standardize_dtype(x.dtype) == "float16"
        if is_float16:
            x = ops.clip(x, -65504, 65504)

        # === Attention sub-block ===
        residual = x
        normalized_x = self.pre_attention_norm(x)
        if attention_mask is None:
            attention_mask = self._compute_attention_mask(
                normalized_x,
                padding_mask,
                vision_mask,
                cache,
                cache_update_index,
            )
        if cache is not None:
            attention, new_cache = self.attention(
                normalized_x,
                attention_mask=attention_mask,
                cache=cache,
                cache_update_index=cache_update_index,
                cache_update_mask=cache_update_mask,
                shared_kv=shared_kv,
                positions=positions,
            )
        else:
            attention, new_cache = self.attention(
                normalized_x,
                attention_mask=attention_mask,
                shared_kv=shared_kv,
                positions=positions,
            )

        # Post-attention norm (always applied in Gemma4).
        attention = self.post_attention_norm(attention)

        if self.dropout:
            attention = self.attention_dropout(attention)

        if is_float16:
            x = ops.cast(
                ops.clip(
                    ops.add(
                        ops.cast(residual, "float32"),
                        ops.cast(attention, "float32"),
                    ),
                    -65504,
                    65504,
                ),
                "float16",
            )
        else:
            x = residual + attention

        # === Feed-forward sub-block ===
        residual = x

        if self.enable_moe_block:
            # === Parallel Dense + MoE paths (26b-a4b architecture) ===
            # Dense path: pre_ffw_norm → dense MLP → post_ffw_norm_dense
            normalized_x = self.pre_ffw_norm(x)
            x1 = self.gating_ffw(normalized_x)
            x2 = self.gating_ffw_2(normalized_x)
            dense_out = keras.activations.gelu(x1, approximate=True) * x2
            dense_out = self.ffw_linear(dense_out)
            dense_out = self.post_ffw_norm_dense(dense_out)

            # MoE path: router uses raw x; expert bank uses pre_ffw_norm_moe(x)
            # Router returns sparse dispatch_weights [T, E] (k non-zero per row)
            dispatch_weights = self.moe_router(x)  # [T, E]
            moe_in = self.pre_ffw_norm_moe(x)
            # Flatten for expert bank.
            shape = ops.shape(moe_in)
            moe_in_flat = ops.reshape(moe_in, (-1, shape[-1]))  # [T, H]
            # Single batched GEMM across all experts; sparse combine via dw.
            moe_out = self.moe_expert_bank(moe_in_flat, dispatch_weights)  # [T, H]
            moe_out = ops.reshape(moe_out, shape)  # [B, S, H]
            moe_out = self.post_ffw_norm_moe_path(moe_out)

            # Sum both paths, then shared post-FFW norm.
            x = dense_out + moe_out
        else:
            # === Standard dense FFW path ===
            normalized_x = self.pre_ffw_norm(x)
            x1 = self.gating_ffw(normalized_x)
            x2 = self.gating_ffw_2(normalized_x)

            x = keras.activations.gelu(x1, approximate=True) * x2
            x = self.ffw_linear(x)

        # Post-FFW norm (shared; always applied in Gemma4).
        x = self.post_ffw_norm(x)

        if self.dropout:
            x = self.feedforward_dropout(x)

        if is_float16:
            x = ops.cast(
                ops.clip(
                    ops.add(ops.cast(residual, "float32"), ops.cast(x, "float32")),
                    -65504,
                    65504,
                ),
                "float16",
            )
        else:
            x = residual + x

        # Per-layer input gate (E4B): gated residual conditioned on per-token
        # per-layer embedding. Applied AFTER the FFW residual and BEFORE the
        # layer_scalar (matching HF Gemma4DecoderLayer forward() order).
        if self.hidden_size_per_layer_input > 0 and per_layer_input is not None:
            residual = x
            gated = self.per_layer_input_gate(x)
            gated = keras.activations.gelu(gated, approximate=True)
            gated = gated * ops.cast(per_layer_input, gated.dtype)
            gated = self.per_layer_up_proj(gated)
            gated = self.post_per_layer_input_norm(gated)
            x = residual + gated

        # Text decoder layers scale the output by their layer_scalar.
        # Applied AFTER the per-layer input gate (matching HF order).
        if self.is_text_layer:
            x = x * ops.cast(self.layer_scalar, x.dtype)

        return x, new_cache


verify_api(Gemma4TextDecoderBlock, QStaticGemma4TextDecoderBlock, "call")
