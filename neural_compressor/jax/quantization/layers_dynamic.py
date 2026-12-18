"""Dynamic quantized layer implementations for JAX-backed Keras models."""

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

from neural_compressor.common import logger
from neural_compressor.jax.quantization.saving import SaveableLayerMixin
from neural_compressor.jax.utils.utility import (
    calculate_w_scale_shape,
    get_dequantize_fun,
    get_q_params,
    get_quantize_fun,
    verify_api,
)

dynamic_quant_mapping = {}


def register_dynamic_quantized_layer(clso):
    """Register quantized layer class for an original layer class.

    Args:
        clso (type): Original layer class to map to a quantized implementation.

    Returns:
        Callable: Decorator that registers the quantized class.
    """

    def decorator(cls):
        """Attach the quantized class to the dynamic mapping.

        Args:
            cls (type): Quantized layer class to register.

        Returns:
            type: The same class, for decorator chaining.
        """
        dynamic_quant_mapping[clso] = cls
        return cls

    return decorator


class DynamicQDQLayer(SaveableLayerMixin, keras.layers.Layer):
    """Layer that applies dynamic quantize-dequantize to activations."""

    def __init__(self, name, activation_dtype, dtype="float32", asymmetric=False, fixed_range=None):
        """Initialize the dynamic QDQ helper layer.

        Args:
            name (str): Layer name.
            activation_dtype (jnp.dtype): Activation dtype used for quantization.
            dtype (str | keras.DTypePolicy): dtype for the layer - see keras.layers.Layer API for details.
            asymmetric (bool): Whether to use asymmetric quantization.
            fixed_range (Optional[Tuple[float, float]]): If provided, use this (min, max) range
                instead of computing min/max dynamically per batch.

        Returns:
            None: Initializes the layer instance.
        """
        super().__init__(name=name, dtype=dtype)
        self._is_quantized = None
        self.activation_dtype = activation_dtype
        self._is_asymmetric = asymmetric
        self.supports_masking = True
        self.fixed_range = fixed_range

    def add_variables(self):
        """Create quantization helper functions for activations.

        When fixed_range is set, pre-computes scale (and zero point) so that
        call avoids per-batch min/max computation.

        Returns:
            None: Initializes quantization functions.
        """
        self._tracker.unlock()
        self.quantize = get_quantize_fun(dtype=self.activation_dtype, asymmetric=self._is_asymmetric)
        self.dequantize = get_dequantize_fun(dtype=self.compute_dtype, asymmetric=self._is_asymmetric)
        if self.fixed_range is not None:
            fixed_min_max = ops.array(self.fixed_range)
            a_scale, a_zero_point = get_q_params(
                fixed_min_max, self.activation_dtype, self.compute_dtype, asymmetric=self._is_asymmetric
            )
            self._fixed_a_scale = a_scale
            if self._is_asymmetric:
                self._fixed_a_zero_point = a_zero_point
                self.take_scale = lambda inputs, mask=None: (self._fixed_a_scale, self._fixed_a_zero_point)
            else:
                self.take_scale = lambda inputs, mask=None: (self._fixed_a_scale,)
        elif self._is_asymmetric:
            self.take_scale = self._take_scale_dynamic_asymmetric
        else:
            self.take_scale = self._take_scale_dynamic_symmetric
        self.call = self.call_quantized
        self._tracker.lock()

    def post_quantization_cleanup(self):
        """Finalize dynamic quantization with no extra cleanup.

        Returns:
            None: Keeps the layer ready for inference.
        """
        pass

    def call(self, inputs, mask=None):
        """Default call before add_variables is invoked.

        Should not be reached after setup.
        """
        raise RuntimeError("DynamicQDQLayer.call: add_variables() must be called before use.")

    def _passthrough(self, x, *args, **kwargs):
        """No-op passthrough. Used when quantize or dequantize is disabled.

        Args:
            x (jnp.ndarray): Input tensor.
            *args: Ignored positional params (e.g. scale, zero_point).
            **kwargs: Ignored keyword params.

        Returns:
            jnp.ndarray: Unmodified input.
        """
        return x

    def _compute_batch_min_max(self, inputs, mask=None):
        """Compute batch min/max from inputs, respecting mask.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Tensor of (min, max) values.
        """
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
        return keras.ops.array((batch_min, batch_max))

    def _take_scale_dynamic_symmetric(self, inputs, mask=None):
        """Compute symmetric scale dynamically from batch min/max.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            Tuple[jnp.ndarray]: Tuple containing (a_scale,).
        """
        batch_min_max = self._compute_batch_min_max(inputs, mask)
        a_scale, _ = get_q_params(batch_min_max, self.activation_dtype, self.compute_dtype, asymmetric=False)
        return (a_scale,)

    def _take_scale_dynamic_asymmetric(self, inputs, mask=None):
        """Compute asymmetric scale and zero point dynamically from batch min/max.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            Tuple[jnp.ndarray, jnp.ndarray]: Tuple containing (a_scale, a_zero_point).
        """
        batch_min_max = self._compute_batch_min_max(inputs, mask)
        a_scale, a_zero_point = get_q_params(batch_min_max, self.activation_dtype, self.compute_dtype, asymmetric=True)
        return (a_scale, a_zero_point)

    def call_quantized(self, inputs, mask=None):
        """Apply quantization pipeline to inputs.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Processed tensor.
        """
        if any([dim == 0 for dim in inputs.shape]):
            return inputs
        params = self.take_scale(inputs, mask)
        x = self.quantize(inputs, *params)
        x = self.dequantize(x, *params)
        return x

    def call_q(self, inputs, mask=None):
        """Q-side of split QDQ: compute scale and quantize.

        Computes scale from inputs (or uses fixed scale), quantizes,
        and stores the scale params for a subsequent call_dq.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Quantized tensor.
        """
        if any([dim == 0 for dim in inputs.shape]):
            return inputs
        params = self.take_scale(inputs, mask)
        self._last_params = params
        return self.quantize(inputs, *params)

    def call_dq(self, inputs, mask=None):
        """DQ-side of split QDQ: dequantize using scale from prior call_q.

        Uses the scale params stored by the most recent ``call_q`` invocation.

        Note:
            ``call_q`` must be called first, as it computes and stores
            the scale parameters (``_last_params``) required by this method.

        Args:
            inputs (jnp.ndarray): Input tensor.
            mask (Optional[jnp.ndarray]): Optional mask tensor.

        Returns:
            jnp.ndarray: Dequantized tensor.
        """
        if any([dim == 0 for dim in inputs.shape]):
            return inputs
        return self.dequantize(inputs, *self._last_params)


class QDynamicDenseMixin(SaveableLayerMixin):
    """Mixin that adds dynamic quantization to dense-like layers."""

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
        """Convert a dense-like layer instance for dynamic quantization.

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
        orig.const_scale = const_scale
        orig.const_weight = const_weight
        orig.w_quant_granularity = w_quant_granularity
        orig._is_int8 = jnp.issubdtype(activation_dtype, jnp.integer)
        orig.input_qdq = DynamicQDQLayer("input_qdq", activation_dtype, orig.dtype_policy, orig._is_int8)
        if const_scale:
            orig._const_variables = ["w_scale"]
        else:
            orig._const_variables = []
        if const_weight:
            orig._const_variables.append("_kernel_quant")
        orig._tracker.lock()
        return orig

    def add_variables(self):
        """Create quantization variables and cached weight tensor.

        Returns:
            None: Initializes quantization variables.
        """
        self._tracker.unlock()
        self.input_qdq.add_variables()

        self.w_quant_axis = self._derive_w_quant_axis() if self.w_quant_granularity == "per_channel" else None
        if hasattr(self, "model_is_during_load"):
            w_scale_shape = calculate_w_scale_shape(self._kernel.shape, self.w_quant_axis)
        else:
            kernel = ops.convert_to_tensor(super().kernel)
            w_scale, _ = get_q_params(
                kernel,
                self.weight_dtype,
                self.compute_dtype,
                asymmetric=False,
                axis=self.w_quant_axis,
            )
            w_scale_shape = w_scale.shape
            wquantfun = get_quantize_fun(dtype=self.weight_dtype, asymmetric=False)
            _kernel_quant = wquantfun(kernel, w_scale, axis=self.w_quant_axis)

        self.w_scale = self.add_weight(
            name="w_scale",
            shape=w_scale_shape,
            initializer="zeros",
            trainable=False,
            dtype=self.compute_dtype,
        )
        self._kernel_quant = self.add_weight(
            name="_kernel_quant",
            shape=self._kernel.shape,
            initializer="zeros",
            trainable=False,
            dtype=self.weight_dtype,
            autocast=False,
        )

        if not hasattr(self, "model_is_during_load"):
            self.w_scale.assign(w_scale)
            self._kernel_quant.assign(_kernel_quant)

        self.wdequantfun = get_dequantize_fun(dtype=self.compute_dtype, asymmetric=False)

        self._tracker.lock()

    def post_quantization_cleanup(self):
        """Remove original weights after quantization is complete.

        Returns:
            None: Cleans up original weights.
        """
        if not hasattr(self, "_kernel"):
            # post_quantization_cleanup was already called before. Cleanup is done
            return

        self._tracker.unlock()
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

        self._tracker.lock()

    @property
    def kernel(self):
        """Return the dequantized kernel tensor.

        Returns:
            jnp.ndarray: Dequantized kernel tensor.
        """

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

    def call(self, inputs, training=None):
        """Apply quantized input processing before the dense computation.

        Args:
            inputs (jnp.ndarray): Input tensor.
            training (Optional[bool]): Training mode flag.

        Returns:
            jnp.ndarray: Layer output tensor.
        """
        x = self.input_qdq(inputs)
        x = super().call(x, training=training)
        return x


@register_dynamic_quantized_layer(keras.layers.Dense)
class QDynamicDense(QDynamicDenseMixin, keras.layers.Dense):
    """Dynamically quantized Dense layer."""

    def _derive_w_quant_axis(self):
        return (0,)


verify_api(keras.layers.Dense, QDynamicDense, "call")


@register_dynamic_quantized_layer(keras.layers.EinsumDense)
class QDynamicEinsumDense(QDynamicDenseMixin, keras.layers.EinsumDense):
    """Dynamically quantized EinsumDense layer."""

    def _derive_w_quant_axis(self):
        self._set_quantization_info()
        return tuple(int(a) for a in self._kernel_reduced_axes)


verify_api(keras.layers.EinsumDense, QDynamicEinsumDense, "call")


class QDynamicConv2DMixin(QDynamicDenseMixin, keras.layers.Conv2D):
    """Mixin that adds dynamic quantization to Conv2D layers."""

    def call(self, inputs):
        """Apply quantized input processing before the convolution computation.

        Args:
            inputs (jnp.ndarray): Input tensor.

        Returns:
            jnp.ndarray: Layer output tensor.
        """
        x = self.input_qdq(inputs)
        x = super(QDynamicDenseMixin, self).call(x)
        return x


@register_dynamic_quantized_layer(keras.layers.Conv2D)
class QDynamicConv2D(QDynamicConv2DMixin, keras.layers.Conv2D):
    """Dynamically quantized Conv2D layer."""

    def _derive_w_quant_axis(self):
        return tuple(i for i in range(self._kernel.ndim - 1))


verify_api(keras.layers.Conv2D, QDynamicConv2D, "call")


@register_dynamic_quantized_layer(keras.layers.MultiHeadAttention)
class QDynamicMultiHeadAttention(SaveableLayerMixin, keras.layers.MultiHeadAttention):
    """Dynamically quantized MultiHeadAttention layer."""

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
        """Convert a MultiHeadAttention instance for dynamic quantization.

        Args:
            orig (keras.layers.MultiHeadAttention): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): ignored, included for API consistency.
            const_weight (bool): ignored, included for API consistency.
            w_quant_granularity (str): ignored, included for API consistency.
            dot_product_attention_enable (bool): Whether attention may route through the fused
                dot-product-attention op; when False the fallback einsum path is always used.

        Returns:
            keras.layers.MultiHeadAttention: Updated layer instance.
        """
        orig._tracker.unlock()
        orig.__class__ = cls
        orig._is_quantized = None
        orig.dot_product_attention_enable = dot_product_attention_enable
        orig._is_int8 = jnp.issubdtype(activation_dtype, jnp.integer)
        orig.qdq = DynamicQDQLayer("qdq", activation_dtype, orig.dtype_policy, orig._is_int8)
        orig.a_qdq = DynamicQDQLayer(
            "a_qdq", activation_dtype, orig.dtype_policy, orig._is_int8, fixed_range=(0.0, 1.0)
        )
        orig._tracker.lock()
        return orig

    def add_variables(self):
        """Create quantization helper layers for activations.

        Returns:
            None: Initializes quantization helper layers.
        """
        self.qdq.add_variables()
        self.a_qdq.add_variables()

    def post_quantization_cleanup(self):
        """Finalize dynamic quantization with no extra cleanup.

        Returns:
            None: Keeps the layer ready for inference.
        """
        pass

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
                query = self.qdq(query)
                key = self.qdq(key)
                value = self.qdq(value)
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
            query = self.qdq(query)
            key = self.qdq(key)
            value = self.qdq(value)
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
        key = self.qdq(key)
        query = self.qdq(query)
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
        value = self.qdq(value)
        attention_output = ops.einsum(
            self._combine_equation, final_attn_scores, value
        )
        return attention_output, attention_scores
    # fmt: on


verify_api(keras.layers.MultiHeadAttention, QDynamicMultiHeadAttention, "_compute_attention")


@register_dynamic_quantized_layer(CachedGemma3Attention)
class QDynamicCachedGemma3Attention(SaveableLayerMixin, CachedGemma3Attention):
    """Dynamically quantized CachedGemma3Attention layer."""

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
        """Convert a CachedGemma3Attention instance for dynamic quantization.

        Args:
            orig (CachedGemma3Attention): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): ignored, included for API consistency.
            const_weight (bool): ignored, included for API consistency.
            w_quant_granularity (str): ignored, included for API consistency.
            dot_product_attention_enable (bool): Whether attention may route through the fused
                dot-product-attention op; when False the fallback einsum path is always used.

        Returns:
            CachedGemma3Attention: Updated layer instance.
        """
        orig._tracker.unlock()
        orig.__class__ = cls
        orig._is_quantized = None
        orig.dot_product_attention_enable = dot_product_attention_enable
        orig.qdq = DynamicQDQLayer("qdq", activation_dtype, orig.dtype_policy, False)
        orig._tracker.lock()
        return orig

    def add_variables(self):
        """Create activation QDQ helper layer.

        Returns:
            None: Initializes activation helper layer.
        """
        self.qdq.add_variables()

    def post_quantization_cleanup(self):
        """Finalize dynamic quantization with no extra cleanup.

        Returns:
            None: Keeps the layer ready for inference.
        """
        pass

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
        """Compute attention with dynamic activation quantization.

        Args:
            q (jnp.ndarray): Query tensor.
            k (jnp.ndarray): Key tensor.
            v (jnp.ndarray): Value tensor.
            attention_mask (Optional[jnp.ndarray]): Optional attention mask.
            training (bool): Training mode flag.
            cache_update_index (int): Cache update index for generation.

        Returns:
            jnp.ndarray: Attention output tensor.
        """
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
            q = self.qdq(q)
            k = self.qdq(k)
            v = self.qdq(v)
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
        q = self.qdq(q)
        k = self.qdq(k)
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

        attention_softmax = self.qdq(attention_softmax)
        v = self.qdq(v)
        results = ops.einsum("bkgts,bskh->btkgh", attention_softmax, v)
        return ops.reshape(results, (b, q_len, self.num_query_heads, h))
    # fmt: on


verify_api(CachedGemma3Attention, QDynamicCachedGemma3Attention, "_compute_attention")


@register_dynamic_quantized_layer(Gemma3VisionAttention)
class QDynamicGemma3VisionAttention(SaveableLayerMixin, Gemma3VisionAttention):
    """Dynamically quantized Gemma3VisionAttention layer."""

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
        """Convert a Gemma3VisionAttention instance for dynamic quantization.

        Args:
            orig (Gemma3VisionAttention): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): ignored, included for API consistency.
            const_weight (bool): ignored, included for API consistency.
            w_quant_granularity (str): ignored, included for API consistency.
            dot_product_attention_enable (bool): ignored, included for API consistency.

        Returns:
            Gemma3VisionAttention: Updated layer instance.
        """
        orig._tracker.unlock()
        orig.__class__ = cls
        orig._is_quantized = None
        orig.qdq = DynamicQDQLayer("qdq", activation_dtype, orig.dtype_policy, False)
        orig._tracker.lock()
        return orig

    def add_variables(self):
        """Create activation QDQ helper layer.

        Returns:
            None: Initializes activation helper layer.
        """
        self.qdq.add_variables()

    def post_quantization_cleanup(self):
        """Finalize dynamic quantization with no extra cleanup.

        Returns:
            None: Keeps the layer ready for inference.
        """
        pass

    def call(
        self,
        x,
        attention_mask=None,
        return_attention_scores=None,
        training=False,
    ):
        """Compute vision attention with quantized activations.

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
        query_layer = self.qdq(query_layer)
        key_layer_transposed = self.qdq(key_layer_transposed)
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

        dropout_attention_probs = self.qdq(dropout_attention_probs)
        value_layer = self.qdq(value_layer)
        attn_output = ops.matmul(dropout_attention_probs, value_layer)
        attn_output = ops.transpose(attn_output, axes=[0, 2, 1, 3])

        # (batch_size, seq_len_q, hidden_dim)
        seq_len_q = ops.shape(attn_output)[1]
        attn_output = ops.reshape(attn_output, (batch_size, seq_len_q, self.hidden_dim))

        attn_output = self.out_proj(attn_output, training=training)
        return (attn_output, attention_probs)


verify_api(Gemma3VisionAttention, QDynamicGemma3VisionAttention, "call")


@register_dynamic_quantized_layer(keras_hub.layers.ReversibleEmbedding)
@register_dynamic_quantized_layer(keras.layers.ReversibleEmbedding)
class QDynamicReversibleEmbedding(SaveableLayerMixin, keras.layers.ReversibleEmbedding):
    """Dynamically quantized ReversibleEmbedding layer."""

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
        """Convert a ReversibleEmbedding instance for dynamic quantization.

        Args:
            orig (ReversibleEmbedding): Original layer instance.
            weight_dtype (jnp.dtype): Dtype for quantized weights.
            activation_dtype (jnp.dtype): Dtype for quantized activations.
            const_scale (bool): Whether to use constant scales.
            const_weight (bool): Whether to use constant weight.
            w_quant_granularity (str): Whether to use per_channel or per_tensor quantization for weights
            dot_product_attention_enable (bool): ignored, included for API consistency.

        Returns:
            ReversibleEmbedding: Updated layer instance.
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
        orig.inputs_qdq = DynamicQDQLayer("inputs_qdq", activation_dtype, orig.dtype_policy, orig._is_int8)
        if const_scale:
            orig._const_variables = ["w_scale"]
        else:
            orig._const_variables = []
        if const_weight:
            orig._const_variables.append("_kernel_quant")
        orig._tracker.lock()
        return orig

    def add_variables(self):
        """Create activation QDQ helper layers.

        Returns:
            None: Initializes activation helper layers.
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

    def post_quantization_cleanup(self):
        """Finalize dynamic quantization with no extra cleanup.

        Returns:
            None: Keeps the layer ready for inference.
        """
        self._tracker.unlock()

        if hasattr(self, "reverse_embeddings"):
            self._trainable_variables.remove(self.reverse_embeddings)
            del self.reverse_embeddings

        # convert variables to attributes (const) if needed
        if not hasattr(self, "model_is_during_load"):
            for name in self._const_variables:
                var = getattr(self, name)
                value = jnp.array(var.value)
                self._non_trainable_variables[:] = [v for v in self._non_trainable_variables if v is not var]
                delattr(self, name)
                setattr(self, name, value)

        self._tracker.lock()

    def call(self, inputs, reverse=False):
        """Compute forward or reverse embedding with activation quantization.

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


verify_api(keras.layers.ReversibleEmbedding, QDynamicReversibleEmbedding, "call")


@register_dynamic_quantized_layer(Gemma4TextDecoderBlock)
class QDynamicGemma4TextDecoderBlock(SaveableLayerMixin, Gemma4TextDecoderBlock):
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

    def add_variables(self):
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


verify_api(Gemma4TextDecoderBlock, QDynamicGemma4TextDecoderBlock, "call")
