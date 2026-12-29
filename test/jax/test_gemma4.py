#!/usr/bin/env python
# -*- coding: utf-8 -*-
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
"""Tests for Gemma4 model after quantization."""

import os
import random
import string
import tempfile
import warnings

import keras
import pytest
from jax_test_utility import compare_models_briefly, load_image, load_model_from_preset
from keras_hub.models import Gemma4CausalLM

from neural_compressor.jax import DynamicQuantConfig, StaticQuantConfig, quantize_model


def chat(text):
    """Wrap a user message in the Gemma4 instruct chat template."""
    return f"<|turn>user\n{text}<turn|>\n<|turn>model\n"


@pytest.fixture
def quantization_dtype():
    return "fp8_e4m3"


@pytest.fixture(scope="module")
def colva_beach_sq():
    repo_root_path = f"{os.path.dirname(__file__)}/../.."
    image_path = f"{repo_root_path}/examples/jax/keras/vit/colva_beach_sq.jpg"
    target_size = (224, 224)
    return load_image(image_path, target_size)


@pytest.fixture(scope="module")
def random_string():
    length = 50
    random.seed(0)
    return "".join(random.choices(string.ascii_letters, k=length))


@pytest.mark.parametrize("dynamic", [True, False], ids=["dynamic=True", "dynamic=False"])
@pytest.mark.parametrize("const_vars", [False, True], ids=["const_vars=False", "const_vars=True"])
@pytest.mark.parametrize("model_dtype", ["float32"], ids=["model_dtype=float32"])
@pytest.mark.parametrize(
    "quantization_dtype", ["fp8_e4m3", "fp8_e5m2"], ids=["quantization_dtype=fp8_e4m3", "quantization_dtype=fp8_e5m2"]
)
def test_text_prompt(dynamic, const_vars, model_dtype, quantization_dtype, random_string):
    gemma = load_model_from_preset(Gemma4CausalLM, "gemma4_instruct_2b", model_dtype)

    def calib_fn(model):
        _ = model.generate(random_string, max_length=100)

    if dynamic:
        config = DynamicQuantConfig(
            weight_dtype=quantization_dtype,
            activation_dtype=quantization_dtype,
            weight_scale_granularity="per_channel",
            const_scale=const_vars,
            const_weight=const_vars,
        )
        gemma_q = quantize_model(gemma, config)
    else:
        config = StaticQuantConfig(
            weight_dtype=quantization_dtype,
            activation_dtype=quantization_dtype,
            weight_scale_granularity="per_channel",
            const_scale=const_vars,
            const_weight=const_vars,
        )
        gemma_q = quantize_model(gemma, config, calib_fn, inplace=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "gemma4_quantized.keras")
        gemma_q.save_to_preset(save_path)
        gemma_q_loaded = Gemma4CausalLM.from_preset(save_path, dtype=model_dtype)

    prompt = chat("Answer what is the capital city of England.")
    answer = gemma_q_loaded.generate(prompt, max_length=40, strip_prompt=True)
    print(f"Gemma answer for prompt '{prompt}': {answer}")
    if "London" not in answer:
        warnings.warn(f"Expected 'London' in answer, but got: '{answer}'")
        prompt = chat("2 + 2 =")
        print("Wrong answer, trying simpler prompt:")
        answer = gemma_q_loaded.generate(prompt, max_length=35, strip_prompt=True)
        print(f"Gemma answer for prompt '{prompt}': {answer}")
        assert "4" in answer or "four" in answer.lower()


@pytest.mark.parametrize("dynamic", [True, False], ids=["dynamic=True", "dynamic=False"])
@pytest.mark.parametrize("const_vars", [False, True], ids=["const_vars=False", "const_vars=True"])
@pytest.mark.parametrize("model_dtype", ["bfloat16"], ids=["model_dtype=bfloat16"])
@pytest.mark.parametrize(
    "quantization_dtype", ["fp8_e4m3", "fp8_e5m2"], ids=["quantization_dtype=fp8_e4m3", "quantization_dtype=fp8_e5m2"]
)
def test_image_recognition(dynamic, const_vars, model_dtype, quantization_dtype, colva_beach_sq):
    gemma = load_model_from_preset(Gemma4CausalLM, "gemma4_instruct_2b", model_dtype)

    def calib_fn(model):
        _ = model.generate(
            {
                "images": colva_beach_sq,
                "prompts": chat("Guess the country where this picture was taken: <|image|>?"),
            },
            max_length=350,
        )

    if dynamic:
        config = DynamicQuantConfig(
            weight_dtype=quantization_dtype,
            activation_dtype=quantization_dtype,
            weight_scale_granularity="per_tensor",
            const_scale=const_vars,
            const_weight=const_vars,
        )
        gemma_q = quantize_model(gemma, config)
    else:
        config = StaticQuantConfig(
            weight_dtype=quantization_dtype,
            activation_dtype=quantization_dtype,
            weight_scale_granularity="per_tensor",
            const_scale=const_vars,
            const_weight=const_vars,
        )
        gemma_q = quantize_model(gemma, config, calib_fn)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "gemma4_quantized.keras")
        keras.saving.save_model(gemma_q, save_path)
        gemma_q_loaded = keras.saving.load_model(save_path)

    res, msg = compare_models_briefly(gemma_q, gemma_q_loaded)
    assert res, f"Model is different after load!: {msg}"

    answer = gemma_q_loaded.generate(
        {
            "images": colva_beach_sq,
            "prompts": chat("Enumerate all elements in the picture: <|image|>?"),
        },
        max_length=450,
    )
    print(answer)

    elements_in_the_picture = ["beach", "chair", "tree", "building", "sea"]
    matches = sum(1 for element in elements_in_the_picture if element in answer.lower())
    assert matches >= 3, f"Expected at least 3 elements from {elements_in_the_picture} in answer (found {matches})."
