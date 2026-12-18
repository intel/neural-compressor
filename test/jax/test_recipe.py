#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests for the quantization recipe saved with quantized JAX models."""

import json
import os
import tempfile
import zipfile

import keras
import pytest
from jax import numpy as jnp

from neural_compressor.jax import DynamicQuantConfig, StaticQuantConfig, get_quantization_recipe, quantize_model
from neural_compressor.jax.quantization.recipe import RECIPE_KEY

pytestmark = pytest.mark.smoke_test


def _calib(batches):
    def calib_function(m):
        for b in batches:
            m(b)

    return calib_function


def test_static_recipe_contents(model, calibration_data):
    config = StaticQuantConfig(weight_dtype="int8", activation_dtype="int8", const_scale=True, const_weight=True)
    batches = [calibration_data] * 3  # 3 batches of 2 samples
    q_model = quantize_model(model, config, _calib(batches), recipe_metadata={"dataset": "unit-test", "bs": 2})

    recipe = get_quantization_recipe(q_model)
    assert recipe is not None
    assert recipe["format_version"] == 1
    assert recipe["inc_version"]
    assert recipe["quantized_at_utc"].endswith("Z")
    assert recipe["quant_config"] == config.to_dict()
    assert recipe["calibration"] == {"num_batches": 3, "num_samples": 6}
    assert recipe["metadata"] == {"dataset": "unit-test", "bs": 2}
    json.dumps(recipe)  # saved as JSON


def test_dynamic_recipe_has_no_calibration(model):
    config = DynamicQuantConfig(weight_dtype="int8", activation_dtype="int8")
    q_model = quantize_model(model, config)
    recipe = get_quantization_recipe(q_model)
    assert recipe["calibration"] is None
    assert recipe["quant_config"] == config.to_dict()


def test_metadata_must_be_json_serializable(model, calibration_data):
    config = StaticQuantConfig(weight_dtype="int8", activation_dtype="int8")
    with pytest.raises(TypeError):
        quantize_model(model, config, _calib([calibration_data]), recipe_metadata={"bad": object()})


def test_recipe_survives_save_load(model, calibration_data, test_data):
    config = StaticQuantConfig(weight_dtype="fp8_e4m3", activation_dtype="fp8_e4m3")
    q_model = quantize_model(model, config, _calib([calibration_data] * 2), recipe_metadata={"dataset": "x"})
    recipe = get_quantization_recipe(q_model)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.keras")
        keras.saving.save_model(q_model, path)
        loaded = keras.saving.load_model(path)
        # Saved again from the loaded model: still there.
        path2 = os.path.join(tmpdir, "model2.keras")
        keras.saving.save_model(loaded, path2)
        loaded2 = keras.saving.load_model(path2)
    assert get_quantization_recipe(loaded) == recipe
    assert get_quantization_recipe(loaded2) == recipe
    assert jnp.allclose(q_model.predict(test_data), loaded.predict(test_data), rtol=1e-5)


def _strip_recipe(src, dst):
    """Copy a .keras archive, removing every "_recipe" entry from its config.json."""

    def strip(obj):
        if isinstance(obj, dict):
            obj.pop(RECIPE_KEY, None)
            for v in obj.values():
                strip(v)
        elif isinstance(obj, list):
            for v in obj:
                strip(v)

    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "config.json":
                cfg = json.loads(data)
                assert RECIPE_KEY in json.dumps(cfg)
                strip(cfg)
                data = json.dumps(cfg).encode()
            zout.writestr(item, data)


def test_load_without_recipe(model, calibration_data, test_data):
    """Models saved before the recipe existed (no "_recipe" key) still load."""
    config = StaticQuantConfig(weight_dtype="int8", activation_dtype="int8")
    q_model = quantize_model(model, config, _calib([calibration_data]))
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.keras")
        old = os.path.join(tmpdir, "old.keras")
        keras.saving.save_model(q_model, path)
        _strip_recipe(path, old)
        loaded = keras.saving.load_model(old)
    assert get_quantization_recipe(loaded) is None
    assert jnp.allclose(q_model.predict(test_data), loaded.predict(test_data), rtol=1e-5)


def test_read_git_head(tmp_path):
    from neural_compressor.jax.quantization.recipe import _read_git_head

    sha = "0123456789abcdef0123456789abcdef01234567"
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    # Detached HEAD.
    (git / "HEAD").write_text(sha + "\n")
    assert _read_git_head(str(git)) == sha
    # Loose branch ref.
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text(sha + "\n")
    assert _read_git_head(str(git)) == sha
    # Packed ref.
    (git / "refs" / "heads" / "main").unlink()
    (git / "packed-refs").write_text("# pack-refs with: peeled\n" + sha + " refs/heads/main\n")
    assert _read_git_head(str(git)) == sha
    # Not a git dir.
    assert _read_git_head(str(tmp_path / "nope")) is None
