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

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from inc_auto_quant.backends.autoround import (
    AutoRoundAdapter,
    AutoRoundCapabilityError,
    build_autoround_init_kwargs,
    layer_config_from_local,
    public_config,
    resolve_export_dir,
)
from inc_auto_quant.contracts import config_sha256


class Params:
    def __init__(self, **values):
        self.values = values

    def get_params_dict(self):
        return dict(self.values)


class Config(Params):
    def __init__(self, local_config=None, **values):
        super().__init__(**values)
        self.local_config = local_config or {}


class FakeAutoScheme:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeScheme:
    @staticmethod
    def get_attributes():
        return ["bits", "group_size", "data_type", "act_bits", "act_data_type", "sym"]


class FakeAutoRound:
    last_instance = None

    def __new__(cls, model, tokenizer=None, scheme="W4A16", alg_configs=None, recipe="auto-round", **kwargs):
        instance = super().__new__(cls)
        instance.model = model
        instance.kwargs = {
            "tokenizer": tokenizer,
            "scheme": scheme,
            "alg_configs": alg_configs,
            "recipe": recipe,
            **kwargs,
        }
        instance.layer_config = kwargs.get("layer_config", {})
        instance.resolved_recipe = SimpleNamespace(name=recipe)
        cls.last_instance = instance
        return instance

    def quantize_and_save(self, output_dir, format, inplace):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text("{}")
        return object(), str(output)


class FakeLegacyAutoRound:
    def __new__(cls, model, **kwargs):
        return super().__new__(cls)


@pytest.fixture(autouse=True)
def fake_auto_round_module(monkeypatch):
    module = ModuleType("auto_round")
    module.__path__ = []
    module.AutoRound = FakeAutoRound
    module.AutoScheme = FakeAutoScheme
    module.__version__ = "0.18.0-test"
    schemes = ModuleType("auto_round.schemes")
    schemes.QuantizationScheme = FakeScheme
    monkeypatch.setitem(sys.modules, "auto_round", module)
    monkeypatch.setitem(sys.modules, "auto_round.schemes", schemes)
    FakeAutoRound.last_instance = None


def test_explicit_recipe_and_alg_configs_are_preserved_without_mutation():
    config = {
        "scheme": "MXFP4",
        "recipe": "custom-recipe",
        "alg_configs": ["hadamard", "awq", "rtn"],
        "iters": 7,
        "static_kv_dtype": "fp8",
        "non_tunable_params": ["options"],
        "output_dir": "/must/not/pass",
        "export_format": "llm_compressor",
        "reloading": False,
    }
    original = json.loads(json.dumps(config))
    kwargs = build_autoround_init_kwargs(config, Path("/actual/output"))
    assert kwargs["recipe"] == "custom-recipe"
    assert kwargs["alg_configs"] == ["hadamard", "awq", "rtn"]
    assert kwargs["iters"] == 7
    assert kwargs["static_kv_dtype"] == "fp8"
    assert "output_dir" not in kwargs
    assert "non_tunable_params" not in kwargs
    assert "reloading" not in kwargs
    assert config == original


def test_default_path_does_not_inject_recipe_or_alg_configs():
    kwargs = build_autoround_init_kwargs({"scheme": "W4A16", "iters": 0}, Path("/out"))
    assert "recipe" not in kwargs
    assert "alg_configs" not in kwargs
    assert kwargs["iters"] == 0


def test_explicit_config_requires_matching_capabilities(monkeypatch):
    monkeypatch.setattr(sys.modules["auto_round"], "AutoRound", FakeLegacyAutoRound)
    with pytest.raises(AutoRoundCapabilityError, match="alg_configs"):
        build_autoround_init_kwargs(
            {"scheme": "MXFP4", "alg_configs": "rtn"},
            Path("/out"),
        )


def test_explicit_recipe_requires_matching_capabilities(monkeypatch):
    monkeypatch.setattr(sys.modules["auto_round"], "AutoRound", FakeLegacyAutoRound)
    with pytest.raises(AutoRoundCapabilityError, match="recipe"):
        build_autoround_init_kwargs({"scheme": "MXFP4", "recipe": "rtn"}, Path("/out"))


def test_multiple_local_layers_are_all_preserved_and_mapped():
    local = {
        "self_attn": Params(bits=8, data_type="mx_fp", use_sym=True),
        "mlp.experts": Params(bits=4, data_type="mx_fp", use_sym=False),
        "lm_head": Params(bits=16, data_type="fp", act_dtype="fp", non_tunable_params=["x"]),
    }
    layers = layer_config_from_local(local)
    assert set(layers) == {"self_attn", "mlp.experts", "lm_head"}
    assert layers["self_attn"]["bits"] == 8
    assert layers["mlp.experts"]["bits"] == 4
    assert layers["lm_head"]["bits"] == 16
    assert layers["self_attn"]["sym"] is True
    assert layers["mlp.experts"]["sym"] is False
    assert layers["lm_head"]["act_data_type"] == "fp"
    assert "non_tunable_params" not in layers["lm_head"]


def test_local_layers_merge_with_base_layer_config():
    config = Config(
        scheme="MXFP8",
        layer_config={"self_attn": {"bits": 8, "data_type": "mx_fp"}},
        local_config={
            "mlp.experts": Params(bits=4, data_type="mx_fp"),
            "lm_head": Params(bits=16, data_type="fp"),
        },
    )
    kwargs = build_autoround_init_kwargs(config, Path("/out"))
    assert set(kwargs["layer_config"]) == {"self_attn", "mlp.experts", "lm_head"}


def test_multi_gpu_default_device_map_and_auto_scheme():
    kwargs = build_autoround_init_kwargs(
        {
            "scheme": "W4A16",
            "target_bits": 4.2,
            "options": ["MXFP4", "MXFP8"],
            "auto_scheme_method": "default",
        },
        Path("/out"),
        num_gpus=2,
    )
    assert isinstance(kwargs["scheme"], FakeAutoScheme)
    assert kwargs["scheme"].kwargs["avg_bits"] == 4.2
    assert kwargs["device_map"] == "auto"


class AlgorithmConfigValue:
    def __init__(self, disable_opt_rtn):
        self.disable_opt_rtn = disable_opt_rtn


def test_public_config_drops_internal_execution_fields_and_large_objects():
    public = public_config(
        Params(
            scheme="MXFP4",
            non_tunable_params=["options"],
            local_config={"x": Params(bits=4)},
            output_dir="/private-output",
            reloading=True,
            tokenizer=object(),
        )
    )
    assert public == {"scheme": "MXFP4"}


def test_algorithm_config_objects_are_part_of_config_identity():
    plain = {"scheme": "MXFP4", "alg_configs": [AlgorithmConfigValue(True)]}
    optimized = {"scheme": "MXFP4", "alg_configs": [AlgorithmConfigValue(False)]}
    assert config_sha256(public_config(plain)) != config_sha256(public_config(optimized))
    assert public_config(plain)["alg_configs"][0]["params"]["disable_opt_rtn"] is True


def test_executor_uses_the_same_config_for_constructor_and_result(tmp_path):
    config = {
        "scheme": "MXFP8",
        "recipe": "rtn",
        "alg_configs": ["hadamard", "awq", "rtn"],
        "layer_config": {
            "mlp.experts": {"bits": 4, "data_type": "mx_fp"},
            "self_attn": {"bits": 8, "data_type": "mx_fp"},
        },
        "export_format": "llm_compressor",
        "reloading": False,
    }
    output = tmp_path / "candidate" / "quantized"
    result = AutoRoundAdapter(autoround_cls=FakeAutoRound).quantize("org/example", config, output)
    instance = FakeAutoRound.last_instance
    assert instance.kwargs["recipe"] == "rtn"
    assert instance.kwargs["alg_configs"] == ["hadamard", "awq", "rtn"]
    assert set(instance.kwargs["layer_config"]) == {"mlp.experts", "self_attn"}
    assert result.resolved_model_path == output
    assert result.resolved_recipe == "rtn"
    assert result.auto_round_version == "0.18.0-test"
    assert result.requested_config_sha256 == config_sha256(public_config(config))
    report = output / "quantization_run.json"
    assert json.loads(report.read_text()) == result.to_dict()


def test_extra_args_is_popped_and_multiple_outputs_do_not_collide(tmp_path):
    from inc_auto_quant.backends.autoround import build_autoround_init_kwargs

    kwargs = build_autoround_init_kwargs(
        {"scheme": "W4A16", "model_free": True, "extra_args": ["--low_gpu_mem_usage"]},
        tmp_path / "out",
        num_gpus=2,
    )
    assert "extra_args" not in kwargs
    assert kwargs["device_map"] == "auto"

    kwargs_custom_dm = build_autoround_init_kwargs(
        {"scheme": "W4A16", "extra_args": ["--device_map", "balanced"]},
        tmp_path / "out2",
        num_gpus=2,
    )
    assert "extra_args" not in kwargs_custom_dm
    assert "device_map" not in kwargs_custom_dm

    adapter = AutoRoundAdapter(autoround_cls=FakeAutoRound)
    res_a = adapter.quantize("org/example", {"scheme": "W4A16", "extra_args": ["--x"]}, tmp_path / "cand_a")
    res_b = adapter.quantize("org/example", {"scheme": "W8A16", "extra_args": ["--y"]}, tmp_path / "cand_b")
    assert json.loads((tmp_path / "cand_a" / "quantization_run.json").read_text())["output_dir"].endswith("cand_a")
    assert json.loads((tmp_path / "cand_b" / "quantization_run.json").read_text())["output_dir"].endswith("cand_b")
    assert res_a.requested_config_sha256 != res_b.requested_config_sha256


def test_nested_export_resolution(tmp_path):
    root = tmp_path / "quantized"
    nested = root / "model-mxfp8"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}")
    assert resolve_export_dir(root) == nested
    assert resolve_export_dir(tmp_path / "missing") == tmp_path / "missing"


def test_report_serializes_torch_dtype_in_resolved_layer_config(tmp_path):
    dtype = type("dtype", (), {"__module__": "torch", "__str__": lambda self: "torch.float16"})()
    config = {
        "scheme": "NVFP4",
        "layer_config": {"mlp.experts": {"bits": 4, "scale_dtype": dtype}},
    }
    output = tmp_path / "candidate" / "quantized"
    result = AutoRoundAdapter(autoround_cls=FakeAutoRound).quantize("org/example", config, output)
    assert result.layer_config["mlp.experts"]["scale_dtype"] == "torch.float16"
    report = json.loads((output / "quantization_run.json").read_text())
    assert report["layer_config"]["mlp.experts"]["scale_dtype"] == "torch.float16"
    assert len(result.resolved_config_sha256) == 64
