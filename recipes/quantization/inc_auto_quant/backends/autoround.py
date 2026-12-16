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

import copy
import inspect
import json
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping

from inc_auto_quant.contracts import canonical_json_bytes, config_sha256

_INTERNAL_KEYS = {
    "params_list",
    "non_tunable_params",
    "_global_config",
    "_local_config",
    "_white_list",
    "_is_initialized",
    "white_list",
    "global_config",
    "local_config",
    "export_format",
    "output_dir",
    "reloading",
    "accelerator",
    "device",
}
_AUTO_SCHEME_KEYS = {
    "target_bits",
    "options",
    "shared_layers",
    "ignore_scale_zp_bits",
    "auto_scheme_method",
    "auto_scheme_batch_size",
    "auto_scheme_device_map",
}
_PUBLIC_SKIP = {"tokenizer", "processor", "image_processor", "template"}
_KEY_MAPPING = {
    "use_sym": "sym",
    "dtype": "data_type",
    "act_dtype": "act_data_type",
    "use_layer_wise": "low_cpu_mem_usage",
}


class AutoRoundCapabilityError(ValueError):
    pass


@dataclass(frozen=True)
class QuantizationResult:
    model: str
    output_dir: Path
    resolved_model_path: Path
    export_format: str
    layer_config: dict[str, Any]
    resolved_recipe: str | None
    auto_round_version: str
    reloading: bool
    requested_config_sha256: str
    resolved_config_sha256: str
    schema_version: int = 1
    source: str = "local_adapter"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "model": self.model,
            "output_dir": str(self.output_dir),
            "resolved_model_path": str(self.resolved_model_path),
            "export_format": self.export_format,
            "layer_config": self.layer_config,
            "resolved_recipe": self.resolved_recipe,
            "auto_round_version": self.auto_round_version,
            "reloading": self.reloading,
            "requested_config_sha256": self.requested_config_sha256,
            "resolved_config_sha256": self.resolved_config_sha256,
        }


def _params(config: Any) -> dict[str, Any]:
    if isinstance(config, dict):
        return copy.deepcopy(config)
    if hasattr(config, "get_params_dict") and callable(config.get_params_dict):
        return copy.deepcopy(config.get_params_dict())
    if hasattr(config, "to_dict") and callable(config.to_dict):
        return copy.deepcopy(config.to_dict())
    raise TypeError(f"unsupported quantization config: {type(config).__name__}")


def _local_configs(config: Any, params: dict[str, Any]) -> dict[str, Any]:
    if isinstance(config, dict):
        return params.get("local_config") or {}
    return getattr(config, "local_config", {}) or {}


def _scheme_fields() -> set[str]:
    from auto_round.schemes import QuantizationScheme

    return set(QuantizationScheme.get_attributes()) | {"scale_dtype"}


def _layer_entry(config: Any, allowed: set[str]) -> dict[str, Any]:
    result = {}
    for key, value in _params(config).items():
        if key in _INTERNAL_KEYS or key.startswith("_"):
            continue
        mapped = _KEY_MAPPING.get(key, key)
        if mapped in allowed:
            result[mapped] = value
    return result


def layer_config_from_local(local_config: dict[str, Any]) -> dict[str, Any]:
    allowed = _scheme_fields()
    return {name: _layer_entry(config, allowed) for name, config in local_config.items()}


def _auto_scheme(params: dict[str, Any]):
    from auto_round import AutoScheme

    return AutoScheme(
        avg_bits=params["target_bits"],
        options=params.get("options"),
        shared_layers=params.get("shared_layers"),
        ignore_scale_zp_bits=params.get("ignore_scale_zp_bits", False),
        method=params.get("auto_scheme_method", "default"),
        batch_size=params.get("auto_scheme_batch_size"),
        device_map=params.get("auto_scheme_device_map"),
        low_gpu_mem_usage=params.get("low_gpu_mem_usage", False),
    )


def _public_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if type(value).__module__ == "torch" and type(value).__name__ == "dtype":
        return str(value)
    if isinstance(value, dict):
        return {str(key): _public_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_public_value(item) for item in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _public_value(value.model_dump(mode="json"))
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _public_value(value.to_dict())
    if hasattr(value, "__dict__"):
        params = {
            key: _public_value(item)
            for key, item in vars(value).items()
            if not key.startswith("_") and key not in _INTERNAL_KEYS
        }
        if params:
            return {"class": type(value).__name__, "params": params}
    if hasattr(value, "name") and isinstance(value.name, str):
        return value.name
    return {"class": type(value).__name__}


def public_config(config: Any) -> dict[str, Any]:
    params = _params(config)
    return {
        key: _public_value(value)
        for key, value in params.items()
        if key not in _INTERNAL_KEYS and key not in _PUBLIC_SKIP
    }


def _autoround_capabilities(autoround_cls: Any) -> set[str]:
    new_fn = getattr(autoround_cls, "__new__", object.__new__)
    target = new_fn if new_fn is not object.__new__ else getattr(autoround_cls, "__init__", autoround_cls)
    return set(inspect.signature(target).parameters)


def build_autoround_init_kwargs(
    config: Any,
    output_dir: Path,
    *,
    num_gpus: int = 1,
    autoround_cls: Any = None,
) -> dict[str, Any]:
    if autoround_cls is None:
        from auto_round import AutoRound as autoround_cls

    params = _params(config)
    capabilities = _autoround_capabilities(autoround_cls)
    if params.get("alg_configs") is not None and "alg_configs" not in capabilities:
        raise AutoRoundCapabilityError("explicit alg_configs requires an AutoRound version with alg_configs support")
    if params.get("recipe") is not None and "recipe" not in capabilities:
        raise AutoRoundCapabilityError("explicit recipe requires an AutoRound version with recipe support")

    kwargs = {}
    for key, value in params.items():
        if key in _INTERNAL_KEYS or key.startswith("_") or key in _AUTO_SCHEME_KEYS:
            continue
        kwargs[_KEY_MAPPING.get(key, key)] = copy.deepcopy(value)

    local = _local_configs(config, params)
    if local:
        local_layers = layer_config_from_local(local)
        base_layers = kwargs.get("layer_config") or {}
        kwargs["layer_config"] = {**base_layers, **local_layers}

    if params.get("target_bits") is not None:
        kwargs["scheme"] = _auto_scheme(params)

    extra_args = kwargs.pop("extra_args", None)
    if num_gpus > 1 and not kwargs.get("device_map") and "--device_map" not in (extra_args or []):
        kwargs["device_map"] = "auto"
    kwargs.pop("export_format", None)
    kwargs.pop("output_dir", None)
    kwargs.pop("reloading", None)
    return kwargs


def resolve_export_dir(quant_dir: Path) -> Path:
    quant_dir = Path(quant_dir)
    if (quant_dir / "config.json").is_file() or not quant_dir.is_dir():
        return quant_dir
    candidates = sorted(path for path in quant_dir.iterdir() if path.is_dir() and (path / "config.json").is_file())
    return candidates[0] if len(candidates) == 1 else quant_dir


_REVERSE_INC_KEY_MAPPING = {
    "data_type": "dtype",
    "sym": "use_sym",
    "act_data_type": "act_dtype",
}


def to_inc_autoround_config(
    config: Any,
    *,
    output_dir: str | Path | None = None,
    config_cls: Any | None = None,
) -> Any:
    """Convert an inc_auto_quant candidate config (or Candidate) into an INC AutoRoundConfig."""
    if hasattr(config, "config") and isinstance(getattr(config, "config"), Mapping):
        raw = dict(config.config)
    else:
        raw = public_config(config)

    if config_cls is None:
        from neural_compressor.torch.quantization import AutoRoundConfig as config_cls

    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in {"extra_args"} or key.startswith("_"):
            continue
        inc_key = _REVERSE_INC_KEY_MAPPING.get(key, key)
        kwargs[inc_key] = copy.deepcopy(value)

    if output_dir is not None:
        kwargs["output_dir"] = str(output_dir)
    return config_cls(**kwargs)


def from_inc_autoround_config(inc_config: Any) -> dict[str, Any]:
    """Extract a canonical inc_auto_quant config dictionary from an INC AutoRoundConfig."""
    raw = inc_config.get_params_dict() if hasattr(inc_config, "get_params_dict") else dict(vars(inc_config))
    excluded = {
        "_global_config",
        "_local_config",
        "_white_list",
        "_is_initialized",
        "params_list",
        "non_tunable_params",
        "white_list",
        "output_dir",
        "enable_full_range",
        "sampler",
        "truncation",
        "use_layer_wise",
        "options",
        "shared_layers",
        "ignore_scale_zp_bits",
        "auto_scheme_method",
        "auto_scheme_device_map",
        "auto_scheme_batch_size",
    }
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key in excluded or key.startswith("_") or value is None:
            continue
        mapped_key = _KEY_MAPPING.get(key, key)
        if mapped_key == "model_free" and value is False:
            continue
        out[mapped_key] = _public_value(value)
    return out


def _auto_round_version() -> str:
    try:
        from auto_round import __version__ as version

        return str(version)
    except (ImportError, AttributeError):
        try:
            return metadata.version("auto-round")
        except metadata.PackageNotFoundError:
            return "unknown"


class AutoRoundAdapter:
    def __init__(self, autoround_cls=None):
        self._autoround_cls = autoround_cls

    def quantize(
        self,
        model: str,
        config: Any,
        output_dir: Path,
        *,
        num_gpus: int = 1,
        write_report: bool = True,
        report_path: Path | None = None,
    ) -> QuantizationResult:
        autoround_cls = self._autoround_cls
        if autoround_cls is None:
            from auto_round import AutoRound as autoround_cls

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        requested = public_config(config)
        requested_sha = config_sha256(requested)
        kwargs = build_autoround_init_kwargs(config, output_dir, num_gpus=num_gpus, autoround_cls=autoround_cls)
        rounder = autoround_cls(model, **kwargs)
        export_format = _params(config).get("export_format", "auto_round")
        saved = rounder.quantize_and_save(output_dir=str(output_dir), format=export_format, inplace=True)
        saved_path = saved[-1] if isinstance(saved, tuple) else saved
        if not isinstance(saved_path, (str, Path)):
            saved_path = getattr(rounder, "output_dir", output_dir)
        resolved_path = resolve_export_dir(Path(saved_path))

        if _params(config).get("reloading", False):
            from transformers import AutoModelForCausalLM

            AutoModelForCausalLM.from_pretrained(resolved_path, device_map="auto")

        resolved_layers = _public_value(getattr(rounder, "layer_config", kwargs.get("layer_config", {})) or {})
        resolved_recipe = getattr(rounder, "resolved_recipe", None)
        recipe_name = getattr(resolved_recipe, "name", None) or _params(config).get("recipe")
        if recipe_name is not None and not isinstance(recipe_name, str):
            recipe_name = getattr(recipe_name, "name", str(recipe_name))
        resolved = {
            "init_kwargs": {key: _public_value(value) for key, value in kwargs.items() if key != "tokenizer"},
            "resolved_layer_config": resolved_layers,
            "resolved_recipe": recipe_name,
        }
        result = QuantizationResult(
            model=model,
            output_dir=output_dir,
            resolved_model_path=resolved_path,
            export_format=export_format,
            layer_config=resolved_layers,
            resolved_recipe=recipe_name,
            auto_round_version=_auto_round_version(),
            reloading=bool(_params(config).get("reloading", False)),
            requested_config_sha256=requested_sha,
            resolved_config_sha256=config_sha256(resolved),
        )
        if write_report:
            target_report = Path(report_path) if report_path is not None else (output_dir / "quantization_run.json")
            target_report.parent.mkdir(parents=True, exist_ok=True)
            target_report.write_bytes(canonical_json_bytes(result.to_dict()))
        return result
