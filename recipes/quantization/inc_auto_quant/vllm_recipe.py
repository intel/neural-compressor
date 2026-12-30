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
import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from inc_auto_quant.benchmark_evaluator import BenchmarkEvalConfig
from inc_auto_quant.contracts import config_sha256

_ALLOWED_RECIPE_ARGS = frozenset(
    {
        "tensor_parallel_size",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "kv_cache_dtype",
        "static_attention_dtype",
        "attention_backend",
        "attention_config",
        "engram_config",
        "kernel_config",
        "safetensors_load_strategy",
        "disable_custom_all_reduce",
        "block_size",
        "enforce_eager",
        "trust_remote_code",
        "language_model_only",
        "enable_prefix_caching",
        "enable_chunked_prefill",
        "reasoning_parser",
        "tool_call_parser",
        "speculative_config",
        "limit_mm_per_prompt",
        "mm_processor_kwargs",
        "hf_overrides",
        "rope_scaling",
        "yarn",
        "dtype",
        "seed",
        "served_model_name",
        "disable_log_stats",
    }
)
_CONFIG_OWNED = frozenset({"max_model_len", "gpu_memory_utilization", "max_tokens", "generation_config"})
_SCRIPT_OWNED = frozenset({"static_kv_dtype", "static_attention_dtype", "batch_size", "tasks"})
_SERVER_ONLY_RECIPE_ARGS = frozenset(
    {
        "reasoning_parser",
        "tool_call_parser",
        "served_model_name",
        "disable_log_stats",
    }
)


class RecipeError(ValueError):
    pass


@dataclass(frozen=True)
class VllmVersionPin:
    channel: str
    commit: str | None = None
    wheel_sha256: str | None = None
    image_digest: str | None = None
    version: str | None = None

    def __post_init__(self):
        if self.channel not in {"release", "nightly", "main", "custom"}:
            raise RecipeError(f"unsupported vLLM channel: {self.channel!r}")
        for name in ("version", "commit", "wheel_sha256", "image_digest"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value or value == "latest"):
                raise RecipeError(f"vLLM {name} must be a concrete pin, not {value!r}")
        if self.channel == "release":
            if not any((self.version, self.commit, self.wheel_sha256, self.image_digest)):
                raise RecipeError("vLLM release channel requires a concrete version, wheel hash, or image digest")
        elif not any((self.commit, self.wheel_sha256, self.image_digest)):
            raise RecipeError("vLLM nightly/main/custom requires a commit, wheel hash, or image digest")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "channel": self.channel,
            "commit": self.commit,
            "wheel_sha256": self.wheel_sha256,
            "image_digest": self.image_digest,
        }
        if self.version is not None:
            payload["version"] = self.version
        return payload


@dataclass(frozen=True)
class VllmRecipe:
    source_url: str
    content_sha256: str
    model: str | None
    variant: str | None
    reference_hardware: dict[str, Any] | None
    prerequisites: dict[str, Any]
    serve_args: dict[str, Any]
    environment: dict[str, Any]
    generation: dict[str, Any]
    notes: tuple[str, ...] = ()
    schema_version: int = 1

    def __post_init__(self):
        if not self.source_url:
            raise RecipeError("vLLM recipe source_url is required")
        if len(self.content_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in self.content_sha256):
            raise RecipeError("vLLM recipe content_sha256 must be a 64-character lowercase hex digest")
        for name in ("prerequisites", "serve_args", "environment", "generation"):
            if not isinstance(getattr(self, name), dict):
                raise RecipeError(f"vLLM recipe {name} must be an object")
        if self.reference_hardware is not None and not isinstance(self.reference_hardware, dict):
            raise RecipeError("vLLM recipe reference_hardware must be an object or null")

    @property
    def sha256(self) -> str:
        return config_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_url": self.source_url,
            "content_sha256": self.content_sha256,
            "model": self.model,
            "variant": self.variant,
            "reference_hardware": copy.deepcopy(self.reference_hardware),
            "prerequisites": copy.deepcopy(self.prerequisites),
            "serve_args": copy.deepcopy(self.serve_args),
            "environment": copy.deepcopy(self.environment),
            "generation": copy.deepcopy(self.generation),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VllmRecipe":
        return cls(
            source_url=data["source_url"],
            content_sha256=data["content_sha256"],
            model=data.get("model"),
            variant=data.get("variant"),
            reference_hardware=copy.deepcopy(data.get("reference_hardware")),
            prerequisites=copy.deepcopy(data.get("prerequisites", {})),
            serve_args=copy.deepcopy(data.get("serve_args", {})),
            environment=copy.deepcopy(data.get("environment", {})),
            generation=copy.deepcopy(data.get("generation", {})),
            notes=tuple(data.get("notes", ())),
            schema_version=data.get("schema_version", 1),
        )

    @classmethod
    def load(cls, path: str | Path) -> "VllmRecipe":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def version_pin(self) -> VllmVersionPin | None:
        environment = self.environment
        prerequisites = self.prerequisites
        channel = environment.get("vllm_channel", prerequisites.get("vllm_channel"))
        version = environment.get("vllm_version", prerequisites.get("vllm_version"))
        commit = environment.get("vllm_commit", prerequisites.get("vllm_commit"))
        wheel = environment.get("wheel_sha256", prerequisites.get("wheel_sha256"))
        image = environment.get("image_digest", prerequisites.get("image_digest"))
        if channel is None and not any((version, commit, wheel, image)):
            return None
        if channel is None and version is not None and not any((commit, wheel, image)):
            channel = "release"
        if channel not in {"release", "nightly", "main", "custom"}:
            raise RecipeError(f"recipe has an unsupported vLLM channel: {channel!r}")
        return VllmVersionPin(
            channel=channel,
            commit=commit,
            wheel_sha256=wheel,
            image_digest=image,
            version=version,
        )


def freeze_recipe(
    source_url: str,
    content: bytes | str | Mapping[str, Any],
    *,
    model: str | None,
    variant: str | None,
    reference_hardware: Mapping[str, Any] | None = None,
    prerequisites: Mapping[str, Any] | None = None,
    serve_args: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    generation: Mapping[str, Any] | None = None,
    notes: Sequence[str] = (),
) -> VllmRecipe:
    if isinstance(content, Mapping):
        payload = json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    elif isinstance(content, str):
        payload = content.encode()
    else:
        payload = bytes(content)
    return VllmRecipe(
        source_url=source_url,
        content_sha256=hashlib.sha256(payload).hexdigest(),
        model=model,
        variant=variant,
        reference_hardware=dict(reference_hardware) if reference_hardware is not None else None,
        prerequisites=dict(prerequisites or {}),
        serve_args=dict(serve_args or {}),
        environment=dict(environment or {}),
        generation=dict(generation or {}),
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class RecipeMatch:
    status: str
    reason: str
    recipe_sha256: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "recipe_sha256": self.recipe_sha256,
            "warnings": list(self.warnings),
        }


def match_recipe(
    recipe: VllmRecipe,
    *,
    model: str,
    hardware: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
    checkpoint_variant: str | None = None,
) -> RecipeMatch:
    if recipe.model is None:
        return RecipeMatch("needs_review", "frozen recipe does not identify a model", recipe.sha256)
    if recipe.model != model:
        return RecipeMatch("not_found", f"recipe is for {recipe.model}, not {model}", recipe.sha256)
    warnings = []
    if recipe.variant and checkpoint_variant and recipe.variant != checkpoint_variant:
        return RecipeMatch(
            "not_found",
            f"recipe variant {recipe.variant} does not match checkpoint variant {checkpoint_variant}",
            recipe.sha256,
        )
    if recipe.variant is None and checkpoint_variant:
        warnings.append("recipe does not declare a checkpoint variant; verify compatibility")
    pin = recipe.version_pin()
    if pin is not None:
        runtime = dict(runtime or {})
        current_version = runtime.get("vllm_version")
        current_commit = runtime.get("vllm_commit")
        current_image = runtime.get("image_digest")
        if pin.version and current_version and pin.version != current_version:
            return RecipeMatch(
                "needs_review",
                "current vLLM version does not match the frozen recipe pin",
                recipe.sha256,
                tuple(warnings),
            )
        if pin.commit and current_commit and pin.commit != current_commit:
            return RecipeMatch(
                "needs_review",
                "current vLLM commit does not match the frozen recipe pin",
                recipe.sha256,
                tuple(warnings),
            )
        if pin.image_digest and current_image and pin.image_digest != current_image:
            return RecipeMatch(
                "needs_review",
                "current runtime image does not match the frozen recipe pin",
                recipe.sha256,
                tuple(warnings),
            )
        if not any((current_version, current_commit, current_image)):
            warnings.append("runtime does not report a vLLM version, commit, or image digest; version is unverified")
    if recipe.reference_hardware and hardware:
        warnings.append("recipe reference hardware is advisory; actual hardware remains authoritative")
    return RecipeMatch("matched", "model and runtime match the frozen recipe", recipe.sha256, tuple(warnings))


@dataclass(frozen=True)
class EvaluationPlan:
    benchmark_config: BenchmarkEvalConfig
    serve_args: dict[str, Any]
    eval_args: dict[str, Any]
    unsupported_recipe_args: tuple[str, ...]
    warnings: tuple[str, ...]
    recipe_sha256: str | None
    recipe_status: str
    source_url: str | None
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "benchmark_config": self.benchmark_config.to_dict(),
            "serve_args": copy.deepcopy(self.serve_args),
            "eval_args": copy.deepcopy(self.eval_args),
            "unsupported_recipe_args": list(self.unsupported_recipe_args),
            "warnings": list(self.warnings),
            "recipe_sha256": self.recipe_sha256,
            "recipe_status": self.recipe_status,
            "source_url": self.source_url,
        }


def serve_args_to_argv(serve_args: Mapping[str, Any]) -> list[str]:
    argv: list[str] = []
    for key, value in serve_args.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif isinstance(value, (dict, list)):
            argv.extend([flag, json.dumps(value, sort_keys=True, separators=(",", ":"))])
        else:
            argv.extend([flag, str(value)])
    return argv


def _extra_serve_args(serve_args: Mapping[str, Any]) -> str:
    return " ".join(serve_args_to_argv(serve_args))


def _extra_lm_eval_model_args(serve_args: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    entries: list[str] = []
    skipped_complex: list[str] = []
    for key, value in serve_args.items():
        if value is None or key in _SERVER_ONLY_RECIPE_ARGS:
            continue
        if isinstance(value, bool):
            entries.append(f"{key}={value}")
        elif isinstance(value, (dict, list)):
            encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
            if "," in encoded:
                skipped_complex.append(key)
            else:
                entries.append(f"{key}={encoded}")
        else:
            text = str(value)
            if "," in text:
                skipped_complex.append(key)
            else:
                entries.append(f"{key}={text}")
    if not entries:
        return "", tuple(skipped_complex)
    return "," + ",".join(entries), tuple(skipped_complex)


def encode_serve_args_for_eval(
    serve_args: Mapping[str, Any],
    *,
    driver: str | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    if not serve_args:
        return {}, ()
    eval_args: dict[str, Any] = {}
    warnings: list[str] = []
    extra_serve = _extra_serve_args(serve_args)
    if extra_serve:
        eval_args["EXTRA_SERVE_ARGS"] = extra_serve
    if driver in {"lm_eval", "evalscope"}:
        eval_args["serve_args"] = copy.deepcopy(dict(serve_args))
    if driver in {None, "lm_eval_script"}:
        extra_lm_eval, skipped_complex = _extra_lm_eval_model_args(serve_args)
        if extra_lm_eval:
            eval_args["EXTRA_LM_EVAL_MODEL_ARGS"] = extra_lm_eval
        if skipped_complex and driver == "lm_eval_script":
            warnings.append(
                f"complex serve_args {list(skipped_complex)} cannot be comma-encoded into EXTRA_LM_EVAL_MODEL_ARGS "
                "for in-process lm_eval_script; use driver='lm_eval' or 'evalscope' if required"
            )
    return eval_args, tuple(warnings)


def resolve_recipe(
    recipe: VllmRecipe | None,
    config: BenchmarkEvalConfig,
    *,
    model: str,
    hardware: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
    checkpoint_variant: str | None = None,
    strict: bool = True,
) -> EvaluationPlan:
    if recipe is None:
        return EvaluationPlan(
            benchmark_config=config,
            serve_args={},
            eval_args={},
            unsupported_recipe_args=(),
            warnings=("no frozen vLLM recipe; using benchmark defaults",),
            recipe_sha256=None,
            recipe_status="not_found",
            source_url=None,
        )
    match = match_recipe(
        recipe,
        model=model,
        hardware=hardware,
        runtime=runtime,
        checkpoint_variant=checkpoint_variant,
    )
    if match.status != "matched":
        return EvaluationPlan(
            benchmark_config=config,
            serve_args={},
            eval_args={},
            unsupported_recipe_args=(),
            warnings=(match.reason, *match.warnings),
            recipe_sha256=match.recipe_sha256,
            recipe_status=match.status,
            source_url=recipe.source_url,
        )
    unsupported = sorted(set(recipe.serve_args) - _ALLOWED_RECIPE_ARGS)
    if strict and unsupported:
        raise RecipeError(f"recipe has unsupported serve args: {unsupported}")
    serve_args = {key: value for key, value in recipe.serve_args.items() if key in _ALLOWED_RECIPE_ARGS}
    warnings = list(match.warnings)
    updates: dict[str, Any] = {}
    if config.max_model_len is None and "max_model_len" in serve_args:
        updates["max_model_len"] = serve_args.pop("max_model_len")
    elif "max_model_len" in serve_args:
        warnings.append("user max_model_len overrides the frozen recipe")
        serve_args.pop("max_model_len")
    if config.gpu_memory_utilization is None and "gpu_memory_utilization" in serve_args:
        updates["gpu_memory_utilization"] = serve_args.pop("gpu_memory_utilization")
    elif "gpu_memory_utilization" in serve_args:
        warnings.append("user gpu_memory_utilization overrides the frozen recipe")
        serve_args.pop("gpu_memory_utilization")
    if not config.generation_config and recipe.generation:
        updates["generation_config"] = copy.deepcopy(recipe.generation)
    if serve_args.get("tensor_parallel_size") is not None and hardware:
        warnings.append("recipe tensor_parallel_size is not used; actual hardware TP is authoritative")
        serve_args.pop("tensor_parallel_size", None)
    kv = serve_args.pop("kv_cache_dtype", None)
    eval_args: dict[str, Any] = {}
    if kv is not None:
        eval_args["static_kv_dtype"] = kv
    attention = serve_args.pop("static_attention_dtype", None)
    if attention is not None:
        eval_args["static_attention_dtype"] = attention
    encoded_args, encode_warnings = encode_serve_args_for_eval(serve_args, driver=config.driver)
    eval_args.update(encoded_args)
    warnings.extend(encode_warnings)
    return EvaluationPlan(
        benchmark_config=replace(config, **updates) if updates else config,
        serve_args=serve_args,
        eval_args=eval_args,
        unsupported_recipe_args=tuple(unsupported),
        warnings=tuple(dict.fromkeys(warnings)),
        recipe_sha256=recipe.sha256,
        recipe_status="matched",
        source_url=recipe.source_url,
    )
