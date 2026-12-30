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

import pytest
from inc_auto_quant import BenchmarkEvalConfig
from inc_auto_quant.vllm_recipe import (
    RecipeError,
    VllmRecipe,
    VllmVersionPin,
    freeze_recipe,
    match_recipe,
    resolve_recipe,
)


def recipe(**overrides):
    values = {
        "source_url": "https://recipes.vllm.ai/org/model",
        "content_sha256": "a" * 64,
        "model": "org/model",
        "variant": "MXFP4",
        "reference_hardware": {"gpu_model": "H200", "gpu_count": 1},
        "prerequisites": {"vllm_channel": "nightly", "vllm_commit": "b" * 40},
        "serve_args": {"max_model_len": 8192, "gpu_memory_utilization": 0.8, "kv_cache_dtype": "fp8"},
        "environment": {"vllm_channel": "nightly", "vllm_commit": "b" * 40},
        "generation": {"temperature": 0.0},
        "notes": (),
    }
    values.update(overrides)
    return VllmRecipe(**values)


def config():
    return BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa",), max_model_len=4096)


def test_freeze_recipe_hashes_content_and_round_trips(tmp_path):
    frozen = freeze_recipe(
        "https://recipes.vllm.ai/org/model",
        {"serve_args": {"max_model_len": 8192}},
        model="org/model",
        variant="MXFP4",
        serve_args={"max_model_len": 8192},
    )
    assert len(frozen.content_sha256) == 64
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(frozen.to_dict()))
    assert VllmRecipe.load(path) == frozen


def test_match_recipe_model_variant_and_version():
    assert match_recipe(recipe(), model="org/model", checkpoint_variant="MXFP4").status == "matched"
    assert match_recipe(recipe(), model="org/other").status == "not_found"
    assert match_recipe(recipe(), model="org/model", checkpoint_variant="W4A16").status == "not_found"
    mismatch = match_recipe(
        recipe(),
        model="org/model",
        runtime={"vllm_commit": "c" * 40},
    )
    assert mismatch.status == "needs_review"


def test_version_pin_requires_concrete_pin():
    with pytest.raises(RecipeError, match="requires"):
        VllmVersionPin("nightly")
    with pytest.raises(RecipeError, match="concrete"):
        VllmVersionPin("main", commit="latest")


def test_resolve_recipe_user_constraints_win_and_unmapped_are_not_dropped():
    plan = resolve_recipe(
        recipe(),
        config(),
        model="org/model",
        hardware={"gpu_model": "H200", "gpu_count": 1},
        runtime={"vllm_commit": "b" * 40},
    )
    assert plan.recipe_status == "matched"
    assert plan.benchmark_config.max_model_len == 4096
    assert plan.eval_args["static_kv_dtype"] == "fp8"
    with pytest.raises(RecipeError, match="unsupported"):
        resolve_recipe(
            recipe(serve_args={"max_model_len": 8192, "unknown_flag": "x"}),
            config(),
            model="org/model",
            runtime={"vllm_commit": "b" * 40},
        )


def test_resolve_without_recipe_is_explicit():
    plan = resolve_recipe(None, config(), model="org/model")
    assert plan.recipe_status == "not_found"
    assert plan.recipe_sha256 is None


def test_resolve_recipe_accepts_onpar_serving_args():
    onpar_recipe = recipe(
        serve_args={
            "kv_cache_dtype": "fp8",
            "block_size": 128,
            "safetensors_load_strategy": "prefetch",
            "disable_custom_all_reduce": True,
            "attention_config": {"backend": "FLASHINFER_MLA_SPARSE_DSV41", "indexer_kv_dtype": "mxfp4"},
            "engram_config": {"cpu_offload": True},
            "kernel_config": {"linear_backend_per_quant": {"mxfp4_w4a16": "humming"}},
        }
    )
    plan = resolve_recipe(
        onpar_recipe,
        config(),
        model="org/model",
        runtime={"vllm_commit": "b" * 40},
    )
    assert plan.recipe_status == "matched"
    assert plan.serve_args["block_size"] == 128
    assert plan.serve_args["attention_config"]["backend"] == "FLASHINFER_MLA_SPARSE_DSV41"
    assert plan.serve_args["engram_config"] == {"cpu_offload": True}
    assert plan.serve_args["kernel_config"] == {"linear_backend_per_quant": {"mxfp4_w4a16": "humming"}}
    assert "--safetensors-load-strategy" in plan.eval_args["EXTRA_SERVE_ARGS"]
    assert "--disable-custom-all-reduce" in plan.eval_args["EXTRA_SERVE_ARGS"]
    assert "--attention-config" in plan.eval_args["EXTRA_SERVE_ARGS"]


def test_release_version_pin_and_compact_dual_channel_serve_args():
    pin = VllmVersionPin("release", version="0.8.5")
    assert pin.to_dict()["version"] == "0.8.5"
    with pytest.raises(RecipeError, match="release"):
        VllmVersionPin("release")

    rel_recipe = recipe(
        prerequisites={"vllm_channel": "release", "vllm_version": "0.8.5"},
        environment={"vllm_version": "0.8.5"},
        serve_args={
            "enforce_eager": True,
            "reasoning_parser": "qwen3",
            "hf_overrides": {"rope_type": "yarn", "factor": 4.0},
        },
    )
    assert match_recipe(rel_recipe, model="org/model", runtime={"vllm_version": "0.8.5"}).status == "matched"
    assert match_recipe(rel_recipe, model="org/model", runtime={"vllm_version": "0.8.4"}).status == "needs_review"

    script_plan = resolve_recipe(
        rel_recipe,
        BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa",)),
        model="org/model",
        runtime={"vllm_version": "0.8.5"},
    )
    tokens = script_plan.eval_args["EXTRA_SERVE_ARGS"].split(" ")
    assert tokens == [
        "--enforce-eager",
        "--reasoning-parser",
        "qwen3",
        "--hf-overrides",
        '{"factor":4.0,"rope_type":"yarn"}',
    ]
    assert script_plan.eval_args["EXTRA_LM_EVAL_MODEL_ARGS"] == ",enforce_eager=True"
    assert any("hf_overrides" in warning for warning in script_plan.warnings)

    direct_plan = resolve_recipe(
        rel_recipe,
        BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa",)),
        model="org/model",
        runtime={"vllm_version": "0.8.5"},
    )
    assert direct_plan.eval_args["serve_args"]["hf_overrides"] == {"rope_type": "yarn", "factor": 4.0}
    assert direct_plan.warnings == ()
