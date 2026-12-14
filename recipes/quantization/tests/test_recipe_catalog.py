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
import json
from pathlib import Path

import pytest
from inc_auto_quant.capabilities import DeclaredCapabilityProbe
from inc_auto_quant.inspection import ModelInspection, ModuleFamily
from inc_auto_quant.recipe_catalog import RecipeCatalog, RecipeCatalogError

ROOT = Path(__file__).resolve().parents[1]


def load_catalog():
    return RecipeCatalog.load(ROOT / "golden" / "recipe_catalog.json")


def analysis(families=("routed_experts", "attention", "shared_expert")):
    return ModelInspection(
        revision="local",
        source_fingerprint="1" * 64,
        status="resolved",
        unknowns=(),
        module_families=tuple(ModuleFamily(name, 1, 16, ("BF16",), ((4, 4),)) for name in families),
        capabilities={"structure.moe": "supported"},
    )


def golden_dict():
    return json.loads((ROOT / "golden" / "recipe_catalog.json").read_text())


def test_catalog_loads_and_hashes_stably():
    first = load_catalog()
    second = load_catalog()
    assert len(first.templates) == 3
    assert first.sha256 == second.sha256
    assert len(first.sha256) == 64
    assert first.by_id("native-mxfp4-hmt-awq-rtn").executable
    assert not first.by_id("reference-modelopt-nvfp4").executable


def test_for_model_filters_reference_only_and_required_families():
    catalog = load_catalog()
    probe = DeclaredCapabilityProbe()
    all_templates = catalog.for_model(analysis(), probe=probe)
    assert [template.id for template in all_templates] == [
        "native-mxfp4-hmt-awq-rtn",
        "public-mxfp8-attn-mxfp4-experts",
    ]
    attention_only = catalog.for_model(analysis(("attention",)), probe=probe)
    assert [template.id for template in attention_only] == ["native-mxfp4-hmt-awq-rtn"]
    references = catalog.for_model(analysis(), producer="modelopt", executable_only=False, probe=probe)
    assert [template.id for template in references] == ["reference-modelopt-nvfp4"]
    assert catalog.candidates(analysis(), producer="modelopt", probe=probe) == []


def test_candidates_preserve_equivalence_and_origin():
    catalog = load_catalog()
    candidates = catalog.candidates(analysis(), probe=DeclaredCapabilityProbe())
    by_name = {candidate.name: candidate for candidate in candidates}
    assert set(by_name) == {"native-mxfp4-hmt-awq-rtn", "public-mxfp8-attn-mxfp4-experts"}
    assert by_name["native-mxfp4-hmt-awq-rtn"].origin["equivalence"] == "native_replay"
    assert by_name["public-mxfp8-attn-mxfp4-experts"].origin["equivalence"] == "semantic_port"
    assert by_name["public-mxfp8-attn-mxfp4-experts"].config["layer_config"] == {
        "mlp.experts": {"bits": 4, "data_type": "mx_fp"}
    }


def test_native_replay_requires_matching_origin_producer():
    data = golden_dict()
    data["templates"][0]["origin"]["producer"] = "modelopt"
    with pytest.raises(RecipeCatalogError, match="native_replay"):
        RecipeCatalog.from_dict(data)


def test_invalid_catalog_is_rejected():
    data = golden_dict()
    data["extra"] = 1
    with pytest.raises(RecipeCatalogError, match="unknown catalog fields"):
        RecipeCatalog.from_dict(data)
    data = golden_dict()
    data["templates"][1]["id"] = data["templates"][0]["id"]
    with pytest.raises(RecipeCatalogError, match="ids must be unique"):
        RecipeCatalog.from_dict(data)
    data = golden_dict()
    data["templates"][0]["algorithm_policy"] = {"name": "empty"}
    with pytest.raises(RecipeCatalogError, match="recipe or alg_configs"):
        RecipeCatalog.from_dict(data)


def test_capability_filter_excludes_templates():
    catalog = load_catalog()
    limited = DeclaredCapabilityProbe(
        schemes=("W4A16",),
        recipes=("rtn",),
        algorithms=("rtn",),
        quantizers=("rtn",),
    )
    assert catalog.for_model(analysis(), probe=limited) == []
    assert catalog.candidates(analysis(), probe=limited) == []


def test_unknown_capability_expression_raises():
    data = golden_dict()
    data["templates"][0]["required_capabilities"] = ["deployment:magic"]
    catalog = RecipeCatalog.from_dict(data)
    with pytest.raises(RecipeCatalogError, match="unknown capability"):
        catalog.for_model(analysis(), probe=DeclaredCapabilityProbe())


def test_round_trip_is_lossless():
    catalog = load_catalog()
    rebuilt = RecipeCatalog.from_dict(copy.deepcopy(catalog.to_dict()))
    assert rebuilt.to_dict() == catalog.to_dict()
    assert rebuilt.sha256 == catalog.sha256
