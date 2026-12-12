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
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_ROOT = ROOT / "schema"
CASES = [
    ("candidate", "candidate"),
    ("plan", "plan"),
    ("candidate_result", "candidate_result"),
    ("evaluation_result", "evaluation_result"),
    ("sweep_report", "sweep_report"),
    ("quant_run_spec", "quant_run_spec"),
    ("pending_approval", "pending_approval"),
    ("workflow_report", "workflow_report"),
    ("advisor_invocation", "advisor_invocation"),
    ("quantization_run", "quantization_run"),
    ("checkpoint_report", "checkpoint_report"),
    ("analysis_advice_request", "analysis_advice_request"),
    ("analysis_advice", "analysis_advice"),
    ("recipe_catalog", "recipe_catalog"),
    ("qda_result", "qda_result"),
    ("shortlist", "shortlist"),
    ("qda_cost", "qda_cost"),
    ("qda_validation", "qda_validation"),
    ("vllm_recipe", "vllm_recipe"),
    ("evaluation_plan", "evaluation_plan"),
    ("evaluation_advice_request", "evaluation_advice_request"),
    ("evaluation_advice", "evaluation_advice"),
    ("repair_plan", "repair_plan"),
    ("patch_proposal", "patch_proposal"),
    ("patch_verification", "patch_verification"),
]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def schema_registry():
    resources = []
    for path in SCHEMA_ROOT.glob("*.schema.json"):
        resource = Resource.from_contents(load(path), default_specification=DRAFT202012)
        resources.append((path.name, resource))
    return Registry().with_resources(resources)


@pytest.mark.parametrize(("schema_name", "golden_name"), CASES)
def test_golden_artifacts_validate_against_schema(schema_name, golden_name):
    schema = load(SCHEMA_ROOT / f"{schema_name}.schema.json")
    validator = Draft202012Validator(schema, registry=schema_registry())
    golden = load(ROOT / "golden" / f"{golden_name}.json")
    validator.validate(golden)


def test_all_schema_documents_use_draft_2020_12():
    for path in SCHEMA_ROOT.glob("*.schema.json"):
        schema = load(path)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["$id"] == path.name
