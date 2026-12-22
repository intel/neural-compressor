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
from inc_auto_quant.advice import (
    AdvisorIdentity,
    AnalysisAdvice,
    AnalysisAdviceError,
    AnalysisAdviceRequest,
    ModuleMappingAdvice,
    QuantizationConstraints,
    QuantizationPermissions,
    apply_analysis_advice,
    validate_analysis_advice,
)
from inc_auto_quant.contracts import config_sha256
from inc_auto_quant.inspection import ModelInspection, ModuleFamily

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "golden" / name).read_text(encoding="utf-8"))


def constraints():
    return QuantizationConstraints(
        allowed_schemes=("MXFP4", "MXFP8"),
        protected_layers=("lm_head",),
        evaluation_id="qwen3-4b-wikitext-ppl-v1",
    )


def inspection_from(data):
    return ModelInspection(
        revision=data["revision"],
        source_fingerprint=data["source_fingerprint"],
        status=data["status"],
        unknowns=tuple(data["unknowns"]),
        module_families=tuple(
            ModuleFamily(
                name=family["name"],
                tensor_count=family["tensor_count"],
                parameter_count=family["parameter_count"],
                dtypes=tuple(family["dtypes"]),
                example_shapes=tuple(tuple(shape) for shape in family["example_shapes"]),
            )
            for family in data["module_families"]
        ),
        capabilities=dict(data["capabilities"]),
    )


def golden_request():
    data = load("analysis_advice_request.json")
    request = AnalysisAdviceRequest.create(
        data["inspection"],
        constraints=constraints(),
        purpose=data["purpose"],
        evidence_paths=tuple(data["evidence_paths"]),
    )
    assert request.request_sha256 == data["request_sha256"]
    return request, data


def test_constraints_serialization():
    assert constraints().to_dict() == {
        "allowed_schemes": ["MXFP4", "MXFP8"],
        "protected_layers": ["lm_head"],
        "evaluation": {"evaluation_id": "qwen3-4b-wikitext-ppl-v1"},
        "permissions": {
            "allow_network": False,
            "allow_package_install": False,
            "allow_machine_migration": False,
            "allow_code_patch": False,
        },
    }
    assert QuantizationPermissions(allow_network=True).to_dict()["allow_network"] is True


def test_request_hash_matches_golden_and_binds_inspection():
    request, data = golden_request()
    assert request.to_dict() == data
    other = copy.deepcopy(data["inspection"])
    other["unknowns"] = ["unclassified:other.weight"]
    changed = AnalysisAdviceRequest.create(
        other,
        constraints=constraints(),
        purpose=data["purpose"],
        evidence_paths=tuple(data["evidence_paths"]),
    )
    assert changed.request_sha256 != request.request_sha256


def test_valid_advice_resolves_inspection():
    request, data = golden_request()
    advice = load("analysis_advice.json")
    inspection = inspection_from(data["inspection"])
    result, summary = apply_analysis_advice(inspection, request, advice)
    assert result.status == "resolved"
    assert result.unknowns == ()
    assert summary["status"] == "resolved"
    assert summary["response_sha256"] == config_sha256(advice)
    assert summary["advisor"] == advice["advisor"]
    assert summary["module_mappings"] == advice["module_mappings"]


def test_dataclass_advice_round_trips():
    request, data = golden_request()
    advice_data = load("analysis_advice.json")
    advice = AnalysisAdvice(
        request_sha256=advice_data["request_sha256"],
        module_mappings=tuple(ModuleMappingAdvice(**entry) for entry in advice_data["module_mappings"]),
        scheme_policies=tuple(advice_data["scheme_policies"]),
        resolved_unknowns=tuple(advice_data["resolved_unknowns"]),
        warnings=tuple(advice_data["warnings"]),
        unknowns=tuple(advice_data["unknowns"]),
        evidence_refs=tuple(advice_data["evidence_refs"]),
        requires_review=advice_data["requires_review"],
        advisor=AdvisorIdentity(**advice_data["advisor"]),
    )
    assert advice.to_dict() == advice_data
    assert advice.response_sha256 == config_sha256(advice_data)
    result, _ = apply_analysis_advice(inspection_from(data["inspection"]), request, advice)
    assert result.status == "resolved"


def test_request_hash_mismatch_is_rejected():
    request, data = golden_request()
    advice = load("analysis_advice.json")
    advice["request_sha256"] = "0" * 64
    with pytest.raises(AnalysisAdviceError, match="does not match the request"):
        validate_analysis_advice(request, advice)


def test_tampered_request_is_rejected():
    request, data = golden_request()
    request = request.__class__(
        inspection=request.inspection,
        purpose=request.purpose,
        constraints=request.constraints,
        evidence_paths=request.evidence_paths,
        request_sha256="0" * 64,
    )
    with pytest.raises(AnalysisAdviceError, match="request hash is inconsistent"):
        validate_analysis_advice(request, load("analysis_advice.json"))


@pytest.mark.parametrize(
    ("field", "match"),
    [
        ("extra", "unknown analysis advice fields"),
        ("schema_version", "unsupported analysis advice schema version"),
        ("requires_review", "requires_review must be boolean"),
    ],
)
def test_malformed_advice_is_rejected(field, match):
    request, _ = golden_request()
    advice = load("analysis_advice.json")
    if field == "extra":
        advice["extra"] = 1
    else:
        advice[field] = "yes" if field == "requires_review" else 2
    with pytest.raises(AnalysisAdviceError, match=match):
        validate_analysis_advice(request, advice)


def test_missing_field_is_rejected():
    request, _ = golden_request()
    advice = load("analysis_advice.json")
    advice.pop("warnings")
    with pytest.raises(AnalysisAdviceError, match="missing analysis advice fields"):
        validate_analysis_advice(request, advice)


def test_advice_cannot_resolve_unknown_not_in_request():
    request, _ = golden_request()
    advice = load("analysis_advice.json")
    advice["resolved_unknowns"] = ["unclassified:not-requested.weight"]
    with pytest.raises(AnalysisAdviceError, match="not present"):
        validate_analysis_advice(request, advice)


def test_duplicate_mapping_and_bad_advisor_are_rejected():
    request, _ = golden_request()
    advice = load("analysis_advice.json")
    duplicate = copy.deepcopy(advice)
    duplicate["module_mappings"].append(copy.deepcopy(duplicate["module_mappings"][0]))
    with pytest.raises(AnalysisAdviceError, match="duplicate module mapping"):
        validate_analysis_advice(request, duplicate)

    bad_advisor = copy.deepcopy(advice)
    bad_advisor["advisor"]["config_sha256"] = "not-a-hash"
    with pytest.raises(AnalysisAdviceError, match="config_sha256 is invalid"):
        validate_analysis_advice(request, bad_advisor)


def test_requires_review_and_new_unknowns_keep_needs_review():
    request, data = golden_request()
    advice = load("analysis_advice.json")
    advice["requires_review"] = True
    result, summary = apply_analysis_advice(inspection_from(data["inspection"]), request, advice)
    assert result.status == "needs_review"
    assert summary["status"] == "needs_review"

    advice = load("analysis_advice.json")
    advice["unknowns"] = ["custom_kernel_unverified"]
    result, _ = apply_analysis_advice(inspection_from(data["inspection"]), request, advice)
    assert result.status == "needs_review"
    assert result.unknowns == ("custom_kernel_unverified",)


def test_partial_resolution_keeps_remaining_unknowns():
    data = copy.deepcopy(load("analysis_advice_request.json"))
    data["inspection"]["unknowns"] = ["unclassified:a.weight", "unclassified:b.weight"]
    request = AnalysisAdviceRequest.create(
        data["inspection"],
        constraints=constraints(),
        purpose=data["purpose"],
        evidence_paths=tuple(data["evidence_paths"]),
    )
    advice = load("analysis_advice.json")
    advice["request_sha256"] = request.request_sha256
    advice["resolved_unknowns"] = ["unclassified:a.weight"]
    result, _ = apply_analysis_advice(inspection_from(data["inspection"]), request, advice)
    assert result.status == "needs_review"
    assert result.unknowns == ("unclassified:b.weight",)


def test_empty_mapping_values_are_rejected():
    request, _ = golden_request()
    advice = load("analysis_advice.json")
    advice["module_mappings"][0]["rationale"] = " "
    with pytest.raises(AnalysisAdviceError, match="nonempty strings"):
        validate_analysis_advice(request, advice)
