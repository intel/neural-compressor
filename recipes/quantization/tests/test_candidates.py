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

import pytest
from inc_auto_quant import Candidate
from inc_auto_quant.candidates import (
    CalibrationPolicy,
    CandidateBudgetError,
    CandidateBuildReport,
    CandidateConflictError,
    CandidateError,
    SchemePreset,
    build_algorithm_candidates,
    build_scheme_candidates,
    compose_candidates,
)
from inc_auto_quant.capabilities import DeclaredCapabilityProbe
from inc_auto_quant.contracts import config_sha256
from inc_auto_quant.inspection import ModelInspection, ModuleFamily

FAMILIES = (
    "routed_experts",
    "shared_expert",
    "dense_mlp",
    "attention",
    "router",
    "embedding",
    "lm_head",
    "vision",
    "mtp",
    "ple",
    "hyper_connection",
    "indexer",
)


def analysis(*, status="resolved", families=FAMILIES):
    return ModelInspection(
        revision="local",
        source_fingerprint="1" * 64,
        status=status,
        unknowns=() if status == "resolved" else ("unclassified:x",),
        module_families=tuple(ModuleFamily(name, 1, 16, ("BF16",), ((4, 4),)) for name in families),
        capabilities={"structure.moe": "supported"},
    )


def probe():
    return DeclaredCapabilityProbe()


def test_builtin_scheme_candidates_are_rich_and_filtered():
    report = CandidateBuildReport()
    candidates = build_scheme_candidates(analysis(), probe=probe(), report=report)
    names = [candidate.name for candidate in candidates]
    assert {"conservative", "aggressive", "mixed-mxfp4-experts", "mixed-mxfp8-attention"} <= set(names)
    assert "autoscheme-4bit" in names
    assert report.skipped == []


def test_mixed_scheme_uses_experts_override_and_sensitive_ignore_layers():
    candidate = next(
        candidate
        for candidate in build_scheme_candidates(analysis(), probe=probe())
        if candidate.name == "mixed-mxfp4-experts"
    )
    assert candidate.config["scheme"] == "MXFP8"
    assert candidate.config["layer_config"] == {"mlp.experts": {"bits": 4, "data_type": "mx_fp"}}
    assert "lm_head" in candidate.config["ignore_layers"]
    assert "embed_tokens" in candidate.config["ignore_layers"]
    assert "mlp.gate$" in candidate.config["ignore_layers"]
    assert "self_attn" not in candidate.config["ignore_layers"]


def test_conservative_protects_attention_and_shared_experts():
    candidate = next(
        candidate
        for candidate in build_scheme_candidates(analysis(), probe=probe())
        if candidate.name == "conservative"
    )
    assert candidate.config["scheme"] == "W8A16"
    assert "self_attn" in candidate.config["ignore_layers"]
    assert "linear_attn" in candidate.config["ignore_layers"]
    assert "shared_expert" in candidate.config["ignore_layers"]


def test_missing_families_are_not_emitted():
    candidate = next(
        candidate
        for candidate in build_scheme_candidates(analysis(families=("attention", "lm_head")), probe=probe())
        if candidate.name == "mixed-mxfp4-experts"
    )
    assert "layer_config" not in candidate.config
    assert "embed_tokens" not in candidate.config["ignore_layers"]


def test_unresolved_analysis_cannot_generate_candidates():
    with pytest.raises(CandidateError, match="resolved"):
        build_scheme_candidates(analysis(status="needs_review"), probe=probe())


def test_unknown_family_names_are_rejected():
    with pytest.raises(CandidateError, match="unknown layer families"):
        build_scheme_candidates(
            analysis(),
            policies=[SchemePreset("bad", "W4A16", layer_schemes={"not_a_family": {"bits": 4}})],
            probe=probe(),
        )
    with pytest.raises(CandidateError, match="unknown protected families"):
        build_scheme_candidates(
            analysis(),
            policies=[SchemePreset("bad", "W4A16", protect_families=("not_a_family",))],
            probe=probe(),
        )


def test_algorithm_candidates_use_native_pipelines_and_calibration():
    candidates = {candidate.name: candidate for candidate in build_algorithm_candidates(probe=probe())}
    assert candidates["rtn"].config == {"recipe": "rtn", "nsamples": 1}
    assert candidates["hmt-awq-rtn"].config["alg_configs"] == ["hadamard", "awq", "rtn"]
    assert candidates["auto-round-v2"].config["alg_configs"] == ["auto_round_v2"]
    assert candidates["auto-round-v2"].config["iters"] == 200


def test_algorithm_calibration_can_be_overridden():
    candidate = next(
        candidate
        for candidate in build_algorithm_candidates(
            recipes=["auto-round"],
            calibration=CalibrationPolicy(nsamples=16, seqlen=512),
            probe=probe(),
        )
        if candidate.name == "auto-round"
    )
    assert candidate.config["recipe"] == "auto-round"
    assert candidate.config["nsamples"] == 16
    assert candidate.config["seqlen"] == 512


def test_unsupported_policies_are_reported_not_silently_dropped():
    report = CandidateBuildReport()
    limited = DeclaredCapabilityProbe(schemes=("W4A16",), algorithms=("rtn",), quantizers=("rtn",))
    scheme_candidates = build_scheme_candidates(analysis(), policies=["w4a16", "mxfp4"], probe=limited, report=report)
    assert [candidate.name for candidate in scheme_candidates] == ["w4a16"]
    algorithm_candidates = build_algorithm_candidates(recipes=["rtn", "hmt-awq-rtn"], probe=limited, report=report)
    assert [candidate.name for candidate in algorithm_candidates] == ["rtn"]
    assert {entry["name"] for entry in report.skipped} == {"mxfp4", "hmt-awq-rtn"}


def test_composition_rebuilds_from_runtime_and_clears_stale_fields():
    scheme = Candidate("w4a16", {"scheme": "W4A16", "ignore_layers": "lm_head"})
    algorithm = Candidate("rtn", {"recipe": "rtn", "nsamples": 1})
    runtime = {
        "device_map": "auto",
        "model_free": False,
        "export_format": "auto_round",
        "scheme": "W8A16",
        "layer_config": {"old": {"bits": 8}},
        "ignore_layers": "old",
        "recipe": "awq",
        "alg_configs": ["awq", "rtn"],
        "disable_opt_rtn": True,
    }
    with pytest.raises(CandidateConflictError, match="policy-owned"):
        compose_candidates([scheme], [algorithm], runtime_config=runtime, probe=probe())
    clean_runtime = {key: runtime[key] for key in ("device_map", "model_free", "export_format")}
    candidates = compose_candidates([scheme], [algorithm], runtime_config=clean_runtime, probe=probe())
    assert len(candidates) == 1
    assert candidates[0].config == {
        "device_map": "auto",
        "model_free": False,
        "export_format": "auto_round",
        "scheme": "W4A16",
        "ignore_layers": "lm_head",
        "recipe": "rtn",
        "nsamples": 1,
    }


def test_composition_product_and_zip():
    schemes = [
        Candidate("a", {"scheme": "W4A16"}),
        Candidate("b", {"scheme": "W8A16"}),
    ]
    algorithms = [Candidate("rtn", {"recipe": "rtn"})]
    assert len(compose_candidates(schemes, algorithms, runtime_config={}, probe=probe())) == 2
    assert len(compose_candidates(schemes, algorithms, runtime_config={}, mode="zip", probe=probe())) == 1


def test_composition_deduplicates_configs_and_rejects_name_conflicts():
    schemes = [
        Candidate("a", {"scheme": "W4A16"}),
        Candidate("b", {"scheme": "W4A16"}),
    ]
    algorithms = [Candidate("rtn", {"recipe": "rtn"})]
    report = CandidateBuildReport()
    candidates = compose_candidates(
        schemes, algorithms, runtime_config={"device_map": "auto"}, probe=probe(), report=report
    )
    assert [candidate.name for candidate in candidates] == ["a--rtn"]
    assert report.skipped[0]["reason"].startswith("duplicate config")

    with pytest.raises(CandidateConflictError, match="maps to different configs"):
        compose_candidates(
            [
                Candidate("same", {"scheme": "W4A16"}),
                Candidate("same", {"scheme": "W8A16"}),
            ],
            [Candidate("one", {"recipe": "rtn"})],
            runtime_config={},
            probe=probe(),
        )


def test_composition_budget_and_eval_args_conflict():
    schemes = [Candidate(f"s{i}", {"scheme": "W4A16"}) for i in range(3)]
    algorithms = [Candidate("rtn", {"recipe": "rtn"})]
    with pytest.raises(CandidateBudgetError, match="limit"):
        compose_candidates(schemes, algorithms, runtime_config={}, max_candidates=2, probe=probe())
    left = Candidate("s", {"scheme": "W4A16"}, eval_args={"batch_size": 1})
    right = Candidate("a", {"recipe": "rtn"}, eval_args={"batch_size": 2})
    with pytest.raises(CandidateConflictError, match="eval_args"):
        compose_candidates([left], [right], runtime_config={}, probe=probe())


def test_model_free_composition_filters_non_rtn_pipelines():
    schemes = [Candidate("w4a16", {"scheme": "W4A16"})]
    algorithms = [
        Candidate("rtn", {"recipe": "rtn", "nsamples": 1}),
        Candidate("awq", {"alg_configs": ["awq", "rtn"]}),
    ]
    report = CandidateBuildReport()
    candidates = compose_candidates(
        schemes,
        algorithms,
        runtime_config={"model_free": True, "export_format": "auto_round"},
        probe=probe(),
        report=report,
    )
    assert [candidate.name for candidate in candidates] == ["w4a16--rtn"]
    assert report.skipped[0]["name"] == "w4a16--awq"


def test_candidate_identity_is_config_bound():
    first = Candidate("same", {"scheme": "W4A16"})
    second = Candidate("same", {"scheme": "W8A16"})
    assert first.requested_config_sha256 == config_sha256({"scheme": "W4A16"})
    assert first.candidate_id != second.candidate_id
    assert first.candidate_id.startswith("same--")
    with pytest.raises(CandidateError, match="requested_config_sha256"):
        Candidate("same", {"scheme": "W4A16"}, requested_config_sha256="0" * 64)


def test_builtin_candidates_protect_engram_and_compressor_families():
    candidate = next(
        candidate
        for candidate in build_scheme_candidates(
            analysis(families=FAMILIES + ("engram", "compressor")), probe=probe()
        )
        if candidate.name == "conservative"
    )
    assert "engram" in candidate.config["ignore_layers"]
    assert "compressor" in candidate.config["ignore_layers"]
