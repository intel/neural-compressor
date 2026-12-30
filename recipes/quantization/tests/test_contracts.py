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
from inc_auto_quant.contracts import (
    artifact_record,
    candidate_id,
    canonical_json_bytes,
    config_sha256,
    execution_id,
    plan_id,
    sha256_bytes,
)

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def test_canonical_json_is_stable_and_compact():
    assert canonical_json_bytes({"b": [2, 1], "a": 1}) == b'{"a":1,"b":[2,1]}\n'
    assert sha256_bytes(b'{"a":1}\n') == config_sha256({"a": 1})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_are_rejected(value):
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json_bytes({"value": value})


def test_candidate_and_plan_identities_match_golden():
    candidate = load("golden/candidate.json")
    assert candidate_id(candidate["name"], candidate["config"]) == ("experts-mxfp4-attn-mxfp8--fc726bfee548")
    plan = load("golden/plan.json")
    assert plan_id(plan) == "ff916445c61b30c174b887f200e7d507b75e2d1bd07bda4a5e4f8fd1bbab8d0a"


def test_execution_identity_matches_golden():
    environment = {
        "vllm_channel": "nightly",
        "vllm_commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "image_digest": "sha256:1111111111111111111111111111111111111111111111111111111111111111",
    }
    hardware = {
        "gpu_model": "B300",
        "gpu_count": 1,
        "tensor_parallel_size": 1,
    }
    software = {
        "auto_round_version": "0.18.0",
        "inc_adapter_version": "1.0.0",
    }
    assert (
        execution_id(environment, hardware, software)
        == "c23c3b3bb547a06a813e3faffc263af77c078f55ef252faac0b87e74b3d87e9b"
    )


def test_artifact_record_hashes_canonical_payload():
    record = artifact_record(
        "golden/example.json",
        {"b": 2, "a": 1},
        producer={"name": "contract-test", "version": "1"},
        inputs={"schema_version": 1},
    )
    assert record["sha256"] == config_sha256({"b": 2, "a": 1})
    assert record["bytes"] == len(canonical_json_bytes({"b": 2, "a": 1}))
    assert record["producer"] == {"name": "contract-test", "version": "1"}


def test_golden_files_do_not_embed_self_hashes():
    forbidden = {"plan_sha256", "report_sha256", "result_sha256", "owner_plan_sha256", "owner_report_sha256"}
    for path in (ROOT / "golden").glob("*.json"):
        payload = load(path.relative_to(ROOT))
        assert forbidden.isdisjoint(payload)


def test_manifest_lists_every_contract_artifact_with_valid_hash():
    manifest_path = ROOT / "artifact_manifest.json"
    manifest = load("artifact_manifest.json")
    expected = sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.name not in {"artifact_manifest.json", ".manifest-exclude"}
        and "__pycache__" not in path.parts
        and ".pytest_cache" not in path.parts
    )
    actual_paths = sorted(row["path"] for row in manifest["artifacts"])
    assert actual_paths == [path.relative_to(ROOT).as_posix() for path in expected]
    for row in manifest["artifacts"]:
        path = ROOT / row["path"]
        data = path.read_bytes()
        assert row["sha256"] == sha256_bytes(data)
        assert row["bytes"] == len(data)
        assert row["producer"]["name"] == "inc-quantization-recipes"
        assert row["inputs"]["schema_version"] == 1


def test_capability_matrix_covers_required_backends_and_modes():
    matrix = load("capability_matrix.json")
    assert matrix["schema_version"] == 1
    assert matrix["implementation_status"] == "pr11_release"
    assert set(matrix["agent_backends"]) == {"codex", "copilot_cli", "kimi_code", "openai_http"}
    assert set(matrix["evaluation"]["qda_kl"]["modes"]) == {"off", "observe", "prune"}
    assert set(matrix["environment_profiles"]) == {"local_restricted", "isolated_workspace", "harbor_sandbox"}
    assert matrix["vllm"]["mid_sweep_upgrade_allowed"] is False
