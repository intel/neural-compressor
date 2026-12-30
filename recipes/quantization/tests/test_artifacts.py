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
from inc_auto_quant import ArtifactStore
from inc_auto_quant.artifacts import ArtifactIntegrityError
from inc_auto_quant.contracts import config_sha256


def make_store(tmp_path):
    return ArtifactStore(tmp_path / "store")


def test_put_json_writes_canonical_payload_and_manifest(tmp_path):
    store = make_store(tmp_path)
    record = store.put_json("plans/plan.json", {"b": [2, 1], "a": 1}, inputs={"model": "org/model"})
    assert record["path"] == "plans/plan.json"
    assert record["sha256"] == config_sha256({"b": [2, 1], "a": 1})
    assert record["inputs"] == {"model": "org/model"}
    assert (tmp_path / "store" / "plans" / "plan.json").read_bytes() == b'{"a":1,"b":[2,1]}\n'
    manifest = json.loads((tmp_path / "store" / "artifact_manifest.json").read_text())
    assert manifest["schema_version"] == 1
    assert manifest["contract_version"] == "1.0.0"
    assert [row["path"] for row in manifest["artifacts"]] == ["plans/plan.json"]
    assert store.verify_all() == []


def test_manifest_does_not_list_itself_and_is_sorted(tmp_path):
    store = make_store(tmp_path)
    store.put_json("z.json", {"z": 1})
    store.put_json("a.json", {"a": 1})
    manifest = json.loads((tmp_path / "store" / "artifact_manifest.json").read_text())
    assert [row["path"] for row in manifest["artifacts"]] == ["a.json", "z.json"]
    assert store.record("artifact_manifest.json") is None


def test_read_json_detects_tampering(tmp_path):
    store = make_store(tmp_path)
    store.put_json("result.json", {"score": 0.5})
    payload, digest = store.read_json("result.json")
    assert payload == {"score": 0.5}
    assert digest == config_sha256({"score": 0.5})
    (tmp_path / "store" / "result.json").write_text('{"score":0.9}\n')
    with pytest.raises(ArtifactIntegrityError, match="hash mismatch"):
        store.read_json("result.json")
    assert store.verify_all() == [{"path": "result.json", "reason": "hash or byte count mismatch"}]


def test_resume_requires_identical_inputs(tmp_path):
    store = make_store(tmp_path)
    inputs = {"model": "org/model", "revision": "abc", "options": [1, 2]}
    store.put_json("run/result.json", {"state": "done"}, inputs=inputs)
    assert store.is_resumable("run/result.json", expected_inputs=dict(inputs))
    assert not store.is_resumable("run/result.json", expected_inputs={**inputs, "revision": "def"})
    assert not store.is_resumable("missing.json", expected_inputs=inputs)


def test_unsafe_paths_are_rejected(tmp_path):
    store = make_store(tmp_path)
    for path in ("../escape.json", "/absolute.json", "artifact_manifest.json"):
        with pytest.raises(ArtifactIntegrityError, match="unsafe artifact path"):
            store.put_json(path, {"value": 1})
    assert not (tmp_path / "escape.json").exists()


def test_atomic_write_failure_leaves_no_partial_file(tmp_path, monkeypatch):
    store = make_store(tmp_path)

    def fail_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr("inc_auto_quant.artifacts.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        store.put_json("plans/plan.json", {"a": 1})
    assert not (tmp_path / "store" / "plans" / "plan.json").exists()
    assert store.record("plans/plan.json") is None
    assert list((tmp_path / "store" / "plans").glob("*.tmp")) == []


def test_manifest_failure_rolls_back_in_memory_record(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    store.put_json("plan.json", {"version": 1})

    def fail_manifest():
        raise OSError("manifest failed")

    monkeypatch.setattr(store, "_write_manifest", fail_manifest)
    with pytest.raises(OSError, match="manifest failed"):
        store.put_json("plan.json", {"version": 2})
    assert store.record("plan.json")["sha256"] == config_sha256({"version": 1})
    assert store.read_json("plan.json")[0] == {"version": 1}


def test_missing_and_corrupt_artifacts_are_reported(tmp_path):
    store = make_store(tmp_path)
    store.put_json("a.json", {"a": 1})
    store.put_json("b.json", {"b": 1})
    (tmp_path / "store" / "a.json").unlink()
    (tmp_path / "store" / "b.json").write_text("{}\n")
    issues = store.verify_all()
    assert {issue["path"] for issue in issues} == {"a.json", "b.json"}


def test_invalid_manifest_is_rejected(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    (root / "artifact_manifest.json").write_text("{not json")
    with pytest.raises(ArtifactIntegrityError, match="invalid artifact manifest"):
        ArtifactStore(root)


def test_input_key_is_canonical(tmp_path):
    store = make_store(tmp_path)
    assert store.input_key({"b": 1, "a": 2}) == store.input_key({"a": 2, "b": 1})
