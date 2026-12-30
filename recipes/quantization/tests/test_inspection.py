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
import re
import struct
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from inc_auto_quant import audit_autoround_export, inspect_autoround_model
from inc_auto_quant.inspection import (
    AnalysisContribution,
    InspectionError,
    ModuleFamily,
    classify_tensor,
    read_safetensors_header,
    source_identity,
)


def make_safetensors(entries):
    """entries: iterable of (name, dtype, shape, payload bytes)."""
    header = {}
    payload = b""
    for name, dtype, shape, data in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(payload), len(payload) + len(data)]}
        payload += data
    raw = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(raw)) + raw + payload


def make_model(root, tensors, config=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config or {"architectures": ["LlamaForCausalLM"]}))
    (root / "model.safetensors").write_bytes(make_safetensors(tensors))


def tensor(name, shape=(4, 4), dtype="BF16", value=0):
    size = 2 if dtype == "BF16" else 4
    count = 1
    for dim in shape:
        count *= dim
    return (name, dtype, shape, bytes([value]) * (count * size))


def families(inspection):
    return {family.name for family in inspection.module_families}


def test_local_inspection_classifies_known_families(tmp_path):
    model = tmp_path / "model"
    make_model(
        model,
        [
            tensor("model.embed_tokens.weight", (8, 8)),
            tensor("model.layers.0.self_attn.q_proj.weight", (8, 8)),
            tensor("model.layers.0.self_attn.o_proj.weight", (8, 8)),
            tensor("model.layers.0.mlp.gate_proj.weight", (16, 8)),
            tensor("model.layers.0.mlp.down_proj.weight", (8, 16)),
            tensor("model.layers.0.mlp.gate.weight", (8, 8)),
            tensor("model.layers.0.mlp.experts.0.gate_proj.weight", (16, 8)),
            tensor("model.layers.0.self_attn.q_norm.weight", (8,)),
            tensor("model.norm.weight", (8,)),
            tensor("lm_head.weight", (8, 8)),
            tensor("model.layers.0.per_layer_embed.weight", (8, 8)),
            tensor("model.visual.patch_embed.weight", (4, 4)),
            tensor("model.layers.0.mtp.eh_proj.weight", (8, 8)),
        ],
    )
    inspection = inspect_autoround_model(str(model))
    assert inspection.revision == "local"
    assert inspection.status == "resolved"
    assert inspection.unknowns == ()
    assert families(inspection) == {
        "routed_experts",
        "dense_mlp",
        "attention",
        "router",
        "embedding",
        "lm_head",
        "vision",
        "mtp",
        "ple",
        "norms",
    }
    attention = next(family for family in inspection.module_families if family.name == "attention")
    assert attention.tensor_count == 3
    assert attention.parameter_count == 64 + 64 + 8


def test_unknown_tensor_requires_review(tmp_path):
    model = tmp_path / "model"
    make_model(model, [tensor("model.layers.0.custom_block.weight", (2, 2))])
    inspection = inspect_autoround_model(str(model))
    assert inspection.status == "needs_review"
    assert inspection.unknowns == ("unclassified:model.layers.N.custom_block.weight",)


def test_provider_can_add_custom_family_and_capability(tmp_path):
    model = tmp_path / "model"
    make_model(model, [tensor("model.layers.0.self_attn.q_proj.weight", (4, 4))])

    class Provider:
        def analyze(self, context):
            assert context.source_fingerprint
            return AnalysisContribution(
                module_families=(ModuleFamily("custom_family", 1, 4, ("BF16",), ((2, 2),)),),
                capabilities={"custom.kernel": "supported"},
            )

    inspection = inspect_autoround_model(str(model), providers=[Provider()])
    assert inspection.status == "resolved"
    assert "custom_family" in families(inspection)
    assert inspection.capabilities["custom.kernel"] == "supported"


def test_nested_text_config_detects_moe(tmp_path):
    model = tmp_path / "model"
    make_model(
        model,
        [tensor("model.layers.0.self_attn.q_proj.weight", (4, 4))],
        config={"architectures": ["Qwen3MoeForCausalLM"], "text_config": {"num_experts": 8}},
    )
    inspection = inspect_autoround_model(str(model))
    assert inspection.capabilities["structure.moe"] == "supported"


def test_fingerprint_changes_with_config_or_header(tmp_path):
    model = tmp_path / "model"
    make_model(model, [tensor("model.layers.0.self_attn.q_proj.weight", (4, 4))])
    first = inspect_autoround_model(str(model)).source_fingerprint
    assert inspect_autoround_model(str(model)).source_fingerprint == first
    (model / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "hidden_size": 32}))
    second = inspect_autoround_model(str(model)).source_fingerprint
    assert second != first
    (model / "model.safetensors").write_bytes(
        make_safetensors([tensor("model.layers.0.self_attn.q_proj.weight", (8, 8))])
    )
    assert inspect_autoround_model(str(model)).source_fingerprint != second


def test_header_reading_can_be_disabled(tmp_path):
    model = tmp_path / "model"
    make_model(model, [tensor("model.layers.0.self_attn.q_proj.weight", (4, 4))])
    inspection = inspect_autoround_model(str(model), read_headers=False)
    assert inspection.status == "needs_review"
    assert "tensor_metadata_unavailable" in inspection.unknowns
    assert inspection.module_families == ()


def test_safetensors_header_rejects_duplicate_and_invalid(tmp_path):
    path = tmp_path / "bad.safetensors"
    raw = b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}'
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    with pytest.raises(InspectionError, match="duplicate JSON key"):
        read_safetensors_header(path)
    path.write_bytes(b"short")
    with pytest.raises(InspectionError, match="truncated"):
        read_safetensors_header(path)


def test_classify_tensor_paths():
    assert classify_tensor("model.layers.0.mlp.experts.0.up_proj.weight") == "routed_experts"
    assert classify_tensor("model.layers.0.mlp.gate.weight") == "router"
    assert classify_tensor("model.layers.0.example.weight") == "other"
    assert classify_tensor("model.layers.0.ple.weight") == "ple"
    assert classify_tensor("model.visual.patch_embed.weight") == "vision"
    assert classify_tensor("model.layers.0.self_attn.q_proj.weight") == "attention"
    assert classify_tensor("model.layers.1.engram.embed.weight") == "engram"
    assert classify_tensor("model.layers.1.engram.wkv.weight") == "engram"
    assert classify_tensor("model.layers.2.attn.compressor.wgate.weight") == "compressor"
    assert classify_tensor("model.dfly_layers.0.mlp.gate_proj.weight") == "mtp"
    assert classify_tensor("model.dfly_layers.hidden_correction.gate_proj.weight") == "mtp"
    assert classify_tensor("model.vit.blocks.0.attn.qkv.weight") == "vision"
    assert classify_tensor("model.layers.45.mlp.experts.0.up_proj.weight", mtp_layer_ids=(45,)) == "mtp"


def test_inspection_detects_engram_compressor_and_layer_number_mtp(tmp_path):
    model = tmp_path / "glm_like"
    make_model(
        model,
        [
            tensor("model.layers.0.self_attn.q_proj.weight", (8, 8)),
            tensor("model.layers.0.mlp.experts.0.up_proj.weight", (8, 8)),
            tensor("model.layers.0.attn.compressor.wgate.weight", (8, 8)),
            tensor("model.layers.0.engram.embed.weight", (8, 8)),
            tensor("model.layers.1.mlp.experts.0.up_proj.weight", (8, 8)),
            tensor("model.layers.1.eh_proj.weight", (8, 8)),
        ],
        config={
            "architectures": ["GlmMoeDsaForCausalLM"],
            "num_hidden_layers": 1,
            "num_nextn_predict_layers": 1,
        },
    )
    inspection = inspect_autoround_model(str(model))
    assert inspection.status == "resolved"
    by_name = {family.name: family for family in inspection.module_families}
    assert {"engram", "compressor", "mtp", "attention", "routed_experts"} <= set(by_name)
    # layer 1 is the MTP/nextn tail: both its expert and eh_proj tensors belong to "mtp"
    assert by_name["mtp"].tensor_count == 2
    assert by_name["routed_experts"].tensor_count == 1


def test_checkpoint_audit_passes_and_hashes_payload(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    entries = [
        ("a.weight", "U8", (4,), b"\x01" * 4),
        ("b.weight", "U8", (2,), b"\x02" * 2),
    ]
    data = make_safetensors(entries)
    (root / "model.safetensors").write_bytes(data)
    (root / "config.json").write_text("{}")
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 6.0},
                "weight_map": {"a.weight": "model.safetensors", "b.weight": "model.safetensors"},
            }
        )
    )
    report = audit_autoround_export(root)
    assert report.status == "passed"
    assert report.payload_bytes == 6
    assert report.disk_bytes == len(data)
    assert report.shards == 1
    assert report.tensor_count == 2
    assert report.issues == ()


def test_checkpoint_audit_reports_missing_config_but_keeps_stats(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    (root / "model.safetensors").write_bytes(make_safetensors([("a", "U8", (2,), b"\x00\x00")]))
    report = audit_autoround_export(root)
    assert report.status == "failed"
    assert [issue["kind"] for issue in report.issues] == ["missing_config"]
    assert report.payload_bytes == 2


def test_checkpoint_audit_rejects_missing_and_unreferenced_shards(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(make_safetensors([("a", "U8", (2,), b"\x00\x00")]))
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    kinds = {issue["kind"] for issue in audit_autoround_export(root).issues}
    assert {"index_missing_shard", "unreferenced_shard"} <= kinds


def test_checkpoint_audit_rejects_key_mismatch(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(make_safetensors([("a", "U8", (2,), b"\x00\x00")]))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"other": "model.safetensors"}}))
    report = audit_autoround_export(root)
    assert report.status == "failed"
    assert any("tensor keys do not match" in issue["detail"] for issue in report.issues)


def test_checkpoint_audit_rejects_non_contiguous_offsets(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    (root / "config.json").write_text("{}")
    header = {
        "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
        "b": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]},
    }
    raw = json.dumps(header, separators=(",", ":")).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 12)
    report = audit_autoround_export(root)
    assert report.status == "failed"
    assert any("holes" in issue["detail"] for issue in report.issues)


def test_checkpoint_audit_rejects_total_size_mismatch(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(make_safetensors([("a", "U8", (2,), b"\x00\x00")]))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 99}, "weight_map": {"a": "model.safetensors"}})
    )
    report = audit_autoround_export(root)
    assert report.status == "failed"
    assert report.issues[0]["kind"] == "index_total_size_mismatch"


def test_checkpoint_audit_handles_non_safetensors_and_missing(tmp_path):
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    (gguf / "config.json").write_text("{}")
    (gguf / "model.gguf").write_bytes(b"GGUF")
    assert audit_autoround_export(gguf).status == "not_applicable"
    assert audit_autoround_export(tmp_path / "missing").status == "failed"


def test_source_identity_local_is_resumable(tmp_path):
    model = tmp_path / "model"
    make_model(model, [tensor("model.layers.0.self_attn.q_proj.weight", (4, 4))])
    identity = source_identity(str(model))
    assert identity["kind"] == "local"
    assert identity["resumable"] is True
    assert identity["payload_hashed"] is False
    assert len(identity["fingerprint"]) == 64


class _QuietHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass


def _send(handler, status, body=b"", content_type="application/json", extra=None):
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    for key, value in (extra or {}).items():
        handler.send_header(key, value)
    handler.end_headers()
    handler.wfile.write(body)


@contextmanager
def range_server(file_bytes, index_payload=None):
    header_end = 8 + struct.unpack("<Q", file_bytes[:8])[0]
    requests = []

    class Handler(_QuietHandler):
        def do_GET(self):
            if self.path.endswith("/config.json"):
                _send(self, 200, b'{"architectures":["LlamaForCausalLM"]}')
                return
            if self.path.endswith("/model.safetensors.index.json"):
                if index_payload is None:
                    _send(self, 404)
                else:
                    _send(self, 200, json.dumps(index_payload).encode())
                return
            if self.path.endswith("/model.safetensors"):
                value = self.headers.get("Range")
                requests.append(value)
                if value is None:
                    _send(self, 200, file_bytes, "application/octet-stream")
                    return
                match = re.fullmatch(r"bytes=(\d+)-(\d+)", value)
                assert match
                start, end = int(match.group(1)), int(match.group(2))
                assert end < len(file_bytes)
                _send(
                    self,
                    206,
                    file_bytes[start : end + 1],
                    "application/octet-stream",
                    {"Content-Range": f"bytes {start}-{end}/{len(file_bytes)}"},
                )
                return
            _send(self, 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests, header_end
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_remote_inspection_uses_only_header_ranges(tmp_path, monkeypatch):
    file_bytes = make_safetensors([tensor("model.layers.0.self_attn.q_proj.weight", (4, 4))])
    with range_server(file_bytes) as (base, requests, header_end):
        monkeypatch.setattr(
            "inc_auto_quant.inspection._hf_url",
            lambda model, revision, filename: f"{base}/{filename}",
        )
        inspection = inspect_autoround_model("org/tiny", revision="main", max_remote_headers=1)
        assert inspection.status == "resolved"
        assert "attention" in families(inspection)
        assert requests == ["bytes=0-7", f"bytes=8-{header_end - 1}"]
        identity = source_identity("org/tiny", revision="main")
        assert identity["kind"] == "hub"
        assert identity["resumable"] is False
        identity = source_identity("org/tiny", revision="a" * 40)
        assert identity["resumable"] is True
        assert all(value is not None for value in requests)


def test_remote_inspection_refuses_unbounded_download(monkeypatch):
    file_bytes = make_safetensors([tensor("model.layers.0.self_attn.q_proj.weight", (4, 4))])

    class Handler(_QuietHandler):
        def do_GET(self):
            if self.path.endswith("/config.json"):
                _send(self, 200, b'{"architectures":["LlamaForCausalLM"]}')
            elif self.path.endswith("/model.safetensors.index.json"):
                _send(self, 404)
            elif self.path.endswith("/model.safetensors"):
                _send(self, 200, file_bytes, "application/octet-stream")
            else:
                _send(self, 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(
            "inc_auto_quant.inspection._hf_url",
            lambda model, revision, filename: f"{base}/{filename}",
        )
        with pytest.raises(InspectionError, match="did not honor HTTP Range"):
            inspect_autoround_model("org/tiny")
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_remote_missing_single_file_requires_review(monkeypatch):
    class Handler(_QuietHandler):
        def do_GET(self):
            if self.path.endswith("/config.json"):
                _send(self, 200, b'{"architectures":["LlamaForCausalLM"]}')
            else:
                _send(self, 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(
            "inc_auto_quant.inspection._hf_url",
            lambda model, revision, filename: f"{base}/{filename}",
        )
        inspection = inspect_autoround_model("org/tiny")
        assert inspection.status == "needs_review"
        assert "tensor_metadata_unavailable" in inspection.unknowns
        assert "remote_header_coverage_unavailable" in inspection.unknowns
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_alignment_risks_skip_engram_compressor_and_label_mtp_tail():
    from inc_auto_quant.inspection import TensorInfo, detect_alignment_risks

    tensors = [
        TensorInfo("model.layers.0.self_attn.q_proj.weight", "BF16", (64, 64)),
        TensorInfo("model.layers.0.engram.embed.weight", "BF16", (64, 64)),
        TensorInfo("model.layers.0.attn.compressor.wgate.weight", "BF16", (64, 64)),
        TensorInfo("model.layers.1.mlp.experts.0.up_proj.weight", "BF16", (64, 64)),
    ]
    risks = detect_alignment_risks(tensors, mtp_layer_ids=(1,))
    by_template = {risk["template"]: risk for risk in risks}
    assert set(by_template) == {
        "model.layers.N.self_attn.q_proj.weight",
        "model.layers.N.mlp.experts.N.up_proj.weight",
    }
    assert by_template["model.layers.N.self_attn.q_proj.weight"]["family"] == "attention"
    assert by_template["model.layers.N.mlp.experts.N.up_proj.weight"]["family"] == "mtp"


def test_inspection_reads_mtp_tail_layers_from_nested_text_config(tmp_path):
    model = tmp_path / "nested_mtp"
    make_model(
        model,
        [
            tensor("model.layers.0.mlp.experts.0.up_proj.weight", (8, 8)),
            tensor("model.layers.1.mlp.experts.0.up_proj.weight", (8, 8)),
        ],
        config={
            "architectures": ["GlmMoeDsaForCausalLM"],
            "text_config": {"num_hidden_layers": 1, "num_nextn_predict_layers": 1},
        },
    )
    inspection = inspect_autoround_model(str(model))
    assert inspection.status == "resolved"
    by_name = {family.name: family for family in inspection.module_families}
    assert by_name["routed_experts"].tensor_count == 1
    assert by_name["mtp"].tensor_count == 1


def test_inspect_default_remote_header_budget(monkeypatch):
    from inc_auto_quant.inspection import TensorInfo

    captured = {}

    def fake_load_remote(model, revision, token, read_headers, max_headers):
        captured["max_headers"] = max_headers
        return (
            {"architectures": ["LlamaForCausalLM"]},
            [TensorInfo("model.layers.0.self_attn.q_proj.weight", "BF16", (4, 4))],
            {"files": [], "header_coverage": "complete"},
        )

    monkeypatch.setattr("inc_auto_quant.inspection._load_remote", fake_load_remote)
    inspection = inspect_autoround_model("org/tiny")
    assert captured["max_headers"] == 512
    assert inspection.status == "resolved"
