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

import io
import json
import os
import struct
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
from inc_auto_quant import (
    AdvisorProfile,
    Candidate,
    EvaluationResult,
    EXIT_OK,
    EXIT_PENDING_APPROVAL,
    inspect_autoround_model,
    PreflightReport,
    QdaPolicy,
    QdaReferenceConfig,
    AutoQuantConfig,
    AutoQuantWorkflow,
    RepairBudget,
    WorkflowPermissions,
)
from inc_auto_quant.advice import (
    AnalysisAdviceError,
    AnalysisAdviceRequest,
    apply_analysis_advice,
    QuantizationConstraints,
    validate_analysis_advice,
)
from inc_auto_quant.advisor import (
    AdvisorError,
    AgentConfig,
    AgentAnalysisAdvisor,
    CliEndpointProfile,
    CodexCliAgent,
    CopilotCliAgent,
    OpenAIHttpAgent,
    extract_json_object,
    AgentEvaluationAdvisor,
    AgentRepairAdvisor,
    StructuredAdvisor,
)
from inc_auto_quant.backends.autoround import QuantizationResult
from inc_auto_quant.candidates import build_scheme_candidates
from inc_auto_quant.capabilities import DeclaredCapabilityProbe
from inc_auto_quant.contracts import config_sha256, sha256_bytes
from inc_auto_quant.engine import HardwareInfo, PreflightCheck, SoftwareInfo
from inc_auto_quant.inspection import inspect_model_details
from inc_auto_quant.qda import QdaReference, QdaResult
from inc_auto_quant.repair import (
    classify_failure,
    InvalidationScope,
    RepairAction,
    RepairAdviceRequest,
    RepairError,
    RepairPlan,
    validate_repair_plan,
    ValidationPlan,
)
from inc_auto_quant.cli import main as cli_main
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

ROOT = Path(__file__).resolve().parents[1]


def schema_registry():
    resources = []
    for path in (ROOT / "schema").glob("*.schema.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        resources.append((path.name, Resource.from_contents(payload, default_specification=DRAFT202012)))
    return Registry().with_resources(resources)


def validate_schema(name, payload):
    schema = json.loads((ROOT / "schema" / f"{name}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema, registry=schema_registry()).validate(payload)


def make_safetensors(entries):
    header = {}
    payload = b""
    for name, dtype, shape, data in entries:
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [len(payload), len(payload) + len(data)],
        }
        payload += data
    raw = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(raw)) + raw + payload


def _u8_tensor(name, shape):
    size = 1
    for dim in shape:
        size *= dim
    return (name, "U8", shape, b"\0" * size)


def write_custom_model(root, *, include_novel_ssm=False, include_misaligned_gate=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
            }
        ),
        encoding="utf-8",
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% if enable_thinking %}<think>{% endif %}{{ messages }}"}),
        encoding="utf-8",
    )
    tensors = [
        _u8_tensor("model.layers.0.self_attn.q_proj.weight", (128, 128)),
        _u8_tensor("model.layers.0.mlp.experts.0.up_proj.weight", (256, 128)),
        _u8_tensor("lm_head.weight", (256, 128)),
    ]
    if include_novel_ssm:
        tensors.append(_u8_tensor("model.layers.0.novel_ssm.mixer_custom.weight", (128, 128)))
    if include_misaligned_gate:
        tensors.append(_u8_tensor("model.layers.0.mlp.shared_expert_gate.weight", (64, 128)))
    data = make_safetensors(tensors)
    (root / "model.safetensors").write_bytes(data)
    total_payload = sum(len(row[3]) for row in tensors)
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": float(total_payload)},
                "weight_map": {row[0]: "model.safetensors" for row in tensors},
            }
        ),
        encoding="utf-8",
    )
    return root


class FakePreflightProbe:
    def run(self, spec, inspection, *, tp_size=1):
        del spec, inspection
        return PreflightReport(
            status="passed",
            checks=(PreflightCheck("gpu", "passed", "synthetic"),),
            hardware=HardwareInfo(gpu_model="B200", gpu_count=1, tensor_parallel_size=tp_size),
            software=SoftwareInfo(auto_round_version="0.18.0", inc_adapter_version="0.1.0"),
        )


class RecordingQuantizeExecutor:
    def __init__(self, payload_size=256):
        self.payload_size = payload_size
        self.calls = []

    def run(self, model, candidate, *, candidate_dir, plan):
        del plan
        self.calls.append((candidate.candidate_id, json.loads(json.dumps(candidate.config))))
        out = Path(candidate_dir) / "quantized"
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({"architectures": ["Qwen3MoeForCausalLM"]}), encoding="utf-8")
        name = "model.layers.0.self_attn.q_proj.weight"
        data = make_safetensors([(name, "U8", (self.payload_size,), b"\0" * self.payload_size)])
        (out / "model.safetensors").write_bytes(data)
        (out / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": float(self.payload_size)}, "weight_map": {name: "model.safetensors"}}
            ),
            encoding="utf-8",
        )
        digest = config_sha256(candidate.config)
        return QuantizationResult(
            model=str(model),
            output_dir=out,
            resolved_model_path=out,
            export_format=str(candidate.config.get("export_format", "auto_round")),
            layer_config=dict(candidate.config.get("layer_config", {})),
            resolved_recipe=candidate.config.get("recipe"),
            auto_round_version="0.18.0",
            reloading=False,
            requested_config_sha256=digest,
            resolved_config_sha256=digest,
        )


def eval_res(score: float) -> EvaluationResult:
    return EvaluationResult(
        score=score,
        metrics={"acc": {"metric": "acc,none", "score": score, "num_samples": 100}},
    )


def test_b5_cli_endpoint_api_key_survives_secret_stripping_and_redacts_artifacts(tmp_path, monkeypatch):
    # B5a: api_key_env="OPENAI_API_KEY" must be resolved BEFORE _SECRET_KEYS strips OPENAI_API_KEY from child env!
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-endpoint-secret-123")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-unrelated-ambient-secret")
    monkeypatch.setenv("HF_TOKEN", "hf_unrelated_secret")

    fake_codex = tmp_path / "fake_codex.py"
    fake_codex.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "if '--version' in sys.argv:\n"
        "    print('codex-cli 0.99.0')\n"
        "    sys.exit(0)\n"
        "args = sys.argv[1:]\n"
        "schema_idx = args.index('--output-schema') + 1\n"
        "assert pathlib.Path(args[schema_idx]).is_file()\n"
        "codex_home = pathlib.Path(os.environ['CODEX_HOME'])\n"
        "cfg_toml = (codex_home / 'config.toml').read_text(encoding='utf-8')\n"
        "assert (codex_home / 'skills' / 'SKILL.md').is_file()\n"
        "payload = {\n"
        "  'provisioned_endpoint_key': 'sk-real-endpoint-secret-123' in cfg_toml,\n"
        "  'stripped_ambient_openai': 'OPENAI_API_KEY' not in os.environ,\n"
        "  'stripped_anthropic': 'ANTHROPIC_API_KEY' not in os.environ,\n"
        "  'stripped_hf': 'HF_TOKEN' not in os.environ,\n"
        "}\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': json.dumps(payload)}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 42, 'output_tokens': 17}}))\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    endpoint = CliEndpointProfile(
        backend="codex",
        base_url="https://internal-llm.example/v1",
        model="gpt-5-codex",
        api_key_env="OPENAI_API_KEY",
    )
    cfg = AgentConfig(
        backend="codex",
        executable=str(fake_codex),
        model="gpt-5-codex",
        env={"EXTRA_SECRET_TOKEN": "top-secret-token", "PLAIN_FLAG": "1"},
    )
    assert cfg.to_dict()["env"]["EXTRA_SECRET_TOKEN"].startswith("<redacted:")
    assert cfg.to_dict()["env"]["PLAIN_FLAG"] == "1"

    adapter = CodexCliAgent(cfg, endpoint=endpoint)
    advisor = StructuredAdvisor(
        adapter,
        agent_config=cfg,
        workspace_root=tmp_path / "jobs",
        skills_dir=ROOT / "skills" / "advisor-analysis",
    )
    parsed, invocation = advisor.invoke(
        role="analysis",
        prompt="Return env check JSON.",
        output_schema={"type": "object", "required": ["provisioned_endpoint_key"]},
        validator=lambda obj, _cfg: obj,
    )
    assert parsed == {
        "provisioned_endpoint_key": True,
        "stripped_ambient_openai": True,
        "stripped_anthropic": True,
        "stripped_hf": True,
    }
    validate_schema("advisor_invocation", invocation.to_dict())
    traj_files = list((tmp_path / "jobs").rglob("trajectory.json"))
    assert len(traj_files) == 1
    traj = json.loads(traj_files[0].read_text(encoding="utf-8"))
    assert traj["schema_version"] == "ATIF/1.0"
    assert traj["final_metrics"]["prompt_tokens"] == 42
    assert traj["final_metrics"]["completion_tokens"] == 17
    for persisted in (tmp_path / "jobs").rglob("*.json"):
        text = persisted.read_text(encoding="utf-8")
        assert "sk-real-endpoint-secret-123" not in text
        assert "top-secret-token" not in text


def test_copilot_cli_adapter_provisions_skills_and_emits_atif_trajectory(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-copilot-endpoint-key")
    fake_copilot = tmp_path / "fake_copilot.py"
    fake_copilot.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "if '--version' in sys.argv:\n"
        "    print('copilot-cli 1.0.0')\n"
        "    sys.exit(0)\n"
        "home = pathlib.Path(os.environ['HOME'])\n"
        "assert (home / '.copilot' / 'skills' / 'SKILL.md').is_file()\n"
        "assert os.environ.get('COPILOT_PROVIDER_API_KEY') == 'sk-copilot-endpoint-key'\n"
        "assert 'OPENAI_API_KEY' not in os.environ\n"
        "print(json.dumps({'type': 'assistant.message', 'data': {'content': json.dumps({'ok': True})}}))\n",
        encoding="utf-8",
    )
    fake_copilot.chmod(0o755)
    cfg = AgentConfig(backend="copilot_cli", executable=str(fake_copilot), model="gpt-5")
    endpoint = CliEndpointProfile(
        backend="copilot_cli",
        base_url="https://internal-copilot.example/v1",
        model="gpt-5",
        api_key_env="OPENAI_API_KEY",
    )
    adapter = CopilotCliAgent(cfg, endpoint=endpoint)
    advisor = StructuredAdvisor(
        adapter,
        agent_config=cfg,
        workspace_root=tmp_path / "jobs",
        skills_dir=ROOT / "skills" / "advisor-repair",
    )
    parsed, invocation = advisor.invoke(
        role="repair",
        prompt="Check copilot adapter",
        output_schema={"type": "object"},
        validator=lambda obj, _cfg: obj,
    )
    assert parsed == {"ok": True}
    validate_schema("advisor_invocation", invocation.to_dict())
    traj_files = list((tmp_path / "jobs").rglob("trajectory.json"))
    assert len(traj_files) == 1
    assert json.loads(traj_files[0].read_text(encoding="utf-8"))["schema_version"] == "ATIF/1.0"


def test_direct_openai_advisor_json_schema_fallback_and_secret_redaction(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_API_KEY", "sk-super-secret-http-key")
    calls = []

    def fake_transport(url, headers, payload, timeout_s):
        calls.append((url, dict(headers), dict(payload), timeout_s))
        if len(calls) == 1:
            assert payload["response_format"]["type"] == "json_schema"
            raise urllib.error.HTTPError(
                url,
                400,
                "Bad Request",
                hdrs=None,
                fp=io.BytesIO(b'{"error":"json_schema unsupported"}'),
            )
        assert payload["response_format"] == {"type": "json_object"}
        return {
            "id": "chatcmpl-1",
            "model": "gpt-5-mini",
            "choices": [{"message": {"role": "assistant", "content": json.dumps({"answer": "ok"})}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        }

    cfg = AgentConfig(backend="openai_http", executable="https://llm-gateway.example/v1", model="gpt-5-mini")
    ep = CliEndpointProfile(
        backend="openai_http",
        base_url="https://llm-gateway.example/v1",
        model="gpt-5-mini",
        api_key_env="TEST_LLM_API_KEY",
        wire_api="completions",
    )
    http_agent = OpenAIHttpAgent(cfg, endpoint=ep, transport=fake_transport)
    structured = StructuredAdvisor(http_agent, agent_config=cfg, workspace_root=tmp_path / "jobs")
    parsed, invocation = structured.invoke(
        role="analysis",
        prompt="Produce answer",
        output_schema={"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
        validator=lambda obj, _cfg: obj,
    )
    assert parsed == {"answer": "ok"}
    assert len(calls) == 2
    validate_schema("advisor_invocation", invocation.to_dict())
    traj_files = list((tmp_path / "jobs").rglob("trajectory.json"))
    traj_metrics = json.loads(traj_files[0].read_text(encoding="utf-8"))["final_metrics"]
    assert traj_metrics["prompt_tokens"] == 100
    assert traj_metrics["completion_tokens"] == 25
    for persisted in (tmp_path / "jobs").rglob("*.json"):
        assert "sk-super-secret-http-key" not in persisted.read_text(encoding="utf-8")


def test_structured_advisor_self_correction_retry_and_fallback_transport(tmp_path, monkeypatch):
    assert extract_json_object('Here is result:\n```json\n{"a": 1}\n```\nDone.') == {"a": 1}
    assert extract_json_object('{"type":"item.completed","item":{"type":"agent_message","text":"{\\"b\\": 2}"}}\n') == {
        "b": 2
    }

    monkeypatch.delenv("MISSING_PRIMARY_KEY", raising=False)
    monkeypatch.setenv("FALLBACK_KEY", "sk-fallback")

    primary_cfg = AgentConfig(backend="openai_http", executable="https://primary.example/v1", model="m1")
    primary_ep = CliEndpointProfile(
        backend="openai_http",
        base_url="https://primary.example/v1",
        model="m1",
        api_key_env="MISSING_PRIMARY_KEY",
        wire_api="completions",
    )
    primary = OpenAIHttpAgent(primary_cfg, endpoint=primary_ep, transport=lambda *a: {})

    fallback_prompts = []

    def fallback_transport(url, headers, payload, timeout_s):
        del url, headers, timeout_s
        user_msg = payload["messages"][-1]["content"]
        fallback_prompts.append(user_msg)
        if len(fallback_prompts) == 1:
            content = json.dumps({"value": -5})
        else:
            assert "value must be positive" in user_msg
            content = json.dumps({"value": 7})
        return {"choices": [{"message": {"content": content}}]}

    fb_cfg = AgentConfig(backend="openai_http", executable="https://fallback.example/v1", model="m2")
    fb_ep = CliEndpointProfile(
        backend="openai_http",
        base_url="https://fallback.example/v1",
        model="m2",
        api_key_env="FALLBACK_KEY",
        wire_api="completions",
    )
    fallback = OpenAIHttpAgent(fb_cfg, endpoint=fb_ep, transport=fallback_transport)

    structured = StructuredAdvisor(
        primary,
        agent_config=primary_cfg,
        fallback_agent=fallback,
        fallback_config=fb_cfg,
        workspace_root=tmp_path / "jobs",
        max_retries=2,
    )

    def positive_validator(raw, _cfg):
        if int(raw.get("value", 0)) <= 0:
            raise ValueError("value must be positive")
        return raw

    result, invocation = structured.invoke(
        role="evaluation",
        prompt="Return positive value.",
        output_schema={"type": "object"},
        validator=positive_validator,
    )
    assert result == {"value": 7}
    assert len(fallback_prompts) == 2
    assert invocation.status == "validated"
    for inv in structured.invocations:
        validate_schema("advisor_invocation", inv.to_dict())
    assert [inv.status for inv in structured.invocations] == ["unavailable", "rejected", "validated"]


def test_b3_analysis_advice_ground_truth_tensor_check_and_candidate_wiring(tmp_path):
    model_dir = write_custom_model(tmp_path / "novel_model", include_novel_ssm=True, include_misaligned_gate=True)
    inspection = inspect_autoround_model(model_dir)
    assert inspection.status == "needs_review"
    unknown_id = next(u for u in inspection.unknowns if u.startswith("unclassified:"))

    details = inspect_model_details(str(model_dir))
    assert details["thinking_template"] is True
    assert any(r["pattern"] == "mlp.shared_expert_gate" and r["min_dim"] == 64 for r in details["alignment_risks"])

    constraints = QuantizationConstraints(
        allowed_schemes=("MXFP8",),
        protected_layers=("lm_head",),
        evaluation_id="eval-1",
    )
    request = AnalysisAdviceRequest.create(inspection, constraints=constraints, purpose="autoround_sweep")
    tensor_names = details["tensor_names"]
    advisor_id = {"name": "openai_http", "version": "1.0", "model": "gpt-5", "config_sha256": "a" * 64}

    # 1. Hallucinated tensor pattern is rejected against real safetensors tensor names
    bad_payload = {
        "schema_version": 1,
        "request_sha256": request.request_sha256,
        "module_mappings": [
            {
                "pattern": "hallucinated_nonexistent_proj",
                "family": "attention",
                "rationale": "fake",
                "evidence_ref": "safetensors_headers",
            }
        ],
        "scheme_policies": [],
        "resolved_unknowns": [unknown_id],
        "warnings": [],
        "unknowns": [],
        "evidence_refs": ["safetensors_headers"],
        "requires_review": False,
        "advisor": advisor_id,
    }
    with pytest.raises(AnalysisAdviceError, match="matched zero model tensors"):
        validate_analysis_advice(request, bad_payload, tensor_names=tensor_names)

    # 2. Valid AgentAnalysisAdvisor output resolves unknowns AND wires into build_scheme_candidates (B3 fix)
    good_payload = {
        "schema_version": 1,
        "request_sha256": request.request_sha256,
        "module_mappings": [
            {
                "pattern": "novel_ssm.mixer_custom",
                "family": "attention",
                "rationale": "SSM mixer behaves like attention projection",
                "evidence_ref": "safetensors_headers",
            }
        ],
        "scheme_policies": [
            {
                "pattern": "mlp.shared_expert_gate",
                "action": "ignore",
                "schemes": ["MXFP8"],
                "rationale": "min_dim 64 < 128",
            },
            {
                "pattern": "novel_ssm.mixer_custom",
                "scheme": "W8A16",
                "schemes": ["MXFP8"],
                "rationale": "Prefer W8A16 override for custom SSM mixer under MXFP8",
            },
        ],
        "resolved_unknowns": [unknown_id],
        "warnings": [],
        "unknowns": [],
        "evidence_refs": ["safetensors_headers"],
        "requires_review": False,
        "advisor": advisor_id,
    }
    validated = validate_analysis_advice(request, good_payload, tensor_names=tensor_names)
    resolved, summary = apply_analysis_advice(inspection, request, validated)
    resolved = type(resolved)(
        revision=resolved.revision,
        source_fingerprint=resolved.source_fingerprint,
        status=resolved.status,
        unknowns=resolved.unknowns,
        module_families=resolved.module_families,
        capabilities=resolved.capabilities,
        advisor=summary,
    )
    assert resolved.status == "resolved"
    assert any(f.name == "attention" for f in resolved.module_families)

    schemes = build_scheme_candidates(
        resolved,
        policies=("mxfp8", "mixed-mxfp8-attention"),
        probe=DeclaredCapabilityProbe(),
    )
    by_name = {s.name: s for s in schemes}
    mxfp8_cfg = by_name["mxfp8"].config
    assert "mlp.shared_expert_gate" in mxfp8_cfg["ignore_layers"]
    assert mxfp8_cfg["layer_config"]["novel_ssm.mixer_custom"] == {"bits": 8, "data_type": "int"}
    # Also verify module_mappings fed novel_ssm.mixer_custom into mixed-mxfp8-attention's attention family!
    mixed_cfg = by_name["mixed-mxfp8-attention"].config
    assert "novel_ssm.mixer_custom" in mixed_cfg["layer_config"]


def test_engine_closed_loops_1_and_2_architecture_and_runtime_eval_advisors(tmp_path, monkeypatch):
    monkeypatch.setenv("ADVISOR_KEY", "sk-loop12")
    model_dir = write_custom_model(tmp_path / "model", include_novel_ssm=True, include_misaligned_gate=True)
    workdir = tmp_path / "run_loops"

    def smart_transport(url, headers, payload, timeout_s):
        del url, headers, timeout_s
        user_text = payload["messages"][-1]["content"]
        ctx_start = user_text.index("```json\n") + len("```json\n")
        ctx_end = user_text.rindex("\n```")
        ctx = json.loads(user_text[ctx_start:ctx_end])
        req = ctx["request"]
        if "inspection" in req:
            resp = {
                "schema_version": 1,
                "request_sha256": req["request_sha256"],
                "module_mappings": [
                    {
                        "pattern": "novel_ssm.mixer_custom",
                        "family": "attention",
                        "rationale": "Custom SSM mixer",
                        "evidence_ref": "safetensors_headers",
                    }
                ],
                "scheme_policies": [
                    {
                        "pattern": "novel_ssm.mixer_custom",
                        "scheme": "W8A16",
                        "schemes": ["MXFP8"],
                        "rationale": "Keep custom SSM mixer in W8A16",
                    }
                ],
                "resolved_unknowns": req["inspection"]["unknowns"],
            }
        else:
            resp = {
                "schema_version": 1,
                "request_sha256": req["request_sha256"],
                "serve_args": {
                    "enforce_eager": True,
                    "max_model_len": 8192,
                    "gpu_memory_utilization": 0.88,
                },
                "eval_args": {},
            }
        return {"choices": [{"message": {"content": json.dumps(resp)}}]}

    cfg = AgentConfig(backend="openai_http", executable="https://adv.example/v1", model="m")
    ep = CliEndpointProfile(
        backend="openai_http",
        base_url="https://adv.example/v1",
        model="m",
        api_key_env="ADVISOR_KEY",
        wire_api="completions",
    )
    agent = OpenAIHttpAgent(cfg, endpoint=ep, transport=smart_transport)
    arch_adv = AgentAnalysisAdvisor(StructuredAdvisor(agent, agent_config=cfg, workspace_root=workdir / "adv_arch"))
    eval_adv = AgentEvaluationAdvisor(StructuredAdvisor(agent, agent_config=cfg, workspace_root=workdir / "adv_eval"))

    spec = AutoQuantConfig(
        model=str(model_dir),
        workdir=workdir,
        schemes=("MXFP8",),
    )
    engine = AutoQuantWorkflow(
        workdir,
        capability_probe=DeclaredCapabilityProbe(),
        preflight_probe=FakePreflightProbe(),
        analysis_advisor=arch_adv,
        evaluation_advisor=eval_adv,
    )
    wf_plan = engine.plan(spec)
    assert (workdir / "inspection_details.json").is_file()
    assert (workdir / "advisor" / "evaluation_advice.json").is_file()
    assert wf_plan.serving_spec.enforce_eager is True
    assert wf_plan.serving_spec.max_model_len == 8192
    assert wf_plan.serving_spec.gpu_memory_utilization == 0.88
    cand = wf_plan.sweep_plan.candidates[0]
    assert "mlp.shared_expert_gate" in cand.config["ignore_layers"]
    assert cand.config["layer_config"]["novel_ssm.mixer_custom"] == {"bits": 8, "data_type": "int"}


def test_closed_loop_3_tier1_serving_retry_and_cross_phase_requantize(tmp_path):
    # Part A: Tier-1 serving retry (torch._dynamo crash -> enforce_eager=True without re-quantizing!)
    model_dir = write_custom_model(tmp_path / "model_a")
    workdir_a = tmp_path / "run_serving_heal"
    quant_a = RecordingQuantizeExecutor()
    eval_calls_a = []

    def dynamo_flaky_eval(model_path, *, output_dir, eval_args):
        del output_dir
        if Path(model_path).resolve() == model_dir.resolve():
            return eval_res(0.80)
        eval_calls_a.append((str(model_path), dict(eval_args)))
        has_eager = (
            "--enforce-eager" in str(eval_args.get("EXTRA_SERVE_ARGS", ""))
            or bool((eval_args.get("serve_args") or {}).get("enforce_eager"))
            or bool(eval_args.get("enforce_eager"))
        )
        if not has_eager:
            raise RuntimeError("torch._dynamo.exc.BackendCompilerFailed: cudagraph capture failed")
        return eval_res(0.795)

    spec_a = AutoQuantConfig(
        model=str(model_dir),
        workdir=workdir_a,
        schemes=("MXFP8",),
        tolerable_loss=0.02,
        heuristic_repair=True,
        stop_on_first_pass=True,
    )
    engine_a = AutoQuantWorkflow(
        workdir_a,
        capability_probe=DeclaredCapabilityProbe(),
        preflight_probe=FakePreflightProbe(),
        quantize_executor=quant_a,
        eval_fn=dynamo_flaky_eval,
    )
    report_a = engine_a.run(spec_a)
    assert report_a.status == "completed"
    assert report_a.exit_code == EXIT_OK
    # First candidate quantized ONLY ONCE; evaluate ran twice and succeeded after enforce_eager repair!
    assert len(quant_a.calls) == 1
    assert len(eval_calls_a) == 2

    # Part B: Cross-phase Evaluate -> Quantize backtrack (mm_mxfp8 alignment failure -> GC broken weights + requantize!)
    model_dir_b = write_custom_model(tmp_path / "model_b", include_misaligned_gate=True)
    workdir_b = tmp_path / "run_requant_heal"
    quant_b = RecordingQuantizeExecutor()

    def mxfp8_alignment_eval(model_path, *, output_dir, eval_args):
        del output_dir, eval_args
        if Path(model_path).resolve() == model_dir_b.resolve():
            return eval_res(0.82)
        latest_cfg = quant_b.calls[-1][1]
        if "mlp.shared_expert_gate" not in str(latest_cfg.get("ignore_layers", "")):
            raise RuntimeError(
                "RuntimeError: mm_mxfp8 kernel requires K and N multiples of 128 at model.layers.0.mlp.shared_expert_gate.weight"
            )
        return eval_res(0.818)

    spec_b = AutoQuantConfig(
        model=str(model_dir_b),
        workdir=workdir_b,
        schemes=(),
        candidates=(
            Candidate(
                name="mxfp8-raw",
                config={
                    "scheme": "MXFP8",
                    "iters": 0,
                    "export_format": "auto_round",
                    "device_map": "auto",
                    "reloading": False,
                },
                rationale="Explicit MXFP8 candidate without pre-populated ignore_layers.",
            ),
        ),
        tolerable_loss=0.02,
        heuristic_repair=True,
        stop_on_first_pass=True,
    )
    engine_b = AutoQuantWorkflow(
        workdir_b,
        capability_probe=DeclaredCapabilityProbe(),
        preflight_probe=FakePreflightProbe(),
        quantize_executor=quant_b,
        eval_fn=mxfp8_alignment_eval,
    )
    report_b = engine_b.run(spec_b)
    assert report_b.status == "completed"
    assert report_b.exit_code == EXIT_OK
    # Same candidate quantized TWICE: attempt 1 without shared_expert_gate, attempt 2 with shared_expert_gate!
    assert len(quant_b.calls) == 2
    assert "mlp.shared_expert_gate" not in str(quant_b.calls[0][1].get("ignore_layers", ""))
    assert "mlp.shared_expert_gate" in str(quant_b.calls[1][1].get("ignore_layers", ""))
    validate_schema("workflow_report", report_b.to_dict())


def test_closed_loop_3_tier2_sandbox_patch_pause_approve_and_worktree_overlay(tmp_path, monkeypatch):
    monkeypatch.setenv("PATCH_ADVISOR_KEY", "sk-patch-advisor")
    repo_dir = tmp_path / "external_repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True, capture_output=True)
    pkg_dir = repo_dir / "fake_serving_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(
        "def serve_check():\n    raise RuntimeError('loader bug in fake_serving_pkg')\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    base_rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()

    diff_text = (
        "diff --git a/fake_serving_pkg/__init__.py b/fake_serving_pkg/__init__.py\n"
        "--- a/fake_serving_pkg/__init__.py\n"
        "+++ b/fake_serving_pkg/__init__.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def serve_check():\n"
        "-    raise RuntimeError('loader bug in fake_serving_pkg')\n"
        "+    return 'patched_ok'\n"
    )

    model_dir = write_custom_model(tmp_path / "model_patch")
    workdir = tmp_path / "run_patch_flow"

    def patch_advisor_transport(url, headers, payload, timeout_s):
        del url, headers, timeout_s
        user_text = payload["messages"][-1]["content"]
        ctx_start = user_text.index("```json\n") + len("```json\n")
        ctx_end = user_text.rindex("\n```")
        req = json.loads(user_text[ctx_start:ctx_end])["request"]
        plan_payload = {
            "schema_version": 1,
            "request_sha256": req["request_sha256"],
            "action": {
                "kind": "apply_reviewed_patch",
                "reason": "Fix loader bug in isolated git worktree without mutating main repo.",
                "evidence": {
                    "repo": str(repo_dir),
                    "base_revision": base_rev,
                    "files": ["fake_serving_pkg/__init__.py"],
                    "diff": diff_text,
                    "test_commands": [
                        [
                            sys.executable,
                            "-c",
                            "import fake_serving_pkg; assert fake_serving_pkg.serve_check() == 'patched_ok'",
                        ]
                    ],
                },
            },
            "expected_validation": {"checks": ["worktree_unit_test"]},
            "invalidation_scope": {"execution_id_changed": False, "rerun": ["candidate_eval"]},
            "requires_approval": True,
        }
        return {"choices": [{"message": {"content": json.dumps(plan_payload)}}]}

    def make_heal_advisor():
        cfg = AgentConfig(backend="openai_http", executable="https://patch-adv.example/v1", model="m")
        ep = CliEndpointProfile(
            backend="openai_http",
            base_url="https://patch-adv.example/v1",
            model="m",
            api_key_env="PATCH_ADVISOR_KEY",
            wire_api="completions",
        )
        agent = OpenAIHttpAgent(cfg, endpoint=ep, transport=patch_advisor_transport)
        return AgentRepairAdvisor(StructuredAdvisor(agent, agent_config=cfg, workspace_root=workdir / "adv_heal"))

    def subprocess_eval(model_path, *, output_dir, eval_args):
        del output_dir, eval_args
        if Path(model_path).resolve() == model_dir.resolve():
            return eval_res(0.85)
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{existing}{os.pathsep}{repo_dir}" if existing else str(repo_dir)
        proc = subprocess.run(
            [sys.executable, "-c", "import fake_serving_pkg; print(fake_serving_pkg.serve_check())"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"serving subprocess failed: {proc.stderr.strip()}")
        assert proc.stdout.strip() == "patched_ok"
        return eval_res(0.848)

    spec = AutoQuantConfig(
        model=str(model_dir),
        workdir=workdir,
        schemes=("MXFP8",),
        tolerable_loss=0.02,
        stop_on_first_pass=True,
        permissions=WorkflowPermissions(approval_policy="gated", allow_code_patch=False),
    )
    quant_exec = RecordingQuantizeExecutor()
    engine1 = AutoQuantWorkflow(
        workdir,
        capability_probe=DeclaredCapabilityProbe(),
        preflight_probe=FakePreflightProbe(),
        quantize_executor=quant_exec,
        eval_fn=subprocess_eval,
        repair_advisor=make_heal_advisor(),
        repo_root=repo_dir,
    )

    # Step 1: Subprocess fails -> AgentRepairAdvisor proposes patch -> pre-verified in temp worktree -> pauses with exit 20!
    report_paused = engine1.run(spec)
    assert report_paused.status == "paused_approval"
    assert report_paused.exit_code == EXIT_PENDING_APPROVAL
    pending = json.loads((workdir / "pending_approval.json").read_text(encoding="utf-8"))
    validate_schema("pending_approval", pending)
    assert pending["kind"] == "sandbox_patch"

    # Main git repository MUST remain 100% clean and unmodified!
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout
    assert git_status.strip() == ""
    assert "raise RuntimeError" in (pkg_dir / "__init__.py").read_text(encoding="utf-8")

    # Step 2: Outer agent approves via resume(approve=approval_id) -> materializes isolated worktree + PYTHONPATH overlay -> succeeds!
    engine2 = AutoQuantWorkflow(
        workdir,
        capability_probe=DeclaredCapabilityProbe(),
        preflight_probe=FakePreflightProbe(),
        quantize_executor=quant_exec,
        eval_fn=subprocess_eval,
        repair_advisor=make_heal_advisor(),
        repo_root=repo_dir,
    )
    report_done = engine2.resume(approve=pending["approval_id"])
    assert report_done.status == "completed"
    assert report_done.exit_code == EXIT_OK
    # Quantization checkpoint from before the pause was reused without re-quantizing!
    assert len(quant_exec.calls) == 1
    git_status_after = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout
    assert git_status_after.strip() == ""


def test_duplicate_repair_action_rejected_and_cli_inspect_details(tmp_path, capsys):
    diag = classify_failure(
        "RuntimeError: mm_mxfp8 requires N >= 128 at model.layers.0.mlp.shared_expert_gate.weight",
        phase="evaluate",
    )
    assert diag.evidence["subtype"] == "vllm_block_alignment"
    assert "mlp.shared_expert_gate" in diag.evidence["suspected_layers"]

    action = RepairAction(
        kind="adjust_candidate_config",
        reason="Protect misaligned gate.",
        evidence={"changes": {"add_ignore_layers": ["mlp.shared_expert_gate"]}},
    )
    req = RepairAdviceRequest.create(
        failure=diag,
        plan_id="a" * 64,
        execution_id="b" * 64,
        attempt=2,
        candidate_config={"scheme": "MXFP8"},
        env_lock={"python": "3.12"},
        previous_actions=[{"action_sha256": action.action_sha256, "kind": action.kind}],
        remaining_budget=RepairBudget(),
    )
    plan = RepairPlan(
        request_sha256=req.request_sha256,
        diagnosis=diag,
        action=action,
        expected_validation=ValidationPlan(checks=("requantize_smoke",)),
        invalidation_scope=InvalidationScope(execution_id_changed=False, rerun=("quantize", "candidate_eval")),
        rollback=None,
        requires_approval=False,
    )
    validate_schema("repair_plan", plan.to_dict())
    with pytest.raises(RepairError, match="previously attempted action"):
        validate_repair_plan(req, plan)

    model_dir = write_custom_model(tmp_path / "cli_model", include_misaligned_gate=True)
    rc = cli_main(["inspect", "--model", str(model_dir), "--details"])
    assert rc == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert "details" in out
    assert any(r["pattern"] == "mlp.shared_expert_gate" for r in out["details"]["alignment_risks"])
    assert out["details"]["thinking_template"] is True

    profile = AdvisorProfile.from_dict(
        {
            "backend": "openai_http",
            "base_url": "https://api.example.com/v1",
            "model": "gpt-5-mini",
            "api_key_env": "MY_KEY",
            "extra_env": {"SECRET_TOKEN": "hidden", "NORMAL": "ok"},
        }
    )
    assert profile.to_dict()["extra_env"]["SECRET_TOKEN"].startswith("<redacted:")
    assert profile.to_dict()["extra_env"]["NORMAL"] == "ok"
    with pytest.raises(AdvisorError, match="api_key"):
        AdvisorProfile.from_dict(
            {"backend": "openai_http", "base_url": "https://x", "model": "m", "api_key": "raw-secret"}
        )


def test_prune_stage2_repair_requantize(tmp_path):
    model_dir = write_custom_model(tmp_path / "model_prune", include_misaligned_gate=True)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt":"hello"}\n', encoding="utf-8")

    class PruneQdaScorer:
        def prepare_reference(self, source, *, config, output_dir):
            analysis = inspect_autoround_model(source)
            return QdaReference(
                status="available",
                source=str(source),
                revision=analysis.revision,
                source_fingerprint=analysis.source_fingerprint,
                prompts_sha256=sha256_bytes(Path(config.prompts).read_bytes()),
                content_sha256="2" * 64,
                tokenizer_sha256="3" * 64,
                qda_version="0.1.0",
                vllm_version="0.14.0",
                tp=config.tp,
                domains=("general",),
                domain_tokens={"general": 16},
                self_check_kl_nats=0.0001,
                config=config,
                path=str(output_dir),
            )

        def score(self, checkpoint, *, reference, output_dir):
            del output_dir
            cid = Path(checkpoint).parent.name
            kl = 0.01 if "c1" in cid else 0.25
            return QdaResult(
                status="measured",
                kl_nats=kl,
                domains_kl_nats={"general": kl},
                flip_rate=0.01,
                tokens=16,
                score_sha256="5" * 64,
                reference_content_sha256=reference.content_sha256,
                tokenizer_sha256=reference.tokenizer_sha256,
                kernels={"linear": "marlin"},
                elapsed_s=0.05,
                reason=None,
            )

    quant_exec = RecordingQuantizeExecutor()

    def prune_eval(model_path, *, output_dir, eval_args):
        del output_dir, eval_args
        if Path(model_path).resolve() == model_dir.resolve():
            return eval_res(0.84)
        latest_cfg = quant_exec.calls[-1][1]
        if "mlp.shared_expert_gate" not in str(latest_cfg.get("ignore_layers", "")):
            raise RuntimeError(
                "RuntimeError: mm_mxfp8 kernel requires K and N multiples of 128 at model.layers.0.mlp.shared_expert_gate.weight"
            )
        return eval_res(0.835)

    workdir = tmp_path / "run_prune_heal"
    spec = AutoQuantConfig(
        model=str(model_dir),
        workdir=workdir,
        schemes=(),
        candidates=(
            Candidate(
                name="c1-mxfp8",
                config={
                    "scheme": "MXFP8",
                    "iters": 0,
                    "export_format": "auto_round",
                    "device_map": "auto",
                    "reloading": False,
                },
                rationale="Shortlist winner",
            ),
            Candidate(
                name="c2-w8a16",
                config={
                    "scheme": "W8A16",
                    "iters": 0,
                    "export_format": "auto_round",
                    "device_map": "auto",
                    "reloading": False,
                },
                rationale="Eliminated by QDA",
            ),
        ),
        qda=QdaPolicy(
            reference=QdaReferenceConfig(prompts=prompts),
            mode="prune",
            top_k=1,
            require_validation=False,
        ),
        qda_bypass_when_le_top_k=False,
        tolerable_loss=0.02,
        heuristic_repair=True,
    )
    engine = AutoQuantWorkflow(
        workdir,
        capability_probe=DeclaredCapabilityProbe(),
        preflight_probe=FakePreflightProbe(),
        quantize_executor=quant_exec,
        qda_scorer=PruneQdaScorer(),
        eval_fn=prune_eval,
    )
    report = engine.run(spec)
    assert report.status == "completed"
    assert report.exit_code == EXIT_OK
    assert report.best_candidate is not None and "c1-mxfp8" in report.best_candidate
    # Stage 1 quantized c1 and c2 (2 calls), then Stage 2 shortlisted c1, failed eval, and self-healed via re-quantizing c1 (3rd call)!
    assert len(quant_exec.calls) == 3
    assert "mlp.shared_expert_gate" in str(quant_exec.calls[-1][1].get("ignore_layers", ""))
