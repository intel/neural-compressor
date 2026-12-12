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
import os
from pathlib import Path

from inc_auto_quant import (
    AdvisorJob,
    AdvisorJobConfig,
    AdvisorRequest,
    AdvisorResult,
    AgentConfig,
    AgentPreflight,
    CodexCliAdapter,
    CopilotCliAdapter,
    IsolatedWorkspaceEnvironment,
    KimiCodeCliAdapter,
    KimiTrajectoryAdapter,
    skills_sha256,
)


def make_executable(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


def fake_cli(path, *, kiml=False):
    body = """#!/bin/bash
if [ "$1" = "--version" ]; then echo "fake 1.0"; exit 0; fi
if [ -n "$KIMI_CODE_HOME" ]; then
  mkdir -p "$KIMI_CODE_HOME/sessions/s1/agents/main"
  printf '%s\\n' '{"type":"metadata","protocol_version":1}' > "$KIMI_CODE_HOME/sessions/s1/agents/main/wire.jsonl"
  printf '%s\\n' '{"type":"profile.bind","modelAlias":"kimi"}' >> "$KIMI_CODE_HOME/sessions/s1/agents/main/wire.jsonl"
  printf '%s\\n' '{"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"hi"}]}}' >> "$KIMI_CODE_HOME/sessions/s1/agents/main/wire.jsonl"
  printf '%s\\n' '{"type":"context.append_loop_event","event":{"type":"content.part","part":{"type":"text","text":"ok"}}}' >> "$KIMI_CODE_HOME/sessions/s1/agents/main/wire.jsonl"
  printf '%s\\n' '{"type":"context.append_loop_event","event":{"type":"step.end","usage":{"inputOther":10,"output":5,"inputCacheRead":2}}}' >> "$KIMI_CODE_HOME/sessions/s1/agents/main/wire.jsonl"
fi
echo '{"ok":true}'
"""
    return make_executable(path, body)


class FakeAgent:
    def __init__(self):
        self.calls = 0

    def preflight(self):
        return AgentPreflight("fake", "fake", "1", True, "ok")

    def run(self, request, *, environment):
        self.calls += 1
        handle = environment.prepare(request)
        return AdvisorResult("succeeded", "ok", raw_path=str(handle.output / "raw"), response_sha256="a" * 64)


def test_skills_hash_and_request_hash_are_stable(tmp_path):
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "SKILL.md").write_text("x")
    assert skills_sha256(skills) == skills_sha256(skills)
    first = AdvisorRequest.create(role="analysis", prompt="p", skills_dir=skills)
    second = AdvisorRequest.create(role="analysis", prompt="p", skills_dir=skills)
    assert first.request_sha256 == second.request_sha256


def test_isolated_environment_copies_evidence_read_only(tmp_path):
    evidence = tmp_path / "evidence.txt"
    evidence.write_text("proof")
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "SKILL.md").write_text("skill")
    request = AdvisorRequest.create(role="analysis", prompt="p", evidence_paths=(str(evidence),), skills_dir=skills)
    env = IsolatedWorkspaceEnvironment(tmp_path / "runs", "inv")
    handle = env.prepare(request)
    copied = next((handle.evidence).iterdir())
    assert copied.read_text() == "proof"
    assert copied.stat().st_mode & 0o222 == 0
    assert handle.skills_sha256 == skills_sha256(skills)
    assert os.access(handle.output, os.W_OK)
    env.close()


def test_advisor_job_prevents_duplicate_invocation(tmp_path):
    request = AdvisorRequest.create(role="analysis", prompt="p")
    config = AdvisorJobConfig("inv", "analysis", AgentConfig("codex", "/bin/true"), request.request_sha256)
    job = AdvisorJob(config, tmp_path / "job")
    (tmp_path / "job").mkdir(parents=True, exist_ok=True)
    (tmp_path / "job" / "invocation.lock").write_text("running")
    result = job.run(FakeAgent(), request, environment=IsolatedWorkspaceEnvironment(tmp_path / "runs", "inv"))
    assert result.status == "rejected"


def test_kimi_wire_adapter_produces_atif_without_fake_zero_metrics(tmp_path):
    wire = tmp_path / "wire.jsonl"
    wire.write_text(
        "\n".join(
            [
                json.dumps({"type": "metadata", "protocol_version": 1}),
                json.dumps({"type": "profile.bind", "modelAlias": "kimi"}),
                json.dumps(
                    {
                        "type": "context.append_message",
                        "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                    }
                ),
                json.dumps(
                    {
                        "type": "context.append_loop_event",
                        "event": {"type": "content.part", "part": {"type": "text", "text": "ok"}},
                    }
                ),
                json.dumps({"type": "context.append_loop_event", "event": {"type": "step.end"}}),
            ]
        )
    )
    trajectory = KimiTrajectoryAdapter().to_atif(wire)
    assert trajectory["agent"]["name"] == "kimi-code"
    assert trajectory["model"] == "kimi"
    assert trajectory["steps"][0]["source"] == "user"
    assert trajectory["steps"][1]["content"] == "ok"
    assert trajectory["final_metrics"]["prompt_tokens"] is None


def test_cli_adapters_preflight_and_run_in_isolated_workspace(tmp_path):
    for backend, adapter_cls in (
        ("codex", CodexCliAdapter),
        ("copilot_cli", CopilotCliAdapter),
        ("kimi_code", KimiCodeCliAdapter),
    ):
        executable = fake_cli(tmp_path / f"{backend}.sh")
        adapter = adapter_cls(AgentConfig(backend, str(executable)))
        assert adapter.preflight().available
        request = AdvisorRequest.create(role="analysis", prompt="p")
        env = IsolatedWorkspaceEnvironment(tmp_path / "runs", backend)
        result = adapter.run(request, environment=env)
        assert result.status == "succeeded"
        assert Path(result.raw_path).is_file()
        if backend == "kimi_code":
            assert result.trajectory_path is not None
            assert Path(result.trajectory_path).is_file()
            assert result.trajectory_sha256
