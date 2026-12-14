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
from inc_auto_quant.advisor import AdvisorError, CliEndpointProfile, EnvironmentHandle


def profile(backend="copilot_cli", **overrides):
    values = {
        "backend": backend,
        "base_url": "http://127.0.0.1:8289/v1",
        "model": "Qwen3.8-Flash-Next-FP8",
        "api_key_env": "INC_ADVISOR_API_KEY",
        "wire_api": "completions",
        "provider_type": "openai",
        "max_context_size": 262144,
    }
    values.update(overrides)
    return CliEndpointProfile(**values)


def handle(tmp_path):
    return EnvironmentHandle(
        root=tmp_path,
        workdir=tmp_path / "work",
        home=tmp_path / "home",
        output=tmp_path / "out",
        evidence=tmp_path / "evidence",
        skills=None,
        skills_sha256=None,
    )


def test_profile_never_serializes_the_key(monkeypatch):
    monkeypatch.setenv("INC_ADVISOR_API_KEY", "secret-value")
    cfg = profile()
    assert cfg.env()["COPILOT_PROVIDER_API_KEY"] == "secret-value"
    assert "secret-value" not in json.dumps(cfg.to_dict())
    assert "INC_ADVISOR_API_KEY" in json.dumps(cfg.to_dict())


def test_missing_key_environment_fails_closed(monkeypatch):
    monkeypatch.delenv("INC_ADVISOR_API_KEY", raising=False)
    with pytest.raises(AdvisorError, match="environment variable"):
        profile().env()


def test_codex_profile_is_written_to_isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("INC_ADVISOR_API_KEY", "secret-value")
    cfg = profile(backend="codex")
    cfg.provision(handle(tmp_path))
    config = tmp_path / "home" / ".codex" / "config.toml"
    text = config.read_text()
    assert "http://127.0.0.1:8289/v1" in text
    assert "Qwen3.8-Flash-Next-FP8" in text
    assert config.stat().st_mode & 0o777 == 0o600


def test_kimi_profile_is_written_to_isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("INC_ADVISOR_API_KEY", "secret-value")
    cfg = profile(backend="kimi_code")
    cfg.provision(handle(tmp_path))
    config = tmp_path / "home" / "config.toml"
    text = config.read_text()
    assert "Qwen3.8-Flash-Next-FP8" in text
    assert "[providers.inc]" in text
    assert "[models." in text
    assert config.stat().st_mode & 0o777 == 0o600
