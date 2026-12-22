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

import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from inc_auto_quant._compat import renamed_attributes

from .base import AdvisorError, AdvisorRequest, AdvisorResult, AgentConfig, AgentPreflight
from .endpoint import CliEndpointProfile
from .trajectory import (
    CodexTrajectoryAdapter,
    CopilotTrajectoryAdapter,
    KimiTrajectoryAdapter,
    TrajectoryWriter,
)

_SECRET_KEYS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)


class _BaseCliAgent:
    backend = ""

    def __init__(self, config: AgentConfig, endpoint: CliEndpointProfile | None = None):
        self.config = config
        self.endpoint = endpoint
        self._version = "unknown"

    def _run_process(self, command: list[str], *, env: dict[str, str], cwd: Path, raw: Path, timeout_s: int) -> int:
        raw.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with raw.open("wb") as stream:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                return process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise AdvisorError(f"advisor timed out after {timeout_s}s; raw: {raw}")
            finally:
                del started

    def preflight(self) -> AgentPreflight:
        try:
            output = subprocess.run(
                [self.config.executable, "--version"],
                capture_output=True,
                check=False,
                text=True,
                timeout=30,
                env={**os.environ, **self.config.env},
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return AgentPreflight(self.backend, self.config.executable, "unknown", False, str(exc))
        text = (output.stdout or output.stderr).strip()
        self._version = text.splitlines()[0] if text else "unknown"
        return AgentPreflight(
            self.backend,
            self.config.executable,
            self._version,
            output.returncode == 0,
            text or f"exit {output.returncode}",
        )

    def _command(self, request: AdvisorRequest, handle: Any) -> list[str]:
        raise NotImplementedError

    def _raw_environ(self) -> dict[str, str]:
        return {**os.environ, **self.config.env}

    def _env(self, handle: Any) -> dict[str, str]:
        raw_environ = self._raw_environ()
        endpoint_env = self.endpoint.env(raw_environ) if self.endpoint is not None else {}
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in _SECRET_KEYS and key not in {"PYTHONPATH", "PYTHONHOME"}
        }
        env.update(self.config.env)
        env["HOME"] = str(handle.home)
        env["XDG_CONFIG_HOME"] = str(handle.home / ".config")
        env["XDG_CACHE_HOME"] = str(handle.home / ".cache")
        env["XDG_DATA_HOME"] = str(handle.home / ".local" / "share")
        env.update(endpoint_env)
        if self.backend == "codex":
            env["CODEX_HOME"] = str(handle.home / ".codex")
        return env

    def _provision_skills(self, handle: Any) -> None:
        if handle.skills is None:
            return
        if self.backend == "codex":
            target = Path(handle.home) / ".codex" / "skills"
        elif self.backend == "copilot_cli":
            target = Path(handle.home) / ".copilot" / "skills"
        else:
            return
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(handle.skills, target)

    def run(self, request: AdvisorRequest, *, environment: Any) -> AdvisorResult:
        handle = environment.prepare(request)
        raw_environ = self._raw_environ()
        if self.endpoint is not None:
            self.endpoint.provision(handle, environ=raw_environ)
        self._provision_skills(handle)
        env = self._env(handle)
        raw = Path(handle.output) / "raw" / "stream.jsonl"
        command = self._command(request, handle)
        try:
            code = self._run_process(command, env=env, cwd=handle.workdir, raw=raw, timeout_s=request.timeout_s)
        except AdvisorError as exc:
            return AdvisorResult("timeout", raw_path=str(raw), error=str(exc))
        data = raw.read_bytes() if raw.is_file() else b""
        if code != 0:
            return AdvisorResult(
                "failed",
                output=data.decode("utf-8", "replace")[-65536:],
                raw_path=str(raw),
                response_sha256=hashlib.sha256(data).hexdigest(),
                error=f"advisor exited with {code}",
            )
        trajectory = Path(handle.output) / "trajectory.json"
        trajectory_sha = None
        session_path = None
        usage = None
        atif = None
        model_name = request.model or (self.endpoint.model if self.endpoint is not None else self.config.model)
        if self.backend == "kimi_code":
            wire = _latest_wire(handle.home)
            if wire is not None:
                session_path = str(wire)
                atif = KimiTrajectoryAdapter().to_atif(wire, instruction=request.prompt)
        elif self.backend == "codex":
            session_path = str(raw)
            atif = CodexTrajectoryAdapter().to_atif(
                raw,
                instruction=request.prompt,
                model=model_name,
                version=self._version,
            )
        elif self.backend == "copilot_cli":
            session_path = str(raw)
            atif = CopilotTrajectoryAdapter().to_atif(
                raw,
                instruction=request.prompt,
                model=model_name,
                version=self._version,
            )
        if atif is not None:
            trajectory_sha = TrajectoryWriter().write(trajectory, atif)
            metrics = atif.get("final_metrics")
            if isinstance(metrics, dict) and any(value is not None for value in metrics.values()):
                usage = dict(metrics)
        return AdvisorResult(
            "succeeded",
            output=data.decode("utf-8", "replace")[-65536:],
            raw_path=str(raw),
            trajectory_path=str(trajectory) if trajectory_sha else None,
            session_path=session_path if trajectory_sha else None,
            response_sha256=hashlib.sha256(data).hexdigest(),
            trajectory_sha256=trajectory_sha,
            usage=usage,
        )


class CodexCliAgent(_BaseCliAgent):
    backend = "codex"

    def _command(self, request: AdvisorRequest, handle: Any) -> list[str]:
        command = [
            self.config.executable,
            *self.config.args,
            "exec",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--json",
            "--cd",
            str(handle.workdir),
        ]
        if request.output_schema is not None:
            schema_file = Path(handle.output) / "output_schema.json"
            schema_file.parent.mkdir(parents=True, exist_ok=True)
            schema_file.write_text(json.dumps(request.output_schema, sort_keys=True, indent=2) + "\n")
            command.extend(["--output-schema", str(schema_file)])
        command.append(request.prompt)
        return command


class CopilotCliAgent(_BaseCliAgent):
    backend = "copilot_cli"

    def _command(self, request: AdvisorRequest, handle: Any) -> list[str]:
        command = [
            self.config.executable,
            *self.config.args,
            "-p",
            request.prompt,
            "--no-color",
            "--output-format",
            "json",
            "--add-dir",
            str(handle.workdir),
        ]
        if handle.skills is not None:
            command.extend(["--add-dir", str(handle.skills)])
        return command


class KimiCodeCliAgent(_BaseCliAgent):
    backend = "kimi_code"

    def _env(self, handle: Any) -> dict[str, str]:
        env = super()._env(handle)
        env["KIMI_CODE_HOME"] = str(handle.home)
        return env

    def _command(self, request: AdvisorRequest, handle: Any) -> list[str]:
        command = [
            self.config.executable,
            *self.config.args,
            "-p",
            request.prompt,
            "--output-format",
            "stream-json",
        ]
        if handle.skills is not None:
            command.extend(["--skills-dir", str(handle.skills)])
        return command


def _latest_wire(home: Path) -> Path | None:
    files = sorted(home.rglob("wire.jsonl"), key=lambda item: item.stat().st_mtime, reverse=True)
    return files[0] if files else None


def agent_for(config: AgentConfig, endpoint: CliEndpointProfile | None = None):
    if config.backend == "codex":
        return CodexCliAgent(config, endpoint)
    if config.backend == "copilot_cli":
        return CopilotCliAgent(config, endpoint)
    if config.backend == "kimi_code":
        return KimiCodeCliAgent(config, endpoint)
    if config.backend == "openai_http":
        from .http import OpenAIHttpAgent

        return OpenAIHttpAgent(config, endpoint)
    raise AdvisorError(f"unsupported advisor backend: {config.backend!r}")


__getattr__ = renamed_attributes(
    __name__,
    {
        "CodexCliAdapter": "CodexCliAgent",
        "CopilotCliAdapter": "CopilotCliAgent",
        "KimiCodeCliAdapter": "KimiCodeCliAgent",
        "adapter_for": "agent_for",
    },
    globals(),
)
