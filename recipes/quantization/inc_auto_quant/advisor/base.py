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
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol


class AdvisorError(RuntimeError):
    pass


_SENSITIVE_ENV_TOKENS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH", "CREDENTIAL")
_SUPPORTED_BACKENDS = {"codex", "copilot_cli", "kimi_code", "openai_http"}
_SUPPORTED_ROLES = {"analysis", "evaluation", "repair"}


def redact_env(env: Mapping[str, str]) -> dict[str, str]:
    sanitized: dict[str, str] = {}
    for key, value in env.items():
        upper = str(key).upper()
        text = str(value)
        if text and any(token in upper for token in _SENSITIVE_ENV_TOKENS):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
            sanitized[str(key)] = f"<redacted:{digest}>"
        else:
            sanitized[str(key)] = text
    return sanitized


@dataclass(frozen=True)
class AgentConfig:
    backend: str
    executable: str = "openai_http"
    model: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.backend not in _SUPPORTED_BACKENDS:
            raise AdvisorError(f"unsupported advisor backend: {self.backend!r}")
        if not self.executable:
            raise AdvisorError("advisor executable is required")

    def identity(self, *, version: str = "unknown", config: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return {
            "name": self.backend,
            "version": version,
            "model": self.model,
            "config_sha256": _sha(config or self.to_dict()),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "executable": self.executable,
            "model": self.model,
            "args": list(self.args),
            "env": redact_env(self.env),
        }


@dataclass(frozen=True)
class AgentPreflight:
    backend: str
    executable: str
    version: str
    available: bool
    detail: str


@dataclass(frozen=True)
class AdvisorRequest:
    role: str
    prompt: str
    model: str | None = None
    evidence_paths: tuple[str, ...] = ()
    skills_dir: Path | None = None
    timeout_s: int = 900
    request_sha256: str = ""
    schema_version: int = 1
    output_schema: dict[str, Any] | None = None

    def __post_init__(self):
        if self.role not in _SUPPORTED_ROLES:
            raise AdvisorError(f"unsupported advisor role: {self.role!r}")
        if not self.prompt:
            raise AdvisorError("advisor prompt is required")
        if self.timeout_s < 1:
            raise AdvisorError("advisor timeout must be positive")

    @classmethod
    def create(
        cls,
        *,
        role: str,
        prompt: str,
        model: str | None = None,
        evidence_paths: tuple[str, ...] | list[str] = (),
        skills_dir: str | Path | None = None,
        timeout_s: int = 900,
        output_schema: Mapping[str, Any] | None = None,
    ) -> "AdvisorRequest":
        request = cls(
            role=role,
            prompt=prompt,
            model=model,
            evidence_paths=tuple(evidence_paths),
            skills_dir=Path(skills_dir) if skills_dir is not None else None,
            timeout_s=timeout_s,
            output_schema=dict(output_schema) if output_schema is not None else None,
        )
        return cls(**{**request.__dict__, "request_sha256": _sha(request.to_dict(include_sha=False))})

    def to_dict(self, *, include_sha: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": self.schema_version,
            "role": self.role,
            "prompt": self.prompt,
            "model": self.model,
            "evidence_paths": list(self.evidence_paths),
            "skills_dir": str(self.skills_dir) if self.skills_dir is not None else None,
            "timeout_s": self.timeout_s,
        }
        if self.output_schema is not None:
            data["output_schema"] = self.output_schema
        if include_sha:
            data["request_sha256"] = self.request_sha256
        return data


@dataclass(frozen=True)
class AdvisorResult:
    status: str
    output: str | None = None
    raw_path: str | None = None
    trajectory_path: str | None = None
    session_path: str | None = None
    response_sha256: str | None = None
    trajectory_sha256: str | None = None
    error: str | None = None
    usage: dict[str, Any] | None = None

    def __post_init__(self):
        if self.status not in {"succeeded", "failed", "timeout", "rejected"}:
            raise AdvisorError(f"unsupported advisor result status: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "output": self.output,
            "raw_path": self.raw_path,
            "trajectory_path": self.trajectory_path,
            "session_path": self.session_path,
            "response_sha256": self.response_sha256,
            "trajectory_sha256": self.trajectory_sha256,
            "error": self.error,
        }
        if self.usage is not None:
            data["usage"] = dict(self.usage)
        return data


class AdvisorAgent(Protocol):
    def preflight(self) -> AgentPreflight: ...

    def run(self, request: AdvisorRequest, *, environment: Any) -> AdvisorResult: ...


@dataclass
class AdvisorJobConfig:
    invocation_id: str
    role: str
    agent: AgentConfig
    request_sha256: str
    timeout_s: int = 900
    max_attempts: int = 1
    plan_id: str = "0" * 64
    execution_id: str = "0" * 64
    attempt: int = 1
    environment_profile: str = "isolated_workspace"


@dataclass(frozen=True)
class AdvisorJobResult:
    invocation_id: str
    status: str
    response_sha256: str | None
    trajectory_sha256: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "invocation_id": self.invocation_id,
            "status": self.status,
            "response_sha256": self.response_sha256,
            "trajectory_sha256": self.trajectory_sha256,
            "error": self.error,
        }


@dataclass(frozen=True)
class AdvisorInvocation:
    invocation_id: str
    role: str
    request_sha256: str
    response_sha256: str | None
    plan_id: str
    execution_id: str
    attempt: int
    agent: dict[str, Any]
    environment_profile: str
    status: str
    trajectory_sha256: str | None
    validation: dict[str, Any]
    cost: dict[str, Any]
    error: str | None
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "invocation_id": self.invocation_id,
            "role": self.role,
            "request_sha256": self.request_sha256,
            "response_sha256": self.response_sha256,
            "plan_id": self.plan_id,
            "execution_id": self.execution_id,
            "attempt": self.attempt,
            "agent": dict(self.agent),
            "environment_profile": self.environment_profile,
            "status": self.status,
            "trajectory_sha256": self.trajectory_sha256,
            "validation": dict(self.validation),
            "cost": dict(self.cost),
            "error": self.error,
        }


class AdvisorJob:
    def __init__(self, config: AdvisorJobConfig, root: str | Path):
        self.config = config
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.root / "invocation.lock"

    def run(self, agent: AdvisorAgent, request: AdvisorRequest, *, environment: Any) -> AdvisorJobResult:
        if request.request_sha256 != self.config.request_sha256:
            raise AdvisorError("request hash does not match the job")
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return AdvisorJobResult(self.config.invocation_id, "rejected", None, None, "invocation is already running")
        os.close(fd)
        preflight = agent.preflight()
        if not preflight.available:
            result = AdvisorJobResult(self.config.invocation_id, "rejected", None, None, preflight.detail)
            self._write(result)
            self.lock_path.unlink(missing_ok=True)
            return result
        last = None
        for _ in range(self.config.max_attempts):
            last = agent.run(request, environment=environment)
            if last.status == "succeeded":
                break
            if last.status == "rejected":
                break
        result = AdvisorJobResult(
            self.config.invocation_id,
            last.status if last is not None else "failed",
            last.response_sha256 if last is not None else None,
            last.trajectory_sha256 if last is not None else None,
            last.error if last is not None else "advisor did not run",
        )
        self._write(result)
        self.lock_path.unlink(missing_ok=True)
        return result

    def _write(self, result: AdvisorJobResult) -> None:
        job_payload = asdict(self.config)
        job_payload["agent"] = self.config.agent.to_dict()
        (self.root / "job.json").write_text(json.dumps(job_payload, sort_keys=True, indent=2) + "\n")
        (self.root / "result.json").write_text(json.dumps(result.to_dict(), sort_keys=True, indent=2) + "\n")


def _sha(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(data).hexdigest()


def skills_sha256(path: str | Path | None) -> str | None:
    if path is None:
        return None
    root = Path(path)
    if not root.is_dir():
        raise AdvisorError(f"skills directory not found: {root}")
    digest = hashlib.sha256()
    for item in sorted(root.rglob("*")):
        if item.is_file():
            digest.update(item.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            digest.update(item.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def new_invocation_id() -> str:
    return uuid.uuid4().hex[:24]
