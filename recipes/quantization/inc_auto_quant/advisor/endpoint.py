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

"""Configure CLI advisors to an OpenAI-compatible endpoint.

This follows the deployment style of ``agent_usages``: the CLI owns the
protocol and tool loop, while this module provisions its isolated home/config.
The endpoint key is read from an environment variable and is never stored in
the profile JSON or artifact manifest.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .base import AdvisorError, redact_env


@dataclass(frozen=True)
class CliEndpointProfile:
    backend: str
    base_url: str
    model: str
    api_key_env: str | None = None
    provider_name: str = "inc"
    wire_api: str = "responses"
    provider_type: str = "openai"
    max_context_size: int = 262144
    max_prompt_tokens: int | None = None
    max_output_tokens: int | None = None
    effort: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self):
        if self.backend not in {"codex", "copilot_cli", "kimi_code", "openai_http"}:
            raise AdvisorError(f"unsupported endpoint backend: {self.backend!r}")
        if not self.base_url.startswith(("http://", "https://")):
            raise AdvisorError("endpoint base_url must be http(s)")
        if not self.model:
            raise AdvisorError("endpoint model is required")
        if self.wire_api not in {"responses", "completions"}:
            raise AdvisorError("wire_api must be responses or completions")
        if self.provider_type not in {"openai", "openai_responses", "anthropic"}:
            raise AdvisorError("unsupported provider_type")
        if self.max_context_size < 1:
            raise AdvisorError("max_context_size must be positive")
        if self.api_key_env is not None and "=" in self.api_key_env:
            raise AdvisorError("api_key_env must be an environment variable name")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "backend": self.backend,
            "base_url": self.base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "provider_name": self.provider_name,
            "wire_api": self.wire_api,
            "provider_type": self.provider_type,
            "max_context_size": self.max_context_size,
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_output_tokens": self.max_output_tokens,
            "effort": self.effort,
            "extra_env": redact_env(self.extra_env),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CliEndpointProfile":
        return cls(
            backend=data["backend"],
            base_url=data["base_url"],
            model=data["model"],
            api_key_env=data.get("api_key_env"),
            provider_name=data.get("provider_name", "inc"),
            wire_api=data.get("wire_api", "responses"),
            provider_type=data.get("provider_type", "openai"),
            max_context_size=data.get("max_context_size", 262144),
            max_prompt_tokens=data.get("max_prompt_tokens"),
            max_output_tokens=data.get("max_output_tokens"),
            effort=data.get("effort"),
            extra_env=dict(data.get("extra_env", {})),
            schema_version=data.get("schema_version", 1),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CliEndpointProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def resolve_api_key(self, environ: Mapping[str, str] | None = None) -> str:
        return self._key(environ)

    def _key(self, environ: Mapping[str, str] | None = None) -> str:
        environ = environ or os.environ
        if self.api_key_env is None:
            return "EMPTY"
        value = environ.get(self.api_key_env)
        if not value:
            raise AdvisorError(f"endpoint API key environment variable is unset: {self.api_key_env}")
        return value

    def env(self, environ: Mapping[str, str] | None = None) -> dict[str, str]:
        if self.backend == "copilot_cli":
            values = {
                "COPILOT_PROVIDER_BASE_URL": self.base_url,
                "COPILOT_MODEL": self.model,
                "COPILOT_PROVIDER_WIRE_API": self.wire_api,
                "COPILOT_PROVIDER_TYPE": self.provider_type,
                "COPILOT_PROVIDER_API_KEY": self._key(environ),
            }
            if self.max_prompt_tokens is not None:
                values["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"] = str(self.max_prompt_tokens)
            if self.max_output_tokens is not None:
                values["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"] = str(self.max_output_tokens)
            values.update(self.extra_env)
            return values
        return dict(self.extra_env)

    def provision(self, handle: Any, *, environ: Mapping[str, str] | None = None) -> None:
        if self.backend != "codex" and self.backend != "kimi_code":
            return
        if self.backend == "codex":
            directory = Path(handle.home) / ".codex"
            directory.mkdir(parents=True, exist_ok=True)
            directory.chmod(0o700)
            path = directory / "config.toml"
            text = (
                f"model = {json.dumps(self.model)}\n"
                f"model_provider = {json.dumps(self.provider_name)}\n"
                'approval_policy = "never"\n'
                "\n"
                f"[model_providers.{self.provider_name}]\n"
                f"name = {json.dumps(self.provider_name)}\n"
                f"base_url = {json.dumps(self.base_url)}\n"
                f"wire_api = {json.dumps(self.wire_api)}\n"
                f"api_key = {json.dumps(self._key(environ))}\n"
            )
        else:
            directory = Path(handle.home)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "config.toml"
            provider_type = "openai_responses" if self.wire_api == "responses" else "openai"
            lines = [
                f"default_model = {json.dumps(self.model)}",
                "",
                f"[providers.{self.provider_name}]",
                f"type = {json.dumps(provider_type)}",
                f"base_url = {json.dumps(self.base_url)}",
                f"api_key = {json.dumps(self._key(environ))}",
                "",
                f"[models.{json.dumps(self.model)}]",
                f"provider = {json.dumps(self.provider_name)}",
                f"model = {json.dumps(self.model)}",
                f"max_context_size = {self.max_context_size}",
                'capabilities = ["thinking", "tool_use"]',
            ]
            if self.effort:
                lines.extend([f"default_effort = {json.dumps(self.effort)}"])
            text = "\n".join(lines) + "\n"
        path.write_text(text, encoding="utf-8")
        path.chmod(0o600)


def load_endpoint_profile(path: str | Path | None) -> CliEndpointProfile | None:
    if path is None:
        return None
    return CliEndpointProfile.load(path)
