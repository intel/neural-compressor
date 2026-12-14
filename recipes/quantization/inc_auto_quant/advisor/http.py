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
"""Direct OpenAI-compatible HTTP chat-completions advisor transport.

Provides low-latency structured JSON Schema output without requiring a local
agent CLI installation, while keeping API keys strictly in environment memory
and writing redacted raw HTTP evidence plus an ATIF/1.0 trajectory.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from inc_auto_quant._compat import renamed_attributes

from .base import AdvisorError, AdvisorRequest, AdvisorResult, AgentConfig, AgentPreflight
from .endpoint import CliEndpointProfile
from .trajectory import HttpTrajectoryAdapter, TrajectoryWriter

HttpTransport = Callable[[str, dict[str, str], dict[str, Any], int], dict[str, Any]]


def _default_http_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: int,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise AdvisorError("HTTP advisor response must be a JSON object")
    return parsed


class OpenAIHttpAgent:
    """``AdvisorAgent`` that calls an OpenAI-compatible ``/chat/completions`` endpoint."""

    backend = "openai_http"

    def __init__(
        self,
        config: AgentConfig,
        endpoint: CliEndpointProfile | None = None,
        *,
        transport: HttpTransport | None = None,
        system_prompt: str | None = None,
    ):
        self.config = config
        self.endpoint = endpoint
        self._transport = transport or _default_http_transport
        self.system_prompt = system_prompt or (
            "You are a deterministic quantization and serving engineering advisor. "
            "Respond with a single valid JSON object matching the requested schema."
        )

    def _base_url(self) -> str:
        if self.endpoint is not None:
            return self.endpoint.base_url.rstrip("/")
        if self.config.executable.startswith(("http://", "https://")):
            return self.config.executable.rstrip("/")
        env_url = self._raw_environ().get("OPENAI_BASE_URL")
        if env_url and env_url.startswith(("http://", "https://")):
            return env_url.rstrip("/")
        raise AdvisorError("OpenAIHttpAgent requires an http(s) base_url via CliEndpointProfile or AgentConfig")

    def _model(self, request: AdvisorRequest | None = None) -> str:
        if request is not None and request.model:
            return request.model
        if self.endpoint is not None and self.endpoint.model:
            return self.endpoint.model
        if self.config.model:
            return self.config.model
        raise AdvisorError("OpenAIHttpAgent requires a model name")

    def _raw_environ(self) -> dict[str, str]:
        return {**os.environ, **self.config.env}

    def _api_key(self) -> str:
        environ = self._raw_environ()
        if self.endpoint is not None:
            return self.endpoint.resolve_api_key(environ)
        return environ.get("OPENAI_API_KEY") or "EMPTY"

    def preflight(self) -> AgentPreflight:
        try:
            base_url = self._base_url()
            model = self._model()
            _ = self._api_key()
        except AdvisorError as exc:
            return AgentPreflight(self.backend, self.config.executable, "http-v1", False, str(exc))
        return AgentPreflight(self.backend, base_url, "http-v1", True, f"ready ({model})")

    def run(self, request: AdvisorRequest, *, environment: Any) -> AdvisorResult:
        handle = environment.prepare(request)
        raw_path = Path(handle.output) / "raw" / "http_exchange.json"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            base_url = self._base_url()
            model = self._model(request)
            api_key = self._api_key()
        except AdvisorError as exc:
            return AdvisorResult("rejected", raw_path=str(raw_path), error=str(exc))

        url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": request.prompt},
        ]
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
        }
        if self.endpoint is not None and self.endpoint.max_output_tokens is not None:
            payload["max_tokens"] = self.endpoint.max_output_tokens
        if request.output_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{request.role}_advice",
                    "strict": False,
                    "schema": request.output_schema,
                },
            }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        try:
            try:
                response = self._transport(url, headers, payload, request.timeout_s)
            except urllib.error.HTTPError as exc:
                if exc.code == 400 and "response_format" in payload:
                    fallback_payload = dict(payload)
                    fallback_payload["response_format"] = {"type": "json_object"}
                    payload = fallback_payload
                    response = self._transport(url, headers, payload, request.timeout_s)
                else:
                    raise
        except (TimeoutError, socket.timeout) as exc:
            return AdvisorResult("timeout", raw_path=str(raw_path), error=f"HTTP advisor timed out: {exc}")
        except urllib.error.URLError as exc:
            if isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)):
                return AdvisorResult("timeout", raw_path=str(raw_path), error=f"HTTP advisor timed out: {exc}")
            return AdvisorResult("failed", raw_path=str(raw_path), error=f"HTTP advisor request failed: {exc}")
        except Exception as exc:
            return AdvisorResult("failed", raw_path=str(raw_path), error=f"HTTP advisor error: {exc}")

        redacted_exchange = {
            "url": url,
            "request": payload,
            "response": response,
        }
        raw_bytes = (json.dumps(redacted_exchange, sort_keys=True, indent=2) + "\n").encode("utf-8")
        raw_path.write_bytes(raw_bytes)
        response_sha = hashlib.sha256(raw_bytes).hexdigest()

        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            return AdvisorResult(
                "failed",
                output=json.dumps(response),
                raw_path=str(raw_path),
                response_sha256=response_sha,
                error="HTTP advisor response contained no choices",
            )
        first_msg = (choices[0] or {}).get("message") or {}
        content = first_msg.get("content")
        if isinstance(content, list):
            content_text = "".join(
                str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in content
            )
        else:
            content_text = str(content or "")
        reasoning = first_msg.get("reasoning_content") or first_msg.get("reasoning")
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else None

        trajectory_path = Path(handle.output) / "trajectory.json"
        atif = HttpTrajectoryAdapter().to_atif(
            messages,
            response_content=content_text,
            reasoning_content=str(reasoning) if reasoning else None,
            session_id=str(response.get("id") or handle.output.parent.name),
            model=str(response.get("model") or model),
            usage=usage,
        )
        trajectory_sha = TrajectoryWriter().write(trajectory_path, atif)
        normalized_usage = atif.get("final_metrics")

        return AdvisorResult(
            "succeeded",
            output=content_text,
            raw_path=str(raw_path),
            trajectory_path=str(trajectory_path),
            session_path=str(raw_path),
            response_sha256=response_sha,
            trajectory_sha256=trajectory_sha,
            usage=normalized_usage if isinstance(normalized_usage, dict) else None,
        )


__getattr__ = renamed_attributes(
    __name__,
    {
        "DirectOpenAIAdvisor": "OpenAIHttpAgent",
    },
    globals(),
)
