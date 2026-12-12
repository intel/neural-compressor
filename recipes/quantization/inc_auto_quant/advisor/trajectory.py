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
from pathlib import Path
from typing import Any


class KimiTrajectoryAdapter:
    """Convert a Kimi Code ``wire.jsonl`` session into a small ATIF document."""

    def to_atif(self, path: str | Path, *, instruction: str | None = None) -> dict[str, Any] | None:
        source = Path(path)
        if not source.is_file():
            return None
        steps: list[dict[str, Any]] = []
        model = ""
        version = "wire"
        text: list[str] = []
        think: list[str] = []
        calls: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {"prompt_tokens": None, "completion_tokens": None, "cached_tokens": None}
        first_user = True

        def flush() -> None:
            nonlocal text, think, calls
            if not (text or think or calls):
                return
            step: dict[str, Any] = {"source": "agent", "content": "".join(text)}
            if think:
                step["reasoning_content"] = "".join(think)
            if calls:
                step["tool_calls"] = list(calls)
            steps.append(step)
            text, think, calls = [], [], []

        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "metadata":
                version = f"wire-{event.get('protocol_version', '')}"
            elif kind == "profile.bind":
                model = model or str(event.get("modelAlias") or "")
            elif kind == "context.append_message":
                message = event.get("message") or {}
                if message.get("role") == "user":
                    content = message.get("content")
                    if first_user and instruction is not None:
                        steps.append({"source": "user", "content": instruction})
                    else:
                        steps.append({"source": "user", "content": _text(content)})
                    first_user = False
            elif kind == "context.append_loop_event":
                event = event.get("event") or {}
                event_type = event.get("type")
                if event_type == "content.part":
                    part = event.get("part") or {}
                    if part.get("type") == "text":
                        text.append(str(part.get("text") or ""))
                    elif part.get("type") == "think":
                        think.append(str(part.get("think") or ""))
                elif event_type == "tool.call":
                    calls.append(
                        {
                            "tool_call_id": event.get("toolCallId"),
                            "name": event.get("name"),
                            "arguments": event.get("args"),
                        }
                    )
                elif event_type == "step.end":
                    usage = event.get("usage") or {}
                    if usage:
                        metrics = {
                            "prompt_tokens": usage.get("inputOther"),
                            "completion_tokens": usage.get("output"),
                            "cached_tokens": usage.get("inputCacheRead"),
                        }
                    flush()
        flush()
        if not steps:
            return None
        session_id = source.parent.parent.parent.name if source.parent.name == "main" else source.parent.name
        return {
            "schema_version": "ATIF/1.0",
            "session_id": session_id,
            "agent": {"name": "kimi-code", "version": version},
            "model": model or None,
            "steps": steps,
            "final_metrics": metrics,
        }


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content or "")


class CodexTrajectoryAdapter:
    """Convert ``codex exec --json`` JSONL output into an ATIF/1.0 document."""

    def to_atif(
        self,
        path: str | Path,
        *,
        instruction: str | None = None,
        model: str | None = None,
        version: str = "exec-json",
    ) -> dict[str, Any] | None:
        source = Path(path)
        if not source.is_file():
            return None
        steps: list[dict[str, Any]] = []
        session_id = source.parent.name
        reasoning: list[str] = []
        calls: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {"prompt_tokens": None, "completion_tokens": None, "cached_tokens": None}
        parsed_events = 0

        for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or "type" not in event:
                continue
            kind = event.get("type")
            if kind == "thread.started":
                parsed_events += 1
                session_id = str(event.get("thread_id") or session_id)
                if instruction is not None and not steps:
                    steps.append({"source": "user", "content": instruction})
            elif kind == "item.completed":
                parsed_events += 1
                if instruction is not None and not steps:
                    steps.append({"source": "user", "content": instruction})
                item = event.get("item") or {}
                item_type = item.get("type")
                if item_type == "reasoning":
                    reasoning.append(str(item.get("text") or ""))
                elif item_type == "command_execution":
                    calls.append(
                        {
                            "tool_call_id": item.get("id"),
                            "name": "bash",
                            "arguments": {"command": item.get("command")},
                            "output": item.get("aggregated_output"),
                            "exit_code": item.get("exit_code"),
                        }
                    )
                elif item_type == "agent_message":
                    step: dict[str, Any] = {"source": "agent", "content": str(item.get("text") or "")}
                    if reasoning:
                        step["reasoning_content"] = "\n".join(reasoning)
                    if calls:
                        step["tool_calls"] = list(calls)
                    steps.append(step)
                    reasoning, calls = [], []
            elif kind == "turn.completed":
                parsed_events += 1
                usage = event.get("usage") or {}
                if isinstance(usage, dict) and usage:
                    metrics = {
                        "prompt_tokens": usage.get("input_tokens"),
                        "completion_tokens": usage.get("output_tokens"),
                        "cached_tokens": usage.get("cached_input_tokens"),
                    }

        if reasoning or calls:
            step = {"source": "agent", "content": ""}
            if reasoning:
                step["reasoning_content"] = "\n".join(reasoning)
            if calls:
                step["tool_calls"] = list(calls)
            steps.append(step)

        if not parsed_events or not steps:
            return None
        return {
            "schema_version": "ATIF/1.0",
            "session_id": session_id,
            "agent": {"name": "codex", "version": version},
            "model": model,
            "steps": steps,
            "final_metrics": metrics,
        }


class CopilotTrajectoryAdapter:
    """Convert ``copilot -p --output-format json`` JSONL output into an ATIF/1.0 document."""

    def to_atif(
        self,
        path: str | Path,
        *,
        instruction: str | None = None,
        model: str | None = None,
        version: str = "json",
    ) -> dict[str, Any] | None:
        source = Path(path)
        if not source.is_file():
            return None
        steps: list[dict[str, Any]] = []
        session_id = source.parent.name
        resolved_model = model
        metrics: dict[str, Any] = {"prompt_tokens": None, "completion_tokens": None, "cached_tokens": None}
        parsed_events = 0

        for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or "type" not in event:
                continue
            kind = event.get("type")
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            if kind == "session.tools_updated":
                parsed_events += 1
                resolved_model = resolved_model or (str(data["model"]) if data.get("model") else None)
            elif kind == "user.message":
                parsed_events += 1
                content = instruction if (instruction is not None and not steps) else _text(data.get("content"))
                steps.append({"source": "user", "content": content})
            elif kind == "assistant.message":
                parsed_events += 1
                if instruction is not None and not steps:
                    steps.append({"source": "user", "content": instruction})
                step: dict[str, Any] = {"source": "agent", "content": _text(data.get("content"))}
                if data.get("reasoningText"):
                    step["reasoning_content"] = str(data["reasoningText"])
                tool_reqs = data.get("toolRequests") or []
                if isinstance(tool_reqs, list) and tool_reqs:
                    step["tool_calls"] = [
                        {
                            "tool_call_id": req.get("toolCallId"),
                            "name": req.get("name"),
                            "arguments": req.get("arguments"),
                        }
                        for req in tool_reqs
                        if isinstance(req, dict)
                    ]
                steps.append(step)
            elif kind == "result":
                parsed_events += 1
                session_id = str(event.get("sessionId") or session_id)
                usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
                if usage:
                    metrics = {
                        "prompt_tokens": usage.get("promptTokens", usage.get("input_tokens")),
                        "completion_tokens": usage.get("completionTokens", usage.get("output_tokens")),
                        "cached_tokens": usage.get("cachedTokens", usage.get("cached_tokens")),
                    }

        if not parsed_events or not steps:
            return None
        return {
            "schema_version": "ATIF/1.0",
            "session_id": session_id,
            "agent": {"name": "copilot-cli", "version": version},
            "model": resolved_model,
            "steps": steps,
            "final_metrics": metrics,
        }


class HttpTrajectoryAdapter:
    """Convert HTTP chat-completion messages and usage into an ATIF/1.0 document."""

    def to_atif(
        self,
        messages: list[dict[str, Any]],
        *,
        response_content: str,
        reasoning_content: str | None = None,
        session_id: str,
        model: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        steps: list[dict[str, Any]] = []
        for msg in messages:
            role = str(msg.get("role") or "user")
            source = "agent" if role == "assistant" else role
            steps.append({"source": source, "content": _text(msg.get("content"))})
        reply: dict[str, Any] = {"source": "agent", "content": response_content}
        if reasoning_content:
            reply["reasoning_content"] = reasoning_content
        steps.append(reply)
        usage_map = usage or {}
        return {
            "schema_version": "ATIF/1.0",
            "session_id": session_id,
            "agent": {"name": "openai-http", "version": "chat.completions"},
            "model": model,
            "steps": steps,
            "final_metrics": {
                "prompt_tokens": usage_map.get("prompt_tokens"),
                "completion_tokens": usage_map.get("completion_tokens"),
                "cached_tokens": (
                    (usage_map.get("prompt_tokens_details") or {}).get("cached_tokens")
                    if isinstance(usage_map.get("prompt_tokens_details"), dict)
                    else usage_map.get("cached_tokens")
                ),
            },
        }


class TrajectoryWriter:
    def write(self, path: str | Path, trajectory: dict[str, Any]) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(trajectory, sort_keys=True, indent=2) + "\n").encode()
        target.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
