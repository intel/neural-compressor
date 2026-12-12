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

"""Optional Harbor sandbox integration.

Harbor is never imported at module import time and is never required by the
default advisor path. A caller either injects a Harbor-compatible environment
and agent or receives ``HarborUnavailable``.
"""

import asyncio
import hashlib
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from inc_auto_quant.advisor.base import (
    AdvisorError,
    AdvisorRequest,
    AdvisorResult,
    AgentPreflight,
)
from inc_auto_quant.advisor.environment import EnvironmentHandle


class HarborUnavailable(AdvisorError):
    pass


@dataclass
class WarmSandboxPool:
    """Small generic warm pool; it does not own Harbor lifecycle itself."""

    factory: Callable[[], Any]
    max_size: int = 1
    _items: list[Any] = field(default_factory=list)

    def acquire(self) -> Any:
        if self._items:
            return self._items.pop()
        return self.factory()

    def release(self, item: Any) -> None:
        if len(self._items) < self.max_size:
            self._items.append(item)

    def close(self, close: Callable[[Any], None] | None = None) -> None:
        for item in self._items:
            if close is not None:
                close(item)
        self._items.clear()


class HarborSandboxEnvironment:
    """Adapter over an injected Harbor ``BaseEnvironment``-compatible object."""

    def __init__(
        self,
        sandbox: Any | None,
        *,
        base: str | Path,
        invocation_id: str,
        warm_pool: WarmSandboxPool | None = None,
    ):
        if sandbox is None:
            raise HarborUnavailable(
                "Harbor sandbox requires an injected Harbor BaseEnvironment; install/configure Harbor explicitly (PR10)"
            )
        self.sandbox = sandbox
        self.base = Path(base) / invocation_id
        self.warm_pool = warm_pool
        self._handle: EnvironmentHandle | None = None

    def prepare(self, request: AdvisorRequest) -> EnvironmentHandle:
        if self._handle is not None:
            return self._handle
        output = self.base / "output"
        evidence = self.base / "evidence"
        home = self.base / "home"
        workdir = self.base / "workdir"
        for path in (output, evidence, home, workdir):
            path.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(request.evidence_paths):
            source = Path(item).expanduser()
            if source.is_file():
                target = evidence / f"{index:03d}-{source.name}"
                target.write_bytes(source.read_bytes())
                target.chmod(0o444)
        self._handle = EnvironmentHandle(
            root=self.base,
            workdir=workdir,
            home=home,
            output=output,
            evidence=evidence,
            skills=Path(request.skills_dir) if request.skills_dir is not None else None,
            skills_sha256=None,
        )
        return self._handle

    def output_dir(self) -> Path:
        if self._handle is None:
            raise HarborUnavailable("Harbor environment is not prepared")
        return self._handle.output

    def close(self) -> None:
        self._handle = None


class HarborAgentAdapter:
    """Run a supplied Harbor ``BaseAgent`` against a supplied Harbor environment."""

    def __init__(self, agent: Any, *, backend: str = "kimi_code"):
        if agent is None:
            raise HarborUnavailable("Harbor agent is required")
        self.agent = agent
        self.backend = backend

    def preflight(self) -> AgentPreflight:
        version = self.agent.version() if hasattr(self.agent, "version") else "unknown"
        return AgentPreflight(self.backend, type(self.agent).__name__, str(version), True, "injected Harbor agent")

    def run(self, request: AdvisorRequest, *, environment: Any) -> AdvisorResult:
        if not isinstance(environment, HarborSandboxEnvironment):
            return AdvisorResult("rejected", error="HarborAgentAdapter requires HarborSandboxEnvironment")
        handle = environment.prepare(request)
        sandbox = environment.sandbox
        context = _context(request)
        try:
            _run_async(_run_agent(self.agent, request.prompt, sandbox, context))
        except Exception as exc:  # noqa: BLE001 - report the agent failure, never hide it
            return AdvisorResult("failed", output=str(exc), error=f"{type(exc).__name__}: {exc}")
        output = handle.output / "agent-output.txt"
        output.write_text(getattr(context, "text", "") or "")
        trajectory = None
        for candidate in ("trajectory.json", "atif.json"):
            path = handle.output / candidate
            if path.is_file():
                trajectory = str(path)
                break
        return AdvisorResult(
            "succeeded",
            output=output.read_text(),
            raw_path=str(output),
            trajectory_path=trajectory,
            trajectory_sha256=hashlib.sha256(Path(trajectory).read_bytes()).hexdigest() if trajectory else None,
        )


def _context(request: AdvisorRequest):
    try:
        from harbor.models.agent.context import AgentContext
    except ImportError:
        return _FallbackContext()
    return AgentContext(metadata={"prompt": request.prompt})


class _FallbackContext:
    text: str = ""


async def _run_agent(agent: Any, prompt: str, sandbox: Any, context: Any) -> None:
    setup = getattr(agent, "setup", None)
    if setup is not None:
        result = setup(sandbox)
        if inspect.isawaitable(result):
            await result
    run = getattr(agent, "run", None)
    if run is None:
        raise HarborUnavailable("Harbor agent has no run method")
    result = run(prompt, sandbox, context)
    if inspect.isawaitable(result):
        await result


def _run_async(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise HarborUnavailable("HarborAgentAdapter.run cannot be called inside an active event loop")
