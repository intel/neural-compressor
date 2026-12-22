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

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .base import AdvisorError, AdvisorRequest, skills_sha256


@dataclass(frozen=True)
class EnvironmentHandle:
    root: Path
    workdir: Path
    home: Path
    output: Path
    evidence: Path
    skills: Path | None
    skills_sha256: str | None


class AdvisorEnvironment(Protocol):
    def prepare(self, request: AdvisorRequest) -> EnvironmentHandle: ...

    def output_dir(self) -> Path: ...

    def close(self) -> None: ...


def _read_only(path: Path) -> None:
    for item in sorted(path.rglob("*"), reverse=True):
        if item.is_file():
            item.chmod(0o444)
        elif item.is_dir():
            item.chmod(0o555)


class IsolatedWorkspaceEnvironment:
    def __init__(self, base: str | Path, invocation_id: str):
        self.base = Path(base) / invocation_id
        self._handle: EnvironmentHandle | None = None

    def prepare(self, request: AdvisorRequest) -> EnvironmentHandle:
        if self._handle is not None:
            return self._handle
        workdir = self.base / "workdir"
        home = self.base / "home"
        output = self.base / "output"
        evidence = self.base / "evidence"
        skills = self.base / "skills"
        for path in (workdir, home, output, evidence, skills):
            path.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(request.evidence_paths):
            source = Path(item).expanduser()
            if not source.is_file():
                raise AdvisorError(f"advisor evidence is not a file: {source}")
            target = evidence / f"{index:03d}-{source.name}"
            shutil.copy2(source, target)
            target.chmod(0o444)
        skills_hash = None
        if request.skills_dir is not None:
            source = Path(request.skills_dir)
            if not source.is_dir():
                raise AdvisorError(f"advisor skills directory not found: {source}")
            shutil.copytree(source, skills, dirs_exist_ok=True)
            _read_only(skills)
            skills_hash = skills_sha256(skills)
        _read_only(evidence)
        workdir.chmod(0o555)
        self._handle = EnvironmentHandle(
            root=self.base,
            workdir=workdir,
            home=home,
            output=output,
            evidence=evidence,
            skills=skills if request.skills_dir is not None else None,
            skills_sha256=skills_hash,
        )
        return self._handle

    def output_dir(self) -> Path:
        if self._handle is None:
            raise AdvisorError("environment is not prepared")
        return self._handle.output

    def close(self) -> None:
        if self._handle is not None:
            for path in (self._handle.workdir, self._handle.evidence):
                if path.exists():
                    path.chmod(0o755)
            if self._handle.skills is not None and self._handle.skills.exists():
                self._handle.skills.chmod(0o755)
        self._handle = None


class LocalRestrictedEnvironment:
    """Lowest-cost profile: no copy and no sandbox; evidence paths are reported as-is."""

    def __init__(self, base: str | Path, invocation_id: str):
        self.base = Path(base) / invocation_id
        self._handle: EnvironmentHandle | None = None

    def prepare(self, request: AdvisorRequest) -> EnvironmentHandle:
        if self._handle is not None:
            return self._handle
        output = self.base / "output"
        output.mkdir(parents=True, exist_ok=True)
        self._handle = EnvironmentHandle(
            root=self.base,
            workdir=self.base,
            home=Path.home(),
            output=output,
            evidence=Path("."),
            skills=Path(request.skills_dir) if request.skills_dir is not None else None,
            skills_sha256=skills_sha256(request.skills_dir) if request.skills_dir is not None else None,
        )
        return self._handle

    def output_dir(self) -> Path:
        if self._handle is None:
            raise AdvisorError("environment is not prepared")
        return self._handle.output

    def close(self) -> None:
        self._handle = None
