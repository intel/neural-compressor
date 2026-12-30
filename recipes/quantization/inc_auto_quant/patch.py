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
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from inc_auto_quant.contracts import config_sha256


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class PatchProposal:
    proposal_id: str
    patch_path: str
    patch_sha256: str
    base_revision: str
    files: tuple[str, ...] = ()
    rationale: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    action_sha256: str = ""
    schema_version: int = 1

    def __post_init__(self):
        if not self.proposal_id or not self.base_revision:
            raise PatchError("patch proposal needs an id and base revision")
        if len(self.patch_sha256) != 64:
            raise PatchError("patch_sha256 must be a 64-character hex digest")
        expected = patch_action_sha256(self.patch_sha256, self.base_revision)
        if self.action_sha256 and self.action_sha256 != expected:
            raise PatchError("patch action hash does not match the proposal")
        object.__setattr__(self, "action_sha256", expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "proposal_id": self.proposal_id,
            "patch_path": self.patch_path,
            "patch_sha256": self.patch_sha256,
            "base_revision": self.base_revision,
            "files": list(self.files),
            "rationale": self.rationale,
            "evidence": dict(self.evidence),
            "action_sha256": self.action_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PatchProposal":
        return cls(
            proposal_id=str(data["proposal_id"]),
            patch_path=str(data["patch_path"]),
            patch_sha256=str(data["patch_sha256"]),
            base_revision=str(data["base_revision"]),
            files=tuple(data.get("files", ())),
            rationale=str(data.get("rationale", "")),
            evidence=dict(data.get("evidence") or {}),
            action_sha256=str(data.get("action_sha256", "")),
            schema_version=int(data.get("schema_version", 1)),
        )


def patch_action_sha256(patch_sha256: str, base_revision: str) -> str:
    return config_sha256({"kind": "apply_reviewed_patch", "patch_sha256": patch_sha256, "base_revision": base_revision})


def load_patch_proposal(
    path: str | Path,
    *,
    proposal_id: str,
    base_revision: str,
    files: Sequence[str] = (),
    rationale: str = "",
    evidence: dict[str, Any] | None = None,
) -> PatchProposal:
    patch = Path(path)
    if not patch.is_file():
        raise PatchError(f"patch file not found: {patch}")
    data = patch.read_bytes()
    return PatchProposal(
        proposal_id=proposal_id,
        patch_path=str(patch),
        patch_sha256=hashlib.sha256(data).hexdigest(),
        base_revision=base_revision,
        files=tuple(files),
        rationale=rationale,
        evidence=dict(evidence or {}),
    )


@dataclass(frozen=True)
class PatchApproval:
    action_sha256: str
    approved: bool
    approved_by: str = ""
    approved_at: str | None = None


@dataclass(frozen=True)
class PatchVerification:
    status: str
    proposal_id: str
    patch_sha256: str
    worktree: str | None = None
    patch_diff_sha256: str | None = None
    checks: tuple[dict[str, Any], ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "proposal_id": self.proposal_id,
            "patch_sha256": self.patch_sha256,
            "worktree": self.worktree,
            "patch_diff_sha256": self.patch_diff_sha256,
            "checks": [dict(item) for item in self.checks],
            "error": self.error,
        }


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        raise PatchError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result


class PatchExecutor:
    """Apply a patch only in a temporary git worktree, never in the main repo."""

    def __init__(self, *, timeout_s: float = 600):
        self.timeout_s = timeout_s

    def execute(
        self,
        proposal: PatchProposal,
        *,
        repo: str | Path,
        approval: PatchApproval | None,
        test_commands: Sequence[Sequence[str]] = (),
        worktree_root: str | Path | None = None,
    ) -> PatchVerification:
        if approval is None or not approval.approved or approval.action_sha256 != proposal.action_sha256:
            return PatchVerification(
                "rejected", proposal.proposal_id, proposal.patch_sha256, error="patch is not approved"
            )
        return self.verify(
            proposal,
            repo=repo,
            test_commands=test_commands,
            worktree_root=worktree_root,
        )

    def verify(
        self,
        proposal: PatchProposal,
        *,
        repo: str | Path,
        test_commands: Sequence[Sequence[str]] = (),
        worktree_root: str | Path | None = None,
    ) -> PatchVerification:
        repo = Path(repo).expanduser().resolve()
        patch = Path(proposal.patch_path).expanduser().resolve()
        if not patch.is_file() or hashlib.sha256(patch.read_bytes()).hexdigest() != proposal.patch_sha256:
            return PatchVerification("failed", proposal.proposal_id, proposal.patch_sha256, error="patch hash mismatch")
        if _git(repo, "rev-parse", "--is-inside-work-tree", check=False).returncode != 0:
            return PatchVerification("failed", proposal.proposal_id, proposal.patch_sha256, error="not a git worktree")
        if _git(repo, "cat-file", "-e", f"{proposal.base_revision}^{{commit}}", check=False).returncode != 0:
            return PatchVerification(
                "failed", proposal.proposal_id, proposal.patch_sha256, error="base revision missing"
            )
        root = Path(worktree_root or tempfile.mkdtemp(prefix="inc-patch-"))
        root.mkdir(parents=True, exist_ok=True)
        worktree = root / f"wt-{proposal.proposal_id}"
        if worktree.exists():
            shutil.rmtree(worktree)
        checks = []
        try:
            _git(repo, "worktree", "add", "--detach", str(worktree), proposal.base_revision)
            _git(worktree, "apply", "--check", str(patch))
            _git(worktree, "apply", str(patch))
            for command in test_commands:
                result = subprocess.run(
                    list(command),
                    cwd=worktree,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
                checks.append(
                    {
                        "command": list(command),
                        "returncode": result.returncode,
                        "stdout": result.stdout[-8192:],
                        "stderr": result.stderr[-8192:],
                    }
                )
                if result.returncode != 0:
                    raise PatchError(f"verification command failed: {command[0]}")
            diff = subprocess.run(
                ["git", "-C", str(worktree), "diff", "--binary"],
                capture_output=True,
                check=False,
            ).stdout
            return PatchVerification(
                "applied",
                proposal.proposal_id,
                proposal.patch_sha256,
                worktree=str(worktree),
                patch_diff_sha256=hashlib.sha256(diff).hexdigest(),
                checks=tuple(checks),
            )
        except (PatchError, OSError, subprocess.SubprocessError) as exc:
            return PatchVerification(
                "failed",
                proposal.proposal_id,
                proposal.patch_sha256,
                worktree=str(worktree),
                checks=tuple(checks),
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            _git(repo, "worktree", "remove", "--force", str(worktree), check=False)
            _git(repo, "worktree", "prune", check=False)

    def materialize(
        self,
        proposal: PatchProposal,
        *,
        repo: str | Path,
        approval: PatchApproval | None,
        dest_worktree: str | Path,
        test_commands: Sequence[Sequence[str]] = (),
    ) -> PatchVerification:
        """Materialize an approved patch into an isolated detached git worktree without touching the main repo."""
        if approval is None or not approval.approved or approval.action_sha256 != proposal.action_sha256:
            return PatchVerification(
                "rejected",
                proposal.proposal_id,
                proposal.patch_sha256,
                error="patch is not approved for materialization",
            )
        repo = Path(repo).expanduser().resolve()
        patch = Path(proposal.patch_path).expanduser().resolve()
        if not patch.is_file() or hashlib.sha256(patch.read_bytes()).hexdigest() != proposal.patch_sha256:
            return PatchVerification("failed", proposal.proposal_id, proposal.patch_sha256, error="patch hash mismatch")
        if _git(repo, "rev-parse", "--is-inside-work-tree", check=False).returncode != 0:
            return PatchVerification("failed", proposal.proposal_id, proposal.patch_sha256, error="not a git worktree")
        if _git(repo, "cat-file", "-e", f"{proposal.base_revision}^{{commit}}", check=False).returncode != 0:
            return PatchVerification(
                "failed", proposal.proposal_id, proposal.patch_sha256, error="base revision missing"
            )
        dest = Path(dest_worktree).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            _git(repo, "worktree", "remove", "--force", str(dest), check=False)
            if dest.exists():
                shutil.rmtree(dest)
            _git(repo, "worktree", "prune", check=False)
        checks = []
        try:
            _git(repo, "worktree", "add", "--detach", str(dest), proposal.base_revision)
            _git(dest, "apply", "--check", str(patch))
            _git(dest, "apply", str(patch))
            for command in test_commands:
                result = subprocess.run(
                    list(command),
                    cwd=dest,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
                checks.append(
                    {
                        "command": list(command),
                        "returncode": result.returncode,
                        "stdout": result.stdout[-8192:],
                        "stderr": result.stderr[-8192:],
                    }
                )
                if result.returncode != 0:
                    raise PatchError(f"verification command failed: {command[0]}")
            diff = subprocess.run(
                ["git", "-C", str(dest), "diff", "--binary"],
                capture_output=True,
                check=False,
            ).stdout
            return PatchVerification(
                "applied",
                proposal.proposal_id,
                proposal.patch_sha256,
                worktree=str(dest),
                patch_diff_sha256=hashlib.sha256(diff).hexdigest(),
                checks=tuple(checks),
            )
        except (PatchError, OSError, subprocess.SubprocessError) as exc:
            _git(repo, "worktree", "remove", "--force", str(dest), check=False)
            if dest.exists():
                shutil.rmtree(dest)
            _git(repo, "worktree", "prune", check=False)
            return PatchVerification(
                "failed",
                proposal.proposal_id,
                proposal.patch_sha256,
                worktree=str(dest),
                checks=tuple(checks),
                error=f"{type(exc).__name__}: {exc}",
            )


@contextmanager
def pythonpath_overlay(worktrees: Sequence[str | Path]) -> Iterator[tuple[str, ...]]:
    """Prepend materialized sandbox worktree paths to PYTHONPATH for subprocess execution."""
    entries: list[str] = []
    for raw in worktrees:
        wt = Path(raw).expanduser().resolve()
        if not wt.is_dir():
            continue
        sub = wt / "recipes" / "quantization"
        if sub.is_dir():
            entries.append(str(sub))
        entries.append(str(wt))
    if not entries:
        yield ()
        return
    prior = os.environ.get("PYTHONPATH")
    combined = os.pathsep.join([*entries, prior] if prior else entries)
    os.environ["PYTHONPATH"] = combined
    try:
        yield tuple(entries)
    finally:
        if prior is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prior
