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

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from inc_auto_quant.advisor import AdvisorRequest
from inc_auto_quant.harbor import HarborAgentAdapter, HarborSandboxEnvironment, HarborUnavailable, WarmSandboxPool
from inc_auto_quant.patch import load_patch_proposal, PatchApproval, PatchExecutor
from inc_auto_quant.patch import PatchError


class FakeSandbox:
    def __init__(self):
        self.setup_calls = 0
        self.run_calls = 0


class FakeAgent:
    def version(self):
        return "1.0"

    async def setup(self, sandbox):
        sandbox.setup_calls += 1

    async def run(self, prompt, sandbox, context):
        sandbox.run_calls += 1
        context.text = f"seen:{prompt}"


def test_harbor_is_optional_and_warm_pool_reuses_items():
    with pytest.raises(HarborUnavailable):
        HarborSandboxEnvironment(None, base=".", invocation_id="x")
    created = []

    def factory():
        item = object()
        created.append(item)
        return item

    pool = WarmSandboxPool(factory, max_size=1)
    item = pool.acquire()
    pool.release(item)
    assert pool.acquire() is item
    pool.close()


def test_harbor_agent_runs_against_injected_sandbox(tmp_path):
    sandbox = FakeSandbox()
    environment = HarborSandboxEnvironment(sandbox, base=tmp_path, invocation_id="inv")
    adapter = HarborAgentAdapter(FakeAgent())
    assert adapter.preflight().available
    result = adapter.run(AdvisorRequest.create(role="repair", prompt="diagnose"), environment=environment)
    assert result.status == "succeeded"
    assert result.output == "seen:diagnose"
    assert sandbox.setup_calls == 1
    assert sandbox.run_calls == 1


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)


def make_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    (repo / "file.txt").write_text("old\n")
    _git(repo, "add", "file.txt")
    _git(repo, "commit", "-m", "initial")
    revision = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "file.txt").write_text("new\n")
    patch = subprocess.run(
        ["git", "-C", str(repo), "diff", "--binary"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    patch_path = tmp_path / "change.patch"
    patch_path.write_text(patch)
    _git(repo, "checkout", "--", "file.txt")
    return repo, revision, patch_path


def test_unapproved_patch_is_never_applied(tmp_path):
    repo, revision, patch_path = make_repo(tmp_path)
    proposal = load_patch_proposal(patch_path, proposal_id="p1", base_revision=revision)
    result = PatchExecutor().execute(proposal, repo=repo, approval=None)
    assert result.status == "rejected"
    assert (repo / "file.txt").read_text() == "old\n"


def test_approved_patch_runs_only_in_worktree(tmp_path):
    repo, revision, patch_path = make_repo(tmp_path)
    proposal = load_patch_proposal(patch_path, proposal_id="p1", base_revision=revision)
    approval = PatchApproval(proposal.action_sha256, True, "tester")
    result = PatchExecutor().execute(
        proposal,
        repo=repo,
        approval=approval,
        test_commands=(
            (sys.executable, "-c", "from pathlib import Path; assert Path('file.txt').read_text() == 'new\\n'"),
        ),
    )
    assert result.status == "applied"
    assert result.patch_diff_sha256
    assert result.checks[0]["returncode"] == 0
    assert (repo / "file.txt").read_text() == "old\n"
    assert not Path(result.worktree).exists()


def test_patch_hash_and_base_revision_are_checked(tmp_path):
    repo, revision, patch_path = make_repo(tmp_path)
    proposal = load_patch_proposal(patch_path, proposal_id="p1", base_revision=revision)
    patch_path.write_text("tampered")
    result = PatchExecutor().verify(proposal, repo=repo)
    assert result.status == "failed"
    assert "hash" in result.error
    bad_base = load_patch_proposal(patch_path, proposal_id="p2", base_revision="0" * 40)
    bad_result = PatchExecutor().verify(bad_base, repo=repo)
    assert bad_result.status == "failed"
    assert "base revision" in bad_result.error
