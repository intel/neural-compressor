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

import importlib.util
import json
import types
from pathlib import Path

import inc_auto_quant
import inc_auto_quant.advisor as advisor_pkg
import pytest
from inc_auto_quant import RepairBudget
from inc_auto_quant.harbor import HarborSandboxEnvironment, HarborUnavailable
from inc_auto_quant.repair import RepairBudgetTracker
from inc_auto_quant.vllm_recipe import RecipeError, VllmVersionPin

ROOT = Path(__file__).resolve().parents[1]


def test_every_public_export_resolves_and_all_is_complete():
    missing = [name for name in inc_auto_quant.__all__ if not hasattr(inc_auto_quant, name)]
    assert missing == []
    public_symbols = {
        name
        for name, value in vars(inc_auto_quant).items()
        if not name.startswith("_") and not isinstance(value, types.ModuleType)
    }
    unlisted = sorted(public_symbols - set(inc_auto_quant.__all__))
    assert unlisted == []
    assert advisor_pkg.HarborSandboxEnvironment is HarborSandboxEnvironment


def test_sync_skills_creates_and_verifies_symlinks(tmp_path):
    script_path = ROOT / "scripts" / "sync_skills.py"
    spec = importlib.util.spec_from_file_location("sync_skills", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "claude_skills"
    assert module.main(["--target", str(target), "--check"]) == 1
    assert module.main(["--target", str(target)]) == 0
    assert module.main(["--target", str(target), "--check"]) == 0
    assert (target / "autoround-sweep").is_symlink()
    assert (target / "autoround-sweep" / "SKILL.md").is_file()


def test_examples_are_valid_python():
    for path in (ROOT / "examples").glob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_optional_features_fail_closed():
    with pytest.raises(HarborUnavailable):
        HarborSandboxEnvironment(None, base=".", invocation_id="x")
    with pytest.raises(RecipeError, match="commit"):
        VllmVersionPin("nightly")
    tracker = RepairBudgetTracker(
        RepairBudget(max_attempts_per_signature=1, max_total_attempts=1, no_progress_patience=1)
    )
    tracker.record("sig", progressed=False)
    assert not tracker.can_attempt("sig")
    assert tracker.unresolved("sig").blocking


def test_release_manifest_and_status():
    matrix = json.loads((ROOT / "capability_matrix.json").read_text())
    assert matrix["implementation_status"] == "pr11_release"
    assert matrix["release"]["inc_core_modified"] is True
    assert matrix["release"]["inc_core_required_at_import"] is False
    manifest = json.loads((ROOT / "artifact_manifest.json").read_text())
    paths = {row["path"] for row in manifest["artifacts"]}
    assert "docs/QUICKSTART.md" in paths
    assert "docs/USAGE_GUIDE.md" in paths
    assert "docs/ARCHITECTURE.md" in paths
    assert "docs/RELEASE_REPORT.md" in paths
    assert "examples/workflow_run.py" in paths
    assert "skills/autoround-sweep/SKILL.md" in paths
