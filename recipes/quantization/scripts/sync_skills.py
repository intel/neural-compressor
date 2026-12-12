#!/usr/bin/env python3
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
"""Link skills from recipes/quantization/skills (single source of truth) into a target skills directory."""

import argparse
import os
from pathlib import Path

SKILLS_ROOT = Path(__file__).resolve().parents[1] / "skills"


def sync_skills(target_dir: Path, *, check_only: bool = False) -> list[str]:
    target_dir = Path(target_dir)
    if not check_only:
        target_dir.mkdir(parents=True, exist_ok=True)
    updated: list[str] = []
    for skill_dir in sorted(path for path in SKILLS_ROOT.iterdir() if path.is_dir() and (path / "SKILL.md").is_file()):
        dest = target_dir / skill_dir.name
        rel_source = Path(os.path.relpath(skill_dir, start=target_dir))
        if dest.is_symlink() and Path(os.readlink(dest)) == rel_source:
            continue
        updated.append(skill_dir.name)
        if check_only:
            continue
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        elif dest.exists():
            raise FileExistsError(f"refusing to overwrite existing directory {dest}; remove it explicitly first")
        dest.symlink_to(rel_source)
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        type=Path,
        required=True,
        help="Target skills directory (for example ~/.claude/skills or .claude/skills).",
    )
    parser.add_argument("--check", action="store_true", help="Verify symlinks without modifying target directory.")
    args = parser.parse_args(argv)
    drifted = sync_skills(args.target, check_only=args.check)
    if args.check and drifted:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
