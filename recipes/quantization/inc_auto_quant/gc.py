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
"""Streaming checkpoint retention and deterministic weight garbage collection."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from inc_auto_quant.artifacts import ArtifactStore

RETENTION_POLICIES = ("best_only", "shortlist_and_best", "none", "all")
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")


@dataclass(frozen=True)
class CheckpointGcReceipt:
    candidate_id: str
    policy: str
    reason: str
    deleted_files: tuple[str, ...]
    reclaimed_bytes: int
    preserved_metadata: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "policy": self.policy,
            "reason": self.reason,
            "deleted_files": list(self.deleted_files),
            "reclaimed_bytes": self.reclaimed_bytes,
            "preserved_metadata": list(self.preserved_metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CheckpointGcReceipt":
        return cls(
            candidate_id=str(data["candidate_id"]),
            policy=str(data["policy"]),
            reason=str(data["reason"]),
            deleted_files=tuple(data.get("deleted_files", ())),
            reclaimed_bytes=int(data.get("reclaimed_bytes", 0)),
            preserved_metadata=tuple(data.get("preserved_metadata", ())),
        )


def validate_retention_policy(policy: str) -> str:
    if policy not in RETENTION_POLICIES:
        raise ValueError(f"unsupported checkpoint_retention policy: {policy!r}")
    return policy


def candidate_has_weights(candidate_dir: Path, candidate_id: str | None = None) -> bool:
    base = Path(candidate_dir)
    if candidate_id is not None:
        base = base / "candidates" / candidate_id
    quant_dir = base / "quantized"
    if not quant_dir.is_dir():
        return False
    return any(path.is_file() and path.suffix in _WEIGHT_SUFFIXES for path in quant_dir.rglob("*"))


def checkpoint_missing_shards(quant_dir: Path) -> str | None:
    """Why the checkpoint in ``quant_dir`` cannot be served, or ``None`` when it is complete.

    With a ``*.index.json`` every shard named in its ``weight_map`` must exist; without
    one, at least one weight file must. Content is not read; ``audit_autoround_export``
    does the full structural check.
    """
    quant_dir = Path(quant_dir)
    if not quant_dir.is_dir():
        return f"{quant_dir} does not exist"
    indexes = sorted(quant_dir.glob("*.index.json"))
    if indexes:
        missing: set[str] = set()
        for index in indexes:
            try:
                weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
            except (OSError, ValueError, AttributeError):
                return f"{index.name} is unreadable"
            if not isinstance(weight_map, Mapping) or not weight_map:
                return f"{index.name} has no weight_map"
            missing.update(str(name) for name in weight_map.values() if not (quant_dir / str(name)).is_file())
        if missing:
            return "missing shard(s): " + ", ".join(sorted(missing))
        return None
    if not any(path.is_file() and path.suffix in _WEIGHT_SUFFIXES for path in quant_dir.rglob("*")):
        return f"no weight files under {quant_dir}"
    return None


def gc_candidate_weights(
    candidate_dir: Path,
    *,
    candidate_id: str,
    policy: str,
    reason: str,
    store: ArtifactStore | None = None,
    plan_id: str | None = None,
) -> CheckpointGcReceipt | None:
    validate_retention_policy(policy)
    if policy == "all":
        return None
    candidate_dir = Path(candidate_dir)
    quant_dir = candidate_dir / "quantized"
    if not quant_dir.is_dir():
        return None

    deleted: list[str] = []
    preserved: list[str] = []
    reclaimed = 0
    for path in sorted(quant_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(candidate_dir).as_posix()
        if path.suffix in _WEIGHT_SUFFIXES:
            size = path.stat().st_size
            path.unlink(missing_ok=True)
            deleted.append(rel)
            reclaimed += size
        else:
            preserved.append(rel)

    if not deleted:
        return None

    receipt = CheckpointGcReceipt(
        candidate_id=candidate_id,
        policy=policy,
        reason=reason,
        deleted_files=tuple(deleted),
        reclaimed_bytes=reclaimed,
        preserved_metadata=tuple(preserved),
    )
    rel_receipt = f"candidates/{candidate_id}/gc_receipt.json"
    if store is not None:
        store.put_json(
            rel_receipt,
            receipt.to_dict(),
            inputs={"plan_id": plan_id, "candidate_id": candidate_id, "policy": policy},
        )
    else:
        receipt_path = candidate_dir / "gc_receipt.json"
        receipt_path.write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def apply_retention_policy(
    sweep_root: Path,
    *,
    policy: str,
    retain_ids: set[str],
    candidate_ids: Sequence[str],
    reason: str,
    store: ArtifactStore | None = None,
    plan_id: str | None = None,
) -> list[CheckpointGcReceipt]:
    validate_retention_policy(policy)
    if policy == "all":
        return []
    sweep_root = Path(sweep_root)
    receipts: list[CheckpointGcReceipt] = []
    for cid in candidate_ids:
        if cid in retain_ids:
            continue
        cdir = sweep_root / "candidates" / cid
        receipt = gc_candidate_weights(
            cdir,
            candidate_id=cid,
            policy=policy,
            reason=reason,
            store=store,
            plan_id=plan_id,
        )
        if receipt is not None:
            receipts.append(receipt)
    return receipts


def total_reclaimed_bytes(sweep_root: Path) -> int:
    candidates_dir = Path(sweep_root) / "candidates"
    if not candidates_dir.is_dir():
        return 0
    total = 0
    for receipt_path in candidates_dir.glob("*/gc_receipt.json"):
        try:
            payload = json.loads(receipt_path.read_text(encoding="utf-8"))
            total += int(payload.get("reclaimed_bytes", 0))
        except (OSError, ValueError, TypeError):
            continue
    return total
