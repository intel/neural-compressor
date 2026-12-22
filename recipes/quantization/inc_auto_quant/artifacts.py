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

import contextlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

try:  # POSIX advisory locks; other platforms fall back to an unlocked single writer.
    import fcntl
except ImportError:  # pragma: no cover - not exercised on Linux
    fcntl = None  # type: ignore[assignment]

from inc_auto_quant.contracts import CONTRACT_VERSION, SCHEMA_VERSION, canonical_json_bytes, config_sha256, sha256_bytes

MANIFEST_NAME = "artifact_manifest.json"
LOCK_NAME = ".artifact_manifest.lock"


class ArtifactIntegrityError(RuntimeError):
    pass


@dataclass
class ArtifactStore:
    root: Path
    producer: dict[str, str] = field(default_factory=lambda: {"name": "inc-quantization-recipes", "version": "0.1.0"})
    _records: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.root = Path(self.root)
        self._records = self._load_records()

    def _load_records(self) -> dict[str, dict[str, Any]]:
        manifest = self.root / MANIFEST_NAME
        if not manifest.is_file():
            return {}
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            if payload.get("schema_version") != SCHEMA_VERSION:
                raise ArtifactIntegrityError("unsupported artifact manifest schema")
            records = payload.get("artifacts")
            if not isinstance(records, list):
                raise ArtifactIntegrityError("artifact manifest has no artifacts list")
            expected = {"path", "sha256", "bytes", "producer", "inputs"}
            for row in records:
                if not isinstance(row, dict) or set(row) != expected:
                    raise ArtifactIntegrityError("artifact manifest contains an invalid record")
                if not isinstance(row["path"], str) or not isinstance(row["sha256"], str):
                    raise ArtifactIntegrityError("artifact manifest contains an invalid record")
                if type(row["bytes"]) is not int or row["bytes"] < 0:
                    raise ArtifactIntegrityError("artifact manifest contains an invalid record")
            return {row["path"]: row for row in records}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ArtifactIntegrityError(f"invalid artifact manifest: {exc}") from exc

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize manifest updates across stores and processes sharing ``root``.

        Under the lock the manifest is re-read from disk, so a writer merges its record
        into what other writers committed instead of overwriting their records.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        if fcntl is None:
            self._records = self._load_records()
            yield
            return
        with open(self.root / LOCK_NAME, "a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                self._records = self._load_records()
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _path(self, relative_path: str | Path, *, allow_manifest: bool = False) -> Path:
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ArtifactIntegrityError(f"unsafe artifact path: {relative}")
        if relative.name == MANIFEST_NAME and not allow_manifest:
            raise ArtifactIntegrityError(f"unsafe artifact path: {relative}")
        path = (self.root / relative).resolve()
        root = self.root.resolve()
        if path != root and root not in path.parents:
            raise ArtifactIntegrityError(f"artifact escapes store root: {relative}")
        return path

    def _write_atomic(self, relative_path: str | Path, data: bytes, *, allow_manifest: bool = False) -> Path:
        path = self._path(relative_path, allow_manifest=allow_manifest)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        temporary_path = Path(temporary)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, path)
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            return path
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise

    def _record(self, relative_path: str | Path, data: bytes, inputs: dict[str, Any]) -> dict[str, Any]:
        relative = Path(relative_path).as_posix()
        return {
            "path": relative,
            "sha256": sha256_bytes(data),
            "bytes": len(data),
            "producer": dict(self.producer),
            "inputs": inputs,
        }

    def _write_manifest(self) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "artifacts": [self._records[key] for key in sorted(self._records)],
        }
        self._write_atomic(MANIFEST_NAME, canonical_json_bytes(payload), allow_manifest=True)

    def put_bytes(
        self,
        relative_path: str | Path,
        payload: bytes,
        *,
        inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record = self._record(relative_path, payload, inputs or {})
        with self._locked():
            previous = self._records.get(record["path"])
            previous_data = None
            if previous is not None:
                try:
                    previous_data = self._path(record["path"]).read_bytes()
                except OSError:
                    previous_data = None
            self._write_atomic(relative_path, payload)
            self._records[record["path"]] = record
            try:
                self._write_manifest()
            except BaseException:
                if previous is None:
                    self._records.pop(record["path"], None)
                    try:
                        self._path(record["path"]).unlink(missing_ok=True)
                    except OSError:
                        pass
                else:
                    self._records[record["path"]] = previous
                    if previous_data is not None:
                        try:
                            self._write_atomic(record["path"], previous_data)
                        except OSError:
                            pass
                raise
        return dict(record)

    def delete(self, relative_path: str | Path) -> bool:
        """Remove an artifact and its manifest record; ``False`` when neither existed."""
        relative = Path(relative_path).as_posix()
        path = self._path(relative)
        with self._locked():
            existed = self._records.pop(relative, None) is not None
            if path.is_file():
                path.unlink()
                existed = True
            if existed:
                self._write_manifest()
        return existed

    def put_json(
        self,
        relative_path: str | Path,
        payload: Any,
        *,
        inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.put_bytes(relative_path, canonical_json_bytes(payload), inputs=inputs)

    def record(self, relative_path: str | Path) -> dict[str, Any] | None:
        return self._records.get(Path(relative_path).as_posix())

    def read_json(self, relative_path: str | Path) -> tuple[Any, str]:
        import json

        relative = Path(relative_path).as_posix()
        record = self._records.get(relative)
        if record is None:
            raise ArtifactIntegrityError(f"artifact is not recorded: {relative}")
        path = self._path(relative)
        data = path.read_bytes()
        digest = sha256_bytes(data)
        if digest != record["sha256"] or len(data) != record["bytes"]:
            raise ArtifactIntegrityError(f"artifact hash mismatch: {relative}")
        return json.loads(data), digest

    def is_resumable(self, relative_path: str | Path, *, expected_inputs: dict[str, Any]) -> bool:
        relative = Path(relative_path).as_posix()
        record = self._records.get(relative)
        if record is None:
            return False
        try:
            if config_sha256(record.get("inputs")) != config_sha256(expected_inputs):
                return False
        except (TypeError, ValueError):
            return False
        try:
            self.read_json(relative)
        except (ArtifactIntegrityError, OSError, ValueError):
            return False
        return True

    def verify_all(self) -> list[dict[str, str]]:
        issues = []
        for relative, record in sorted(self._records.items()):
            try:
                path = self._path(relative)
                if not path.is_file():
                    raise ArtifactIntegrityError("missing file")
                data = path.read_bytes()
                if sha256_bytes(data) != record["sha256"] or len(data) != record["bytes"]:
                    raise ArtifactIntegrityError("hash or byte count mismatch")
            except (ArtifactIntegrityError, OSError) as exc:
                issues.append({"path": relative, "reason": str(exc)})
        return issues

    def input_key(self, inputs: dict[str, Any]) -> str:
        return config_sha256(inputs)
