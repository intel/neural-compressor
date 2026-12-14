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
import math
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
CONTRACT_VERSION = "1.0.0"
_CANDIDATE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_EXECUTION_CONFIG_FIELDS = (
    "output_dir",
    "baseline_cache_dir",
    "resume",
    "retry_failed",
    "checkpoint_retention",
    "stop_on_first_pass",
)


def _contract_data(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float is not valid in a deterministic contract")
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _contract_data(asdict(value))
    if isinstance(value, dict):
        data = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"contract keys must be strings, got {type(key).__name__}")
            data[key] = _contract_data(item)
        return data
    if isinstance(value, (list, tuple)):
        return [_contract_data(item) for item in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _contract_data(value.model_dump(mode="json"))
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _contract_data(value.to_dict())
    raise TypeError(f"unsupported contract value: {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    data = _contract_data(value)
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return (text + "\n").encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def config_sha256(config: Any) -> str:
    return sha256_bytes(canonical_json_bytes(config))


def candidate_id(name: str, config: Any) -> str:
    if not _CANDIDATE_NAME.fullmatch(name):
        raise ValueError(f"unsafe candidate name: {name!r}")
    return f"{name}--{config_sha256(config)[:12]}"


def plan_id(plan: dict[str, Any]) -> str:
    semantic = dict(plan)
    semantic.pop("plan_id", None)
    config = dict(semantic.get("config", {}))
    for field in _EXECUTION_CONFIG_FIELDS:
        config.pop(field, None)
    semantic["config"] = config
    return config_sha256(semantic)


def execution_id(environment: dict[str, Any], hardware: dict[str, Any], producer: dict[str, Any]) -> str:
    return config_sha256({"environment": environment, "hardware": hardware, "producer": producer})


def artifact_record(
    path: str,
    payload: Any,
    *,
    producer: dict[str, str],
    inputs: dict[str, Any],
) -> dict[str, Any]:
    data = canonical_json_bytes(payload)
    return {
        "path": path,
        "sha256": sha256_bytes(data),
        "bytes": len(data),
        "producer": producer,
        "inputs": inputs,
    }
