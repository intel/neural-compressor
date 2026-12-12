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

"""Adapter for the pinned external ``qda-kl`` executable.

The QDA package is not a dependency of this repository. This adapter invokes
``qda-kl ref`` and ``qda-kl score`` from a separate environment and converts
their on-disk artifacts to the self-contained QDA contracts in ``qda.py``.
"""

import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from inc_auto_quant.contracts import config_sha256, sha256_bytes
from inc_auto_quant.inspection import source_identity
from inc_auto_quant.qda import (
    QdaError,
    QdaReference,
    QdaReferenceConfig,
    QdaResult,
    validate_qda_result,
)

_REFERENCE_FORMAT = "qda-kl-reference/1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class CliQdaScorer:
    def __init__(
        self,
        executable: str | Path | None = None,
        *,
        python_executable: str | Path | None = None,
        timeout_s: int = 3600,
        env: dict[str, str] | None = None,
    ):
        self.executable = str(executable) if executable is not None else None
        self.python_executable = str(python_executable) if python_executable is not None else None
        self.timeout_s = timeout_s
        self.env = dict(env or {})

    def _executable(self, config: QdaReferenceConfig) -> str:
        return self.executable or config.executable or "qda-kl"

    def _python(self, executable: str) -> str:
        if self.python_executable:
            return self.python_executable
        resolved = shutil.which(executable) or executable
        sibling = Path(resolved).expanduser().resolve().parent / "python"
        if sibling.is_file():
            return str(sibling)
        found = shutil.which("python3")
        if found:
            return found
        raise QdaError("cannot locate the QDA Python interpreter; pass python_executable")

    def _run(self, command: list[str], *, log_path: Path, env: dict[str, str] | None = None) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update(self.env)
        environment.update(env or {})
        with log_path.open("wb") as stream:
            process = subprocess.run(
                command,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=environment,
                timeout=self.timeout_s,
                check=False,
            )
        if process.returncode != 0:
            raise QdaError(f"qda-kl command failed with rc={process.returncode}; log: {log_path}")

    def _reference_manifest(self, path: Path) -> dict[str, Any]:
        manifest_path = path / "manifest.json"
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise QdaError(f"cannot read QDA reference manifest {manifest_path}: {exc}") from exc
        if data.get("format") != _REFERENCE_FORMAT:
            raise QdaError(f"unsupported QDA reference format: {data.get('format')!r}")
        for key in ("content_sha256", "sequences", "positions", "build", "model"):
            if key not in data:
                raise QdaError(f"QDA reference manifest is missing {key}")
        return data

    def _reference_command(self, source: str, config: QdaReferenceConfig, out: Path) -> list[str]:
        command = [
            self._executable(config),
            "ref",
            "--model",
            source,
            "--prompts",
            str(config.prompts),
            "--out",
            str(out),
            "--answers",
            str(config.answers),
            "--seed",
            str(config.seed),
            "--max-tokens",
            str(config.max_tokens),
            "--tp",
            str(config.tp),
        ]
        if config.thinking is not None:
            command.extend(["--chat-template-kwargs", json.dumps({"enable_thinking": config.thinking == "on"})])
        if config.serve_args:
            command.extend(["--serve-args", json.dumps(config.serve_args, sort_keys=True)])
        if config.sampling:
            command.extend(["--sampling", json.dumps(config.sampling, sort_keys=True)])
        if config.gpu_memory_utilization is not None:
            command.extend(["--gpu-memory-utilization", str(config.gpu_memory_utilization)])
        return command

    def _tokenizer_sha256(self, reference: Path, executable: str) -> str:
        python = self._python(executable)
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            "from qda_kl.store import Reference\n"
            "from qda_kl.tokenizer import original_tokenizer, tokenizer_sha256\n"
            "ref = Reference(sys.argv[1], verify=False)\n"
            "try:\n"
            "    anchor = original_tokenizer(ref.manifest.model, ref.tokenizer)\n"
            "except Exception:\n"
            "    from transformers import AutoTokenizer\n"
            "    model = ref.manifest.model.get('path') if hasattr(ref.manifest.model, 'get') else getattr(ref.manifest.model, 'path', None)\n"
            "    compat = Path(model) / 'tokenizer-compat' if model else None\n"
            "    if compat is None or not compat.is_dir():\n"
            "        raise\n"
            "    anchor = AutoTokenizer.from_pretrained(str(compat))\n"
            "stops = (ref.manifest.build.get('sampling') or {}).get('stop_token_ids')\n"
            "print(tokenizer_sha256(anchor, stop_ids=stops))\n"
        )
        try:
            output = subprocess.run(
                [python, "-I", "-c", code, str(reference)],
                capture_output=True,
                check=False,
                text=True,
                env={**os.environ, **self.env},
                timeout=self.timeout_s,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise QdaError(f"cannot compute the QDA reference tokenizer hash: {exc}") from exc
        digest = output.stdout.strip()
        if output.returncode != 0 or not _SHA256.fullmatch(digest):
            raise QdaError(f"cannot compute the QDA reference tokenizer hash: {output.stderr.strip()}")
        return digest

    def _source_fingerprint(self, source: str) -> str:
        try:
            return source_identity(source)["fingerprint"]
        except Exception:
            return config_sha256({"source": source})

    def prepare_reference(
        self,
        source: str,
        *,
        config: QdaReferenceConfig,
        output_dir: Path,
    ) -> QdaReference:
        start = time.monotonic()
        out = Path(output_dir)
        out.parent.mkdir(parents=True, exist_ok=True)
        executable = self._executable(config)
        if (out / "manifest.json").is_file():
            manifest = self._reference_manifest(out)
        else:
            if out.exists():
                raise QdaError(f"QDA reference output already exists without manifest.json: {out}")
            self._run(
                self._reference_command(source, config, out),
                log_path=out.parent / f"{out.name}.qda-ref.log",
            )
            manifest = self._reference_manifest(out)
        build = manifest.get("build") or {}
        model = manifest.get("model") or {}
        versions = build.get("versions") or {}
        sequences = manifest.get("sequences") or []
        domains: dict[str, int] = {}
        for sequence in sequences:
            if sequence.get("kind", "answer") not in {"answer", "text"}:
                continue
            domain = sequence.get("domain")
            if not isinstance(domain, str) or not domain:
                raise QdaError("QDA reference contains an answer without a domain")
            domains[domain] = domains.get(domain, 0) + int(sequence["n_tokens"]) - int(sequence["start"])
        if not domains:
            raise QdaError("QDA reference contains no scored answer domains")
        prompts_sha256 = build.get("prompts_sha256")
        if not isinstance(prompts_sha256, str) or not _SHA256.fullmatch(prompts_sha256):
            raise QdaError("QDA reference has no prompts SHA-256")
        content_sha256 = manifest.get("content_sha256")
        if not isinstance(content_sha256, str) or not _SHA256.fullmatch(content_sha256):
            raise QdaError("QDA reference has no content SHA-256")
        tokenizer_sha256 = self._tokenizer_sha256(out, executable)
        qda_version = str(versions.get("qda-kl") or versions.get("qda_kl") or "qda-kl")
        vllm_version = str(versions.get("vllm") or model.get("engine") or "vllm")
        reference = QdaReference(
            status="available",
            source=source,
            revision=str(model.get("revision") or build.get("revision") or ""),
            source_fingerprint=self._source_fingerprint(source),
            prompts_sha256=prompts_sha256,
            content_sha256=content_sha256,
            tokenizer_sha256=tokenizer_sha256,
            qda_version=qda_version,
            vllm_version=vllm_version,
            tp=config.tp,
            domains=tuple(sorted(domains)),
            domain_tokens=domains,
            self_check_kl_nats=None,
            config=config,
            elapsed_s=time.monotonic() - start,
            path=str(out),
        )
        if config.self_check_max_kl is not None:
            self_check, _ = self._score(
                source,
                reference,
                out=out.parent / f"{out.name}.self-check",
                executable=executable,
                validate=False,
            )
            reference = replace(reference, self_check_kl_nats=self_check.kl_nats)
        return reference

    def _score_config(
        self,
        checkpoint: str,
        reference: QdaReference,
        out: Path,
    ) -> dict[str, Any]:
        settings: dict[str, Any] = {"tp": reference.config.tp}
        if reference.config.gpu_memory_utilization is not None:
            settings["gpu_memory_utilization"] = reference.config.gpu_memory_utilization
        if reference.config.serve_args:
            settings["serve_args"] = reference.config.serve_args
        if reference.path is None:
            raise QdaError("QDA reference has no on-disk path")
        return {
            "checkpoint": checkpoint,
            "reference": reference.path,
            "out": str(out),
            "scorer": {"topk": settings},
        }

    def _score(
        self,
        checkpoint: str,
        reference: QdaReference,
        *,
        out: Path,
        executable: str,
        validate: bool = True,
    ) -> tuple[QdaResult, Path]:
        out = Path(out)
        if (out / "score.json").is_file():
            score_path = out / "score.json"
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            config_path = out.parent / f"{out.name}.qda-score.yaml"
            config_path.write_text(json.dumps(self._score_config(checkpoint, reference, out), sort_keys=True))
            self._run(
                [executable, "score", str(config_path)],
                log_path=out.parent / f"{out.name}.qda-score.log",
            )
            score_path = out / "score.json"
        data = json.loads(score_path.read_text(encoding="utf-8"))
        reference_data = data.get("reference") or {}
        if reference.content_sha256 and reference_data.get("content_sha256") != reference.content_sha256:
            raise QdaError("existing qda-kl score.json was produced against another reference")
        try:
            flip_rate = None if data.get("flip_rate") is None else float(data["flip_rate"])
            if flip_rate is not None and math.isnan(flip_rate):
                flip_rate = None
            result = QdaResult(
                status="measured",
                kl_nats=float(data["kl"]),
                domains_kl_nats={key: float(value) for key, value in data["domains"].items()},
                flip_rate=flip_rate,
                tokens=int(data["tokens"]),
                score_sha256=sha256_bytes(score_path.read_bytes()),
                reference_content_sha256=reference_data.get("content_sha256"),
                tokenizer_sha256=data.get("tokenizer_sha256"),
                kernels=data.get("kernels") or {},
                elapsed_s=float(data.get("wall_s") or (data.get("seconds") or {}).get("score") or 0.0),
                reason=None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise QdaError(f"invalid qda-kl score.json: {exc}") from exc
        if validate:
            validate_qda_result(result, reference)
        return result, score_path

    def score(
        self,
        checkpoint: str,
        *,
        reference: QdaReference,
        output_dir: Path,
    ) -> QdaResult:
        executable = self._executable(reference.config)
        result, _ = self._score(checkpoint, reference, out=Path(output_dir), executable=executable)
        return result
