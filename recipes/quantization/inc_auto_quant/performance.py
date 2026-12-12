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

"""Paired offline vLLM throughput and checkpoint size measurement."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Protocol

from inc_auto_quant.contracts import config_sha256

if TYPE_CHECKING:
    from inc_auto_quant.sweep import EvaluationResult

_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")
_SYNTHETIC_SPAN = (
    "Quantization compresses neural network weights into compact numerical formats "
    "to reduce memory bandwidth and accelerate tensor core inference throughput. "
)


class PerformanceError(RuntimeError):
    pass


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class PerformanceConfig:
    enabled: bool = False
    num_prompts: int = 32
    prompt_len: int = 256
    output_len: int = 128
    warmup_prompts: int = 4
    gpu_memory_utilization: float = 0.85
    max_model_len: int | None = 4096
    seed: int = 42
    timeout_s: float = 1800.0
    python_executable: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise PerformanceError("performance.enabled must be a boolean")
        if type(self.num_prompts) is not int or self.num_prompts < 1:
            raise PerformanceError("performance.num_prompts must be >= 1")
        if type(self.prompt_len) is not int or self.prompt_len < 1:
            raise PerformanceError("performance.prompt_len must be >= 1")
        if type(self.output_len) is not int or self.output_len < 1:
            raise PerformanceError("performance.output_len must be >= 1")
        if type(self.warmup_prompts) is not int or self.warmup_prompts < 0:
            raise PerformanceError("performance.warmup_prompts must be >= 0")
        if not _finite(self.gpu_memory_utilization) or not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise PerformanceError("performance.gpu_memory_utilization must be in (0, 1]")
        if self.max_model_len is not None and (type(self.max_model_len) is not int or self.max_model_len < 1):
            raise PerformanceError("performance.max_model_len must be >= 1 or null")
        if type(self.seed) is not int:
            raise PerformanceError("performance.seed must be an int")
        if not _finite(self.timeout_s) or float(self.timeout_s) <= 0:
            raise PerformanceError("performance.timeout_s must be > 0")

    def protocol_id(self, serve_args: Mapping[str, Any] | None = None) -> str:
        normalized_serve = {
            k: v for k, v in dict(serve_args or {}).items() if k not in {"model", "served_model_name", "port", "host"}
        }
        return config_sha256(
            {
                "num_prompts": self.num_prompts,
                "prompt_len": self.prompt_len,
                "output_len": self.output_len,
                "warmup_prompts": self.warmup_prompts,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "max_model_len": self.max_model_len,
                "seed": self.seed,
                "serve_args": normalized_serve,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "num_prompts": self.num_prompts,
            "prompt_len": self.prompt_len,
            "output_len": self.output_len,
            "warmup_prompts": self.warmup_prompts,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "seed": self.seed,
            "timeout_s": self.timeout_s,
        }
        if self.python_executable is not None:
            payload["python_executable"] = self.python_executable
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PerformanceConfig":
        prompt_len = data.get("prompt_len", data.get("input_tokens", 256))
        output_len = data.get("output_len", data.get("output_tokens", 128))
        return cls(
            enabled=bool(data.get("enabled", True)),
            num_prompts=int(data.get("num_prompts", 32)),
            prompt_len=int(prompt_len),
            output_len=int(output_len),
            warmup_prompts=int(data.get("warmup_prompts", 4)),
            gpu_memory_utilization=float(data.get("gpu_memory_utilization", 0.85)),
            max_model_len=int(data["max_model_len"]) if data.get("max_model_len") is not None else None,
            seed=int(data.get("seed", 42)),
            timeout_s=float(data.get("timeout_s", 1800.0)),
            python_executable=str(data["python_executable"]) if data.get("python_executable") else None,
        )


@dataclass(frozen=True)
class PerformanceMeasurement:
    protocol_id: str
    output_tokens_per_s: float
    total_tokens_per_s: float
    elapsed_s: float
    output_tokens: int
    prompt_tokens: int
    num_prompts: int
    gpu_peak_mem_gb: float | None = None
    vllm_version: str = "unknown"
    checkpoint_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "output_tokens_per_s": self.output_tokens_per_s,
            "total_tokens_per_s": self.total_tokens_per_s,
            "elapsed_s": self.elapsed_s,
            "output_tokens": self.output_tokens,
            "prompt_tokens": self.prompt_tokens,
            "num_prompts": self.num_prompts,
            "gpu_peak_mem_gb": self.gpu_peak_mem_gb,
            "vllm_version": self.vllm_version,
            "checkpoint_bytes": self.checkpoint_bytes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PerformanceMeasurement":
        return cls(
            protocol_id=str(data["protocol_id"]),
            output_tokens_per_s=float(data["output_tokens_per_s"]),
            total_tokens_per_s=float(data["total_tokens_per_s"]),
            elapsed_s=float(data["elapsed_s"]),
            output_tokens=int(data["output_tokens"]),
            prompt_tokens=int(data["prompt_tokens"]),
            num_prompts=int(data["num_prompts"]),
            gpu_peak_mem_gb=float(data["gpu_peak_mem_gb"]) if data.get("gpu_peak_mem_gb") is not None else None,
            vllm_version=str(data.get("vllm_version", "unknown")),
            checkpoint_bytes=int(data["checkpoint_bytes"]) if data.get("checkpoint_bytes") is not None else None,
        )


@dataclass(frozen=True)
class PairedPerformanceReport:
    protocol_id: str
    baseline: PerformanceMeasurement
    candidate: PerformanceMeasurement
    speedup: float | None
    compression_ratio: float | None
    baseline_bytes: int | None = None
    candidate_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "speedup": self.speedup,
            "compression_ratio": self.compression_ratio,
            "baseline_bytes": self.baseline_bytes,
            "candidate_bytes": self.candidate_bytes,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PairedPerformanceReport":
        return cls(
            protocol_id=str(data["protocol_id"]),
            baseline=PerformanceMeasurement.from_dict(data["baseline"]),
            candidate=PerformanceMeasurement.from_dict(data["candidate"]),
            speedup=float(data["speedup"]) if data.get("speedup") is not None else None,
            compression_ratio=(float(data["compression_ratio"]) if data.get("compression_ratio") is not None else None),
            baseline_bytes=int(data["baseline_bytes"]) if data.get("baseline_bytes") is not None else None,
            candidate_bytes=int(data["candidate_bytes"]) if data.get("candidate_bytes") is not None else None,
        )


class PerformanceProbe(Protocol):
    def run(
        self,
        model_path: str,
        *,
        config: PerformanceConfig,
        serve_args: Mapping[str, Any],
        log_path: Path,
    ) -> PerformanceMeasurement: ...


def checkpoint_bytes(path: str | Path) -> int | None:
    """Return total weight payload bytes on disk for a local checkpoint directory."""
    if not path:
        return None
    root = Path(str(path)).expanduser()
    if not root.is_dir():
        return None
    total = sum(
        item.stat().st_size for suffix in _WEIGHT_SUFFIXES for item in root.glob(f"*{suffix}") if item.is_file()
    )
    return total if total > 0 else None


def _build_calibrated_prompts(tokenizer: Any, n: int, target_tokens: int) -> list[str]:
    unit_ids = tokenizer.encode(_SYNTHETIC_SPAN, add_special_tokens=False) or [1]
    repeats = max(1, target_tokens // max(1, len(unit_ids)) + 2)
    base_text = _SYNTHETIC_SPAN * repeats
    prompts: list[str] = []
    for idx in range(n):
        prefixed = f"[{idx:04d}] {base_text}"
        ids = tokenizer.encode(prefixed, add_special_tokens=False)[:target_tokens]
        prompts.append(tokenizer.decode(ids, skip_special_tokens=True))
    return prompts


def _device_identity(torch_mod: Any) -> dict[str, Any]:
    names: list[str] = []
    if torch_mod.cuda.is_available():
        names = [torch_mod.cuda.get_device_name(i) for i in range(torch_mod.cuda.device_count())]
    uuids: list[str] = []
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            uuids = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        pass
    return {"gpus": names, "uuids": uuids}


def measure_performance(
    model: str,
    cfg: PerformanceConfig,
    *,
    serve_args: Mapping[str, Any] | None = None,
) -> PerformanceMeasurement:
    """Run fixed-token offline vLLM throughput benchmark in the current process."""
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    serve = dict(serve_args or {})
    tp_size = int(serve.get("tensor_parallel_size", serve.get("tp_size", 1)) or 1)
    gpu_mem = float(serve.get("gpu_memory_utilization", cfg.gpu_memory_utilization) or cfg.gpu_memory_utilization)
    raw_max_len = serve.get("max_model_len", cfg.max_model_len)
    max_len = int(raw_max_len) if raw_max_len is not None else max(2048, cfg.prompt_len + cfg.output_len + 128)
    if max_len < cfg.prompt_len + cfg.output_len + 64:
        max_len = cfg.prompt_len + cfg.output_len + 128

    llm_kwargs: dict[str, Any] = {
        "model": model,
        "tensor_parallel_size": max(1, tp_size),
        "gpu_memory_utilization": gpu_mem,
        "max_model_len": max_len,
        "trust_remote_code": bool(serve.get("trust_remote_code", False)),
        "enforce_eager": bool(serve.get("enforce_eager", False)),
        "enable_prefix_caching": False,
        "seed": cfg.seed,
    }
    if serve.get("hf_overrides"):
        llm_kwargs["hf_overrides"] = dict(serve["hf_overrides"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    prompts = _build_calibrated_prompts(tokenizer, cfg.num_prompts, cfg.prompt_len)
    sampling = SamplingParams(
        temperature=0.0,
        ignore_eos=True,
        min_tokens=cfg.output_len,
        max_tokens=cfg.output_len,
    )

    if cfg.warmup_prompts > 0:
        llm.generate(prompts[: min(cfg.warmup_prompts, len(prompts))], sampling, use_tqdm=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling, use_tqdm=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = max(1e-9, time.perf_counter() - t0)

    peak_gb: float | None = None
    if torch.cuda.is_available():
        peak_gb = round(
            max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / (1024**3), 4
        )

    prompt_tokens = sum(len(item.prompt_token_ids) for item in outputs)
    output_tokens = sum(len(item.outputs[0].token_ids) for item in outputs)
    return PerformanceMeasurement(
        protocol_id=cfg.protocol_id(serve),
        output_tokens_per_s=round(output_tokens / elapsed_s, 4),
        total_tokens_per_s=round((prompt_tokens + output_tokens) / elapsed_s, 4),
        elapsed_s=round(elapsed_s, 4),
        output_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        num_prompts=len(prompts),
        gpu_peak_mem_gb=peak_gb,
        vllm_version=str(getattr(vllm, "__version__", "unknown")),
        checkpoint_bytes=checkpoint_bytes(model),
    )


class SubprocessPerformanceProbe:
    """Isolated subprocess probe ensuring vLLM releases all GPU memory on exit."""

    def __init__(self, *, python_executable: str | None = None):
        self.python_executable = python_executable

    def run(
        self,
        model_path: str,
        *,
        config: PerformanceConfig,
        serve_args: Mapping[str, Any],
        log_path: Path,
    ) -> PerformanceMeasurement:
        executable = self.python_executable or config.python_executable or sys.executable
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="inc_perf_") as tmp:
            req_path = Path(tmp) / "request.json"
            out_path = Path(tmp) / "result.json"
            req_path.write_text(
                json.dumps(
                    {
                        "model": str(model_path),
                        "config": config.to_dict(),
                        "serve_args": dict(serve_args or {}),
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            cmd = [
                executable,
                "-m",
                "inc_auto_quant.performance",
                "--request",
                str(req_path),
                "--out",
                str(out_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=config.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise PerformanceError(
                    f"performance probe timed out after {config.timeout_s}s for {model_path}"
                ) from exc
            log_path.write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
            if proc.returncode != 0 or not out_path.is_file():
                tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-40:])
                raise PerformanceError(f"performance probe failed (rc={proc.returncode}) for {model_path}:\n{tail}")
            return PerformanceMeasurement.from_dict(json.loads(out_path.read_text(encoding="utf-8")))


def measure_pair(
    baseline_model: str | Path,
    candidate_model: str | Path,
    *,
    config: PerformanceConfig,
    serve_args: Mapping[str, Any] | None = None,
    baseline_cache_dir: Path | None = None,
    output_dir: Path | None = None,
    probe: PerformanceProbe | None = None,
) -> PairedPerformanceReport:
    """Measure baseline (cached) and candidate throughput under a verified protocol."""
    active_probe = probe or SubprocessPerformanceProbe(python_executable=config.python_executable)
    serve = dict(serve_args or {})
    protocol_id = config.protocol_id(serve)
    base_str = str(baseline_model)
    cand_str = str(candidate_model)

    cache_id = config_sha256({"baseline_model": base_str, "protocol_id": protocol_id})
    baseline_meas: PerformanceMeasurement | None = None
    cache_file: Path | None = None
    if baseline_cache_dir is not None:
        Path(baseline_cache_dir).mkdir(parents=True, exist_ok=True)
        cache_file = Path(baseline_cache_dir) / f"{cache_id}.json"
        if cache_file.is_file():
            try:
                cached = PerformanceMeasurement.from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
                if cached.protocol_id == protocol_id and _finite(cached.output_tokens_per_s):
                    baseline_meas = cached
            except (OSError, ValueError, KeyError, TypeError):
                baseline_meas = None

    if baseline_meas is None:
        base_log = (
            Path(baseline_cache_dir) / f"{cache_id}.log"
            if baseline_cache_dir is not None
            else Path(output_dir or tempfile.gettempdir()) / "baseline_perf.log"
        )
        base_log.parent.mkdir(parents=True, exist_ok=True)
        baseline_meas = active_probe.run(base_str, config=config, serve_args=serve, log_path=base_log)
        if baseline_meas.checkpoint_bytes is None:
            baseline_meas = replace(baseline_meas, checkpoint_bytes=checkpoint_bytes(base_str))
        if cache_file is not None:
            cache_file.write_text(json.dumps(baseline_meas.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    cand_dir = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="inc_cand_perf_"))
    cand_dir.mkdir(parents=True, exist_ok=True)
    candidate_meas = active_probe.run(cand_str, config=config, serve_args=serve, log_path=cand_dir / "probe.log")
    if candidate_meas.checkpoint_bytes is None:
        candidate_meas = replace(candidate_meas, checkpoint_bytes=checkpoint_bytes(cand_str))

    comparable = baseline_meas.protocol_id == candidate_meas.protocol_id
    speedup = (
        round(candidate_meas.output_tokens_per_s / baseline_meas.output_tokens_per_s, 4)
        if comparable and baseline_meas.output_tokens_per_s > 0 and candidate_meas.output_tokens_per_s > 0
        else None
    )
    base_bytes = baseline_meas.checkpoint_bytes
    cand_bytes = candidate_meas.checkpoint_bytes
    compression_ratio = (
        round(base_bytes / cand_bytes, 4)
        if isinstance(base_bytes, int) and isinstance(cand_bytes, int) and cand_bytes > 0
        else None
    )

    paired = PairedPerformanceReport(
        protocol_id=protocol_id,
        baseline=baseline_meas,
        candidate=candidate_meas,
        speedup=speedup,
        compression_ratio=compression_ratio,
        baseline_bytes=base_bytes,
        candidate_bytes=cand_bytes,
    )
    if output_dir is not None:
        (cand_dir / "performance_report.json").write_text(
            json.dumps(paired.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return paired


def attach_performance_to_evaluation(
    evaluation: "EvaluationResult",
    pair_report: PairedPerformanceReport | Mapping[str, Any],
) -> "EvaluationResult":
    """Return a copy of *evaluation* enriched with measured throughput and size metadata."""
    report = (
        pair_report
        if isinstance(pair_report, PairedPerformanceReport)
        else PairedPerformanceReport.from_dict(pair_report)
    )
    tps = report.candidate.output_tokens_per_s
    throughput = float(tps) if _finite(tps) and float(tps) > 0 else evaluation.throughput
    details = copy.deepcopy(evaluation.details)
    details["throughput_protocol"] = report.protocol_id
    details["performance"] = report.to_dict()
    if report.candidate_bytes is not None:
        details["checkpoint_bytes"] = report.candidate_bytes
    return replace(evaluation, throughput=throughput, details=details)


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated offline vLLM performance probe")
    parser.add_argument("--request", required=True, help="JSON request file path")
    parser.add_argument("--out", required=True, help="JSON output file path")
    args = parser.parse_args(argv)

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    cfg = PerformanceConfig.from_dict(req["config"])
    result = measure_performance(
        str(req["model"]),
        cfg,
        serve_args=req.get("serve_args") or {},
    )
    Path(args.out).write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
