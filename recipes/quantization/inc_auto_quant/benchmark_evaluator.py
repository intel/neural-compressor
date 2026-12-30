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

import copy
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from inc_auto_quant.contracts import canonical_json_bytes, config_sha256
from inc_auto_quant.sweep import EvaluationResult
from inc_auto_quant.thinking import (
    apply_thinking_mode_to_eval_args,
    combine_thinking_results,
    resolve_thinking_modes,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_SCRIPTS = {
    "lm_eval_script": _REPO_ROOT / "benchmark" / "lm_eval" / "run_lm_eval.sh",
    "evalscope_script": _REPO_ROOT / "benchmark" / "evalscope" / "run_evalscope.sh",
}
_SUPPORTED_DRIVERS = frozenset({"lm_eval", "evalscope", "lm_eval_script", "evalscope_script"})
_MODEL_FAMILY_ENV_PRESETS: dict[str, dict[str, str]] = {
    "qwen3": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    "qwen3_moe": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    "qwen3_5": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    "qwen4": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    "deepseek": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    "deepseek_v2": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    "deepseek_v3": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    "glm": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    "llama": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
}


class BenchmarkError(RuntimeError):
    pass


@dataclass(frozen=True)
class BenchmarkEvalConfig:
    driver: str
    tasks: tuple[str, ...]
    backend: str = "vllm"
    runtime: str = "vllm"
    batch_size: str = "auto"
    num_runs: int = 1
    temperature: float = 0.0
    top_p: float | None = None
    max_tokens: int | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    generation_config: dict[str, Any] = field(default_factory=dict)
    model_family: str | None = None
    #: Wall-clock limit for one evaluation run, in seconds; ``None`` keeps the 3600 s default.
    #: An execution limit, not part of the evaluation protocol identity.
    timeout_s: float | None = field(default=None, compare=False)
    script_path: Path | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.driver not in _SUPPORTED_DRIVERS:
            raise BenchmarkError(f"unsupported benchmark driver: {self.driver!r}")
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise BenchmarkError("tasks must be a nonempty unique sequence")
        if any(not isinstance(task, str) or not task for task in self.tasks):
            raise BenchmarkError("task names must be nonempty strings")
        if type(self.num_runs) is not int or self.num_runs < 1:
            raise BenchmarkError("num_runs must be a positive integer")
        if not _finite(self.temperature):
            raise BenchmarkError("temperature must be finite")
        if self.top_p is not None and not (0 <= self.top_p <= 1):
            raise BenchmarkError("top_p must be in [0, 1]")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise BenchmarkError("max_tokens must be positive")
        if self.max_model_len is not None and self.max_model_len < 1:
            raise BenchmarkError("max_model_len must be positive")
        if self.gpu_memory_utilization is not None and not (0 < self.gpu_memory_utilization <= 1):
            raise BenchmarkError("gpu_memory_utilization must be in (0, 1]")
        if not isinstance(self.generation_config, dict):
            raise BenchmarkError("generation_config must be an object")
        if self.timeout_s is not None and (not _finite(self.timeout_s) or self.timeout_s <= 0):
            raise BenchmarkError("timeout_s must be a positive number or null")

    def protocol_dict(self) -> dict[str, Any]:
        """Fields that define what is measured; execution limits such as ``timeout_s`` are excluded."""
        payload = self.to_dict()
        payload.pop("timeout_s", None)
        return payload

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "driver": self.driver,
            "tasks": list(self.tasks),
            "backend": self.backend,
            "runtime": self.runtime,
            "batch_size": self.batch_size,
            "num_runs": self.num_runs,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "generation_config": copy.deepcopy(self.generation_config),
            "model_family": self.model_family,
        }
        if self.timeout_s is not None:
            payload["timeout_s"] = self.timeout_s
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BenchmarkEvalConfig":
        return cls(
            driver=data["driver"],
            tasks=tuple(data["tasks"]),
            backend=data.get("backend", "vllm"),
            runtime=data.get("runtime", "vllm"),
            batch_size=data.get("batch_size", "auto"),
            num_runs=data.get("num_runs", 1),
            temperature=data.get("temperature", 0.0),
            top_p=data.get("top_p"),
            max_tokens=data.get("max_tokens"),
            max_model_len=data.get("max_model_len"),
            gpu_memory_utilization=data.get("gpu_memory_utilization"),
            generation_config=copy.deepcopy(data.get("generation_config", {})),
            model_family=data.get("model_family"),
            timeout_s=data.get("timeout_s"),
        )


@dataclass(frozen=True)
class ScriptRun:
    returncode: int
    log_path: Path
    duration_s: float


class ScriptRunner:
    def __init__(self, *, timeout_s: float = 3600):
        if timeout_s <= 0:
            raise BenchmarkError("timeout_s must be positive")
        self.timeout_s = timeout_s

    def run(
        self,
        command: list[str],
        *,
        cwd: Path,
        log_path: Path,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> ScriptRun:
        cwd = Path(cwd)
        cwd.mkdir(parents=True, exist_ok=True)
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update(dict(env or {}))
        start = time.monotonic()
        with log_path.open("wb") as stream:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=timeout_s or self.timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise BenchmarkError(f"benchmark command timed out; log: {log_path}")
        if returncode != 0:
            raise BenchmarkError(f"benchmark command failed with rc={returncode}; log: {log_path}")
        return ScriptRun(returncode, log_path, time.monotonic() - start)


class BenchmarkEvaluator(Protocol):
    def evaluate(
        self,
        model_path: str,
        *,
        output_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> EvaluationResult: ...


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _environment_identity() -> dict[str, Any]:
    versions = {}
    for package in ("torch", "vllm", "transformers", "auto-round", "lm_eval", "evalscope"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    gpu_names = []
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        ).stdout
        gpu_names = [line.strip() for line in output.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "gpu_names": gpu_names,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


class _BaseEvaluator:
    def __init__(
        self,
        config: BenchmarkEvalConfig,
        *,
        runner: ScriptRunner | None = None,
        script_path: str | Path | None = None,
    ):
        self.config = config
        if config.driver in _DEFAULT_SCRIPTS:
            self.script_path: Path | None = Path(script_path or config.script_path or _DEFAULT_SCRIPTS[config.driver])
            if not self.script_path.is_file():
                raise BenchmarkError(f"benchmark script not found: {self.script_path}")
            self.script_sha256 = _file_sha256(self.script_path)
        else:
            self.script_path = Path(script_path) if script_path else config.script_path
            self.script_sha256 = (
                _file_sha256(self.script_path)
                if self.script_path is not None and self.script_path.is_file()
                else f"builtin:{config.driver}"
            )
        self.runner = runner or ScriptRunner()
        self.environment = _environment_identity()
        self.evaluation_id = config_sha256(
            {"config": config.protocol_dict(), "script_sha256": self.script_sha256, "environment": self.environment}
        )

    def _identity(self, model_path: str, eval_args: Mapping[str, Any]) -> str:
        return config_sha256(
            {
                "protocol": self.evaluation_id,
                "model": str(model_path),
                "eval_args": dict(eval_args),
            }
        )

    def _run_dir(self, output_dir: Path, run: int) -> Path:
        return Path(output_dir) / f"run-{run}"

    def _env(self, output_dir: Path, eval_args: Mapping[str, Any]) -> dict[str, str]:
        del output_dir
        env: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
        if self.config.model_family:
            family_key = self.config.model_family.strip().lower().replace("-", "_").replace(".", "_")
            for key, value in _MODEL_FAMILY_ENV_PRESETS.get(family_key, {}).items():
                if key not in os.environ:
                    env[key] = value
            env["INC_MODEL_FAMILY"] = self.config.model_family
        env["SERVER_PORT"] = str(eval_args["SERVER_PORT"]) if eval_args.get("SERVER_PORT") else str(_free_port())
        serve_args = eval_args.get("serve_args")
        if isinstance(serve_args, Mapping) and serve_args:
            from inc_auto_quant.vllm_recipe import encode_serve_args_for_eval

            encoded, _ = encode_serve_args_for_eval(serve_args, driver=self.config.driver)
            for key in ("EXTRA_SERVE_ARGS", "EXTRA_LM_EVAL_MODEL_ARGS"):
                if encoded.get(key) and not eval_args.get(key):
                    env[key] = str(encoded[key])
        for key in ("EXTRA_SERVE_ARGS", "EXTRA_LM_EVAL_MODEL_ARGS"):
            if eval_args.get(key):
                env[key] = str(eval_args[key])
        custom_env = eval_args.get("env")
        if isinstance(custom_env, Mapping):
            for key, value in custom_env.items():
                if value is not None:
                    env[str(key)] = str(value)
        return env

    def _run_with_port_retry(
        self,
        command: list[str],
        *,
        cwd: Path,
        log_path: Path,
        env: Mapping[str, str],
        eval_args: Mapping[str, Any],
    ) -> ScriptRun:
        try:
            return self.runner.run(command, cwd=cwd, log_path=log_path, env=env)
        except BenchmarkError:
            if eval_args.get("SERVER_PORT") or not log_path.is_file():
                raise
            text = log_path.read_text(encoding="utf-8", errors="ignore").lower()
            if "already in use" not in text:
                raise
            retry_env = {**dict(env), "SERVER_PORT": str(_free_port())}
            return self.runner.run(command, cwd=cwd, log_path=log_path, env=retry_env)

    def _details(self, model_path: str, eval_args: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
        clean_eval_args = {k: v for k, v in eval_args.items() if k not in {"_RESOLVED_THINKING_MODE", "_SOURCE_MODEL"}}
        details = {
            "driver": self.config.driver,
            "script_sha256": self.script_sha256,
            "evaluation_id": self.evaluation_id,
            "evaluation_identity_sha256": self._identity(model_path, clean_eval_args),
            **extra,
        }
        if self.config.model_family is not None:
            details["model_family"] = self.config.model_family
        return details

    def _evaluate_single(
        self,
        model_path: str,
        *,
        output_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> EvaluationResult:
        raise NotImplementedError

    def evaluate(
        self,
        model_path: str,
        *,
        output_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> EvaluationResult:
        raw_mode = eval_args.get("THINKING_MODE") if "THINKING_MODE" in eval_args else eval_args.get("thinking_mode")
        if raw_mode is None or raw_mode == "":
            return self._evaluate_single(model_path, output_dir=Path(output_dir), eval_args=eval_args)

        try:
            modes = resolve_thinking_modes(
                str(raw_mode),
                model_path,
                fallback_model=eval_args.get("_SOURCE_MODEL"),
            )
        except ValueError as exc:
            raise BenchmarkError(str(exc)) from exc

        if len(modes) == 1:
            mode = modes[0]
            mode_args = apply_thinking_mode_to_eval_args(eval_args, mode, driver=self.config.driver)
            single = self._evaluate_single(model_path, output_dir=Path(output_dir), eval_args=mode_args)
            return combine_thinking_results({mode: single}, requested_mode=str(raw_mode))

        by_mode: dict[str, EvaluationResult] = {}
        for mode in modes:
            mode_args = apply_thinking_mode_to_eval_args(eval_args, mode, driver=self.config.driver)
            mode_dir = Path(output_dir) / f"thinking_{mode}"
            by_mode[mode] = self._evaluate_single(model_path, output_dir=mode_dir, eval_args=mode_args)
        return combine_thinking_results(by_mode, requested_mode=str(raw_mode))


def _file_sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _with_localhost_no_proxy(env: Mapping[str, str]) -> dict[str, str]:
    merged = dict(env)
    hosts = ("127.0.0.1", "localhost", "0.0.0.0", "::1")
    for var in ("no_proxy", "NO_PROXY"):
        existing = [item.strip() for item in merged.get(var, os.environ.get(var, "")).split(",") if item.strip()]
        for host in hosts:
            if host not in existing:
                existing.append(host)
        merged[var] = ",".join(existing)
    return merged


class LmEvalScriptEvaluator(_BaseEvaluator):
    def _command(self, model_path: str, eval_args: Mapping[str, Any]) -> list[str]:
        command = [
            "bash",
            str(self.script_path),
            f"--model_path={model_path}",
            f"--tasks={','.join(self.config.tasks)}",
            f"--batch_size={eval_args.get('batch_size', self.config.batch_size)}",
        ]
        values = {
            "gpu_memory_utilization": eval_args.get("gpu_memory_utilization", self.config.gpu_memory_utilization),
            "max_model_len": eval_args.get("max_model_len", self.config.max_model_len),
            "static_kv_dtype": eval_args.get("static_kv_dtype"),
            "static_attention_dtype": eval_args.get("static_attention_dtype"),
            "ruler_max_pos": eval_args.get("ruler_max_pos"),
        }
        for name, value in values.items():
            if value is not None:
                command.append(f"--{name}={value}")
        return command

    def _evaluate_single(
        self,
        model_path: str,
        *,
        output_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> EvaluationResult:
        runs = []
        logs = []
        for run in range(1, self.config.num_runs + 1):
            cwd = self._run_dir(output_dir, run)
            log = cwd / "driver.log"
            self._run_with_port_retry(
                self._command(model_path, eval_args),
                cwd=cwd,
                log_path=log,
                env=self._env(cwd, eval_args),
                eval_args=eval_args,
            )
            logs.append(str(log))
            runs.append(_parse_lm_eval(cwd, tasks=self.config.tasks))
        result = _aggregate_lm_eval(runs)
        details = self._details(
            model_path,
            eval_args,
            logs=logs,
            raw_result_sha256s=[run["raw_result_sha256"] for run in runs],
        )
        return EvaluationResult(result["score"], result["metrics"], details=details)


class EvalscopeScriptEvaluator(_BaseEvaluator):
    def _command(self, model_path: str, eval_args: Mapping[str, Any]) -> list[str]:
        command = [
            "bash",
            str(self.script_path),
            f"--model_path={model_path}",
            f"--tasks={','.join(self.config.tasks)}",
            f"--num_runs={eval_args.get('num_runs', self.config.num_runs)}",
            f"--temperature={eval_args.get('temperature', self.config.temperature)}",
        ]
        for name, value in {
            "top_p": eval_args.get("top_p", self.config.top_p),
            "max_tokens": eval_args.get("max_tokens", self.config.max_tokens),
            "max_model_len": eval_args.get("max_model_len", self.config.max_model_len),
            "gpu_memory_utilization": eval_args.get("gpu_memory_utilization", self.config.gpu_memory_utilization),
            "static_kv_dtype": eval_args.get("static_kv_dtype"),
            "static_attention_dtype": eval_args.get("static_attention_dtype"),
            "eval_batch_size": eval_args.get("eval_batch_size"),
        }.items():
            if value is not None:
                command.append(f"--{name}={value}")
        return command

    def _evaluate_single(
        self,
        model_path: str,
        *,
        output_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> EvaluationResult:
        cwd = Path(output_dir) / "run-1"
        log = cwd / "driver.log"
        env = self._env(cwd, eval_args)
        merged_gen = copy.deepcopy(self.config.generation_config)
        extra_gen = eval_args.get("EXTRA_GENERATION_CONFIG")
        if isinstance(extra_gen, str) and extra_gen.strip():
            try:
                parsed_extra = json.loads(extra_gen)
                if isinstance(parsed_extra, dict):
                    merged_gen.update(parsed_extra)
            except ValueError:
                pass
        elif isinstance(extra_gen, Mapping):
            merged_gen.update(copy.deepcopy(dict(extra_gen)))
        if merged_gen:
            env["EXTRA_GENERATION_CONFIG"] = json.dumps(merged_gen, sort_keys=True, separators=(",", ":"))
        self._run_with_port_retry(
            self._command(model_path, eval_args),
            cwd=cwd,
            log_path=log,
            env=env,
            eval_args=eval_args,
        )
        result = _parse_evalscope(cwd, self.config.tasks)
        details = self._details(
            model_path,
            eval_args,
            logs=[str(log)],
            raw_result_sha256=result["raw_result_sha256"],
        )
        return EvaluationResult(result["score"], result["metrics"], details=details)


class DirectLmEvalEvaluator(_BaseEvaluator):
    """Direct Python lm_eval runner using structured argv (shell=False, no .sh wrapper)."""

    def _format_model_args(self, model_path: str, eval_args: Mapping[str, Any]) -> str:
        from inc_auto_quant.vllm_recipe import _SERVER_ONLY_RECIPE_ARGS

        args: dict[str, Any] = {"pretrained": model_path}
        tp = eval_args.get("tensor_parallel_size")
        if tp is not None:
            args["tensor_parallel_size"] = tp
        gpu_mem = eval_args.get("gpu_memory_utilization", self.config.gpu_memory_utilization)
        if gpu_mem is not None:
            args["gpu_memory_utilization"] = gpu_mem
        max_len = eval_args.get("max_model_len", self.config.max_model_len)
        if max_len is not None:
            args["max_model_len"] = max_len
        kv_dtype = eval_args.get("static_kv_dtype", eval_args.get("kv_cache_dtype"))
        if kv_dtype is not None:
            args["kv_cache_dtype"] = kv_dtype
        lm_eval_extra = eval_args.get("lm_eval_model_args")
        if isinstance(lm_eval_extra, Mapping):
            for key, value in lm_eval_extra.items():
                if value is not None:
                    args[str(key)] = value
        serve_args = eval_args.get("serve_args")
        if isinstance(serve_args, Mapping):
            for key, value in serve_args.items():
                if value is not None and key not in _SERVER_ONLY_RECIPE_ARGS:
                    args[str(key)] = value
        needs_json = any(isinstance(val, (dict, list)) or "," in str(val) for val in args.values())
        if needs_json:
            return json.dumps(args, sort_keys=True, separators=(",", ":"))
        return ",".join(f"{key}={value}" for key, value in args.items())

    def _command(self, model_path: str, cwd: Path, eval_args: Mapping[str, Any]) -> list[str]:
        executable = str(eval_args.get("python_executable", sys.executable))
        command = [
            executable,
            "-m",
            "lm_eval",
            "--model",
            self.config.backend,
            "--model_args",
            self._format_model_args(model_path, eval_args),
            "--tasks",
            ",".join(self.config.tasks),
            "--batch_size",
            str(eval_args.get("batch_size", self.config.batch_size)),
            "--output_path",
            str(cwd),
        ]
        if eval_args.get("apply_chat_template"):
            command.append("--apply_chat_template")
        if eval_args.get("fewshot_as_multiturn"):
            command.append("--fewshot_as_multiturn")
        if eval_args.get("num_fewshot") is not None:
            command.extend(["--num_fewshot", str(eval_args["num_fewshot"])])
        if eval_args.get("limit") is not None:
            command.extend(["--limit", str(eval_args["limit"])])
        gen_kwargs = dict(self.config.generation_config)
        if self.config.max_tokens is not None and "max_gen_toks" not in gen_kwargs:
            gen_kwargs["max_gen_toks"] = self.config.max_tokens
        if self.config.top_p is not None and "top_p" not in gen_kwargs:
            gen_kwargs["top_p"] = self.config.top_p
        if self.config.temperature != 0.0 and "temperature" not in gen_kwargs:
            gen_kwargs["temperature"] = self.config.temperature
        if gen_kwargs:
            command.extend(["--gen_kwargs", json.dumps(gen_kwargs, sort_keys=True, separators=(",", ":"))])
        return command

    def _evaluate_single(
        self,
        model_path: str,
        *,
        output_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> EvaluationResult:
        runs = []
        logs = []
        recovered_shutdown_errors: list[dict[str, str]] = []
        for run in range(1, self.config.num_runs + 1):
            cwd = self._run_dir(output_dir, run)
            log = cwd / "driver.log"
            try:
                self.runner.run(
                    self._command(model_path, cwd, eval_args),
                    cwd=cwd,
                    log_path=log,
                    env=self._env(cwd, eval_args),
                )
            except BenchmarkError as exc:
                # vLLM's engine can abort during interpreter finalization after
                # lm_eval has already aggregated and written its complete
                # results_*.json. Trust completed, validated results only for
                # that specific post-results crash; every other nonzero exit
                # remains a failure.
                log_text = log.read_text(encoding="utf-8", errors="ignore") if log.is_file() else ""
                if not _lm_eval_post_results_shutdown_crash(log_text):
                    raise
                try:
                    parsed = _parse_lm_eval(cwd, tasks=self.config.tasks)
                except BenchmarkError:
                    raise exc
                recovered_shutdown_errors.append({"log": str(log), "error": str(exc)})
            else:
                parsed = _parse_lm_eval(cwd, tasks=self.config.tasks)
            logs.append(str(log))
            runs.append(parsed)
        result = _aggregate_lm_eval(runs)
        extra: dict[str, Any] = {}
        if recovered_shutdown_errors:
            extra["recovered_shutdown_errors"] = recovered_shutdown_errors
        details = self._details(
            model_path,
            eval_args,
            logs=logs,
            raw_result_sha256s=[run["raw_result_sha256"] for run in runs],
            **extra,
        )
        return EvaluationResult(result["score"], result["metrics"], details=details)


class DirectEvalscopeEvaluator(_BaseEvaluator):
    """Direct Python evalscope runner managing vLLM server via structured argv (shell=False)."""

    def _generation_config(self, eval_args: Mapping[str, Any]) -> dict[str, Any]:
        gen: dict[str, Any] = {
            "temperature": eval_args.get("temperature", self.config.temperature),
            **copy.deepcopy(self.config.generation_config),
        }
        top_p = eval_args.get("top_p", self.config.top_p)
        if top_p is not None:
            gen.setdefault("top_p", top_p)
        max_tokens = eval_args.get("max_tokens", self.config.max_tokens)
        if max_tokens is not None:
            gen.setdefault("max_tokens", max_tokens)
        ct_kwargs = eval_args.get("chat_template_kwargs")
        if isinstance(ct_kwargs, Mapping) and ct_kwargs:
            extra_body = copy.deepcopy(dict(gen.get("extra_body") or {}))
            merged_ct = {**dict(ct_kwargs), **dict(extra_body.get("chat_template_kwargs") or {})}
            extra_body["chat_template_kwargs"] = merged_ct
            gen["extra_body"] = extra_body
        return gen

    def _evalscope_command(
        self,
        *,
        executable: str,
        served_model: str,
        api_url: str,
        task: str,
        work_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> list[str]:
        command = [
            executable,
            "-m",
            "evalscope.cli.cli",
            "eval",
            "--model",
            served_model,
            "--api-url",
            api_url,
            "--api-key",
            str(eval_args.get("api_key", "EMPTY")),
            "--eval-type",
            "openai_api",
            "--datasets",
            task,
            "--work-dir",
            str(work_dir),
            "--generation-config",
            json.dumps(self._generation_config(eval_args), sort_keys=True, separators=(",", ":")),
        ]
        if eval_args.get("eval_batch_size") is not None:
            command.extend(["--eval-batch-size", str(eval_args["eval_batch_size"])])
        if eval_args.get("limit") is not None:
            command.extend(["--limit", str(eval_args["limit"])])
        return command

    def _server_command(
        self, *, executable: str, model_path: str, port: int, eval_args: Mapping[str, Any]
    ) -> list[str]:
        from inc_auto_quant.vllm_recipe import serve_args_to_argv

        served_model = str(eval_args.get("served_model_name") or Path(model_path).name or model_path)
        serve_args = dict(eval_args.get("serve_args") or {})
        serve_args.setdefault("served_model_name", served_model)
        if eval_args.get("tensor_parallel_size") is not None:
            serve_args.setdefault("tensor_parallel_size", eval_args["tensor_parallel_size"])
        max_len = eval_args.get("max_model_len", self.config.max_model_len)
        if max_len is not None:
            serve_args.setdefault("max_model_len", max_len)
        gpu_mem = eval_args.get("gpu_memory_utilization", self.config.gpu_memory_utilization)
        if gpu_mem is not None:
            serve_args.setdefault("gpu_memory_utilization", gpu_mem)
        kv_dtype = eval_args.get("static_kv_dtype", eval_args.get("kv_cache_dtype"))
        if kv_dtype is not None:
            serve_args.setdefault("kv_cache_dtype", kv_dtype)
        return [
            executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *serve_args_to_argv(serve_args),
        ]

    def _wait_server_ready(self, process: subprocess.Popen[bytes], port: int, log_path: Path, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        health_url = f"http://127.0.0.1:{port}/health"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise BenchmarkError(f"vLLM server exited early with rc={process.returncode}; log: {log_path}")
            try:
                with opener.open(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except (OSError, urllib.error.URLError):
                time.sleep(0.2)
        raise BenchmarkError(f"timed out waiting for vLLM server readiness; log: {log_path}")

    def evaluate(
        self,
        model_path: str,
        *,
        output_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> EvaluationResult:
        raw_mode = eval_args.get("THINKING_MODE") if "THINKING_MODE" in eval_args else eval_args.get("thinking_mode")
        if raw_mode is not None and raw_mode != "" and not eval_args.get("api_url"):
            try:
                modes = resolve_thinking_modes(
                    str(raw_mode),
                    model_path,
                    fallback_model=eval_args.get("_SOURCE_MODEL"),
                )
            except ValueError as exc:
                raise BenchmarkError(str(exc)) from exc
            if len(modes) == 2:
                shared_dir = Path(output_dir) / "shared_server"
                shared_dir.mkdir(parents=True, exist_ok=True)
                executable = str(eval_args.get("python_executable", sys.executable))
                env = _with_localhost_no_proxy(self._env(shared_dir, eval_args))
                port = int(env["SERVER_PORT"])
                server_log = shared_dir / "vllm_server.log"
                environment = _with_localhost_no_proxy({**os.environ, **env})
                server_proc: subprocess.Popen[bytes] | None = None
                server_stream = server_log.open("wb")
                try:
                    server_proc = subprocess.Popen(
                        self._server_command(
                            executable=executable, model_path=model_path, port=port, eval_args=eval_args
                        ),
                        cwd=shared_dir,
                        env=environment,
                        stdout=server_stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    ready_timeout = float(eval_args.get("server_ready_timeout_s", min(600.0, self.runner.timeout_s)))
                    self._wait_server_ready(server_proc, port, server_log, ready_timeout)
                    shared_api = f"http://127.0.0.1:{port}/v1"
                    by_mode: dict[str, EvaluationResult] = {}
                    for mode in modes:
                        mode_args = apply_thinking_mode_to_eval_args(eval_args, mode, driver=self.config.driver)
                        mode_args["api_url"] = shared_api
                        by_mode[mode] = self._evaluate_single(
                            model_path,
                            output_dir=Path(output_dir) / f"thinking_{mode}",
                            eval_args=mode_args,
                        )
                    return combine_thinking_results(by_mode, requested_mode=str(raw_mode))
                finally:
                    if server_proc is not None and server_proc.poll() is None:
                        os.killpg(server_proc.pid, signal.SIGTERM)
                        try:
                            server_proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(server_proc.pid, signal.SIGKILL)
                            server_proc.wait()
                    server_stream.close()
        return super().evaluate(model_path, output_dir=output_dir, eval_args=eval_args)

    def _evaluate_single(
        self,
        model_path: str,
        *,
        output_dir: Path,
        eval_args: Mapping[str, Any],
    ) -> EvaluationResult:
        cwd = Path(output_dir) / "run-1"
        cwd.mkdir(parents=True, exist_ok=True)
        executable = str(eval_args.get("python_executable", sys.executable))
        served_model = str(eval_args.get("served_model_name") or Path(model_path).name or model_path)
        env = _with_localhost_no_proxy(self._env(cwd, eval_args))
        logs: list[str] = []
        api_url = eval_args.get("api_url")
        server_proc: subprocess.Popen[bytes] | None = None
        server_stream = None
        try:
            if not api_url:
                port = int(env["SERVER_PORT"])
                server_log = cwd / "vllm_server.log"
                logs.append(str(server_log))
                environment = _with_localhost_no_proxy({**os.environ, **env})
                server_stream = server_log.open("wb")
                server_proc = subprocess.Popen(
                    self._server_command(executable=executable, model_path=model_path, port=port, eval_args=eval_args),
                    cwd=cwd,
                    env=environment,
                    stdout=server_stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                ready_timeout = float(eval_args.get("server_ready_timeout_s", min(600.0, self.runner.timeout_s)))
                self._wait_server_ready(server_proc, port, server_log, ready_timeout)
                api_url = f"http://127.0.0.1:{port}/v1"
            num_runs = int(eval_args.get("num_runs", self.config.num_runs))
            for task in self.config.tasks:
                for run_idx in range(1, num_runs + 1):
                    work_dir = cwd / task / f"run{run_idx}"
                    log = cwd / f"evalscope_{task}_run{run_idx}.log"
                    self.runner.run(
                        self._evalscope_command(
                            executable=executable,
                            served_model=served_model,
                            api_url=str(api_url),
                            task=task,
                            work_dir=work_dir,
                            eval_args=eval_args,
                        ),
                        cwd=cwd,
                        log_path=log,
                        env=env,
                    )
                    logs.append(str(log))
        finally:
            if server_proc is not None and server_proc.poll() is None:
                os.killpg(server_proc.pid, signal.SIGTERM)
                try:
                    server_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(server_proc.pid, signal.SIGKILL)
                    server_proc.wait()
            if server_stream is not None:
                server_stream.close()
        result = _parse_evalscope(cwd, self.config.tasks)
        details = self._details(
            model_path,
            eval_args,
            logs=logs,
            raw_result_sha256=result["raw_result_sha256"],
        )
        return EvaluationResult(result["score"], result["metrics"], details=details)


def _lm_eval_post_results_shutdown_crash(log_text: str) -> bool:
    if "Saving results aggregated" not in log_text:
        return False
    return (
        "Fatal Python error:" in log_text
        or "terminate called without an active exception" in log_text
    )


_LM_EVAL_NON_METRIC_KEYS = frozenset({"sample_len", "sample_count", "num_samples"})


def _lm_eval_group_leaves(task: str, group_subtasks: Mapping[str, Any]) -> list[str]:
    children = group_subtasks.get(task)
    if not isinstance(children, (list, tuple)) or not children:
        return []
    leaves: list[str] = []
    for child in children:
        child_name = str(child)
        nested = _lm_eval_group_leaves(child_name, group_subtasks)
        leaves.extend(nested if nested else [child_name])
    return sorted(dict.fromkeys(leaves))


def _lm_eval_sample_count(
    task: str,
    value: Mapping[str, Any],
    metric_key: str,
    samples: Mapping[str, Any],
    merged: Mapping[str, Any],
    group_subtasks: Mapping[str, Any],
) -> int | None:
    entry = samples.get(task) or {}
    for key in ("effective", "original"):
        count = entry.get(key)
        if type(count) is int and count > 0:
            return count
    sample_count = value.get("sample_count")
    if isinstance(sample_count, Mapping):
        count = sample_count.get(metric_key)
        if type(count) is int and count > 0:
            return count
    sample_len = value.get("sample_len")
    if type(sample_len) is int and sample_len > 0:
        return sample_len
    children = group_subtasks.get(task)
    if isinstance(children, (list, tuple)):
        total = 0
        for child in children:
            child_name = str(child)
            child_value = merged.get(child_name)
            if not isinstance(child_value, Mapping):
                continue
            child_metric = _lm_eval_metric_key(child_value, {})
            total += _lm_eval_sample_count(child_name, child_value, child_metric, samples, merged, group_subtasks) or 0
        if total > 0:
            return total
    return None


def _parse_lm_eval(root: Path, tasks: Sequence[str] | None = None) -> dict[str, Any]:
    files = sorted(Path(root).rglob("results_*.json"))
    if not files:
        raise BenchmarkError(f"lm_eval produced no results_*.json under {root}")
    merged: dict[str, Any] = {}
    configs: dict[str, Any] = {}
    samples: dict[str, Any] = {}
    group_subtasks: dict[str, Any] = {}
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise BenchmarkError(f"invalid lm_eval result {path}: {exc}") from exc
        results = data.get("results")
        if not isinstance(results, dict) or not results:
            raise BenchmarkError(f"lm_eval result has no results object: {path}")
        file_groups = data.get("groups")
        candidates = dict(results)
        if isinstance(file_groups, dict):
            for task, value in file_groups.items():
                candidates.setdefault(task, value)
        for task, value in candidates.items():
            if task in merged and canonical_json_bytes(merged[task]) != canonical_json_bytes(value):
                raise BenchmarkError(f"lm_eval produced conflicting results for task {task!r}")
            merged[task] = value
        file_configs = data.get("configs")
        if isinstance(file_configs, dict):
            for task, config in file_configs.items():
                configs.setdefault(task, config)
        file_samples = data.get("n-samples")
        if isinstance(file_samples, dict):
            for task, sample in file_samples.items():
                samples.setdefault(task, sample)
        file_subtasks = data.get("group_subtasks")
        if isinstance(file_subtasks, dict):
            for task, children in file_subtasks.items():
                if isinstance(children, (list, tuple)):
                    group_subtasks.setdefault(task, [str(child) for child in children])
    if tasks is not None:
        selected = list(dict.fromkeys(str(task) for task in tasks))
        missing = [task for task in selected if task not in merged]
        if missing:
            raise BenchmarkError(f"lm_eval result is missing requested task(s): {missing}")
    else:
        selected = list(merged)
    metrics = {}
    for task in selected:
        value = merged[task]
        if not isinstance(value, Mapping):
            raise BenchmarkError(f"lm_eval result for {task!r} is not an object")
        config = configs.get(task) or {}
        if not isinstance(config, Mapping):
            config = {}
        metric_key = _lm_eval_metric_key(value, config)
        score = value[metric_key]
        if not _finite(score):
            raise BenchmarkError(f"lm_eval metric {task}/{metric_key} is not finite")
        num_samples = _lm_eval_sample_count(task, value, metric_key, samples, merged, group_subtasks)
        if type(num_samples) is not int or num_samples < 1:
            raise BenchmarkError(f"lm_eval result for {task!r} has no positive sample count")
        fingerprint_payload = {
            "dataset_path": config.get("dataset_path"),
            "dataset_name": config.get("dataset_name"),
            "test_split": config.get("test_split"),
            "num_fewshot": config.get("num_fewshot"),
            "num_samples": num_samples,
        }
        if not config:
            fingerprint_payload["group"] = task
            fingerprint_payload["subtasks"] = _lm_eval_group_leaves(task, group_subtasks)
        metrics[task] = {
            "metric": metric_key,
            "score": score,
            "num_samples": num_samples,
            "sample_fingerprint": config_sha256(fingerprint_payload),
        }
    score = sum(metric["score"] for metric in metrics.values()) / len(metrics)
    return {
        "score": score,
        "metrics": metrics,
        "raw_result_sha256": config_sha256({"results": merged, "configs": configs, "n-samples": samples}),
    }


def _lm_eval_metric_key(result: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    candidates = [
        key
        for key, value in result.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and not key.endswith("_stderr")
        and key not in _LM_EVAL_NON_METRIC_KEYS
    ]
    preferred = (config.get("metric_list") or [{}])[0].get("metric")
    if preferred:
        matching = [key for key in candidates if key.split(",", 1)[0] == preferred]
        if matching:
            return matching[0]
    sample_count = result.get("sample_count")
    if isinstance(sample_count, Mapping):
        for key in sample_count:
            if key in candidates:
                return key
    if not candidates:
        raise BenchmarkError("lm_eval result contains no numeric metric")
    return candidates[0]


def _aggregate_lm_eval(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise BenchmarkError("no lm_eval runs to aggregate")
    metric_names = set(runs[0]["metrics"])
    for run in runs[1:]:
        if set(run["metrics"]) != metric_names:
            raise BenchmarkError("lm_eval runs have different task sets")
    metrics = {}
    for task in sorted(metric_names):
        first = runs[0]["metrics"][task]
        for run in runs[1:]:
            current = run["metrics"][task]
            if (
                current["metric"] != first["metric"]
                or current["num_samples"] != first["num_samples"]
                or current["sample_fingerprint"] != first["sample_fingerprint"]
            ):
                raise BenchmarkError(f"lm_eval runs for {task!r} are not comparable")
        metrics[task] = {
            **first,
            "score": sum(run["metrics"][task]["score"] for run in runs) / len(runs),
        }
    return {
        "score": sum(run["score"] for run in runs) / len(runs),
        "metrics": metrics,
        "raw_result_sha256": config_sha256([run["raw_result_sha256"] for run in runs]),
    }


def _load_eval_summary(script: Path):
    spec = importlib.util.spec_from_file_location("inc_quantization_eval_summary", script)
    if spec is None or spec.loader is None:
        raise BenchmarkError(f"cannot load evalscope summary helper: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_evalscope_output_root(root: Path, tasks: tuple[str, ...]) -> Path:
    root = Path(root)
    probe_task = tasks[0]
    direct_dir = root / probe_task
    if direct_dir.is_dir() and any(direct_dir.glob("run*")):
        return root
    candidates: list[Path] = []
    seen: set[Path] = set()
    for pattern in ("*-evalscope/outputs_*", "**/outputs_*"):
        for cand in sorted(root.glob(pattern)):
            resolved = cand.resolve()
            if resolved in seen or not cand.is_dir():
                continue
            seen.add(resolved)
            task_dir = cand / probe_task
            if task_dir.is_dir() and any(task_dir.glob("run*")):
                candidates.append(cand)
    if candidates:
        candidates.sort(key=lambda item: (item.stat().st_mtime_ns, str(item)))
        return candidates[-1]
    return root


def _parse_evalscope(root: Path, tasks: tuple[str, ...]) -> dict[str, Any]:
    summary_path = _REPO_ROOT / "benchmark" / "evalscope" / "eval_summary.py"
    summary = _load_eval_summary(summary_path)
    resolved_root = _resolve_evalscope_output_root(root, tasks)
    metrics = {}
    hashes = []
    for task in tasks:
        try:
            metric_name, scores = summary.collect_task(str(resolved_root), task)
            kept = summary.trim(scores)
            value = summary.mean([scores[index] for index in kept]) / 100.0
            run_dirs = summary.task_run_dirs(str(resolved_root), task)
            report, metric = summary.load_report(run_dirs[0])
            num_samples = metric.get("num") or report.get("num")
        except (OSError, ValueError, KeyError, TypeError, FileNotFoundError, ZeroDivisionError) as exc:
            raise BenchmarkError(f"invalid evalscope result for {task!r}: {exc}") from exc
        if not _finite(value):
            raise BenchmarkError(f"evalscope score for {task!r} is not finite")
        if type(num_samples) is not int or num_samples < 1:
            raise BenchmarkError(f"evalscope result for {task!r} has no positive sample count")
        metrics[task] = {
            "metric": metric_name,
            "score": value,
            "num_samples": num_samples,
            "sample_fingerprint": config_sha256(
                {
                    "dataset": report.get("dataset"),
                    "config": report.get("config"),
                    "identity": metric.get("identity"),
                    "num_samples": num_samples,
                }
            ),
        }
        hashes.append(
            config_sha256({"task": task, "metric": metric_name, "scores": scores, "num_samples": num_samples})
        )
    return {
        "score": sum(metric["score"] for metric in metrics.values()) / len(metrics),
        "metrics": metrics,
        "raw_result_sha256": config_sha256(hashes),
    }


def make_benchmark_eval_fn(
    config: BenchmarkEvalConfig,
    *,
    advisor: Any | None = None,
    runner: ScriptRunner | None = None,
    script_path: str | Path | None = None,
    timeout_s: float = 3600,
    evaluation_plan: Any | None = None,
    advisor_request: Any | None = None,
    source_model: str | None = None,
) -> Callable[..., EvaluationResult]:
    base_eval_args: dict[str, Any] = {}
    if source_model:
        base_eval_args["_SOURCE_MODEL"] = str(source_model)
    if evaluation_plan is not None:
        if advisor is not None:
            raise BenchmarkError("choose either an evaluation plan or an advisor, not both")
        config = evaluation_plan.benchmark_config
        base_eval_args.update(evaluation_plan.eval_args)
    if advisor is not None:
        from inc_auto_quant.evaluation_advisor import (
            EvaluationAdvice,
            EvaluationAdviceError,
            EvaluationNeedsReview,
            validate_evaluation_advice,
        )
        from inc_auto_quant.vllm_recipe import encode_serve_args_for_eval

        if advisor_request is None:
            raise BenchmarkError("advisor requires an EvaluationAdviceRequest")
        proposal = advisor.propose(advisor_request)
        try:
            validate_evaluation_advice(advisor_request, proposal)
        except EvaluationAdviceError as exc:
            raise BenchmarkError(str(exc)) from exc
        if isinstance(proposal, EvaluationNeedsReview):
            raise BenchmarkError(f"evaluation advisor requires review: {proposal.reason}")
        if not isinstance(proposal, EvaluationAdvice):
            raise BenchmarkError("evaluation advisor returned an unsupported response")
        config = proposal.config
        base_eval_args.update(proposal.eval_args)
        encoded, _ = encode_serve_args_for_eval(proposal.serve_args, driver=config.driver)
        base_eval_args.update(encoded)
    if runner is None:
        runner = ScriptRunner(timeout_s=timeout_s)
    evaluator: BenchmarkEvaluator
    if config.driver == "lm_eval":
        evaluator = DirectLmEvalEvaluator(config, runner=runner, script_path=script_path)
    elif config.driver == "evalscope":
        evaluator = DirectEvalscopeEvaluator(config, runner=runner, script_path=script_path)
    elif config.driver == "lm_eval_script":
        evaluator = LmEvalScriptEvaluator(config, runner=runner, script_path=script_path)
    else:
        evaluator = EvalscopeScriptEvaluator(config, runner=runner, script_path=script_path)

    def eval_fn(model_path: str, *, output_dir: Path, eval_args: Mapping[str, Any]) -> EvaluationResult:
        merged = {**base_eval_args, **dict(eval_args)}
        return evaluator.evaluate(model_path, output_dir=Path(output_dir), eval_args=merged)

    eval_fn.evaluator = evaluator
    eval_fn.evaluation_id = evaluator.evaluation_id
    return eval_fn
