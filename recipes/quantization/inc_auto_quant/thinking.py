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

"""Thinking dual-mode detection, harness argument injection, and result pairing."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from inc_auto_quant.sweep import EvaluationResult

THINKING_MODES = ("auto", "on", "off", "both")
_CONCRETE_MODES = ("on", "off")


def _extract_template_text(raw_template: Any) -> str:
    if isinstance(raw_template, str):
        return raw_template
    if isinstance(raw_template, list):
        parts = []
        for entry in raw_template:
            if isinstance(entry, Mapping) and isinstance(entry.get("template"), str):
                parts.append(entry["template"])
            elif isinstance(entry, str):
                parts.append(entry)
        return "\n".join(parts)
    return ""


def detect_thinking_capable(model: str | Path) -> bool:
    """Return True if *model*'s chat template exposes an ``enable_thinking`` toggle.

    Models whose Jinja template checks ``enable_thinking`` (Qwen3/3.5/4, GLM-4.5+,
    DeepSeek-V3.1+, etc.) can serve both reasoning (``on``) and non-reasoning
    (``off``) modes from the same checkpoint. Models without that template switch
    cannot be toggled via ``enable_thinking=False`` and therefore default to a
    single ``on`` pass under ``thinking_mode='auto'``.
    """
    if not model:
        return False
    root = Path(str(model)).expanduser()
    if not root.is_dir():
        return False

    jinja_path = root / "chat_template.jinja"
    if jinja_path.is_file():
        try:
            if "enable_thinking" in jinja_path.read_text(encoding="utf-8", errors="replace"):
                return True
        except OSError:
            pass

    tok_cfg_path = root / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            payload = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, Mapping):
            template_text = _extract_template_text(payload.get("chat_template"))
            if "enable_thinking" in template_text:
                return True

    return False


def resolve_thinking_modes(
    thinking_mode: str | None,
    model: str | Path,
    *,
    fallback_model: str | Path | None = None,
) -> tuple[str, ...]:
    """Resolve configured *thinking_mode* into concrete modes ``('on',)``, ``('off',)``, or ``('on', 'off')``.

    Returns ``()`` when *thinking_mode* is ``None`` or empty so legacy callers
    without ``THINKING_MODE`` run a single unmodified pass.
    """
    if thinking_mode is None or thinking_mode == "":
        return ()
    normalized = str(thinking_mode).strip().lower()
    if normalized not in THINKING_MODES:
        raise ValueError(f"unsupported thinking_mode: {thinking_mode!r}; expected one of {THINKING_MODES}")
    if normalized == "both":
        return ("on", "off")
    if normalized in _CONCRETE_MODES:
        return (normalized,)
    capable = detect_thinking_capable(model) or (fallback_model is not None and detect_thinking_capable(fallback_model))
    return ("on", "off") if capable else ("on",)


def apply_thinking_mode_to_eval_args(
    eval_args: Mapping[str, Any],
    mode: str,
    *,
    driver: str,
) -> dict[str, Any]:
    """Return a copy of *eval_args* configured for concrete thinking *mode* (``'on'`` or ``'off'``)."""
    if mode not in _CONCRETE_MODES:
        raise ValueError(f"concrete thinking mode must be 'on' or 'off', got {mode!r}")

    out = copy.deepcopy(dict(eval_args))
    out.pop("thinking_mode", None)
    out.pop("_SOURCE_MODEL", None)
    out["THINKING_MODE"] = mode
    out["_RESOLVED_THINKING_MODE"] = mode

    if mode == "on":
        return out

    # mode == "off": inject non-thinking switch while preserving explicit user overrides.
    if driver == "lm_eval":
        lm_model_args = dict(out.get("lm_eval_model_args") or {})
        lm_model_args.setdefault("enable_thinking", False)
        out["lm_eval_model_args"] = lm_model_args
        out.setdefault("apply_chat_template", True)
    elif driver == "lm_eval_script":
        existing = str(out.get("EXTRA_LM_EVAL_MODEL_ARGS") or "").strip().strip(",")
        if "enable_thinking=" not in existing:
            out["EXTRA_LM_EVAL_MODEL_ARGS"] = (
                f"{existing},enable_thinking=False" if existing else "enable_thinking=False"
            )
    elif driver == "evalscope":
        ct_kwargs = dict(out.get("chat_template_kwargs") or {})
        ct_kwargs.setdefault("enable_thinking", False)
        out["chat_template_kwargs"] = ct_kwargs
    elif driver == "evalscope_script":
        raw_gen = out.get("EXTRA_GENERATION_CONFIG")
        gen_cfg: dict[str, Any] = {}
        if isinstance(raw_gen, str) and raw_gen.strip():
            try:
                parsed = json.loads(raw_gen)
                if isinstance(parsed, dict):
                    gen_cfg = parsed
            except ValueError:
                gen_cfg = {}
        elif isinstance(raw_gen, Mapping):
            gen_cfg = copy.deepcopy(dict(raw_gen))
        extra_body = dict(gen_cfg.get("extra_body") or {})
        ct_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
        ct_kwargs.setdefault("enable_thinking", False)
        extra_body["chat_template_kwargs"] = ct_kwargs
        gen_cfg["extra_body"] = extra_body
        out["EXTRA_GENERATION_CONFIG"] = json.dumps(gen_cfg, sort_keys=True, separators=(",", ":"))
    return out


def combine_thinking_results(
    by_mode: Mapping[str, "EvaluationResult"],
    *,
    requested_mode: str,
) -> "EvaluationResult":
    """Combine single- or dual-mode ``EvaluationResult`` objects into one contract-valid result."""
    from inc_auto_quant.sweep import EvaluationResult

    if not by_mode:
        raise ValueError("by_mode must be nonempty")

    ordered_modes = [m for m in _CONCRETE_MODES if m in by_mode] + [m for m in by_mode if m not in _CONCRETE_MODES]

    if len(ordered_modes) == 1:
        only_mode = ordered_modes[0]
        single = by_mode[only_mode]
        details = {
            **copy.deepcopy(single.details),
            "thinking_mode": only_mode,
            "thinking_requested_mode": requested_mode,
        }
        return EvaluationResult(
            score=single.score,
            metrics=copy.deepcopy(single.metrics),
            throughput=single.throughput,
            details=details,
        )

    merged_metrics: dict[str, dict[str, Any]] = {}
    serialized_modes: dict[str, dict[str, Any]] = {}
    scores: list[float] = []
    throughput: float | None = None
    first_details = copy.deepcopy(by_mode[ordered_modes[0]].details)
    first_details.pop("_RESOLVED_THINKING_MODE", None)

    for mode in ordered_modes:
        res = by_mode[mode]
        scores.append(res.score)
        if throughput is None and res.throughput is not None:
            throughput = res.throughput
        serialized_modes[mode] = res.to_dict()
        for task_name, metric_entry in res.metrics.items():
            merged_metrics[f"thinking_{mode}:{task_name}"] = copy.deepcopy(metric_entry)

    details = {
        **first_details,
        "thinking_mode": "both",
        "thinking_requested_mode": requested_mode,
        "thinking_modes": serialized_modes,
    }
    return EvaluationResult(
        score=sum(scores) / len(scores),
        metrics=merged_metrics,
        throughput=throughput,
        details=details,
    )
