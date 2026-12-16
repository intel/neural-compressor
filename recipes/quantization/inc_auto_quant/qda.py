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
import math
import re
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from inc_auto_quant.contracts import config_sha256, sha256_bytes

_SHA256 = re.compile(r"[0-9a-f]{64}")
_MODES = {"off", "observe", "prune"}
_FALLBACKS = {"full_eval", "fail"}
DEFAULT_SELF_CHECK_MAX_KL = 1e-3


class QdaError(ValueError):
    pass


class QdaIdentityError(QdaError):
    pass


class QdaPolicyError(QdaError):
    pass


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sha(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise QdaError(f"{field_name} must be a 64-character lowercase hex digest")
    return value


@dataclass(frozen=True)
class QdaReferenceConfig:
    prompts: Path
    executable: str = "qda-kl"
    answers: int = 1
    seed: int = 17
    max_tokens: int = 1024
    tp: int = 1
    thinking: str | None = None
    timeout_s: int = 3600
    serve_args: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] | None = None
    gpu_memory_utilization: float | None = None
    self_check_max_kl: float | None = None

    def __post_init__(self):
        if not str(self.prompts):
            raise QdaError("QDA prompts path is required")
        if self.answers < 1 or self.max_tokens < 1 or self.tp < 1 or self.timeout_s < 1:
            raise QdaError("QDA answers/max_tokens/tp/timeout_s must be positive")
        if self.thinking not in {None, "on", "off"}:
            raise QdaError("QDA thinking must be on, off, or null")
        if not isinstance(self.serve_args, dict):
            raise QdaError("QDA serve_args must be an object")
        if self.sampling is not None and not isinstance(self.sampling, dict):
            raise QdaError("QDA sampling must be an object or null")
        if self.gpu_memory_utilization is not None and not (0 < self.gpu_memory_utilization <= 1):
            raise QdaError("QDA gpu_memory_utilization must be in (0, 1]")
        if self.self_check_max_kl is not None and self.self_check_max_kl < 0:
            raise QdaError("QDA self_check_max_kl must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompts": str(self.prompts),
            "executable": self.executable,
            "answers": self.answers,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "tp": self.tp,
            "thinking": self.thinking,
            "timeout_s": self.timeout_s,
            "serve_args": copy.deepcopy(self.serve_args),
            "sampling": copy.deepcopy(self.sampling),
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "self_check_max_kl": self.self_check_max_kl,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QdaReferenceConfig":
        return cls(
            prompts=Path(data["prompts"]),
            executable=data.get("executable", "qda-kl"),
            answers=data.get("answers", 1),
            seed=data.get("seed", 17),
            max_tokens=data.get("max_tokens", 1024),
            tp=data.get("tp", 1),
            thinking=data.get("thinking"),
            timeout_s=data.get("timeout_s", 3600),
            serve_args=copy.deepcopy(data.get("serve_args", {})),
            sampling=copy.deepcopy(data.get("sampling")),
            gpu_memory_utilization=data.get("gpu_memory_utilization"),
            self_check_max_kl=data.get("self_check_max_kl"),
        )


@dataclass(frozen=True)
class QdaPolicy:
    reference: QdaReferenceConfig
    mode: str = "observe"
    top_k: int = 4
    per_domain: int = 1
    protected_candidates: tuple[str, ...] = ()
    kl_tie_nats: float = 0.0
    max_optional_keep: int | None = None
    validation_report: Path | None = None
    fallback: str = "full_eval"
    require_validation: bool = True

    def __post_init__(self):
        if self.mode not in _MODES:
            raise QdaPolicyError(f"unsupported QDA mode: {self.mode!r}")
        if self.top_k < 1 or self.per_domain < 1:
            raise QdaPolicyError("QDA top_k and per_domain must be positive")
        if self.kl_tie_nats < 0:
            raise QdaPolicyError("QDA kl_tie_nats must be nonnegative")
        if self.max_optional_keep is not None and self.max_optional_keep < 1:
            raise QdaPolicyError("QDA max_optional_keep must be positive or null")
        if self.fallback not in _FALLBACKS:
            raise QdaPolicyError(f"unsupported QDA fallback: {self.fallback!r}")
        if len(set(self.protected_candidates)) != len(self.protected_candidates):
            raise QdaPolicyError("QDA protected candidates must be unique")

    @property
    def sha256(self) -> str:
        return config_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "reference": self.reference.to_dict(),
            "mode": self.mode,
            "top_k": self.top_k,
            "per_domain": self.per_domain,
            "protected_candidates": list(self.protected_candidates),
            "kl_tie_nats": self.kl_tie_nats,
            "max_optional_keep": self.max_optional_keep,
            "validation_report": str(self.validation_report) if self.validation_report is not None else None,
            "fallback": self.fallback,
        }
        if not self.require_validation:
            payload["require_validation"] = False
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QdaPolicy":
        return cls(
            reference=QdaReferenceConfig.from_dict(data["reference"]),
            mode=data.get("mode", "observe"),
            top_k=data.get("top_k", 4),
            per_domain=data.get("per_domain", 1),
            protected_candidates=tuple(data.get("protected_candidates", ())),
            kl_tie_nats=data.get("kl_tie_nats", 0.0),
            max_optional_keep=data.get("max_optional_keep"),
            validation_report=Path(data["validation_report"]) if data.get("validation_report") else None,
            fallback=data.get("fallback", "full_eval"),
            require_validation=bool(data.get("require_validation", True)),
        )


@dataclass(frozen=True)
class QdaReference:
    status: str
    source: str
    revision: str
    source_fingerprint: str
    prompts_sha256: str | None
    content_sha256: str | None
    tokenizer_sha256: str | None
    qda_version: str
    vllm_version: str
    tp: int
    domains: tuple[str, ...]
    domain_tokens: dict[str, int]
    self_check_kl_nats: float | None
    config: QdaReferenceConfig
    elapsed_s: float = 0.0
    reason: str | None = None
    path: str | None = None

    def __post_init__(self):
        if self.status not in {"available", "unavailable"}:
            raise QdaError(f"unsupported QDA reference status: {self.status!r}")
        if self.tp < 1:
            raise QdaError("QDA reference tp must be positive")
        if len(set(self.domains)) != len(self.domains):
            raise QdaError("QDA reference domains must be unique")
        if not isinstance(self.domain_tokens, dict):
            raise QdaError("QDA reference domain_tokens must be an object")
        for domain, count in self.domain_tokens.items():
            if not isinstance(domain, str) or type(count) is not int or count < 0:
                raise QdaError("QDA reference domain_tokens must map names to nonnegative integers")
        if self.elapsed_s < 0:
            raise QdaError("QDA reference elapsed_s must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source": self.source,
            "path": self.path,
            "revision": self.revision,
            "source_fingerprint": self.source_fingerprint,
            "prompts_sha256": self.prompts_sha256,
            "content_sha256": self.content_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "qda_version": self.qda_version,
            "vllm_version": self.vllm_version,
            "tp": self.tp,
            "domains": list(self.domains),
            "domain_tokens": dict(self.domain_tokens),
            "self_check_kl_nats": self.self_check_kl_nats,
            "config": self.config.to_dict(),
            "elapsed_s": self.elapsed_s,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QdaReference":
        return cls(
            status=data["status"],
            source=data["source"],
            path=data.get("path"),
            revision=data["revision"],
            source_fingerprint=data["source_fingerprint"],
            prompts_sha256=data.get("prompts_sha256"),
            content_sha256=data.get("content_sha256"),
            tokenizer_sha256=data.get("tokenizer_sha256"),
            qda_version=data["qda_version"],
            vllm_version=data["vllm_version"],
            tp=data["tp"],
            domains=tuple(data["domains"]),
            domain_tokens=dict(data.get("domain_tokens", {})),
            self_check_kl_nats=data.get("self_check_kl_nats"),
            config=QdaReferenceConfig.from_dict(data["config"]),
            elapsed_s=data.get("elapsed_s", 0.0),
            reason=data.get("reason"),
        )


@dataclass(frozen=True)
class QdaResult:
    status: str
    kl_nats: float | None
    domains_kl_nats: dict[str, float]
    flip_rate: float | None
    tokens: int
    score_sha256: str | None
    reference_content_sha256: str | None
    elapsed_s: float
    reason: str | None
    tokenizer_sha256: str | None = None
    kernels: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in {"measured", "unavailable", "incomplete"}:
            raise QdaError(f"unsupported QDA status: {self.status!r}")
        if self.kl_nats is not None and (not _finite(self.kl_nats) or self.kl_nats < 0):
            raise QdaError("QDA kl_nats must be finite and nonnegative or null")
        if not isinstance(self.domains_kl_nats, dict):
            raise QdaError("QDA domains_kl_nats must be an object")
        for domain, value in self.domains_kl_nats.items():
            if not isinstance(domain, str) or not _finite(value) or value < 0:
                raise QdaError("QDA domain KL values must be finite and nonnegative")
        if self.flip_rate is not None and (not _finite(self.flip_rate) or not (0 <= self.flip_rate <= 1)):
            raise QdaError("QDA flip_rate must be in [0, 1] or null")
        if type(self.tokens) is not int or self.tokens < 0:
            raise QdaError("QDA tokens must be a nonnegative integer")
        if self.elapsed_s < 0 or not _finite(self.elapsed_s):
            raise QdaError("QDA elapsed_s must be finite and nonnegative")
        if not isinstance(self.kernels, dict):
            raise QdaError("QDA kernels must be an object")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "kl_nats": self.kl_nats,
            "domains_kl_nats": dict(self.domains_kl_nats),
            "flip_rate": self.flip_rate,
            "tokens": self.tokens,
            "score_sha256": self.score_sha256,
            "reference_content_sha256": self.reference_content_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "kernels": copy.deepcopy(self.kernels),
            "elapsed_s": self.elapsed_s,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QdaResult":
        return cls(
            status=data["status"],
            kl_nats=data.get("kl_nats"),
            domains_kl_nats=dict(data.get("domains_kl_nats", {})),
            flip_rate=data.get("flip_rate"),
            tokens=data["tokens"],
            score_sha256=data.get("score_sha256"),
            reference_content_sha256=data.get("reference_content_sha256"),
            tokenizer_sha256=data.get("tokenizer_sha256"),
            kernels=copy.deepcopy(data.get("kernels", {})),
            elapsed_s=data["elapsed_s"],
            reason=data.get("reason"),
        )


def unavailable_qda_result(reason: str, reference: QdaReference | None = None, *, elapsed_s: float = 0.0) -> QdaResult:
    return QdaResult(
        status="unavailable",
        kl_nats=None,
        domains_kl_nats={},
        flip_rate=None,
        tokens=0,
        score_sha256=None,
        reference_content_sha256=reference.content_sha256 if reference is not None else None,
        tokenizer_sha256=reference.tokenizer_sha256 if reference is not None else None,
        kernels={},
        elapsed_s=elapsed_s,
        reason=reason,
    )


class QdaScorer(Protocol):
    def prepare_reference(
        self,
        source: str,
        *,
        config: QdaReferenceConfig,
        output_dir: Path,
    ) -> QdaReference: ...

    def score(
        self,
        checkpoint: str,
        *,
        reference: QdaReference,
        output_dir: Path,
    ) -> QdaResult: ...


def validate_qda_reference(
    reference: QdaReference,
    *,
    policy: QdaPolicy | None = None,
    require_self_check: bool = False,
    check_prompts: bool = True,
) -> None:
    if reference.status != "available":
        raise QdaIdentityError(f"QDA reference is unavailable: {reference.reason}")
    _sha(reference.source_fingerprint, "reference source_fingerprint")
    _sha(reference.content_sha256, "reference content_sha256")
    _sha(reference.prompts_sha256, "reference prompts_sha256")
    _sha(reference.tokenizer_sha256, "reference tokenizer_sha256")
    if not reference.qda_version or not reference.vllm_version:
        raise QdaIdentityError("QDA and vLLM versions must be recorded")
    if not reference.domains:
        raise QdaIdentityError("QDA reference has no domains")
    missing = set(reference.domains) - set(reference.domain_tokens)
    if missing:
        raise QdaIdentityError(f"QDA reference is missing domain token counts: {sorted(missing)}")
    if require_self_check and reference.self_check_kl_nats is None:
        raise QdaIdentityError("QDA source self-check is required")
    if reference.self_check_kl_nats is not None and (
        not _finite(reference.self_check_kl_nats) or reference.self_check_kl_nats < 0
    ):
        raise QdaIdentityError("QDA source self-check must be finite and nonnegative")
    if policy is not None:
        if reference.tp != policy.reference.tp:
            raise QdaIdentityError("QDA reference TP does not match the policy")
        if reference.config.to_dict() != policy.reference.to_dict():
            raise QdaIdentityError("QDA reference config does not match the policy")
        if (
            policy.reference.self_check_max_kl is not None
            and reference.self_check_kl_nats is not None
            and reference.self_check_kl_nats > policy.reference.self_check_max_kl
        ):
            raise QdaIdentityError("QDA source self-check exceeds self_check_max_kl")
    if check_prompts:
        prompts = Path(reference.config.prompts)
        if not prompts.is_file():
            raise QdaIdentityError(f"QDA prompts are missing: {prompts}")
        if sha256_bytes(prompts.read_bytes()) != reference.prompts_sha256:
            raise QdaIdentityError("QDA prompts hash does not match the reference")


def validate_qda_result(
    result: QdaResult,
    reference: QdaReference | None = None,
    *,
    require_domains: bool = True,
) -> None:
    if result.status != "measured":
        raise QdaIdentityError(f"QDA result is not measured: {result.status}")
    if result.kl_nats is None or not _finite(result.kl_nats) or result.kl_nats < 0:
        raise QdaIdentityError("QDA global KL must be finite and nonnegative")
    if result.tokens < 1:
        raise QdaIdentityError("QDA result has no tokens")
    _sha(result.score_sha256, "QDA score_sha256")
    if reference is not None:
        if result.reference_content_sha256 != reference.content_sha256:
            raise QdaIdentityError("QDA result reference identity does not match")
        if result.tokenizer_sha256 != reference.tokenizer_sha256:
            raise QdaIdentityError("QDA result tokenizer identity does not match")
        if require_domains and set(result.domains_kl_nats) != set(reference.domains):
            raise QdaIdentityError("QDA result domain coverage does not match the reference")
    if not result.kernels:
        raise QdaIdentityError("QDA measured result has no kernel evidence")


@dataclass(frozen=True)
class ShortlistEntry:
    candidate_id: str
    shortlisted: bool
    decision: str
    rules: tuple[str, ...]
    kl_nats: float | None
    domains_kl_nats: dict[str, float]
    tie_margin_nats: float | None
    full_eval_required: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "shortlisted": self.shortlisted,
            "decision": self.decision,
            "rules": list(self.rules),
            "kl_nats": self.kl_nats,
            "domains_kl_nats": dict(self.domains_kl_nats),
            "tie_margin_nats": self.tie_margin_nats,
            "full_eval_required": self.full_eval_required,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ShortlistDecision:
    coverage: str
    fallback: str | None
    reference_content_sha256: str | None
    policy_sha256: str
    decisions: tuple[ShortlistEntry, ...]
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "coverage": self.coverage,
            "fallback": self.fallback,
            "reference_content_sha256": self.reference_content_sha256,
            "policy_sha256": self.policy_sha256,
            "decisions": [item.to_dict() for item in self.decisions],
        }


def _fallback_shortlist(
    results: Mapping[str, QdaResult],
    candidate_order: Sequence[str],
    *,
    policy: QdaPolicy,
    reference: QdaReference | None,
    fallback: str,
    disqualified: set[str] | None = None,
) -> ShortlistDecision:
    disqualified = disqualified or set()
    decisions = []
    for candidate_id in candidate_order:
        if candidate_id in disqualified:
            decisions.append(
                ShortlistEntry(
                    candidate_id=candidate_id,
                    shortlisted=False,
                    decision="disqualified",
                    rules=("candidate_failed",),
                    kl_nats=None,
                    domains_kl_nats={},
                    tie_margin_nats=None,
                    full_eval_required=False,
                    reason="candidate failed prior to QDA shortlist",
                )
            )
            continue
        result = results.get(candidate_id)
        keep = fallback == "full_eval"
        decisions.append(
            ShortlistEntry(
                candidate_id=candidate_id,
                shortlisted=keep,
                decision="fallback_full_eval" if keep else "unavailable",
                rules=(f"fallback:{fallback}",),
                kl_nats=result.kl_nats if result is not None else None,
                domains_kl_nats=dict(result.domains_kl_nats) if result is not None else {},
                tie_margin_nats=None,
                full_eval_required=keep,
                reason=(
                    "QDA unavailable; full evaluation required"
                    if keep
                    else f"QDA unavailable; policy fallback={fallback}"
                ),
            )
        )
    return ShortlistDecision(
        coverage="full" if fallback == "full_eval" else "shortlisted",
        fallback=fallback,
        reference_content_sha256=reference.content_sha256 if reference is not None else None,
        policy_sha256=policy.sha256,
        decisions=tuple(decisions),
    )


def select_shortlist(
    results: Mapping[str, QdaResult],
    *,
    policy: QdaPolicy,
    candidate_order: Sequence[str],
    reference: QdaReference | None = None,
    disqualified_candidates: Collection[str] = (),
) -> ShortlistDecision:
    order = tuple(candidate_order)
    if not order or len(set(order)) != len(order):
        raise QdaPolicyError("candidate_order must be nonempty and unique")
    if set(policy.protected_candidates) - set(order):
        raise QdaPolicyError("protected candidates must exist in candidate_order")
    disqualified = set(disqualified_candidates)
    unknown_disqualified = disqualified - set(order)
    if unknown_disqualified:
        raise QdaPolicyError(f"disqualified candidates not in candidate_order: {sorted(unknown_disqualified)}")
    extra = set(results) - set(order)
    if extra:
        raise QdaPolicyError(f"QDA results contain unknown candidates: {sorted(extra)}")

    if policy.mode in {"off", "observe"}:
        decisions = []
        for candidate_id in order:
            if candidate_id in disqualified:
                decisions.append(
                    ShortlistEntry(
                        candidate_id=candidate_id,
                        shortlisted=False,
                        decision="disqualified",
                        rules=("candidate_failed",),
                        kl_nats=None,
                        domains_kl_nats={},
                        tie_margin_nats=None,
                        full_eval_required=False,
                        reason="candidate failed prior to evaluation",
                    )
                )
                continue
            result = results.get(candidate_id)
            if (
                policy.mode == "observe"
                and result is not None
                and result.status == "measured"
                and reference is not None
            ):
                validate_qda_result(result, reference)
            decisions.append(
                ShortlistEntry(
                    candidate_id=candidate_id,
                    shortlisted=True,
                    decision="not_requested" if policy.mode == "off" else "observe",
                    rules=("qda_off",) if policy.mode == "off" else ("observe",),
                    kl_nats=result.kl_nats if result is not None else None,
                    domains_kl_nats=dict(result.domains_kl_nats) if result is not None else {},
                    tie_margin_nats=None,
                    full_eval_required=True,
                    reason="QDA does not change the formal evaluation set",
                )
            )
        return ShortlistDecision(
            coverage="full",
            fallback=None,
            reference_content_sha256=reference.content_sha256 if reference is not None else None,
            policy_sha256=policy.sha256,
            decisions=tuple(decisions),
        )

    measured: dict[str, QdaResult] = {}
    unmeasured: set[str] = set()
    for candidate_id in order:
        if candidate_id in disqualified:
            continue
        result = results.get(candidate_id)
        if result is None or result.status != "measured":
            unmeasured.add(candidate_id)
            continue
        validate_qda_result(result, reference)
        measured[candidate_id] = result
    if not measured:
        return _fallback_shortlist(
            results,
            order,
            policy=policy,
            reference=reference,
            fallback=policy.fallback,
            disqualified=disqualified,
        )

    index = {candidate_id: position for position, candidate_id in enumerate(order)}
    ranked = sorted(measured, key=lambda cid: (measured[cid].kl_nats, index[cid], cid))
    top = ranked[: min(policy.top_k, len(ranked))]
    boundary = max(measured[cid].kl_nats for cid in top)
    global_top = {cid: "global_top_k" for cid in top}
    tied = {
        cid: "kl_tie"
        for cid in ranked
        if measured[cid].kl_nats <= boundary + policy.kl_tie_nats and cid not in global_top
    }

    domains = (
        tuple(sorted(reference.domains))
        if reference is not None
        else tuple(sorted({domain for result in measured.values() for domain in result.domains_kl_nats}))
    )
    domain_top: dict[str, set[str]] = {}
    for domain in domains:
        candidates = [cid for cid in ranked if domain in measured[cid].domains_kl_nats]
        candidates.sort(key=lambda cid: (measured[cid].domains_kl_nats[domain], index[cid], cid))
        domain_top[domain] = set(candidates[: policy.per_domain])

    selected = set(global_top) | set(tied)
    for domain, candidates in domain_top.items():
        selected |= candidates
    protected = set(policy.protected_candidates) - disqualified
    selected |= protected & set(measured)

    optional = (selected - protected) & set(measured)
    dropped_by_cap: set[str] = set()
    if policy.max_optional_keep is not None and len(optional) > policy.max_optional_keep:
        optional_ranked = sorted(optional, key=lambda cid: (measured[cid].kl_nats, index[cid], cid))
        kept_optional = set(optional_ranked[: policy.max_optional_keep])
        dropped_by_cap = optional - kept_optional
        selected -= dropped_by_cap

    decisions = []
    for candidate_id in order:
        if candidate_id in disqualified:
            decisions.append(
                ShortlistEntry(
                    candidate_id=candidate_id,
                    shortlisted=False,
                    decision="disqualified",
                    rules=("candidate_failed",),
                    kl_nats=None,
                    domains_kl_nats={},
                    tie_margin_nats=None,
                    full_eval_required=False,
                    reason="candidate failed prior to QDA shortlist",
                )
            )
            continue
        if candidate_id in protected:
            if candidate_id in measured:
                rules = ["protected"]
                if candidate_id in global_top:
                    rules.append("global_top_k")
                if candidate_id in tied:
                    rules.append("kl_tie")
                for domain, candidates in domain_top.items():
                    if candidate_id in candidates:
                        rules.append(f"domain_top:{domain}")
                decisions.append(
                    ShortlistEntry(
                        candidate_id=candidate_id,
                        shortlisted=True,
                        decision="protected",
                        rules=tuple(rules),
                        kl_nats=measured[candidate_id].kl_nats,
                        domains_kl_nats=dict(measured[candidate_id].domains_kl_nats),
                        tie_margin_nats=measured[candidate_id].kl_nats - boundary,
                        full_eval_required=True,
                        reason="protected candidate always receives full evaluation",
                    )
                )
            else:
                raw = results.get(candidate_id)
                decisions.append(
                    ShortlistEntry(
                        candidate_id=candidate_id,
                        shortlisted=True,
                        decision="protected",
                        rules=("protected", "qda_unavailable"),
                        kl_nats=None,
                        domains_kl_nats={},
                        tie_margin_nats=None,
                        full_eval_required=True,
                        reason="protected candidate always receives full evaluation (QDA unavailable)",
                    )
                )
            continue
        if candidate_id in unmeasured:
            raw = results.get(candidate_id)
            reason = raw.reason if raw is not None and raw.reason else "candidate QDA score unavailable"
            decisions.append(
                ShortlistEntry(
                    candidate_id=candidate_id,
                    shortlisted=False,
                    decision="disqualified",
                    rules=("qda_unavailable",),
                    kl_nats=None,
                    domains_kl_nats={},
                    tie_margin_nats=None,
                    full_eval_required=False,
                    reason=reason,
                )
            )
            continue
        if candidate_id in selected:
            rules = []
            if candidate_id in global_top:
                rules.append("global_top_k")
            if candidate_id in tied:
                rules.append("kl_tie")
            for domain, candidates in domain_top.items():
                if candidate_id in candidates:
                    rules.append(f"domain_top:{domain}")
            decisions.append(
                ShortlistEntry(
                    candidate_id=candidate_id,
                    shortlisted=True,
                    decision="shortlisted",
                    rules=tuple(rules),
                    kl_nats=measured[candidate_id].kl_nats,
                    domains_kl_nats=dict(measured[candidate_id].domains_kl_nats),
                    tie_margin_nats=measured[candidate_id].kl_nats - boundary,
                    full_eval_required=True,
                    reason="selected by QDA shortlist",
                )
            )
        else:
            decisions.append(
                ShortlistEntry(
                    candidate_id=candidate_id,
                    shortlisted=False,
                    decision="deferred",
                    rules=("max_optional_keep",) if candidate_id in dropped_by_cap else (),
                    kl_nats=measured[candidate_id].kl_nats,
                    domains_kl_nats=dict(measured[candidate_id].domains_kl_nats),
                    tie_margin_nats=measured[candidate_id].kl_nats - boundary,
                    full_eval_required=False,
                    reason="not selected by QDA shortlist",
                )
            )
    return ShortlistDecision(
        coverage="shortlisted",
        fallback=None,
        reference_content_sha256=reference.content_sha256 if reference is not None else None,
        policy_sha256=policy.sha256,
        decisions=tuple(decisions),
    )


@dataclass(frozen=True)
class QdaCostReport:
    reference_elapsed_s: float
    scoring_elapsed_s: float
    formal_eval_elapsed_s: float
    reference_tokens: int
    scored_tokens: int
    scored_candidates: int
    formally_evaluated_candidates: int
    notes: tuple[str, ...] = ()
    schema_version: int = 1

    def __post_init__(self):
        if self.schema_version != 1:
            raise QdaError("unsupported QDA cost report schema version")
        for value in (self.reference_elapsed_s, self.scoring_elapsed_s, self.formal_eval_elapsed_s):
            if not _finite(value) or value < 0:
                raise QdaError("QDA cost durations must be finite and nonnegative")
        for value in (
            self.reference_tokens,
            self.scored_tokens,
            self.scored_candidates,
            self.formally_evaluated_candidates,
        ):
            if type(value) is not int or value < 0:
                raise QdaError("QDA cost counts must be nonnegative integers")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "reference_elapsed_s": self.reference_elapsed_s,
            "scoring_elapsed_s": self.scoring_elapsed_s,
            "formal_eval_elapsed_s": self.formal_eval_elapsed_s,
            "reference_tokens": self.reference_tokens,
            "scored_tokens": self.scored_tokens,
            "scored_candidates": self.scored_candidates,
            "formally_evaluated_candidates": self.formally_evaluated_candidates,
            "notes": list(self.notes),
        }
