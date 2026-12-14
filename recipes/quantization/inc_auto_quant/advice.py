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

import fnmatch
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Protocol, Sequence

from inc_auto_quant.contracts import config_sha256

_SHA256 = re.compile(r"[0-9a-f]{64}")


class AnalysisAdviceError(ValueError):
    pass


@dataclass(frozen=True)
class QuantizationPermissions:
    allow_network: bool = False
    allow_package_install: bool = False
    allow_machine_migration: bool = False
    allow_code_patch: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {
            "allow_network": self.allow_network,
            "allow_package_install": self.allow_package_install,
            "allow_machine_migration": self.allow_machine_migration,
            "allow_code_patch": self.allow_code_patch,
        }


@dataclass(frozen=True)
class QuantizationConstraints:
    allowed_schemes: tuple[str, ...]
    protected_layers: tuple[str, ...]
    evaluation_id: str
    permissions: QuantizationPermissions = field(default_factory=QuantizationPermissions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_schemes": list(self.allowed_schemes),
            "protected_layers": list(self.protected_layers),
            "evaluation": {"evaluation_id": self.evaluation_id},
            "permissions": self.permissions.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QuantizationConstraints":
        permissions = data.get("permissions", {})
        return cls(
            allowed_schemes=tuple(data["allowed_schemes"]),
            protected_layers=tuple(data["protected_layers"]),
            evaluation_id=data["evaluation"]["evaluation_id"],
            permissions=QuantizationPermissions(
                allow_network=permissions.get("allow_network", False),
                allow_package_install=permissions.get("allow_package_install", False),
                allow_machine_migration=permissions.get("allow_machine_migration", False),
                allow_code_patch=permissions.get("allow_code_patch", False),
            ),
        )


@dataclass(frozen=True)
class AdvisorIdentity:
    name: str
    version: str
    model: str | None
    config_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "model": self.model,
            "config_sha256": self.config_sha256,
        }


@dataclass(frozen=True)
class ModuleMappingAdvice:
    pattern: str
    family: str
    rationale: str
    evidence_ref: str

    def to_dict(self) -> dict[str, str]:
        return {
            "pattern": self.pattern,
            "family": self.family,
            "rationale": self.rationale,
            "evidence_ref": self.evidence_ref,
        }


@dataclass(frozen=True)
class AnalysisAdviceRequest:
    inspection: Any
    purpose: str
    constraints: QuantizationConstraints
    evidence_paths: tuple[str, ...] = ()
    request_sha256: str = ""
    schema_version: int = 1

    @classmethod
    def create(
        cls,
        inspection: Any,
        *,
        constraints: QuantizationConstraints,
        purpose: str,
        evidence_paths: tuple[str, ...] | list[str] = (),
    ) -> "AnalysisAdviceRequest":
        request = cls(
            inspection=inspection,
            purpose=purpose,
            constraints=constraints,
            evidence_paths=tuple(evidence_paths),
        )
        return replace(request, request_sha256=config_sha256(request.to_dict(include_sha=False)))

    def to_dict(self, *, include_sha: bool = True) -> dict[str, Any]:
        inspection = self.inspection.to_dict() if hasattr(self.inspection, "to_dict") else dict(self.inspection)
        data = {
            "schema_version": self.schema_version,
            "inspection": inspection,
            "purpose": self.purpose,
            "constraints": self.constraints.to_dict(),
            "evidence_paths": list(self.evidence_paths),
        }
        if include_sha:
            data["request_sha256"] = self.request_sha256
        return data


@dataclass(frozen=True)
class AnalysisAdvice:
    request_sha256: str
    module_mappings: tuple[ModuleMappingAdvice, ...]
    scheme_policies: tuple[dict[str, Any], ...]
    resolved_unknowns: tuple[str, ...]
    warnings: tuple[str, ...]
    unknowns: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    requires_review: bool
    advisor: AdvisorIdentity
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_sha256": self.request_sha256,
            "module_mappings": [mapping.to_dict() for mapping in self.module_mappings],
            "scheme_policies": list(self.scheme_policies),
            "resolved_unknowns": list(self.resolved_unknowns),
            "warnings": list(self.warnings),
            "unknowns": list(self.unknowns),
            "evidence_refs": list(self.evidence_refs),
            "requires_review": self.requires_review,
            "advisor": self.advisor.to_dict(),
        }

    @property
    def response_sha256(self) -> str:
        return config_sha256(self.to_dict())


class AnalysisAdvisor(Protocol):
    """Analysis role: map unknown module families and flag alignment risks.

    Returns an ``analysis_advice`` document (see ``schema/analysis_advice.schema.json``);
    the result is applied only after ``validate_analysis_advice``.
    """

    def propose(self, request: AnalysisAdviceRequest) -> Mapping[str, Any]: ...


def _string_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise AnalysisAdviceError(f"{field_name} must be a list of nonempty strings")
    return value


def _inspection_unknowns(inspection: Any) -> set[str]:
    unknowns = inspection.get("unknowns") if isinstance(inspection, Mapping) else getattr(inspection, "unknowns", None)
    if not isinstance(unknowns, (list, tuple)) or any(not isinstance(item, str) for item in unknowns):
        raise AnalysisAdviceError("analysis request inspection has no valid unknowns list")
    return set(unknowns)


def _compile_pattern(pattern: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error:
        try:
            return re.compile(fnmatch.translate(pattern))
        except re.error as exc:
            raise AnalysisAdviceError(f"invalid module pattern {pattern!r}: {exc}") from exc


def validate_analysis_advice(
    request: AnalysisAdviceRequest,
    advice: AnalysisAdvice | Mapping[str, Any],
    *,
    tensor_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    if request.request_sha256 != config_sha256(request.to_dict(include_sha=False)):
        raise AnalysisAdviceError("analysis request hash is inconsistent")
    data = advice.to_dict() if isinstance(advice, AnalysisAdvice) else dict(advice)
    allowed = {
        "schema_version",
        "request_sha256",
        "module_mappings",
        "scheme_policies",
        "resolved_unknowns",
        "warnings",
        "unknowns",
        "evidence_refs",
        "requires_review",
        "advisor",
    }
    if extra := set(data) - allowed:
        raise AnalysisAdviceError(f"unknown analysis advice fields: {sorted(extra)}")
    missing = allowed - set(data)
    if missing:
        raise AnalysisAdviceError(f"missing analysis advice fields: {sorted(missing)}")
    if data["schema_version"] != 1:
        raise AnalysisAdviceError("unsupported analysis advice schema version")
    if data["request_sha256"] != request.request_sha256:
        raise AnalysisAdviceError("analysis advice does not match the request")
    mappings = data["module_mappings"]
    if not isinstance(mappings, list):
        raise AnalysisAdviceError("module_mappings must be a list")
    patterns = set()
    compiled_mappings: list[tuple[str, re.Pattern[str]]] = []
    for mapping in mappings:
        if not isinstance(mapping, dict) or set(mapping) != {"pattern", "family", "rationale", "evidence_ref"}:
            raise AnalysisAdviceError("invalid module mapping entry")
        if any(not isinstance(value, str) or not value.strip() for value in mapping.values()):
            raise AnalysisAdviceError("module mapping values must be nonempty strings")
        if mapping["pattern"] in patterns:
            raise AnalysisAdviceError(f"duplicate module mapping pattern: {mapping['pattern']}")
        patterns.add(mapping["pattern"])
        compiled_mappings.append((mapping["pattern"], _compile_pattern(mapping["pattern"])))
    if not isinstance(data["scheme_policies"], list) or any(
        not isinstance(policy, dict) for policy in data["scheme_policies"]
    ):
        raise AnalysisAdviceError("scheme_policies must be a list of objects")
    if tensor_names is not None and len(tensor_names) > 0:
        for raw_pat, regex in compiled_mappings:
            if not any(regex.search(name) for name in tensor_names):
                raise AnalysisAdviceError(f"module mapping pattern {raw_pat!r} matched zero model tensors")
        for policy in data["scheme_policies"]:
            pol_pat = policy.get("pattern")
            if isinstance(pol_pat, str) and pol_pat.strip():
                regex = _compile_pattern(pol_pat)
                if not any(regex.search(name) for name in tensor_names):
                    raise AnalysisAdviceError(f"scheme policy pattern {pol_pat!r} matched zero model tensors")
    resolved = _string_list(data["resolved_unknowns"], "resolved_unknowns")
    _string_list(data["warnings"], "warnings")
    unknowns = _string_list(data["unknowns"], "unknowns")
    evidence = _string_list(data["evidence_refs"], "evidence_refs")
    for field_name, values in (
        ("resolved_unknowns", resolved),
        ("unknowns", unknowns),
        ("evidence_refs", evidence),
    ):
        if len(set(values)) != len(values):
            raise AnalysisAdviceError(f"{field_name} must not contain duplicates")
    original_unknowns = _inspection_unknowns(request.inspection)
    claimed = set(data["resolved_unknowns"])
    if claimed - original_unknowns:
        raise AnalysisAdviceError(
            f"advice resolved unknowns that were not present: {sorted(claimed - original_unknowns)}"
        )
    if not isinstance(data["requires_review"], bool):
        raise AnalysisAdviceError("requires_review must be boolean")
    advisor = data["advisor"]
    if not isinstance(advisor, dict) or set(advisor) != {"name", "version", "model", "config_sha256"}:
        raise AnalysisAdviceError("invalid advisor identity")
    if not all(isinstance(advisor[key], str) and advisor[key] for key in ("name", "version", "config_sha256")):
        raise AnalysisAdviceError("advisor name, version and config hash must be nonempty strings")
    if advisor["model"] is not None and not isinstance(advisor["model"], str):
        raise AnalysisAdviceError("advisor model must be a string or null")
    if not _SHA256.fullmatch(advisor["config_sha256"]):
        raise AnalysisAdviceError("advisor config_sha256 is invalid")
    try:
        config_sha256(data)
    except (TypeError, ValueError) as exc:
        raise AnalysisAdviceError(f"analysis advice is not deterministic JSON: {exc}") from exc
    return data


def _merge_mapped_families(
    inspection: Any,
    mappings: list[dict[str, str]],
    tensors: Sequence[Any] | None = None,
) -> tuple[Any, ...]:
    from inc_auto_quant.inspection import _FAMILY_ORDER, ModuleFamily, classify_tensor

    existing: dict[str, ModuleFamily] = {family.name: family for family in getattr(inspection, "module_families", ())}
    if not mappings:
        return tuple(existing.values())

    compiled = [(entry["family"], _compile_pattern(entry["pattern"])) for entry in mappings]
    if tensors:
        reclassified_by_family: dict[str, list[Any]] = {}
        remaining_other: list[Any] = []
        for tensor in tensors:
            base_family = classify_tensor(tensor.name)
            if base_family != "other":
                continue
            matched_family = None
            for fam_name, regex in compiled:
                if regex.search(tensor.name):
                    matched_family = fam_name
                    break
            if matched_family is not None:
                reclassified_by_family.setdefault(matched_family, []).append(tensor)
            else:
                remaining_other.append(tensor)

        for fam_name, items in reclassified_by_family.items():
            add_count = len(items)
            add_params = sum(math.prod(t.shape) for t in items)
            dtypes = set(existing[fam_name].dtypes) if fam_name in existing else set()
            dtypes.update(t.dtype for t in items)
            shapes = list(existing[fam_name].example_shapes) if fam_name in existing else []
            for shape in sorted({t.shape for t in items}):
                if shape not in shapes and len(shapes) < 3:
                    shapes.append(shape)
            prev_count = existing[fam_name].tensor_count if fam_name in existing else 0
            prev_params = existing[fam_name].parameter_count if fam_name in existing else 0
            existing[fam_name] = ModuleFamily(
                name=fam_name,
                tensor_count=prev_count + add_count,
                parameter_count=prev_params + add_params,
                dtypes=tuple(sorted(dtypes)),
                example_shapes=tuple(shapes),
            )
        if "other" in existing:
            if remaining_other:
                existing["other"] = ModuleFamily(
                    name="other",
                    tensor_count=len(remaining_other),
                    parameter_count=sum(math.prod(t.shape) for t in remaining_other),
                    dtypes=tuple(sorted({t.dtype for t in remaining_other})),
                    example_shapes=tuple(sorted({t.shape for t in remaining_other})[:3]),
                )
            else:
                existing.pop("other", None)

    for entry in mappings:
        fam_name = entry["family"]
        if fam_name not in existing:
            existing[fam_name] = ModuleFamily(
                name=fam_name,
                tensor_count=1,
                parameter_count=0,
                dtypes=("BF16",),
                example_shapes=(),
            )

    extras = sorted(name for name in existing if name not in _FAMILY_ORDER)
    return tuple(existing[name] for name in (*_FAMILY_ORDER, *extras) if name in existing)


def apply_analysis_advice(
    inspection: Any,
    request: AnalysisAdviceRequest,
    advice: AnalysisAdvice | Mapping[str, Any],
    *,
    tensors: Sequence[Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    tensor_names = [t.name for t in tensors] if tensors is not None else None
    data = validate_analysis_advice(request, advice, tensor_names=tensor_names)
    remaining = tuple(unknown for unknown in inspection.unknowns if unknown not in set(data["resolved_unknowns"]))
    unknowns = tuple(dict.fromkeys((*remaining, *data["unknowns"])))
    status = "resolved" if not unknowns and not data["requires_review"] else "needs_review"
    summary = {
        "status": status,
        "request_sha256": data["request_sha256"],
        "response_sha256": config_sha256(data),
        "module_mappings": data["module_mappings"],
        "scheme_policies": data["scheme_policies"],
        "resolved_unknowns": data["resolved_unknowns"],
        "warnings": data["warnings"],
        "unknowns": data["unknowns"],
        "evidence_refs": data["evidence_refs"],
        "advisor": data["advisor"],
    }
    updated_families = _merge_mapped_families(inspection, data["module_mappings"], tensors=tensors)
    return (
        replace(
            inspection,
            status=status,
            unknowns=unknowns,
            module_families=updated_families,
            advisor=summary,
        ),
        summary,
    )
