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

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from inc_auto_quant.candidates import (
    AlgorithmPolicy,
    AutoRoundCandidate,
    CandidateBuildReport,
    SchemePolicy,
    build_algorithm_candidates,
    build_scheme_candidates,
    compose_candidates,
)
from inc_auto_quant.capabilities import CapabilityProbe, default_capability_probe
from inc_auto_quant.contracts import canonical_json_bytes, config_sha256

_EQUIVALENCE = {"native_replay", "semantic_port", "reference_only", "unsupported"}


class RecipeCatalogError(ValueError):
    pass


def _strings(value: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise RecipeCatalogError(f"{field_name} must be a list of nonempty strings")
    return tuple(value)


@dataclass(frozen=True)
class RecipeOrigin:
    repo: str
    revision: str
    config_sha256: str
    producer: str
    producer_version: str = ""
    source_url: str = ""
    card_sha256: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("repo", "revision", "producer"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise RecipeCatalogError(f"origin {name} must be a nonempty string")
        if len(self.config_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in self.config_sha256):
            raise RecipeCatalogError("origin config_sha256 must be a 64-character lowercase hex digest")
        if self.card_sha256 is not None and (
            len(self.card_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in self.card_sha256)
        ):
            raise RecipeCatalogError("origin card_sha256 must be a 64-character lowercase hex digest")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RecipeOrigin":
        allowed = {
            "repo",
            "revision",
            "config_sha256",
            "producer",
            "producer_version",
            "source_url",
            "card_sha256",
            "notes",
        }
        if set(data) - allowed:
            raise RecipeCatalogError(f"unknown origin fields: {sorted(set(data) - allowed)}")
        required = {"repo", "revision", "config_sha256", "producer"}
        if required - set(data):
            raise RecipeCatalogError(f"missing origin fields: {sorted(required - set(data))}")
        return cls(
            repo=data["repo"],
            revision=data["revision"],
            config_sha256=data["config_sha256"],
            producer=data["producer"],
            producer_version=data.get("producer_version", ""),
            source_url=data.get("source_url", ""),
            card_sha256=data.get("card_sha256"),
            notes=_strings(data.get("notes", []), "origin notes"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "revision": self.revision,
            "config_sha256": self.config_sha256,
            "producer": self.producer,
            "producer_version": self.producer_version,
            "source_url": self.source_url,
            "card_sha256": self.card_sha256,
            "notes": list(self.notes),
        }

    def candidate_origin(self, equivalence: str) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "revision": self.revision,
            "config_sha256": self.config_sha256,
            "producer": self.producer,
            "equivalence": equivalence,
        }


@dataclass(frozen=True)
class RecipeTemplate:
    id: str
    origin: RecipeOrigin
    producer: str
    equivalence: str
    scheme_policy: dict[str, Any]
    algorithm_policy: dict[str, Any]
    runtime_policy: dict[str, Any]
    required_families: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self):
        if not self.id or not self.producer:
            raise RecipeCatalogError("template id and producer must be nonempty")
        if self.equivalence not in _EQUIVALENCE:
            raise RecipeCatalogError(f"unsupported equivalence: {self.equivalence!r}")
        if self.equivalence == "native_replay" and self.origin.producer != self.producer:
            raise RecipeCatalogError("native_replay requires the origin producer to match the template producer")
        self.to_scheme_policy()
        self.to_algorithm_policy()

    @property
    def executable(self) -> bool:
        return self.equivalence in {"native_replay", "semantic_port"} and self.producer == "auto-round"

    def to_scheme_policy(self) -> SchemePolicy:
        data = self.scheme_policy
        if not isinstance(data, dict) or not data.get("name") or not data.get("scheme"):
            raise RecipeCatalogError("scheme_policy requires name and scheme")
        return SchemePolicy(
            name=data["name"],
            scheme=data["scheme"],
            layer_schemes=data.get("layer_schemes", {}),
            protect_families=tuple(data.get("protect_families", ())),
            required_families=tuple(data.get("required_families", self.required_families)),
            auto_scheme=data.get("auto_scheme"),
            quant_lm_head=data.get("quant_lm_head"),
            eval_args=data.get("eval_args", {}),
            description=data.get("description", self.description),
        )

    def to_algorithm_policy(self) -> AlgorithmPolicy:
        data = self.algorithm_policy
        if not isinstance(data, dict) or not data.get("name"):
            raise RecipeCatalogError("algorithm_policy requires name")
        if not data.get("recipe") and not data.get("alg_configs"):
            raise RecipeCatalogError("algorithm_policy requires recipe or alg_configs")
        return AlgorithmPolicy(
            name=data["name"],
            recipe=data.get("recipe"),
            alg_configs=tuple(data.get("alg_configs", ())),
            iters=data.get("iters"),
            calibration=data.get("calibration", {}),
            eval_args=data.get("eval_args", {}),
            description=data.get("description", self.description),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RecipeTemplate":
        allowed = {
            "id",
            "origin",
            "producer",
            "equivalence",
            "scheme_policy",
            "algorithm_policy",
            "runtime_policy",
            "required_families",
            "required_capabilities",
            "description",
        }
        if set(data) - allowed:
            raise RecipeCatalogError(f"unknown template fields: {sorted(set(data) - allowed)}")
        required = {"id", "origin", "producer", "equivalence", "scheme_policy", "algorithm_policy", "runtime_policy"}
        if required - set(data):
            raise RecipeCatalogError(f"missing template fields: {sorted(required - set(data))}")
        if not isinstance(data["runtime_policy"], dict):
            raise RecipeCatalogError("runtime_policy must be an object")
        return cls(
            id=data["id"],
            origin=RecipeOrigin.from_dict(data["origin"]),
            producer=data["producer"],
            equivalence=data["equivalence"],
            scheme_policy=dict(data["scheme_policy"]),
            algorithm_policy=dict(data["algorithm_policy"]),
            runtime_policy=dict(data["runtime_policy"]),
            required_families=_strings(data.get("required_families", []), "required_families"),
            required_capabilities=_strings(data.get("required_capabilities", []), "required_capabilities"),
            description=data.get("description", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "origin": self.origin.to_dict(),
            "producer": self.producer,
            "equivalence": self.equivalence,
            "scheme_policy": dict(self.scheme_policy),
            "algorithm_policy": dict(self.algorithm_policy),
            "runtime_policy": dict(self.runtime_policy),
            "required_families": list(self.required_families),
            "required_capabilities": list(self.required_capabilities),
            "description": self.description,
        }


@dataclass(frozen=True)
class RecipeCatalog:
    schema_version: int
    templates: tuple[RecipeTemplate, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.schema_version != 1:
            raise RecipeCatalogError("unsupported recipe catalog schema version")
        ids = [template.id for template in self.templates]
        if len(set(ids)) != len(ids):
            raise RecipeCatalogError("recipe template ids must be unique")

    @classmethod
    def load(cls, path: str | Path) -> "RecipeCatalog":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RecipeCatalog":
        allowed = {"schema_version", "templates"}
        if set(data) - allowed:
            raise RecipeCatalogError(f"unknown catalog fields: {sorted(set(data) - allowed)}")
        if data.get("schema_version") != 1:
            raise RecipeCatalogError("unsupported recipe catalog schema version")
        templates = data.get("templates")
        if not isinstance(templates, list):
            raise RecipeCatalogError("catalog templates must be a list")
        return cls(1, tuple(RecipeTemplate.from_dict(item) for item in templates))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "templates": [template.to_dict() for template in self.templates]}

    @property
    def sha256(self) -> str:
        return config_sha256(self.to_dict())

    def by_id(self, template_id: str) -> RecipeTemplate:
        for template in self.templates:
            if template.id == template_id:
                return template
        raise KeyError(template_id)

    def _capability_supported(self, capability: str, probe: CapabilityProbe) -> tuple[bool, str]:
        if capability.startswith("scheme:"):
            decision = probe.scheme(capability.split(":", 1)[1])
            return decision.supported, decision.reason
        if capability.startswith("recipe:"):
            decision = probe.recipe(capability.split(":", 1)[1])
            return decision.supported, decision.reason
        if capability.startswith("algorithm:"):
            names = tuple(name for name in capability.split(":", 1)[1].split(",") if name)
            if not names:
                raise RecipeCatalogError("algorithm capability has no names")
            decision, _ = probe.pipeline(names)
            return decision.supported, decision.reason
        raise RecipeCatalogError(f"unknown capability expression: {capability}")

    def for_model(
        self,
        analysis: Any,
        *,
        producer: str = "auto-round",
        executable_only: bool = True,
        probe: CapabilityProbe | None = None,
    ) -> list[RecipeTemplate]:
        if getattr(analysis, "status", None) != "resolved" or getattr(analysis, "unknowns", ()):
            return []
        families = {family.name for family in analysis.module_families}
        if not families:
            return []
        probe = probe or default_capability_probe()
        result = []
        for template in self.templates:
            if template.producer != producer:
                continue
            if executable_only and not template.executable:
                continue
            if template.required_families and not set(template.required_families) <= families:
                continue
            if any(
                not self._capability_supported(capability, probe)[0] for capability in template.required_capabilities
            ):
                continue
            result.append(template)
        return result

    def candidates(
        self,
        analysis: Any,
        *,
        producer: str = "auto-round",
        probe: CapabilityProbe | None = None,
        report: CandidateBuildReport | None = None,
    ) -> list[AutoRoundCandidate]:
        probe = probe or default_capability_probe()
        report = report or CandidateBuildReport()
        candidates = []
        for template in self.for_model(analysis, producer=producer, executable_only=True, probe=probe):
            scheme = build_scheme_candidates(
                analysis, policies=[template.to_scheme_policy()], probe=probe, report=report
            )
            algorithm = build_algorithm_candidates(recipes=[template.to_algorithm_policy()], probe=probe, report=report)
            if not scheme or not algorithm:
                continue
            composed = compose_candidates(
                scheme,
                algorithm,
                runtime_config=template.runtime_policy,
                probe=probe,
                report=report,
            )
            if not composed:
                continue
            candidate = replace(
                composed[0],
                name=template.id,
                requested_config_sha256="",
                origin=template.origin.candidate_origin(template.equivalence),
            )
            candidates.append(candidate)
        return candidates


def catalog_bytes(catalog: RecipeCatalog) -> bytes:
    return canonical_json_bytes(catalog.to_dict())
