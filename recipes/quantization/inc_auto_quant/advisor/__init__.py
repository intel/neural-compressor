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

from typing import Any

from .base import (
    AdvisorAgent,
    AdvisorError,
    AdvisorInvocation,
    AdvisorJob,
    AdvisorJobConfig,
    AdvisorJobResult,
    AdvisorRequest,
    AdvisorResult,
    AgentConfig,
    AgentPreflight,
    new_invocation_id,
    redact_env,
    skills_sha256,
)
from .cli import CodexCliAdapter, CopilotCliAdapter, KimiCodeCliAdapter, adapter_for
from .endpoint import CliEndpointProfile, load_endpoint_profile
from .environment import (
    AdvisorEnvironment,
    EnvironmentHandle,
    IsolatedWorkspaceEnvironment,
    LocalRestrictedEnvironment,
)
from .http import DirectOpenAIAdvisor
from .structured import (
    AdvisorProfile,
    ArchitectureAdvisor,
    RuntimeEvalAdvisor,
    SelfHealAdvisor,
    StructuredAdvisor,
    extract_json_object,
    load_advisor_profile,
)
from .trajectory import (
    CodexTrajectoryAdapter,
    CopilotTrajectoryAdapter,
    HttpTrajectoryAdapter,
    KimiTrajectoryAdapter,
    TrajectoryWriter,
)


def __getattr__(name: str) -> Any:
    if name == "HarborSandboxEnvironment":
        from inc_auto_quant.harbor import HarborSandboxEnvironment

        return HarborSandboxEnvironment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AdvisorAgent",
    "AdvisorEnvironment",
    "AdvisorError",
    "AdvisorInvocation",
    "AdvisorJob",
    "AdvisorJobConfig",
    "AdvisorJobResult",
    "AdvisorProfile",
    "AdvisorRequest",
    "AdvisorResult",
    "AgentConfig",
    "AgentPreflight",
    "ArchitectureAdvisor",
    "CliEndpointProfile",
    "CodexCliAdapter",
    "CodexTrajectoryAdapter",
    "CopilotCliAdapter",
    "CopilotTrajectoryAdapter",
    "DirectOpenAIAdvisor",
    "EnvironmentHandle",
    "HarborSandboxEnvironment",
    "HttpTrajectoryAdapter",
    "IsolatedWorkspaceEnvironment",
    "KimiCodeCliAdapter",
    "KimiTrajectoryAdapter",
    "LocalRestrictedEnvironment",
    "RuntimeEvalAdvisor",
    "SelfHealAdvisor",
    "StructuredAdvisor",
    "TrajectoryWriter",
    "adapter_for",
    "extract_json_object",
    "load_advisor_profile",
    "load_endpoint_profile",
    "new_invocation_id",
    "redact_env",
    "skills_sha256",
]
