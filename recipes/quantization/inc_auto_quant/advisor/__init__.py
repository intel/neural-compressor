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

from inc_auto_quant._compat import renamed_attributes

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
from .cli import CodexCliAgent, CopilotCliAgent, KimiCodeCliAgent, agent_for
from .endpoint import CliEndpointProfile, load_endpoint_profile
from .environment import (
    AdvisorEnvironment,
    EnvironmentHandle,
    IsolatedWorkspaceEnvironment,
    LocalRestrictedEnvironment,
)
from .http import OpenAIHttpAgent
from .structured import (
    AdvisorProfile,
    AgentAnalysisAdvisor,
    AgentEvaluationAdvisor,
    AgentRepairAdvisor,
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


def _lazy(name: str) -> Any:
    if name == "HarborSandboxEnvironment":
        from inc_auto_quant.harbor import HarborSandboxEnvironment

        return HarborSandboxEnvironment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__getattr__ = renamed_attributes(
    __name__,
    {
        "ArchitectureAdvisor": "AgentAnalysisAdvisor",
        "RuntimeEvalAdvisor": "AgentEvaluationAdvisor",
        "SelfHealAdvisor": "AgentRepairAdvisor",
        "DirectOpenAIAdvisor": "OpenAIHttpAgent",
        "CodexCliAdapter": "CodexCliAgent",
        "CopilotCliAdapter": "CopilotCliAgent",
        "KimiCodeCliAdapter": "KimiCodeCliAgent",
        "adapter_for": "agent_for",
    },
    globals(),
    fallback=_lazy,
)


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
    "AgentAnalysisAdvisor",
    "CliEndpointProfile",
    "CodexCliAgent",
    "CodexTrajectoryAdapter",
    "CopilotCliAgent",
    "CopilotTrajectoryAdapter",
    "OpenAIHttpAgent",
    "EnvironmentHandle",
    "HarborSandboxEnvironment",
    "HttpTrajectoryAdapter",
    "IsolatedWorkspaceEnvironment",
    "KimiCodeCliAgent",
    "KimiTrajectoryAdapter",
    "LocalRestrictedEnvironment",
    "AgentEvaluationAdvisor",
    "AgentRepairAdvisor",
    "StructuredAdvisor",
    "TrajectoryWriter",
    "agent_for",
    "extract_json_object",
    "load_advisor_profile",
    "load_endpoint_profile",
    "new_invocation_id",
    "redact_env",
    "skills_sha256",
]
