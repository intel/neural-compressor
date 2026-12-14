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

"""Deprecated module path; use :mod:`inc_auto_quant.backends.autoround`."""

import warnings

from inc_auto_quant.backends.autoround import (  # noqa: F401
    AutoRoundAdapter,
    AutoRoundCapabilityError,
    QuantizationResult,
    build_autoround_init_kwargs,
    from_inc_autoround_config,
    layer_config_from_local,
    public_config,
    resolve_export_dir,
    to_inc_autoround_config,
)

warnings.warn(
    "inc_auto_quant.autoround_adapter is deprecated; use inc_auto_quant.backends.autoround",
    DeprecationWarning,
    stacklevel=2,
)
