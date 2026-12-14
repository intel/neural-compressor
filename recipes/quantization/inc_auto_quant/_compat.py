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

"""Deprecated names kept for one release after the 0.2 renames."""

import warnings
from typing import Any, Callable, Mapping


def renamed_attributes(
    module_name: str,
    renamed: Mapping[str, str],
    namespace: Mapping[str, Any],
    fallback: Callable[[str], Any] | None = None,
) -> Callable[[str], Any]:
    """Build a module ``__getattr__`` that resolves old names and warns.

    ``renamed`` maps each old name to its new name in ``namespace`` (the module globals).
    """

    def __getattr__(name: str) -> Any:
        new = renamed.get(name)
        if new is None:
            if fallback is not None:
                return fallback(name)
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        warnings.warn(f"{module_name}.{name} is deprecated; use {new}", DeprecationWarning, stacklevel=2)
        return namespace[new]

    return __getattr__
