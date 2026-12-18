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
"""Quantization recipe recorded in saved quantized models.

The recipe says how a model was quantized: the INC version and git commit, the full quantization config, how much
calibration data the model saw, when it was quantized, and any user metadata (e.g. the calibration dataset). It is
saved as ``"_recipe"`` in the wrapper configs (``config.json`` / ``task.json`` for presets) and is informational only:
loading never depends on it, and models saved without it load as before.
"""

import datetime
import json
import os
import re
from importlib import metadata as importlib_metadata
from typing import Any, Dict, Optional

RECIPE_KEY = "_recipe"
RECIPE_FORMAT_VERSION = 1


def _inc_distribution():
    for name in ("neural_compressor", "neural_compressor_jax"):
        try:
            return importlib_metadata.distribution(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return None


def get_inc_version() -> Optional[str]:
    """Return the installed INC version string, or None if INC is not installed as a package."""
    dist = _inc_distribution()
    return dist.version if dist is not None else None


def _read_git_head(git_dir: str) -> Optional[str]:
    """Return the commit of ``HEAD`` in ``git_dir`` (loose or packed ref), or None."""
    if not os.path.isdir(git_dir):
        return None
    with open(os.path.join(git_dir, "HEAD"), encoding="utf-8") as f:
        head = f.read().strip()
    if re.fullmatch(r"[0-9a-f]{40}", head):
        return head
    if not head.startswith("ref: "):
        return None
    ref = head[len("ref: ") :]
    ref_file = os.path.join(git_dir, *ref.split("/"))
    if os.path.isfile(ref_file):
        with open(ref_file, encoding="utf-8") as f:
            commit = f.read().strip()
        return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None
    packed = os.path.join(git_dir, "packed-refs")
    if os.path.isfile(packed):
        with open(packed, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                    return parts[0]
    return None


def get_inc_git_commit() -> Optional[str]:
    """Return the git commit INC was built from, if it can be determined.

    Tries, in order: the commit pip recorded for a VCS install (``direct_url.json``), the ``+g<sha>`` suffix of a
    setuptools-scm version, and the ``.git`` HEAD of the source tree the package is imported from.
    """
    dist = _inc_distribution()
    if dist is not None:
        try:
            direct_url = dist.read_text("direct_url.json")
            if direct_url:
                commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
                if commit:
                    return commit
        except (OSError, ValueError):
            pass
        match = re.search(r"\+g([0-9a-f]{7,40})", dist.version or "")
        if match:
            return match.group(1)
    try:
        import neural_compressor

        src_dir = os.path.dirname(os.path.abspath(list(neural_compressor.__path__)[0]))
        return _read_git_head(os.path.join(src_dir, ".git"))
    except (OSError, IndexError, AttributeError):
        pass
    return None


def build_recipe(
    quant_config,
    calibration: Optional[Dict[str, int]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the recipe dictionary stored with a quantized model.

    Args:
        quant_config (JaxBaseConfig): The quantization config used.
        calibration (Optional[Dict[str, int]]): Observed calibration amount, e.g.
            ``{"num_batches": 40, "num_samples": 10240}``; None for dynamic quantization.
        metadata (Optional[Dict[str, Any]]): User metadata, e.g. ``{"dataset": "ImageNet val (last 40 x 256)"}``.
            Must be JSON serializable.

    Returns:
        Dict[str, Any]: The recipe.
    """
    if metadata is not None:
        json.dumps(metadata)  # fail early: the recipe is saved as JSON
    return {
        "format_version": RECIPE_FORMAT_VERSION,
        "inc_version": get_inc_version(),
        "inc_git_commit": get_inc_git_commit(),
        "quantized_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quant_config": quant_config.to_dict(),
        "calibration": calibration,
        "metadata": metadata or {},
    }


def get_quantization_recipe(model) -> Optional[Dict[str, Any]]:
    """Return the recipe of a quantized (or loaded) model, or None if it has none.

    Args:
        model: A model returned by ``quantize_model`` or loaded from a saved quantized model.

    Returns:
        Optional[Dict[str, Any]]: The recipe dictionary.
    """
    try:
        return object.__getattribute__(model, RECIPE_KEY)
    except AttributeError:
        return None
