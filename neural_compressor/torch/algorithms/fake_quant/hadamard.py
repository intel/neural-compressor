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
"""Block-diagonal Orthogonal Walsh-Hadamard Rotation (RHT) for MXFP4/NVFP4/FP8 outlier suppression.

For any power-of-two ``block_size`` :math:`B` (e.g. ``32`` for MXFP4/MXFP8) and optional
:math:`\\{\\pm 1\\}` sign vector :math:`s`, the normalized transform
:math:`R(x) = (x \\odot s) H_B` satisfies :math:`R(x) R(w)^\\top = x w^\\top` identically.
Applying :func:`apply_block_hadamard` to both activations and weights prior to block-scaled
fake-quantization disperses channel outliers across all :math:`B` elements (:math:`1/\\sqrt{B}`
bound), preventing E8M0 power-of-two exponent jumps while remaining an exact identity when
quantizers are disabled (e.g. ``teacher="self"``).
"""

from __future__ import annotations

import math
from typing import Optional

import torch

_HADAMARD_CACHE: dict[tuple[int, str, Optional[int], torch.dtype], torch.Tensor] = {}


def is_power_of_two(n: int) -> bool:
    """Return True if ``n`` is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def get_normalized_hadamard(
    block_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return cached normalized Sylvester Walsh-Hadamard matrix ``H_B / sqrt(B)`` on ``device``."""
    if not is_power_of_two(block_size):
        raise ValueError(f"Hadamard block_size must be a positive power of two, got {block_size}")
    key = (block_size, device.type, device.index, dtype)
    if not torch.compiler.is_compiling():
        cached = _HADAMARD_CACHE.get(key)
        if cached is not None:
            return cached

    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    size = 1
    while size < block_size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        size *= 2
    h = (h / math.sqrt(block_size)).to(dtype=dtype).contiguous()
    if not torch.compiler.is_compiling():
        _HADAMARD_CACHE[key] = h
    return h


def make_rht_signs(
    dim: int,
    *,
    seed: int = 42,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a deterministic ``{+1, -1}`` Rademacher sign vector of length ``dim``."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int64)
    signs = (bits * 2 - 1).to(dtype=dtype)
    if device is not None:
        signs = signs.to(device=device)
    return signs


def apply_block_hadamard(
    x: torch.Tensor,
    block_size: int = 32,
    *,
    signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply normalized block-diagonal Walsh-Hadamard rotation along the last dimension of ``x``."""
    if block_size <= 1:
        return x
    last_dim = x.shape[-1]
    if last_dim % block_size != 0:
        raise ValueError(f"Last dimension ({last_dim}) must be divisible by hadamard_block_size ({block_size})")
    orig_dtype = x.dtype
    compute_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    work = x.to(compute_dtype)
    if signs is not None:
        s = signs.to(device=x.device, dtype=compute_dtype)
        if s.numel() == block_size:
            work = (work.reshape(*x.shape[:-1], last_dim // block_size, block_size) * s).reshape(x.shape)
        elif s.numel() == last_dim:
            work = work * s
        else:
            raise ValueError(f"RHT signs length ({s.numel()}) must match block_size ({block_size}) or dim ({last_dim})")
    h = get_normalized_hadamard(block_size, device=x.device, dtype=compute_dtype)
    rotated = work.reshape(-1, block_size) @ h
    return rotated.reshape(x.shape).to(orig_dtype)


__all__ = [
    "apply_block_hadamard",
    "get_normalized_hadamard",
    "is_power_of_two",
    "make_rht_signs",
]
