# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 (E2M1 + E4M3 block scale) encoding in pure PyTorch.

Storage follows compressed-tensors ``nvfp4-pack-quantized``: ``weight_packed``
holds two E2M1 codes per byte (low nibble = even K index), ``weight_scale`` is
the FP8 E4M3 scale per 16 elements, and ``weight_global_scale`` is the FP32
divisor, so a value is ``code * weight_scale / weight_global_scale``.
"""

import math

import torch

NVFP4_GROUP_SIZE = 16
NVFP4_MAX = 6.0
NVFP4_FP8_MAX = 448.0
# compressed-tensors substitutes this for a zero FP8 scale.
NVFP4_ZERO_SCALE = 0.125
# Data-free activation global scale: the runtime derives the per-group E4M3 local
# scales from the live activations, and 1.0 keeps the stored divisor neutral.
NVFP4_INPUT_GLOBAL_SCALE = 1.0
# Keep the FP32 global divisor finite for arbitrarily small finite weights.
_AMAX_FLOOR = NVFP4_FP8_MAX * NVFP4_MAX / torch.finfo(torch.float32).max

# E2M1 magnitudes indexed by code 0..7; codes 8..15 are the negatives.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_NVFP4_LUT = _E2M1_VALUES + tuple(-v for v in _E2M1_VALUES)

# Midpoint thresholds for codes 1..7; the inclusive ones resolve ties to the
# even code, matching compressed-tensors' cast_to_fp4.
_E2M1_THRESHOLDS = (
    (0.25, False), (0.75, True), (1.25, False), (1.75, True),
    (2.5, False), (3.5, True), (5.0, False),
)

# Keep encoder temporaries near 1 GB of float32 working memory.
_CHUNK_ELEMS = 32 << 20


def _check_2d(weight: torch.Tensor) -> None:
    if weight.dim() != 2:
        raise ValueError(
            f"NVFP4 quantization requires a 2D tensor, got shape={list(weight.shape)}"
        )
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"NVFP4 quantization requires bf16/fp16/fp32 input, got {weight.dtype}"
        )


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """(rows, K) uint8 codes -> (rows, K/2) packed with even indices in the low nibble."""
    return codes[:, 0::2] | (codes[:, 1::2] << 4)


def nvfp4_local_scale_to_float(local_scale: torch.Tensor) -> torch.Tensor:
    """Decode stored E4M3 local scales to FP32; uint8 carriers hold the bit pattern."""
    if local_scale.dtype == torch.uint8:
        local_scale = local_scale.contiguous().view(torch.float8_e4m3fn)
    return local_scale.to(torch.float32)


def nvfp4_effective_scale(local_scale: torch.Tensor, global_scale: torch.Tensor,
                          group_size: int = NVFP4_GROUP_SIZE) -> torch.Tensor:
    """Return the FP32 per-element step ``local_scale / global_scale``.

    Accepts FP8 or raw uint8 local scales; rejects a non-scalar or non-positive
    global scale.
    """
    divisor = global_scale.to(torch.float32).reshape(-1)
    if divisor.numel() != 1:
        raise ValueError(
            f"NVFP4 global scale must be a scalar, got shape={list(global_scale.shape)}"
        )
    divisor_value = float(divisor.item())
    if not math.isfinite(divisor_value) or divisor_value <= 0.0:
        raise ValueError(
            f"NVFP4 global scale must be finite and positive, got {divisor_value}"
        )
    return nvfp4_local_scale_to_float(local_scale).repeat_interleave(
        group_size, dim=-1) / divisor_value


def nvfp4_weight_quant(
    weight: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(weight_packed, weight_scale, weight_global_scale)`` for a 2D weight."""
    _check_2d(weight)
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
        raise ValueError(f"NVFP4 group_size must be a positive integer, got {group_size!r}")
    rows, cols = weight.shape
    if cols % group_size:
        raise ValueError(
            f"NVFP4 requires K divisible by group_size={group_size}, got K={cols}"
        )
    if cols % 2:
        raise ValueError(f"NVFP4 requires an even K to pack nibbles, got K={cols}")

    groups = cols // group_size
    device = weight.device
    # Fill scales in FP32 and cast once so `fill_` never writes the float8 dtype.
    local = torch.empty(rows, groups, dtype=torch.float32, device=device)
    packed = torch.empty(rows, cols // 2, dtype=torch.uint8, device=device)

    step = max(1, _CHUNK_ELEMS // max(1, cols))
    # Native-dtype amax is exact for bf16/fp16 and avoids a full fp32 copy.
    chunk_max = torch.zeros((), dtype=weight.dtype, device=device)
    for start in range(0, rows, step):
        chunk_amax = weight[start:start + step].abs().amax()
        if not bool(torch.isfinite(chunk_amax)):
            raise ValueError(
                f"NVFP4 quantization requires finite weights, got amax={float(chunk_amax)}"
            )
        chunk_max = torch.maximum(chunk_max, chunk_amax)
    amax = float(chunk_max.item())
    if amax == 0.0:
        local.fill_(NVFP4_ZERO_SCALE)
        packed.zero_()
        return (packed, local.to(torch.float8_e4m3fn),
                torch.ones(1, dtype=torch.float32, device=device))

    # Both scales normalize by the same amax, so the effective step stays
    # group_amax / 6 while the divisor cannot overflow FP32.
    norm_amax = max(amax, _AMAX_FLOOR)
    global_scale = torch.full(
        (1,), min(NVFP4_FP8_MAX * NVFP4_MAX / norm_amax, torch.finfo(torch.float32).max),
        dtype=torch.float32, device=device
    )

    for start in range(0, rows, step):
        end = min(start + step, rows)
        chunk = weight[start:end].float()
        group_amax = chunk.view(end - start, groups, group_size).abs().amax(dim=2)
        local_fp8 = NVFP4_FP8_MAX * group_amax / norm_amax
        # The product overflows FP32 once amax nears 3e38, which would clamp every
        # group to 448; overflowing entries take the ratio first instead.
        local_fp8 = torch.where(
            torch.isinf(local_fp8), NVFP4_FP8_MAX * (group_amax / norm_amax), local_fp8
        ).clamp(max=NVFP4_FP8_MAX)
        local_fp8 = local_fp8.to(torch.float8_e4m3fn).float()
        # Rounding can underflow a tiny group scale to zero; CT stores 0.125 there.
        local_fp8 = torch.where(
            local_fp8 == 0, torch.full_like(local_fp8, NVFP4_ZERO_SCALE), local_fp8
        )
        local[start:end] = local_fp8

        scaled = chunk / (local_fp8.repeat_interleave(group_size, dim=1) / global_scale)
        magnitude = scaled.abs()
        codes = torch.zeros_like(magnitude, dtype=torch.uint8)
        for threshold, inclusive in _E2M1_THRESHOLDS:
            over = magnitude >= threshold if inclusive else magnitude > threshold
            codes += over.to(torch.uint8)
        codes |= (scaled < 0).to(torch.uint8) << 3
        packed[start:end] = _pack_codes(codes)

    return packed, local.to(torch.float8_e4m3fn), global_scale


def nvfp4_weight_dequant(
    packed: torch.Tensor,
    local_scale: torch.Tensor,
    global_scale: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
) -> torch.Tensor:
    """Rebuild FP32 weights from packed NVFP4 storage; leading batch dims are kept."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed NVFP4 weight must be uint8, got {packed.dtype}")
    if packed.shape[-1] * 2 != local_scale.shape[-1] * group_size:
        raise ValueError(
            f"packed K={packed.shape[-1] * 2} does not match local scale groups "
            f"{local_scale.shape[-1]} x group_size={group_size}"
        )

    codes = packed.to(torch.int32)
    lut = torch.tensor(_NVFP4_LUT, dtype=torch.float32, device=packed.device)
    values = torch.stack((lut[codes & 0xF], lut[(codes >> 4) & 0xF]), dim=-1)
    values = values.reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return values * nvfp4_effective_scale(local_scale, global_scale, group_size)
