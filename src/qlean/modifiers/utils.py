# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
import torch
import shutil
from pathlib import Path
from glob import glob
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from typing import Tuple, Dict, List

from compressed_tensors.quantization import (
    QuantizationArgs, QuantizationScheme, preset_name_to_scheme,
)
import triton
import triton.language as tl
from compressed_tensors.utils import getattr_chain
from qlean.utils.downcast_to_mxfp import downcast_to_mxfp
from qlean.utils.nvfp4_quant import nvfp4_weight_quant

import logging

logger = logging.getLogger(__name__)

__all__ = [
    "weight_quant",
    "validate_scheme",
    "copy_necessary_files",
    "FP8_SCALE_SUFFIXES",
    "find_scale_name",
    "load_file_to_cuda",
    "safe_save_file",
]

FP8_SCALE_SUFFIXES = ["_scale_inv", ".scale"]

# Row chunks bound finite-scan and MXFP8 encoder temporaries.
_FINITE_CHUNK_ELEMS = 32 << 20
_MXFP8_CHUNK_ELEMS = 32 << 20


def load_file_to_cuda(path: str) -> dict:
    """Load a safetensors file on CPU, then move every tensor to the default CUDA device."""
    state_dict = load_file(path, device="cpu")
    return {name: tensor.cuda() for name, tensor in state_dict.items()}


def _tensors_to_cpu(tensors: dict) -> dict:
    return {k: (v.cpu()).contiguous() for k, v in tensors.items()}


def safe_save_file(tensors: dict, path: str, metadata=None) -> None:
    """Save contiguous CPU tensors to a temporary file, then atomically replace path."""
    tmp_path = f"{path}.qlean_tmp"
    save_file(_tensors_to_cpu(tensors), tmp_path, metadata=metadata)
    os.replace(tmp_path, path)

def find_scale_name(weight_name: str, weight_map: dict) -> str | None:
    """Find the scale tensor name of an FP8 weight by trying candidate suffixes in order; None if absent."""
    for suffix in FP8_SCALE_SUFFIXES:
        candidate = f"{weight_name}{suffix}"
        if candidate in weight_map:
            return candidate
    if weight_name.endswith(".weight"):
        candidate = weight_name[:-len(".weight")] + ".scale"
        if candidate in weight_map:
            return candidate
    return None

def ensure_scales_in_weight_map(weight_map: dict, model_path: str) -> None:
    """If weight_map has no scale entries, scan the safetensors files under model_path to fill them in."""
    SCALE_SUFFIXES = ("input_scale", "weight_scale", "weight_scale_2", "scale_inv", "_global_scale")
    has_scale = any(name.endswith(SCALE_SUFFIXES) for name in weight_map)
    if has_scale:
        return

    logger.info("Scanning weight files for scales")
    safetensor_files = sorted(glob(os.path.join(model_path, "*.safetensors")))
    for st_file in safetensor_files:
        file_name = os.path.basename(st_file)
        with safe_open(st_file, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                if key.endswith(SCALE_SUFFIXES):
                    weight_map[key] = file_name

def int8_channel_weight_quant(tensor: torch.Tensor):
    """Return INT8 weights and FP32 per-row scales for a 2D tensor."""
    if tensor.dim() != 2:
        raise ValueError(f"Expected 2D tensor, got {tensor.dim()}D")
    if tensor.dtype != torch.float32:
        tensor = tensor.float()
    qmax = 127.0
    eps = torch.finfo(torch.float32).eps
    abs_max = torch.abs(tensor).max(dim=1, keepdim=True)[0]  # [rows, 1]
    scale = abs_max / qmax  # [rows, 1]
    scale = torch.clamp(scale, min=eps)
    assert scale.shape == (tensor.shape[0], 1)
    quantized = torch.round(tensor / scale)
    quantized = torch.clamp(quantized, -qmax, qmax)
    return quantized.to(torch.int8), scale.to(torch.float32)

def fp8_channel_weight_quant(tensor: torch.Tensor):
    """Return E4M3 FP8 weights and FP32 per-row scales for a 2D tensor."""
    if tensor.dim() != 2:
        raise ValueError(f"Expected 2D tensor, got {tensor.dim()}D")
    if tensor.dtype != torch.float32:
        tensor = tensor.float()
    qtype = torch.float8_e4m3fn
    qmin, qmax = torch.finfo(qtype).min, torch.finfo(qtype).max
    abs_max = torch.abs(tensor).max(dim=1, keepdim=True)[0]  # [rows, 1]
    scale = abs_max / qmax  # [rows, 1]
    eps = torch.finfo(torch.float32).eps
    scale = torch.clamp(scale, min=eps)
    assert scale.shape == (tensor.shape[0], 1)
    quantized = tensor / scale
    quantized = torch.clamp(quantized, qmin, qmax)
    return quantized.to(torch.float8_e4m3fn), scale.to(torch.float32)

def _fp8_mse_divisor_search(
    groups: torch.Tensor,
    divisor_min: float,
    divisor_max: float,
    divisor_step: float,
    refine_step: float | None = None,
):
    """Return per-group scales minimizing FP8 reconstruction MSE.

    Optional refinement searches around each coarse optimum without regressing MSE.
    """
    if not torch.isfinite(groups).all():
        raise ValueError("FP8 MSE search requires finite input values")
    qtype = torch.float8_e4m3fn
    qmin, qmax = torch.finfo(qtype).min, torch.finfo(qtype).max
    eps = torch.finfo(torch.float32).eps
    abs_max = groups.abs().max(dim=1)[0]
    divisors = torch.arange(
        divisor_min, divisor_max + divisor_step, divisor_step,
        device=groups.device, dtype=torch.float32,
    )
    divisors = divisors[divisors <= divisor_max]
    best_mse = torch.full(
        abs_max.shape, float("inf"), device=groups.device, dtype=torch.float64,
    )
    best_scale = torch.clamp(abs_max / divisors[0], min=eps)
    best_divisor = (
        torch.full_like(abs_max, divisors[0]) if refine_step is not None else None
    )

    # Choose the scoring precision per row so rows stay independent of each other
    # and streaming chunk boundaries, while syncing only once per search.
    f32_max = torch.finfo(torch.float32).max
    qmax_abs = max(abs(float(qmin)), abs(float(qmax)))
    abs_max_d = abs_max.double()
    min_divisor = float(divisor_min)
    max_ref_scale = (abs_max_d / min_divisor if min_divisor > 0
                     else torch.full_like(abs_max_d, float("inf")))
    max_scale = torch.clamp(max_ref_scale, min=float(eps))
    worst_square = (
        (abs_max_d + qmax_abs * max_scale).square() * groups.shape[1]
    )
    stable_rows_mask = torch.isnan(worst_square) | (worst_square > float(f32_max))
    n_rows = groups.shape[0]
    n_stable = int(stable_rows_mask.sum().item())
    all_stable = n_rows > 0 and n_stable == n_rows
    mixed = 0 < n_stable < n_rows
    if all_stable:
        groups_d = groups.double()
    if mixed:
        stable_indices = stable_rows_mask.nonzero(as_tuple=True)[0]
        groups_stable = groups.index_select(0, stable_indices).double()

    def score(divisor):
        scale = torch.clamp(abs_max / divisor, min=eps)
        scale_expanded = scale.unsqueeze(1)
        quantized = torch.clamp(groups / scale_expanded, qmin, qmax).to(qtype)
        if all_stable:
            error = groups_d - quantized.double() * scale_expanded.double()
            mse = error.square().mean(dim=1)
        else:
            dequantized = quantized.float() * scale_expanded
            error = groups - dequantized
            mse = (error ** 2).mean(dim=1).double()
            if mixed:
                stable_scale = scale.index_select(0, stable_indices)
                stable_error = (
                    groups_stable
                    - quantized.index_select(0, stable_indices).double()
                    * stable_scale.unsqueeze(1).double()
                )
                mse.index_copy_(
                    0, stable_indices, stable_error.square().mean(dim=1)
                )
        return mse, scale

    for divisor in divisors:
        mse, scale = score(divisor)
        improved = mse < best_mse
        best_mse = torch.where(improved, mse, best_mse)
        best_scale = torch.where(improved, scale, best_scale)
        if best_divisor is not None:
            best_divisor = torch.where(improved, divisor, best_divisor)

    if refine_step is not None:
        offsets = torch.arange(
            -divisor_step, divisor_step + refine_step, refine_step,
            device=groups.device, dtype=torch.float32,
        )
        candidates = (best_divisor.unsqueeze(1) + offsets.unsqueeze(0)).clamp(
            min=divisor_min, max=divisor_max)
        for index in range(candidates.shape[1]):
            mse, scale = score(candidates[:, index])
            improved = mse < best_mse
            best_mse = torch.where(improved, mse, best_mse)
            best_scale = torch.where(improved, scale, best_scale)

    return best_scale

def fp8_channel_weight_quant_mse(
    tensor: torch.Tensor,
    divisor_min: float,
    divisor_max: float,
    divisor_step: float,
    refine_step: float | None = None,
):
    """Return E4M3 weights and FP32 per-row scales using MSE-direct search."""
    if tensor.dim() != 2:
        raise ValueError(f"Expected 2D tensor, got {tensor.dim()}D")
    if divisor_min <= 0 or divisor_max < divisor_min or divisor_step <= 0:
        raise ValueError(
            "Invalid MSE fp8 divisor grid: require min > 0, max >= min, step > 0; "
            f"got min={divisor_min}, max={divisor_max}, step={divisor_step}"
        )
    if refine_step is not None and refine_step <= 0:
        raise ValueError(f"refine_step must be > 0 when set; got {refine_step}")
    if tensor.dtype != torch.float32:
        tensor = tensor.float()
    qtype = torch.float8_e4m3fn
    qmin, qmax = torch.finfo(qtype).min, torch.finfo(qtype).max
    best_scale = _fp8_mse_divisor_search(
        tensor, divisor_min, divisor_max, divisor_step, refine_step)

    scale = best_scale.unsqueeze(1)
    quantized = torch.clamp(tensor / scale, qmin, qmax)
    return quantized.to(qtype), scale.to(torch.float32)

def fp8_block_weight_quant(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 weights and FP32 scales for complete 128x128 blocks.

    Both dimensions must be multiples of 128; partial blocks are not handled.
    """
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D tensor, got {weight.dim()}D")
    rows, cols = weight.shape
    num_row_blocks = rows  // 128
    num_col_blocks = cols  // 128

    scales = torch.zeros((num_row_blocks, num_col_blocks), dtype=torch.float32, device=weight.device)
    for i in range(num_row_blocks):
        row_start = i * 128
        row_end = row_start + 128

        for j in range(num_col_blocks):
            col_start = j * 128
            col_end = col_start + 128

            block = weight[row_start:row_end, col_start:col_end]
            absmax = block.abs().max()

            # Avoid division by zero
            if absmax > 1e-12:
                scales[i, j] = absmax / 448.0
            else:
                scales[i, j] = 1.0

    quantized = torch.empty_like(weight, dtype=torch.float8_e4m3fn)

    for i in range(num_row_blocks):
        row_start = i * 128
        row_end = min(row_start + 128, rows)

        for j in range(num_col_blocks):
            col_start = j * 128
            col_end = col_start + 128

            block = weight[row_start:row_end, col_start:col_end]
            quant_block = torch.clamp(block / scales[i,j], -448.0, 448.0)

            quantized[row_start:row_end, col_start:col_end] = quant_block.to(torch.float8_e4m3fn)

    return quantized, scales

def fp8_block_weight_quant_mse(
    weight: torch.Tensor,
    divisor_min: float,
    divisor_max: float,
    divisor_step: float,
    refine_step: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 weights and FP32 per-block scales using MSE-direct search.

    Both dimensions must be multiples of 128.
    """
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D tensor, got {weight.dim()}D")
    rows, cols = weight.shape
    if rows % 128 or cols % 128:
        raise ValueError(
            "FP8 blockwise MSE quantization requires both dimensions to be "
            f"multiples of 128; got shape ({rows}, {cols})"
        )
    if divisor_min <= 0 or divisor_max < divisor_min or divisor_step <= 0:
        raise ValueError(
            "Invalid MSE fp8 divisor grid: require min > 0, max >= min, step > 0; "
            f"got min={divisor_min}, max={divisor_max}, step={divisor_step}"
        )
    if refine_step is not None and refine_step <= 0:
        raise ValueError(f"refine_step must be > 0 when set; got {refine_step}")
    if weight.dtype != torch.float32:
        weight = weight.float()
    qtype = torch.float8_e4m3fn
    qmin, qmax = torch.finfo(qtype).min, torch.finfo(qtype).max
    num_row_blocks, num_col_blocks = rows // 128, cols // 128
    blocks = (weight.reshape(num_row_blocks, 128, num_col_blocks, 128)
              .permute(0, 2, 1, 3).reshape(-1, 128 * 128))
    best_scale = _fp8_mse_divisor_search(
        blocks, divisor_min, divisor_max, divisor_step, refine_step)

    scales = best_scale.reshape(num_row_blocks, num_col_blocks)
    scale_expanded = scales.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    quantized = torch.clamp(weight / scale_expanded, qmin, qmax)
    return quantized.to(qtype), scales.to(torch.float32)

@triton.jit
def int8_block_weight_quant_kernel(x_ptr, y_ptr, s_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """Write INT8 weights and one absmax scale per square block."""
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    n = tl.cdiv(N, BLOCK_SIZE)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    s = tl.max(tl.abs(x)) / 127.
    y = x / s
    y = y.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + offs, y, mask=mask)
    tl.store(s_ptr + pid_m * n + pid_n, s)

def int8_block_weight_quant(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise INT8 quantization (128×128 blocks), Triton kernel."""
    if weight.dtype != torch.float32:
        weight = weight.float()
    block_size = 128
    assert weight.is_contiguous()
    assert weight.dim() == 2
    M, N = weight.size()
    y = torch.empty_like(weight, dtype=torch.int8)
    sM, sN = torch.tensor(1.0*M/block_size).ceil().int(), torch.tensor(1.0*N/block_size).ceil().int()
    s = weight.new_empty(sM, sN, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE']), triton.cdiv(N, meta['BLOCK_SIZE']))
    int8_block_weight_quant_kernel[grid](weight, y, s, M, N, BLOCK_SIZE=block_size)
    return y, s

def _fp8_channel_weight_quant_for_cfg(tensor: torch.Tensor, cfg: dict | None):
    """Route FP8 channelwise quantization by scale_search: absmax (default) | mse (per-region cfg)."""
    search = cfg.get("scale_search", "absmax") if cfg is not None else "absmax"
    assert search in ("absmax", "mse"), f"Unsupported scale_search: {search!r}"
    if search != "mse":
        return fp8_channel_weight_quant(tensor)
    try:
        divisor_min = cfg["mse_divisor_min"]
        divisor_max = cfg["mse_divisor_max"]
        divisor_step = cfg["mse_divisor_step"]
    except KeyError as exc:
        raise ValueError(
            "scale_search='mse' requires mse_divisor_min, mse_divisor_max, "
            "mse_divisor_step for FP8_DYNAMIC regions"
        ) from exc
    return fp8_channel_weight_quant_mse(
        tensor, divisor_min, divisor_max, divisor_step,
        refine_step=cfg.get("mse_refine_step") or None,
    )

def _fp8_block_weight_quant_for_cfg(tensor: torch.Tensor, cfg: dict | None):
    """Route FP8 blockwise quantization by scale_search: absmax (default) | mse (per-region cfg)."""
    search = cfg.get("scale_search", "absmax") if cfg is not None else "absmax"
    assert search in ("absmax", "mse"), f"Unsupported scale_search: {search!r}"
    if search != "mse":
        return fp8_block_weight_quant(tensor)
    try:
        divisor_min = cfg["mse_divisor_min"]
        divisor_max = cfg["mse_divisor_max"]
        divisor_step = cfg["mse_divisor_step"]
    except KeyError as exc:
        raise ValueError(
            "scale_search='mse' requires mse_divisor_min, mse_divisor_max, "
            "mse_divisor_step for FP8_BLOCK regions"
        ) from exc
    return fp8_block_weight_quant_mse(
        tensor, divisor_min, divisor_max, divisor_step,
        refine_step=cfg.get("mse_refine_step") or None,
    )


def _assert_finite_rows(tensor: torch.Tensor, scheme_name: str) -> None:
    """Reject NaN/Inf weights before MX encoding produces invalid E8M0 scales."""
    cols = max(1, tensor.shape[-1])
    step = max(1, _FINITE_CHUNK_ELEMS // cols)
    for start in range(0, tensor.shape[0], step):
        if not bool(torch.isfinite(tensor[start:start + step]).all()):
            raise ValueError(f"{scheme_name} quantization requires finite weights")


def mxfp8_weight_quant(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 weights and uint8 E8M0 scales for 32-element groups along K."""
    if weight.dim() != 2:
        raise ValueError(f"MXFP8 quantization requires a 2D tensor, got {weight.dim()}D")
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"MXFP8 quantization requires bf16/fp16/fp32 input, got {weight.dtype}")
    _assert_finite_rows(weight, "MXFP8")

    rows, cols = weight.shape
    if cols % 32:
        raise ValueError(f"MXFP8 quantization requires K divisible by 32, got K={cols}")
    groups = cols // 32
    quantized = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows, groups, dtype=torch.uint8, device=weight.device)
    step = max(1, _MXFP8_CHUNK_ELEMS // max(1, cols))

    for start in range(0, rows, step):
        end = min(start + step, rows)
        chunk = weight[start:end].float()
        grouped = chunk.reshape(end - start, groups, 32)
        max_val = grouped.abs().amax(dim=2, keepdim=True)
        dequant_scale = max_val / 448.0
        # Adding the mantissa mask rounds a positive FP32 scale up to a power of two.
        # The bit trick rounds 2**-127 up to 2**-126, so handle the E8M0 floor
        # explicitly in both the stored exponent and the reciprocal used to encode.
        scale_bits = (dequant_scale.view(torch.int32) + 0x007FFFFF) & 0x7F800000
        at_minimum = max_val <= 448.0 * (2.0 ** -127)
        scale_bits = scale_bits.masked_fill(at_minimum, 0)
        rounded = scale_bits.view(torch.float32).masked_fill(at_minimum, 2.0 ** -127)
        quant_scale = rounded.reciprocal()
        encoded = (grouped * quant_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        quantized[start:end] = encoded.reshape(end - start, cols)
        scales[start:end] = (scale_bits >> 23).to(torch.uint8).reshape(end - start, groups)

    return quantized, scales


def weight_quant_2D(tensor: torch.Tensor, scheme_name: str, cfg: dict | None = None):
    """Quantize a 2D tensor by scheme name and return weights and scales."""
    if scheme_name == "W8A8":
        quant_weight, scale_inv = int8_channel_weight_quant(tensor)
    elif scheme_name == "W8A8_BLOCK":
        quant_weight, scale_inv = int8_block_weight_quant(tensor)
    elif scheme_name == "FP8_DYNAMIC":
        quant_weight, scale_inv = _fp8_channel_weight_quant_for_cfg(tensor, cfg)
    elif scheme_name == "FP8_BLOCK":
        quant_weight, scale_inv = _fp8_block_weight_quant_for_cfg(tensor, cfg)
    elif scheme_name == "MXFP4":
        quant_weight, scale_inv = downcast_to_mxfp(tensor, torch.uint8, axis=1)
    elif scheme_name == "MXFP8":
        return mxfp8_weight_quant(tensor)
    elif scheme_name == "NVFP4":
        return nvfp4_weight_quant(tensor)
    else:
        raise ValueError(f"Unsupported quantization scheme: {scheme_name}")

    return quant_weight, scale_inv

def weight_quant(tensor: torch.Tensor, scheme_name: str, cfg: dict | None = None):
    """Return quantized weights and scales for a 2D tensor or a nonempty 3D batch."""

    if tensor.dim() == 2:
        return weight_quant_2D(tensor, scheme_name, cfg)
    elif tensor.dim() == 3:
        outs = [
            weight_quant_2D(tensor[idx], scheme_name, cfg)
            for idx in range(tensor.shape[0])
        ]
        return tuple(torch.stack(parts) for parts in zip(*outs))
    else:
        raise ValueError(f"Unsupported tensor dimension: {tensor.dim()}")

def _make_mxfp8_scheme() -> QuantizationScheme:
    """Build the compressed-tensors >= 0.20 MXFP8 scheme for a pinned 0.13 install.

    Weights are 8-bit E4M3 with uint8 E8M0 scales per 32 elements along K;
    activations are dynamic group-32 (no activation scale tensor is stored).
    """
    def args(dynamic: bool) -> QuantizationArgs:
        return QuantizationArgs(
            num_bits=8,
            type="float",
            strategy="group",
            group_size=32,
            symmetric=True,
            dynamic=dynamic,
            # Pass torch dtypes: the fields are torch.dtype, not strings.
            scale_dtype=torch.uint8,
            zp_dtype=torch.uint8,
        )

    return QuantizationScheme(
        targets=["Linear"], weights=args(False), input_activations=args(True),
    )


def validate_scheme(scheme: QuantizationScheme, *, engine: bool = False) -> tuple[str, QuantizationScheme]:
    """Validate a preset or scheme for data-free PTQ and return its name and normalized scheme.

    A supplied scheme object is modified in place. Legacy modifiers unpack two
    tensors from ``weight_quant``, so NVFP4 is only accepted for the engine path.
    """
    # treat strings as preset schemes
    if isinstance(scheme, str):
        scheme_name = scheme
        if scheme == "W8A8_BLOCK":
            scheme = preset_name_to_scheme("W8A8", [])
        elif scheme == "MXFP8":
            scheme = _make_mxfp8_scheme()
        else:
            scheme = preset_name_to_scheme(scheme, [])
    else:
        scheme_name = "config_group_0"

    if scheme_name == "NVFP4" and not engine:
        raise ValueError(
            "NVFP4 is only supported through GeneralQuantEngineModifier recipes"
        )

    # weight quantization must be provided
    if scheme.weights is None:
        raise ValueError(
            "Must provide a weights quantization scheme to perform weights-only PTQ"
        )

    # activation quantization must be dynamic
    input_dynamic = getattr_chain(scheme, "input_activations.dynamic", True)
    output_dynamic = getattr_chain(scheme, "output_activations.dynamic", True)
    if input_dynamic not in (True, "local") or output_dynamic is not True:
        raise ValueError("Model Free PTQ cannot calibrate activations. ")

    # override with static observers
    # Remove after https://github.com/vllm-project/compressed-tensors/pull/489
    if scheme.weights.observer in ("minmax", "mse"):
        new_observer = f"static_{scheme.weights.observer}"
        logger.info(
            f"Scheme uses {scheme.weights.observer} weight observer. "
            f"Using {new_observer} instead"
        )
        scheme.weights.observer = new_observer

    # target all modules; filter by ignore list
    # technically this should be "re:.*", but vllm's
    # ct moe layer has a hard coded check for "Linear"
    scheme.targets = ["Linear"]

    if scheme_name == "W8A8":
        scheme.format = "int-quantized"
    elif scheme_name == "W8A8_BLOCK":
        scheme.format = "int-quantized"
    elif scheme_name == "FP8_DYNAMIC":
        scheme.format = "float-quantized"
    elif scheme_name == "FP8_BLOCK":
        scheme.format = "float-quantized"
    elif scheme_name == "MXFP4":
        scheme.format = "mxfp4-pack-quantized"
    elif scheme_name == "NVFP4":
        scheme.format = "nvfp4-pack-quantized"
    elif scheme_name == "MXFP8":
        scheme.format = "mxfp8-quantized"

    return scheme_name, scheme

def generate_model_index_file(src_dir: str, dst_dir: str):
    """Write a safetensors index in dst_dir from source shard headers; reject duplicate keys."""
    from safetensors import safe_open
    import json

    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    if not src_dir.is_dir():
        raise ValueError(f"Source directory {src_dir} does not exist.")

    safetensor_files = sorted([f for f in src_dir.glob("*.safetensors")])
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    weight_map = {}
    for file_path in safetensor_files:
        filename = file_path.name
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in weight_map:
                    raise ValueError(f"Duplicate weight key '{key}' found in {filename} and {weight_map[key]}")
                weight_map[key] = filename

    index = {
        "metadata": {
            "total_size": sum(os.path.getsize(f) for f in safetensor_files)
        },
        "weight_map": weight_map
    }

    output_path = dst_dir / "model.safetensors.index.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    logger.info(f"Generated index file: {output_path}. Total tensors: {len(weight_map)}. Shard files: {len(safetensor_files)}")

def copy_necessary_files(src_dir: str, dst_dir: str):
    """Copy selected non-weight assets and return output config and index paths.

    Require config.json and generate an index when the source has none.
    README.md, LICENSE, safetensors-md5sum.txt, and hf_quant_config.json are excluded.
    """

    logger.debug(f"copy files {src_dir} -> {dst_dir}")
    os.makedirs(dst_dir, exist_ok=True)

    # check for model index file and config file
    config_file = os.path.join(src_dir, "config.json")
    model_index_file = os.path.join(src_dir, "model.safetensors.index.json")
    if not os.path.exists(config_file):
        raise FileNotFoundError(
            f"Config file not found in {src_dir}"
        )

    if not os.path.exists(model_index_file):
        logger.warning(
            f"Model index file not found in {src_dir}. Use safetensor files to generate one in {dst_dir}."
        )
        generate_model_index_file(src_dir, dst_dir)

    def get_files_except_safetensors(dir: str):
        path = Path(dir)
        exclude_names = {"README.md", "LICENSE", "safetensors-md5sum.txt", "hf_quant_config.json"}
        files = []
        for root, dirs, filenames in os.walk(path):
            root_path = Path(root)
            rel_dir = root_path.relative_to(path)
            if rel_dir != Path("."):
                os.makedirs(Path(dst_dir) / rel_dir, exist_ok=True)
            for filename in filenames:
                if filename.endswith(".safetensors") or filename in exclude_names:
                    continue
                files.append(root_path / filename)
        return files

    src_root = Path(src_dir)
    dst_root = Path(dst_dir)
    src_files = get_files_except_safetensors(src_dir)
    for f in src_files:
        rel_path = f.relative_to(src_root)
        dst_file = dst_root / rel_path
        os.makedirs(dst_file.parent, exist_ok=True)
        shutil.copy2(f, dst_file)
    logger.info(f"non-weight files copied to {dst_dir}")

    new_config_file = os.path.join(dst_dir, "config.json")
    new_model_index_file = os.path.join(dst_dir, "model.safetensors.index.json")

    return new_config_file, new_model_index_file
