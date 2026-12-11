# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""FP8 blockwise (FP8_BLOCK) absmax and mse-direct quantization references."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def _block_search_reference(weight, divisors):
    """Per-block candidate search with native FP8 rounding, keeping the first on ties."""
    import torch

    qmin = torch.finfo(torch.float8_e4m3fn).min
    qmax = torch.finfo(torch.float8_e4m3fn).max
    eps = torch.finfo(torch.float32).eps
    rows, cols = weight.shape
    codes = torch.zeros_like(weight)
    scales = torch.zeros(rows // 128, cols // 128, dtype=torch.float32)
    for i in range(rows // 128):
        for j in range(cols // 128):
            block = weight[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128]
            values = block.flatten()
            peak = values.abs().max()
            best = None
            for divisor in divisors:
                scale = torch.clamp(peak / divisor, min=eps)
                quant = torch.clamp(values / scale, qmin, qmax).to(torch.float8_e4m3fn)
                error = ((values - quant.float() * scale) ** 2).sum()
                if best is None or error < best[0]:
                    best = (error, quant, scale)
            codes[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128] = best[1].reshape(128, 128)
            scales[i, j] = best[2]
    return codes, scales


@pytest.mark.parametrize("block_values, divisors", [
    ([[8, 1, 1, 1], [-8, 1, 1, 1], [8, 0, 0, 0], [0, 0, 0, 0]], (224, 448)),
    ([[8, 4, 0, 0], [0.5, 0.25, 0.125, 0]], (224, 336, 448)),
    ([[7, 1.5, -1.5, 0]], (448,)),
    ([[0.3, 0.1, -0.2, 0.05], [-0.01, 0.02, 0.001, 0]], (224, 280, 336, 392, 448)),
])
def test_mse_matches_independent_candidate_search(tensor_factory, block_values, divisors):
    import torch
    from qlean.modifiers.utils import fp8_block_weight_quant_mse

    cols = len(block_values) * 128
    weight = tensor_factory((128, cols), pattern="zeros")
    # Place the representative values at fixed offsets inside each 128x128 block.
    for j, values in enumerate(block_values):
        for k, value in enumerate(values):
            weight[k // 2, j * 128 + k % 2] = value
    expected_codes, expected_scales = _block_search_reference(weight, divisors)

    codes, scale = fp8_block_weight_quant_mse(
        weight, divisors[0], divisors[-1],
        divisors[1] - divisors[0] if len(divisors) > 1 else 1,
    )

    torch.testing.assert_close(codes.float(), expected_codes, rtol=0, atol=0)
    torch.testing.assert_close(scale, expected_scales, rtol=0, atol=0)


@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("grid", [(224, 448, 8), (336, 448, 16)])
def test_mse_wide_grid_dtype_experts_and_absmax_bound(dtype_name, batched, grid):
    import torch
    from qlean.modifiers.utils import weight_quant

    torch.manual_seed(0)
    weight = torch.randn(128, 256, dtype=getattr(torch, dtype_name))
    weight[1] = 0
    if batched:
        weight = torch.stack((weight, -weight * 2))
    before = weight.clone()
    low, high, step = grid
    cfg = dict(scale_search="mse", fp8_mse_divisor_min=low,
               fp8_mse_divisor_max=high, fp8_mse_divisor_step=step)

    codes, scale = weight_quant(weight, "FP8_BLOCK", cfg)
    abs_codes, abs_scale = weight_quant(weight, "FP8_BLOCK")

    assert codes.dtype == torch.float8_e4m3fn
    assert scale.shape == (*weight.shape[:-2], 1, 2)

    def block_mse(quant, scales):
        expanded = scales.repeat_interleave(128, -2).repeat_interleave(128, -1)
        error = (weight.float() - quant.float() * expanded) ** 2
        return error.reshape(*weight.shape[:-2], 1, 128, 2, 128).mean(dim=(-3, -1))

    # The grid includes 448 (the absmax divisor), so MSE cannot be worse.
    assert 448 in [low + i * step for i in range(round((high - low) / step) + 1)]
    assert (block_mse(codes, scale) <= block_mse(abs_codes, abs_scale) + 1e-7).all()
    torch.testing.assert_close(weight, before, rtol=0, atol=0)


def test_zero_blocks_keep_eps_scale_floor(tensor_factory):
    import torch
    from qlean.modifiers.utils import fp8_block_weight_quant_mse

    weight = tensor_factory((256, 128), pattern="zeros")
    codes, scale = fp8_block_weight_quant_mse(weight, 224.0, 448.0, 8.0)
    eps = torch.finfo(torch.float32).eps
    torch.testing.assert_close(codes.float(), torch.zeros(256, 128), rtol=0, atol=0)
    torch.testing.assert_close(scale, torch.full((2, 1), eps), rtol=0, atol=0)


def test_default_and_absmax_cfg_match_absmax_path(tensor_factory):
    import torch
    from qlean.modifiers.utils import fp8_block_weight_quant, weight_quant

    weight = tensor_factory((128, 256), seed=3)
    expected_w, expected_s = fp8_block_weight_quant(weight)
    for cfg in (None, {}, {"scale_search": "absmax"}):
        qw, qs = weight_quant(weight, "FP8_BLOCK", cfg)
        torch.testing.assert_close(qw.float(), expected_w.float(), rtol=0, atol=0)
        torch.testing.assert_close(qs, expected_s, rtol=0, atol=0)


def test_execute_op_routes_mse_cfg(tensor_factory):
    import torch
    from qlean.modifiers.utils import weight_quant
    from qlean.modifiers_engine._runtime.plan import execute_op

    weight = tensor_factory((128, 256), seed=5)
    cfg = dict(scale_search="mse", fp8_mse_divisor_min=224.0,
               fp8_mse_divisor_max=448.0, fp8_mse_divisor_step=8.0)
    op = ("quant", "module.weight", "FP8_BLOCK")
    produced = dict(execute_op(op, weight, cfg))
    qw, qs = weight_quant(weight, "FP8_BLOCK", cfg)
    torch.testing.assert_close(produced["module.weight"].float(), qw.float(),
                               rtol=0, atol=0)
    torch.testing.assert_close(produced["module.weight_scale"], qs, rtol=0, atol=0)


@pytest.mark.parametrize("cfg, message", [
    ({"scale_search": "mse"}, "requires transform_cfg fields"),
    ({"scale_search": "mse", "fp8_mse_divisor_min": 0, "fp8_mse_divisor_max": 448,
      "fp8_mse_divisor_step": 8}, "Invalid MSE fp8 divisor grid"),
    ({"scale_search": "mse", "fp8_mse_divisor_min": 448, "fp8_mse_divisor_max": 224,
      "fp8_mse_divisor_step": 8}, "Invalid MSE fp8 divisor grid"),
    ({"scale_search": "mse", "fp8_mse_divisor_min": 224, "fp8_mse_divisor_max": 448,
      "fp8_mse_divisor_step": 0}, "Invalid MSE fp8 divisor grid"),
])
def test_invalid_search_configuration_fails(tensor_factory, cfg, message):
    from qlean.modifiers.utils import weight_quant

    with pytest.raises(ValueError, match=message):
        weight_quant(tensor_factory((128, 128)), "FP8_BLOCK", cfg)


@pytest.mark.parametrize("shape", [(4,), (1, 1, 2, 4)])
def test_invalid_rank_fails(tensor_factory, shape):
    from qlean.modifiers.utils import fp8_block_weight_quant_mse

    with pytest.raises(ValueError, match="Expected 2D"):
        fp8_block_weight_quant_mse(tensor_factory(shape), 224.0, 448.0, 8.0)


@pytest.mark.parametrize("shape", [(128, 192), (100, 128)])
def test_non_block_multiple_shape_fails(tensor_factory, shape):
    from qlean.modifiers.utils import fp8_block_weight_quant_mse

    with pytest.raises(ValueError, match="multiples of 128"):
        fp8_block_weight_quant_mse(tensor_factory(shape), 224.0, 448.0, 8.0)


def test_default_grid_is_theoretical_mxfp8_range():
    """Default grid includes every reachable optimal divisor for MXFP8 requantization."""
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    fields = GeneralQuantEngineModifier.model_fields
    low = fields["fp8_mse_divisor_min"].default
    high = fields["fp8_mse_divisor_max"].default
    step = fields["fp8_mse_divisor_step"].default
    assert (low, high, step) == (240.0, 448.0, 16.0)
    grid = {low + i * step for i in range(round((high - low) / step) + 1)}
    # Reachable MXFP8 optima under the upstream E8M0 scale rule.
    assert {240.0, 256.0, 288.0, 320.0, 352.0, 384.0, 416.0, 448.0} <= grid