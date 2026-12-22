# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""FP8 channelwise (FP8_DYNAMIC) absmax and mse-direct quantization references."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def _row_search_reference(rows, divisors):
    """Per-row candidate search with native FP8 rounding, keeping the first on ties."""
    import torch

    qmin = torch.finfo(torch.float8_e4m3fn).min
    qmax = torch.finfo(torch.float8_e4m3fn).max
    eps = torch.finfo(torch.float32).eps
    codes, scales = [], []
    for row in rows:
        values = torch.tensor(row, dtype=torch.float32)
        peak = values.abs().max()
        best = None
        for divisor in divisors:
            scale = torch.clamp(peak / divisor, min=eps)
            quant = torch.clamp(values / scale, qmin, qmax).to(torch.float8_e4m3fn)
            error = ((values - quant.float() * scale) ** 2).sum()
            if best is None or error < best[0]:
                best = (error, quant, scale)
        codes.append(best[1].float().tolist())
        scales.append([best[2].item()])
    return codes, scales


@pytest.mark.parametrize("values, divisors", [
    ([[8, 1, 1, 1], [-8, 1, 1, 1], [8, 0, 0, 0], [0, 0, 0, 0]], (224, 448)),
    ([[8, 4, 0, 0]], (224, 336, 448)),
    ([[7, 1.5, -1.5, 0]], (448,)),
    ([[0.3, 0.1, -0.2, 0.05, -0.01, 0.02, 0.001, 0]], (224, 280, 336, 392, 448)),
])
def test_mse_matches_independent_candidate_search(tensor_factory, values, divisors):
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    weight = tensor_factory((len(values), len(values[0])), pattern="zeros")
    weight.copy_(torch.tensor(values, dtype=torch.float32))
    expected_codes, expected_scales = _row_search_reference(values, divisors)

    codes, scale = fp8_channel_weight_quant_mse(
        weight, divisors[0], divisors[-1],
        divisors[1] - divisors[0] if len(divisors) > 1 else 1,
    )

    torch.testing.assert_close(
        codes.float(), torch.tensor(expected_codes, dtype=torch.float32), rtol=0, atol=0,
    )
    torch.testing.assert_close(
        scale, torch.tensor(expected_scales, dtype=torch.float32), rtol=0, atol=0,
    )


@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("grid", [(224, 448, 8), (336, 448, 16)])
def test_mse_wide_grid_dtype_experts_and_absmax_bound(dtype_name, batched, grid):
    import torch
    from qlean.modifiers.utils import weight_quant

    torch.manual_seed(0)
    weight = torch.randn(3, 64, dtype=getattr(torch, dtype_name))
    weight[1] = 0
    if batched:
        weight = torch.stack((weight, -weight * 2))
    before = weight.clone()
    low, high, step = grid
    cfg = dict(scale_search="mse", mse_divisor_min=low,
               mse_divisor_max=high, mse_divisor_step=step)

    codes, scale = weight_quant(weight, "FP8_DYNAMIC", cfg)
    abs_codes, abs_scale = weight_quant(weight, "FP8_DYNAMIC")

    assert codes.dtype == torch.float8_e4m3fn
    mse = ((weight.float() - codes.float() * scale) ** 2).mean(-1)
    baseline = ((weight.float() - abs_codes.float() * abs_scale) ** 2).mean(-1)
    # The grid includes 448 (the absmax divisor), so MSE cannot be worse.
    assert 448 in [low + i * step for i in range(round((high - low) / step) + 1)]
    assert (mse <= baseline + 1e-7).all()
    torch.testing.assert_close(weight, before, rtol=0, atol=0)


def test_zero_rows_keep_eps_scale_floor(tensor_factory):
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    weight = tensor_factory((2, 8), pattern="zeros")
    codes, scale = fp8_channel_weight_quant_mse(weight, 224.0, 448.0, 8.0)
    eps = torch.finfo(torch.float32).eps
    torch.testing.assert_close(
        codes.float(), torch.zeros(2, 8, dtype=torch.float32), rtol=0, atol=0,
    )
    torch.testing.assert_close(
        scale, torch.full((2, 1), eps, dtype=torch.float32), rtol=0, atol=0,
    )


def test_default_and_absmax_cfg_match_absmax_path(tensor_factory):
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant, weight_quant

    weight = tensor_factory((4, 16), seed=3)
    expected_w, expected_s = fp8_channel_weight_quant(weight)
    for cfg in (None, {}, {"scale_search": "absmax"}):
        qw, qs = weight_quant(weight, "FP8_DYNAMIC", cfg)
        torch.testing.assert_close(qw.float(), expected_w.float(), rtol=0, atol=0)
        torch.testing.assert_close(qs, expected_s, rtol=0, atol=0)


def test_execute_op_routes_mse_cfg(tensor_factory):
    import torch
    from qlean.modifiers.utils import weight_quant
    from qlean.modifiers_engine._runtime.plan import execute_op

    weight = tensor_factory((4, 16), seed=5)
    cfg = dict(scale_search="mse", mse_divisor_min=224.0,
               mse_divisor_max=448.0, mse_divisor_step=8.0)
    op = ("quant", "module.weight", "FP8_DYNAMIC")
    produced = dict(execute_op(op, weight, cfg))
    qw, qs = weight_quant(weight, "FP8_DYNAMIC", cfg)
    torch.testing.assert_close(produced["module.weight"].float(), qw.float(),
                               rtol=0, atol=0)
    torch.testing.assert_close(produced["module.weight_scale"], qs, rtol=0, atol=0)


@pytest.mark.parametrize("cfg, message", [
    ({"scale_search": "mse"}, "requires mse_divisor_min"),
    ({"scale_search": "mse", "mse_divisor_min": 0, "mse_divisor_max": 448,
      "mse_divisor_step": 8}, "Invalid MSE fp8 divisor grid"),
    ({"scale_search": "mse", "mse_divisor_min": 448, "mse_divisor_max": 224,
      "mse_divisor_step": 8}, "Invalid MSE fp8 divisor grid"),
    ({"scale_search": "mse", "mse_divisor_min": 224, "mse_divisor_max": 448,
      "mse_divisor_step": 0}, "Invalid MSE fp8 divisor grid"),
])
def test_invalid_search_configuration_fails(tensor_factory, cfg, message):
    from qlean.modifiers.utils import weight_quant

    with pytest.raises(ValueError, match=message):
        weight_quant(tensor_factory((2, 4)), "FP8_DYNAMIC", cfg)


@pytest.mark.parametrize("shape", [(4,), (1, 1, 2, 4)])
def test_invalid_rank_fails(tensor_factory, shape):
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    with pytest.raises(ValueError, match="Expected 2D"):
        fp8_channel_weight_quant_mse(tensor_factory(shape), 224.0, 448.0, 8.0)


def test_divisor_grid_never_exceeds_configured_maximum():
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    weight = torch.tensor([[8.0, 1.0, -2.0, 0.5], [-3.0, 0.25, 1.5, 7.0]])
    divisors = [240 + 15 * i for i in range(14)]  # Last valid candidate is 435, not 450.
    expected_codes, expected_scales = _row_search_reference(weight.tolist(), divisors)
    codes, scale = fp8_channel_weight_quant_mse(weight, 240.0, 448.0, 15.0)

    torch.testing.assert_close(
        codes.float(), torch.tensor(expected_codes, dtype=torch.float32), rtol=0, atol=0,
    )
    torch.testing.assert_close(
        scale, torch.tensor(expected_scales, dtype=torch.float32), rtol=0, atol=0,
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_input_fails_deterministically(value):
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    with pytest.raises(ValueError, match="requires finite input"):
        fp8_channel_weight_quant_mse(
            torch.tensor([[1.0, value]]), 240.0, 448.0, 15.0,
        )


def test_finite_large_input_uses_stable_mse_without_uninitialized_scale():
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    weight = torch.tensor([[1e38, 3e37, -2e37, 1e36]])
    codes, scale = fp8_channel_weight_quant_mse(weight, 240.0, 448.0, 16.0)
    peak = weight.abs().max()
    expected_scale = None
    expected_mse = None
    for divisor in range(240, 449, 16):
        candidate = torch.clamp(peak / divisor, min=torch.finfo(torch.float32).eps)
        quant = torch.clamp(weight / candidate, -448, 448).to(torch.float8_e4m3fn)
        mse = (weight.double() - quant.double() * candidate.double()).square().mean()
        if expected_mse is None or mse < expected_mse:
            expected_scale, expected_mse = candidate, mse

    assert torch.isfinite(scale).all()
    torch.testing.assert_close(
        scale, expected_scale.reshape(1, 1).float(), rtol=0, atol=0,
    )
    assert torch.isfinite(codes.float()).all()


def test_large_input_with_refine_keeps_finite_scale_and_absmax_bound():
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    weight = torch.tensor([
        [1e38, 3e37, -2e37, 1e36],
        [8.0, 1.0, -2.0, 0.5],
    ], dtype=torch.float32)
    codes, scale = fp8_channel_weight_quant_mse(
        weight, 224.0, 448.0, 16.0, refine_step=4.0,
    )

    assert torch.isfinite(scale).all() and (scale > 0).all()
    mse = (weight.double() - codes.double() * scale.double()).square().mean(dim=1)
    abs_scale = torch.clamp(
        weight.abs().max(dim=1, keepdim=True)[0] / 448.0,
        min=torch.finfo(torch.float32).eps,
    )
    abs_codes = torch.clamp(weight / abs_scale, -448, 448).to(torch.float8_e4m3fn)
    baseline = (
        weight.double() - abs_codes.double() * abs_scale.double()
    ).square().mean(dim=1)
    assert (mse <= baseline).all()


def test_mse_precision_is_per_row_independent_of_other_rows_and_chunks():
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    small = torch.tensor([[8.0, 1.0, 0.0, 0.0], [8.0, 1.0, 0.0, 0.0]])
    huge = torch.tensor([[float(2 ** 70), 3.0, -1.5, 0.25]])
    grid = (240.0, 448.0, 16.0)

    small_codes, small_scales = fp8_channel_weight_quant_mse(small, *grid)
    huge_codes, huge_scales = fp8_channel_weight_quant_mse(huge, *grid)
    combined = torch.cat((small, huge), dim=0)
    combined_codes, combined_scales = fp8_channel_weight_quant_mse(combined, *grid)

    # The huge row switches only its own scoring to float64.
    torch.testing.assert_close(
        combined_scales[0:2], small_scales, rtol=0, atol=0)
    torch.testing.assert_close(
        combined_scales[2:3], huge_scales, rtol=0, atol=0)
    torch.testing.assert_close(
        combined_codes[0:2].float(), small_codes.float(), rtol=0, atol=0)
    torch.testing.assert_close(
        combined_codes[2:3].float(), huge_codes.float(), rtol=0, atol=0)

    chunk_edges = [(0, 2), (2, 3), (0, 1), (1, 2), (1, 3)]
    for a, b in chunk_edges:
        codes, scales = fp8_channel_weight_quant_mse(combined[a:b], *grid)
        torch.testing.assert_close(
            scales, combined_scales[a:b], rtol=0, atol=0)
        torch.testing.assert_close(
            codes.float(), combined_codes[a:b].float(), rtol=0, atol=0)