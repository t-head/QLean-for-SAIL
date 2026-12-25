# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Two-stage coarse-grid and local-refinement tests for FP8 MSE search."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def _nvfp4_like(rows, cols, group=16, seed=0):
    """FP4 code x E4M3 local scale: optimal divisors land off the coarse grid."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    codes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    signs = torch.randint(0, 2, (rows, cols), generator=gen) * 2 - 1
    values = codes[torch.randint(0, 8, (rows, cols), generator=gen)] * signs
    mantissa = 1 + torch.randint(0, 8, (rows, cols // group), generator=gen) / 8
    exponent = torch.randint(-3, 4, (rows, cols // group), generator=gen)
    local = mantissa * torch.exp2(exponent.float())
    weight = (values.view(rows, -1, group) * local.unsqueeze(-1)).view(rows, cols)
    return weight * 0.01


def _independent_two_stage(groups, low, high, coarse, fine):
    """Straight-loop reference: coarse grid, then a per-group +/- coarse window."""
    import torch

    qmin, qmax = torch.finfo(torch.float8_e4m3fn).min, torch.finfo(torch.float8_e4m3fn).max
    eps = torch.finfo(torch.float32).eps

    def mse_of(values, scale):
        quant = torch.clamp(values / scale, qmin, qmax).to(torch.float8_e4m3fn)
        return ((values - quant.float() * scale) ** 2).sum()

    scales = []
    for group in groups:
        peak = group.abs().max()
        best = None
        for divisor in torch.arange(low, high + coarse, coarse):
            scale = torch.clamp(peak / divisor, min=eps)
            error = mse_of(group, scale)
            if best is None or error < best[0]:
                best = (error, scale, divisor)
        center = best[2]
        for offset in torch.arange(-coarse, coarse + fine, fine):
            divisor = torch.clamp(center + offset, min=low, max=high)
            scale = torch.clamp(peak / divisor, min=eps)
            error = mse_of(group, scale)
            if error < best[0]:
                best = (error, scale, divisor)
        scales.append(best[1])
    return torch.stack(scales).unsqueeze(1)


def _row_mse(weight, codes, scale):
    return ((weight.float() - codes.float() * scale) ** 2).mean(dim=1)


def test_two_stage_matches_independent_reference_channel():
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    weight = _nvfp4_like(6, 64, seed=1)
    weight[0] = 0  # zero row must keep the eps floor through both stages
    _, scale = fp8_channel_weight_quant_mse(weight, 224.0, 448.0, 8.0, refine_step=0.25)
    expected = _independent_two_stage(weight, 224.0, 448.0, 8.0, 0.25)
    torch.testing.assert_close(scale, expected, rtol=0, atol=0)


def test_two_stage_matches_independent_reference_block():
    import torch
    from qlean.modifiers.utils import fp8_block_weight_quant_mse

    weight = _nvfp4_like(128, 256, seed=2)
    _, scales = fp8_block_weight_quant_mse(weight, 224.0, 448.0, 8.0, refine_step=0.25)
    blocks = weight.reshape(1, 128, 2, 128).permute(0, 2, 1, 3).reshape(-1, 128 * 128)
    expected = _independent_two_stage(blocks, 224.0, 448.0, 8.0, 0.25)
    torch.testing.assert_close(scales.reshape(-1, 1), expected, rtol=0, atol=0)


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_two_stage_invariants_against_coarse_and_dense_reference(seed):
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse

    weight = _nvfp4_like(12, 128, seed=seed)
    coarse_codes, coarse_scale = fp8_channel_weight_quant_mse(weight, 224.0, 448.0, 8.0)
    refined_codes, refined_scale = fp8_channel_weight_quant_mse(
        weight, 224.0, 448.0, 8.0, refine_step=0.25)
    dense_codes, dense_scale = fp8_channel_weight_quant_mse(weight, 224.0, 448.0, 0.25)

    coarse_mse = _row_mse(weight, coarse_codes, coarse_scale)
    refined_mse = _row_mse(weight, refined_codes, refined_scale)
    dense_mse = _row_mse(weight, dense_codes, dense_scale)
    # The refinement window contains the coarse best, so per-row MSE cannot grow.
    assert (refined_mse <= coarse_mse).all()
    # The dense search over the same lattice is a per-row lower bound.
    assert (refined_mse >= dense_mse - 1e-12).all()
    # Refinement must actually leave the coarse lattice on NVFP4-like data.
    divisor = weight.abs().max(dim=1)[0] / refined_scale[:, 0]
    off_coarse = ((divisor - 224.0) / 8.0 - ((divisor - 224.0) / 8.0).round()).abs() > 1e-3
    assert off_coarse.any()


def test_cfg_routes_refine_step_and_default_stays_coarse(tensor_factory):
    import torch
    from qlean.modifiers.utils import fp8_channel_weight_quant_mse, weight_quant

    weight = tensor_factory((4, 32), seed=11)
    base = dict(scale_search="mse", mse_divisor_min=224.0,
                mse_divisor_max=448.0, mse_divisor_step=8.0)
    coarse = weight_quant(weight, "FP8_DYNAMIC", base)
    refined = weight_quant(weight, "FP8_DYNAMIC", {**base, "mse_refine_step": 0.25})
    direct_coarse = fp8_channel_weight_quant_mse(weight, 224.0, 448.0, 8.0)
    direct_refined = fp8_channel_weight_quant_mse(weight, 224.0, 448.0, 8.0, refine_step=0.25)
    for produced, expected in ((coarse, direct_coarse), (refined, direct_refined)):
        torch.testing.assert_close(produced[0].float(), expected[0].float(), rtol=0, atol=0)
        torch.testing.assert_close(produced[1], expected[1], rtol=0, atol=0)
    # 0 disables refinement, matching an absent field byte-for-byte.
    disabled = weight_quant(weight, "FP8_DYNAMIC", {**base, "mse_refine_step": 0.0})
    torch.testing.assert_close(disabled[1], coarse[1], rtol=0, atol=0)


@pytest.mark.parametrize("scheme, shape", [("FP8_DYNAMIC", (4, 32)), ("FP8_BLOCK", (128, 128))])
def test_invalid_refine_step_fails(scheme, shape):
    import torch
    from qlean.modifiers.utils import weight_quant

    cfg = dict(scale_search="mse", mse_divisor_min=224.0,
               mse_divisor_max=448.0, mse_divisor_step=8.0,
               mse_refine_step=-0.25)
    with pytest.raises(ValueError, match="refine_step must be > 0"):
        weight_quant(torch.randn(*shape), scheme, cfg)


def test_modifier_rejects_negative_refine_step():
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    modifier = GeneralQuantEngineModifier(
        regions=[{"name": "experts", "match": "*weight", "src": "NVFP4",
                  "dst": "FP8_DYNAMIC", "scale_search": "mse",
                  "mse_divisor_min": 224.0, "mse_divisor_max": 448.0,
                  "mse_divisor_step": 8.0, "mse_refine_step": -1.0},
                 {"name": "fallback", "match": "*"}],
    )
    with pytest.raises(ValueError, match="mse_refine_step must be >= 0"):
        modifier.on_initialize(None)
