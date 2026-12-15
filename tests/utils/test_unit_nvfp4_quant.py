# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 encoder/decoder against the compressed-tensors NVFP4 layout."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def test_encoder_matches_ct_cast_to_fp4():
    import torch
    from compressed_tensors.quantization.quant_args import FP4_E2M1_DATA
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant, nvfp4_weight_quant

    # Every group hits amax 6, pinning local scales to 448 and the step to 1.0;
    # the grid row sits on both sides of every E2M1 midpoint.
    grid = torch.tensor([
        0.0, 0.25, 0.26, 0.75, 0.76, 1.25, 1.26, 1.75,
        1.76, 2.5, 2.51, 3.5, 3.51, 5.0, 5.01, 6.0,
    ])
    torch.manual_seed(0)
    random_row = torch.rand(16) * 12.0 - 6.0
    random_row[0], random_row[15] = -6.0, 6.0  # each group must hit amax 6
    weight = torch.stack([grid, random_row])
    packed, local, global_scale = nvfp4_weight_quant(weight)

    assert packed.dtype == torch.uint8 and packed.shape == (2, 8)
    # Ties resolve to the even code; low nibble is the even K index; global is 2688/amax.
    assert packed[0].tolist() == [0x00, 0x21, 0x22, 0x43, 0x44, 0x65, 0x66, 0x77]
    assert local.dtype == torch.float8_e4m3fn and local[0, 0].item() == 448.0
    torch.testing.assert_close(global_scale, torch.tensor([448.0]), rtol=1e-6, atol=0)
    recon = nvfp4_weight_dequant(packed, local, global_scale)
    torch.testing.assert_close(recon, FP4_E2M1_DATA.cast_to_fp4(weight), rtol=0, atol=0)


def test_round_trip_reproduces_grid_values():
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant, nvfp4_weight_quant

    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.5, -1.0, -2.0, -3.0, -4.0, -6.0, 0.0, 0.0])
    weight = torch.stack([grid, grid * 2], dim=0)
    packed, local, global_scale = nvfp4_weight_quant(weight)
    recon = nvfp4_weight_dequant(packed, local, global_scale)

    assert recon.shape == weight.shape
    # Both rows use the same codes; the per-row local scale carries the 2x range.
    torch.testing.assert_close(recon, weight, rtol=0, atol=0)


def test_zero_tensor_and_zero_group_conventions():
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant, nvfp4_weight_quant

    packed, local, global_scale = nvfp4_weight_quant(torch.zeros(2, 32))
    assert packed.count_nonzero() == 0
    assert (local.float() == 0.125).all()
    torch.testing.assert_close(global_scale, torch.ones(1), rtol=0, atol=0)
    assert nvfp4_weight_dequant(packed, local, global_scale).count_nonzero() == 0

    # One zero group: it stores 0.125 while the global scale comes from the tensor amax.
    weight = torch.zeros(1, 32)
    weight[0, 16] = 6.0
    packed, local, global_scale = nvfp4_weight_quant(weight)
    assert local[0].tolist() == [0.125, 448.0]
    torch.testing.assert_close(global_scale, torch.tensor([448.0]), rtol=1e-6, atol=0)
    recon = nvfp4_weight_dequant(packed, local, global_scale)
    assert recon[0, :16].count_nonzero() == 0
    torch.testing.assert_close(recon[0, 16], torch.tensor(6.0), rtol=1e-6, atol=0)


def test_encoder_amax_is_chunked_and_matches_full_reduction(monkeypatch):
    import torch
    from qlean.utils import nvfp4_quant

    # Two chunks with the maximum in the second one: a per-chunk amax would miss it.
    monkeypatch.setattr(nvfp4_quant, "_CHUNK_ELEMS", 16 * 4)
    weight = torch.full((8, 16), 0.25)
    weight[6, 3] = 6.0
    packed, local, global_scale = nvfp4_quant.nvfp4_weight_quant(weight)
    torch.testing.assert_close(global_scale, torch.tensor([448.0]), rtol=1e-6, atol=0)
    assert (local.float() != 448.0).sum() == 7
    assert local.float()[6, 0] == 448.0


def test_global_scale_stays_finite_for_tiny_weights():
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant, nvfp4_weight_quant

    # 2688 / 1e-36 overflows FP32; the divisor must stay finite and usable.
    weight = torch.full((1, 32), 1e-36, dtype=torch.float32)
    weight[0, 0] = -1e-36
    packed, local, global_scale = nvfp4_weight_quant(weight)

    assert bool(torch.isfinite(global_scale).all()) and float(global_scale) > 0.0
    recon = nvfp4_weight_dequant(packed, local, global_scale)
    torch.testing.assert_close(recon, weight, rtol=0.1, atol=0)


def test_group_scale_does_not_overflow_fp32():
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant, nvfp4_weight_quant

    # 448 * 3e38 overflows FP32, so both scales would clamp to 448 and the
    # 1e36 group would quantize to zero.
    weight = torch.empty(1, 32)
    weight[0, :16], weight[0, 16:] = 3e38, 1e36
    packed, local, global_scale = nvfp4_weight_quant(weight)

    assert local[0].tolist() == [448.0, 1.5]
    recon = nvfp4_weight_dequant(packed, local, global_scale)
    torch.testing.assert_close(recon[0, :16], torch.full((16,), 3e38), rtol=1e-3, atol=0)
    torch.testing.assert_close(recon[0, 16:], torch.full((16,), 1e36), rtol=2e-2, atol=0)


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_encoder_rejects_non_finite_weights(value):
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_quant

    weight = torch.ones(2, 32)
    weight[1, 5] = value
    with pytest.raises(ValueError, match="finite"):
        nvfp4_weight_quant(weight)


def test_dequant_accepts_uint8_stored_fp8_bytes():
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant, nvfp4_weight_quant

    weight = torch.linspace(-6, 6, 64, dtype=torch.float32).reshape(1, 64)
    packed, local, global_scale = nvfp4_weight_quant(weight)
    raw_local = local.contiguous().view(torch.uint8)
    expected = nvfp4_weight_dequant(packed, local, global_scale)
    actual = nvfp4_weight_dequant(packed, raw_local, global_scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("values", [[0.0], [1.0, 2.0]], ids=["zero", "two-elements"])
def test_dequant_rejects_invalid_global_scale(values):
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant

    packed = torch.zeros((1, 8), dtype=torch.uint8)
    local = torch.full((1, 1), 1.0, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="global scale"):
        nvfp4_weight_dequant(packed, local, torch.tensor(values))


@pytest.mark.parametrize("shape", [(32,), (4, 24)], ids=["1d", "k-not-multiple-of-16"])
def test_encoder_rejects_unsupported_shapes(shape):
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_quant

    with pytest.raises(ValueError):
        nvfp4_weight_quant(torch.zeros(shape))
