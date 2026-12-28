# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MXFP8 weight quantization against scalar references and runtime decoding."""

import math

import pytest

pytestmark = pytest.mark.unit


def _reference_mxfp8(weight):
    import torch

    payload_rows, scale_rows = [], []
    for row in weight.float().tolist():
        payload, scales = [], []
        for start in range(0, len(row), 32):
            group = row[start:start + 32]
            peak = max(abs(value) for value in group)
            exponent = max(-127, math.ceil(math.log2(peak / 448.0))) if peak else -127
            scales.append(exponent + 127)
            normalized = torch.tensor(
                [value / 2 ** exponent for value in group], dtype=torch.float32)
            encoded = normalized.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            payload.extend(encoded.view(torch.uint8).tolist())
        payload_rows.append(payload)
        scale_rows.append(scales)
    return (torch.tensor(payload_rows, dtype=torch.uint8).reshape(weight.shape),
            torch.tensor(scale_rows, dtype=torch.uint8).reshape(weight.shape[0], -1))


@pytest.mark.cpu
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_mxfp8_rejects_non_finite_weights(bad):
    import torch
    from qlean.modifiers.utils import weight_quant_2D

    weight = torch.ones(4, 32)
    weight[1, 7] = bad
    with pytest.raises(ValueError, match="MXFP8 quantization requires finite weights"):
        weight_quant_2D(weight, "MXFP8")


@pytest.mark.cpu
def test_mxfp8_finite_scan_covers_every_chunk():
    import torch
    from qlean.modifiers import utils

    original = utils._FINITE_CHUNK_ELEMS
    utils._FINITE_CHUNK_ELEMS = 32  # 8 columns -> 4 rows per chunk
    try:
        utils._assert_finite_rows(torch.ones(8, 8), "MXFP8")
        weight = torch.ones(8, 8)
        weight[7, 3] = float("nan")  # last row of the last chunk
        with pytest.raises(ValueError, match="requires finite weights"):
            utils._assert_finite_rows(weight, "MXFP8")
    finally:
        utils._FINITE_CHUNK_ELEMS = original


@pytest.mark.cpu
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_mxfp8_weight_quant_matches_scalar_reference(dtype_name):
    import torch
    from qlean.modifiers.utils import weight_quant_2D

    dtype = getattr(torch, dtype_name)
    tiny = torch.tensor(2 ** -10, dtype=dtype)
    midpoint = torch.tensor(1.03125, dtype=dtype)
    values = torch.tensor([0.0, -0.0, 0.5, 1.0, 2.0, 448.0, -448.0,
                           2 ** -9, -(2 ** -9), 2 ** -6], dtype=dtype)
    neighbors = torch.stack([
        torch.nextafter(tiny, torch.tensor(0.0, dtype=dtype)), tiny,
        torch.nextafter(tiny, torch.tensor(1.0, dtype=dtype)),
        torch.nextafter(midpoint, torch.tensor(0.0, dtype=dtype)), midpoint,
        torch.nextafter(midpoint, torch.tensor(2.0, dtype=dtype)),
    ])
    row = torch.cat([values, neighbors, torch.zeros(16, dtype=dtype)])
    weight = torch.stack([row, row * 2, torch.zeros_like(row)])
    before = weight.clone()
    expected_codes, expected_scales = _reference_mxfp8(weight)

    known = torch.tensor([0.5, 1.0, 2.0]).to(torch.float8_e4m3fn).view(torch.uint8)
    assert known.tolist() == [0x30, 0x38, 0x40]
    assert expected_codes[0, 1].item() == 0x80

    codes, scales = weight_quant_2D(weight, "MXFP8")
    assert codes.dtype == torch.float8_e4m3fn
    assert codes.shape == weight.shape
    assert scales.dtype == torch.uint8 and scales.shape == (3, 1)
    torch.testing.assert_close(codes.view(torch.uint8), expected_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)
    torch.testing.assert_close(weight, before, rtol=0, atol=0)


@pytest.mark.cpu
@pytest.mark.parametrize("peak, expected_code", [
    (448.0 * 2.0 ** -127, 0x7E),
    (2.0 ** -136, 0x01),
], ids=["minimum-scale-maximum-payload", "minimum-e4m3-subnormal"])
def test_mxfp8_weight_quant_preserves_values_at_minimum_e8m0(peak, expected_code):
    import torch
    from qlean.modifiers.utils import weight_quant_2D
    from qlean.utils.bound_check import dequantize_mxfp8

    weight = torch.zeros(1, 32)
    weight[0, 0] = peak
    codes, scales = weight_quant_2D(weight, "MXFP8")

    assert scales.tolist() == [[0]]
    assert codes.view(torch.uint8)[0, 0].item() == expected_code
    assert codes.view(torch.uint8)[0, 1:].count_nonzero() == 0
    reconstructed = dequantize_mxfp8(codes, scales)
    torch.testing.assert_close(reconstructed, weight, rtol=0, atol=0)


@pytest.mark.cpu
def test_mxfp8_weight_quant_row_chunks_and_noncontiguous():
    import torch
    from qlean.modifiers import utils

    original = utils._MXFP8_CHUNK_ELEMS
    utils._MXFP8_CHUNK_ELEMS = 32
    try:
        weight = torch.randn(64, 5).t()
        assert not weight.is_contiguous()
        expected_codes, expected_scales = _reference_mxfp8(weight)
        codes, scales = utils.weight_quant_2D(weight, "MXFP8")
    finally:
        utils._MXFP8_CHUNK_ELEMS = original
    torch.testing.assert_close(codes.view(torch.uint8), expected_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)


@pytest.mark.cpu
@pytest.mark.parametrize("shape,message", [
    ((32,), "requires a 2D tensor"),
    ((2, 31), "requires K divisible by 32"),
])
def test_mxfp8_weight_quant_rejects_invalid_shape(shape, message):
    import torch
    from qlean.modifiers.utils import weight_quant_2D

    with pytest.raises(ValueError, match=message):
        weight_quant_2D(torch.ones(shape), "MXFP8")


@pytest.mark.gpu
def test_mxfp8_weight_quant_runs_on_cuda():
    import torch
    from qlean.modifiers.utils import weight_quant_2D
    from qlean.utils.upcast_from_mxfp import upcast_from_mxfp

    weight = torch.ones(4, 32, device="cuda")
    quantized, scales = weight_quant_2D(weight, "MXFP8")
    assert quantized.dtype == torch.float8_e4m3fn
    assert quantized.shape == weight.shape
    assert scales.dtype == torch.uint8 and scales.shape == (4, 1)
    reconstructed = upcast_from_mxfp(quantized, scales, torch.float32, axis=1)
    torch.testing.assert_close(reconstructed, weight, rtol=0, atol=0)


@pytest.mark.gpu
def test_mxfp8_small_fp16_roundtrip_on_cuda():
    import torch
    from qlean.modifiers.utils import weight_quant_2D
    from qlean.utils.upcast_from_mxfp import upcast_from_mxfp

    weight = torch.zeros(1, 32, device="cuda")
    weight[0, 0] = 2.0 ** -20
    quantized, scales = weight_quant_2D(weight, "MXFP8")
    assert quantized.view(torch.uint8)[0, 0].item() == 0x78  # E4M3 payload 256
    assert scales[0, 0].item() == 99  # E8M0 scale 2**-28

    reconstructed = upcast_from_mxfp(quantized, scales, torch.float16, axis=1)
    torch.testing.assert_close(reconstructed, weight.to(torch.float16), rtol=0, atol=0)


@pytest.mark.gpu
def test_mxfp8_minimum_e8m0_roundtrip_on_cuda():
    import torch
    from qlean.modifiers.utils import weight_quant_2D
    from qlean.utils.upcast_from_mxfp import upcast_from_mxfp

    weight = torch.zeros(2, 32, device="cuda")
    weight[0, 0] = 448.0 * 2.0 ** -127
    weight[1, 0] = 2.0 ** -136
    quantized, scales = weight_quant_2D(weight, "MXFP8")
    assert scales.cpu().tolist() == [[0], [0]]

    reconstructed = upcast_from_mxfp(quantized, scales, torch.float32, axis=1)
    torch.testing.assert_close(reconstructed, weight, rtol=0, atol=0)
