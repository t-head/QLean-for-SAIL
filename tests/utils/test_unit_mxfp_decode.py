# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MXFP encoding semantics for the CPU verification decoder, not Triton kernels."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]

_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


@pytest.mark.parametrize("experts", [None, 2])
@pytest.mark.parametrize("scale_kind", ["e8m0", "float32"])
def test_fp4_nibbles_group_boundary_and_tail(tensor_factory, experts, scale_kind):
    import torch
    from qlean.utils.bound_check import dequantize_mxfp4, dequantize_mxfp4_scale32

    indices = tensor_factory((2, 17), experts=experts, pattern="arange").to(torch.int64) % 16
    packed = (indices + (15 - indices) * 16).to(torch.uint8)
    exponent = (tensor_factory((*packed.shape[:-1], 2), pattern="arange") + 126).to(torch.uint8)
    expected_rows = []
    for row, scales in zip(packed.reshape(-1, 17).tolist(), exponent.reshape(-1, 2).tolist()):
        decoded = []
        for column in range(34):
            code = row[column // 2] // (16 ** (column % 2)) % 16
            decoded.append(_FP4_VALUES[code] * 2.0 ** (scales[column // 32] - 127))
        expected_rows.append(decoded)
    expected = torch.tensor(expected_rows, dtype=torch.float32).reshape(*packed.shape[:-1], 34)
    if scale_kind == "e8m0":
        actual = dequantize_mxfp4(packed, exponent)
    else:
        scales = torch.tensor([2.0 ** (value - 127) for value in exponent.flatten().tolist()],
                              dtype=torch.float32).reshape(exponent.shape)
        actual = dequantize_mxfp4_scale32(packed, scales)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.device.type == "cpu"


def test_e8m0_powers_are_decoded_exactly(tensor_factory):
    import torch
    from qlean.utils.bound_check import _e8m0_to_float32

    exponents = (tensor_factory((1, 5), pattern="arange") + 125).to(torch.uint8)
    expected = torch.tensor([[0.25, 0.5, 1.0, 2.0, 4.0]], dtype=torch.float32)
    torch.testing.assert_close(_e8m0_to_float32(exponents), expected, rtol=0, atol=0)


def test_e8m0_decodes_minimum_and_nan_sentinel():
    import torch
    from qlean.utils.bound_check import _e8m0_to_float32

    decoded = _e8m0_to_float32(torch.tensor([0x00, 0x01, 0xFF], dtype=torch.uint8))
    assert decoded[0].item() == 2.0 ** -127
    assert decoded[1].item() == 2.0 ** -126
    assert torch.isnan(decoded[2])


def test_offline_fp4_decode_preserves_minimum_e8m0():
    import torch
    from qlean.utils.checkpoints_compare import dequantize_mxfp4

    packed = torch.tensor([[0x07] + [0] * 15], dtype=torch.uint8)
    scale = torch.zeros((1, 1), dtype=torch.uint8)
    expected = torch.zeros((1, 32), dtype=torch.float32)
    expected[0, 0] = 6.0 * 2.0 ** -127
    torch.testing.assert_close(dequantize_mxfp4(packed, scale), expected, rtol=0, atol=0)


def test_mxfp8_decode_rejects_non_fp8_payload():
    import torch
    from qlean.utils.bound_check import dequantize_mxfp8

    weight = torch.full((1, 32), 126, dtype=torch.uint8)
    scale = torch.full((1, 1), 127, dtype=torch.uint8)
    with pytest.raises(TypeError, match="weight dtype=torch.float8_e4m3fn"):
        dequantize_mxfp8(weight, scale)


@pytest.mark.parametrize("scale_shape", [(1, 1), (2, 2), (3, 1)])
def test_mxfp8_decode_rejects_broadcast_or_mismatched_scale_shapes(scale_shape):
    import torch
    from qlean.utils.bound_check import dequantize_mxfp8

    weight = torch.zeros((2, 32), dtype=torch.float8_e4m3fn)
    scale = torch.full(scale_shape, 127, dtype=torch.uint8)
    with pytest.raises(ValueError, match="scale shape.*expected.*2, 1"):
        dequantize_mxfp8(weight, scale)


@pytest.mark.parametrize("scale_kind, bad_part", [
    ("e8m0", "weight"), ("e8m0", "scale"),
    ("float32", "weight"), ("float32", "scale"),
])
def test_decode_rejects_wrong_storage_dtype(tensor_factory, scale_kind, bad_part):
    import torch
    from qlean.utils.bound_check import dequantize_mxfp4, dequantize_mxfp4_scale32

    weight = tensor_factory((1, 2), pattern="zeros", dtype=torch.uint8)
    scale_dtype = torch.uint8 if scale_kind == "e8m0" else torch.float32
    scale = tensor_factory((1, 1), pattern="zeros", dtype=scale_dtype)
    if bad_part == "weight":
        weight = weight.to(torch.int8)
    else:
        scale = scale.to(torch.int32)
    decode = dequantize_mxfp4 if scale_kind == "e8m0" else dequantize_mxfp4_scale32
    with pytest.raises(TypeError, match="expects"):
        decode(weight, scale)


def test_e8m0_rejects_numeric_instead_of_byte_storage(tensor_factory):
    from qlean.utils.bound_check import _e8m0_to_float32

    with pytest.raises(TypeError, match="uint8"):
        _e8m0_to_float32(tensor_factory((1, 2)))
