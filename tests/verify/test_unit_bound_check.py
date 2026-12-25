# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Quantization bounds with handwritten errors and expected statistics."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


@pytest.mark.parametrize("mode, peak, half_gap", [
    ("int8", 127, 0.5), ("int4", 7, 0.5), ("fp8", 448, 16.0),
])
@pytest.mark.parametrize("skip_tail", [False, True])
def test_inside_boundary_and_violation_counts(tensor_factory, mode, peak, half_gap, skip_tail):
    import torch
    from qlean.utils.bound_check import compute_bound_check

    reference = tensor_factory((1, 5), pattern="zeros")
    reference[0, 0] = peak
    reconstructed = reference.clone()
    reconstructed[0, 2] = half_gap
    reconstructed[0, 3] = half_gap * (1 + 2 ** -15)
    reconstructed[0, 4] = half_gap * 2

    result, bound = compute_bound_check(reference, reconstructed, half_gap, quant_mode=mode,
                                        return_bound=True, skip_tail_stats=skip_tail)

    assert result == {
        "violations": 1, "nonfinite": 0, "boundary": 1, "max_over_ratio": 2.0,
        "max_over_count": -1 if skip_tail else 1,
        "max_over_pct": -1.0 if skip_tail else 20.0,
        "ratio_p99": -1.0 if skip_tail else 2.0,
    }
    torch.testing.assert_close(bound, torch.full((1, 5), half_gap, dtype=torch.float32),
                               rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["int8", "int4"])
def test_zero_row_has_positive_floor_and_zero_violations(tensor_factory, mode):
    import torch
    from qlean.utils.bound_check import compute_bound_check

    weight = tensor_factory((1, 3), pattern="zeros")
    result, bound = compute_bound_check(weight, weight.clone(), 0.5, quant_mode=mode,
                                        return_bound=True, skip_tail_stats=True)
    assert result["violations"] == result["boundary"] == 0
    assert result["max_over_ratio"] == 0.0
    torch.testing.assert_close(bound, torch.full((1, 3), 2 ** -24, dtype=torch.float32),
                               rtol=0, atol=0)


def test_mxfp_bound_broadcasts_and_crops_tail(tensor_factory):
    import torch
    from qlean.utils.bound_check import compute_bound_check

    weight = tensor_factory((1, 34), pattern="zeros")
    weight[0, 0], weight[0, 32] = 6, 12
    result, bound = compute_bound_check(weight, weight.clone(), 1.0, quant_mode="mxfp4",
                                        return_bound=True, skip_tail_stats=True)
    expected = torch.tensor([[1.0] * 32 + [2.0] * 2], dtype=torch.float32)
    torch.testing.assert_close(bound, expected, rtol=0, atol=0)
    assert result["violations"] == result["boundary"] == 0
    assert result["max_over_ratio"] == 0.0


@pytest.mark.parametrize("chunk_elems", [1, 4, 8, 20])
def test_chunked_counts_match_handwritten_result(tensor_factory, monkeypatch, chunk_elems):
    import torch
    from qlean.modifiers_engine._runtime import verify
    from qlean.utils.bound_check import dequantize_int8_per_channel

    reference = tensor_factory((5, 4), pattern="zeros")
    reference[:, 0] = 127
    codes = reference.to(torch.int8)
    codes[1, 1], codes[4, 2] = 1, -2
    scale = tensor_factory((5, 1), pattern="zeros").fill_(1)
    monkeypatch.setattr(verify, "VERIFY_CHUNK_ELEMS", chunk_elems)

    result = verify._bound_check_chunked(reference, codes, scale, "int8",
                                         dequantize_int8_per_channel)

    assert result == {"violations": 2, "nonfinite": 0, "boundary": 0, "max_over_ratio": 4.0}


def test_chunked_verify_rejects_padded_reconstruction():
    import torch
    from qlean.modifiers_engine._runtime import verify

    reference = torch.zeros(1, 34)
    scales = torch.zeros(1, 2, dtype=torch.uint8)

    def dequant_with_padding(weight, scale):
        return torch.zeros(weight.shape[0], 64)

    with pytest.raises(ValueError, match="dequantized shape.*64.*reference shape.*34"):
        verify._bound_check_chunked(reference, reference, scales, "mxfp8", dequant_with_padding)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")],
                         ids=["nan", "positive-inf", "negative-inf"])
@pytest.mark.parametrize("in_reference", [False, True], ids=["reconstruction", "reference"])
@pytest.mark.parametrize("skip_tail", [False, True])
def test_nonfinite_values_are_violations_not_success(
    tensor_factory, invalid, in_reference, skip_tail,
):
    from qlean.utils.bound_check import compute_bound_check

    reference = tensor_factory((1, 4), pattern="zeros")
    reference[0, 0] = 127
    reconstructed = reference.clone()
    reconstructed[0, 2] = 1
    (reference if in_reference else reconstructed)[0, 1] = invalid

    result = compute_bound_check(reference, reconstructed, 0.5, quant_mode="int8",
                                 skip_tail_stats=skip_tail)

    assert result == {
        "violations": 4 if in_reference else 2,
        "nonfinite": 4 if in_reference else 1,
        "boundary": 0,
        "max_over_ratio": -1.0 if in_reference else 2.0,
        "max_over_count": -1 if skip_tail else (0 if in_reference else 1),
        "max_over_pct": -1.0 if skip_tail else (0.0 if in_reference else 25.0),
        "ratio_p99": -1.0 if skip_tail or in_reference else 2.0,
    }


@pytest.mark.parametrize("overflow", ["error", "ratio"])
def test_finite_inputs_distinguish_error_overflow_from_ratio_overflow(overflow):
    import torch
    from qlean.utils.bound_check import compute_bound_check

    if overflow == "error":
        reference = torch.tensor([[torch.finfo(torch.float32).max]], dtype=torch.float32)
        reconstructed = -reference
    else:
        reference = torch.zeros((1, 1), dtype=torch.float32)
        reconstructed = torch.tensor([[1e32]], dtype=torch.float32)
    assert torch.isfinite(reference).all() and torch.isfinite(reconstructed).all()

    result = compute_bound_check(reference, reconstructed, 0.5, quant_mode="int8",
                                 skip_tail_stats=True)

    assert result == {
        "violations": 1, "nonfinite": 1 if overflow == "error" else 0,
        "boundary": 0, "max_over_ratio": -1.0 if overflow == "error" else float("inf"),
        "max_over_count": -1, "max_over_pct": -1.0, "ratio_p99": -1.0,
    }


@pytest.mark.parametrize("invalid_first", [False, True])
def test_chunked_nonfinite_counts_preserve_finite_worst_ratio(monkeypatch, invalid_first):
    import torch
    from qlean.modifiers_engine._runtime import verify
    from qlean.utils.bound_check import dequantize_int8_per_channel

    reference = torch.tensor([[127, 0], [127, 0]], dtype=torch.float32)
    codes = torch.tensor([[127, 0], [127, 1]], dtype=torch.int8)
    scales = torch.tensor([[float("nan")], [1]], dtype=torch.float32)
    if not invalid_first:
        reference, codes, scales = (tensor.flip(0) for tensor in (reference, codes, scales))
    monkeypatch.setattr(verify, "VERIFY_CHUNK_ELEMS", 2)

    result = verify._bound_check_chunked(reference, codes, scales, "int8",
                                         dequantize_int8_per_channel)

    assert result == {"violations": 3, "nonfinite": 2, "boundary": 0, "max_over_ratio": 2.0}


def test_mxfp8_bound_uses_e4m3_range(tensor_factory):
    import torch
    from qlean.utils.bound_check import compute_bound_check

    weight = tensor_factory((1, 34), pattern="zeros")
    weight[0, 0], weight[0, 32] = 48, 96
    result, bound = compute_bound_check(weight, weight.clone(), 16.0, quant_mode="mxfp8",
                                        return_bound=True, skip_tail_stats=True)
    # E8M0 scale = 2^ceil(log2(group_max/448)): 48 -> 0.125, 96 -> 0.25.
    expected = torch.tensor([[2.0] * 32 + [4.0] * 2], dtype=torch.float32)
    torch.testing.assert_close(bound, expected, rtol=0, atol=0)
    assert result["violations"] == result["boundary"] == 0
    assert result["max_over_ratio"] == 0.0


@pytest.mark.parametrize("peak, expected_scale", [
    (0.0, 2.0 ** -127),
    (448.0 * 2.0 ** -127, 2.0 ** -127),
    (448.0 * 2.0 ** -60, 2.0 ** -60),
    (448.0 * 2.0 ** -55, 2.0 ** -55),
], ids=["zero", "minimum-e8m0", "below-ratio-floor", "tiny-nonzero"])
def test_mxfp8_bound_matches_encoder_for_tiny_groups(peak, expected_scale):
    import torch
    from qlean.utils.bound_check import compute_bound_check

    weight = torch.zeros(1, 32)
    weight[0, 0] = peak
    result, bound = compute_bound_check(
        weight, torch.zeros_like(weight), 16.0, quant_mode="mxfp8",
        return_bound=True, skip_tail_stats=True,
    )

    torch.testing.assert_close(
        bound, torch.full_like(weight, 16.0 * expected_scale), rtol=0, atol=0)
    assert result["violations"] == int(peak != 0.0)
    assert result["max_over_ratio"] == (28.0 if peak else 0.0)


def test_mxfp8_byte_zero_scale_checks_payload_against_e8m0_floor():
    import torch
    from qlean.utils.bound_check import compute_bound_check, dequantize_mxfp8

    reference = torch.zeros(1, 32)
    raw = torch.zeros((1, 32), dtype=torch.uint8)
    raw[0, 0] = 0x7E  # 448 in E4M3FN
    codes = raw.view(torch.float8_e4m3fn)
    scales = torch.zeros((1, 1), dtype=torch.uint8)
    reconstructed = dequantize_mxfp8(codes, scales)
    assert reconstructed[0, 0].item() == 448.0 * 2.0 ** -127

    result = compute_bound_check(
        reference, reconstructed, 16.0, quant_mode="mxfp8", skip_tail_stats=True,
    )
    assert result["violations"] == 1
    assert result["max_over_ratio"] == 28.0


@pytest.mark.parametrize("damage", [None, "payload", "scale"])
def test_mxfp8_dequant_saturates_finite_products_but_rejects_invalid_codes(damage):
    import torch
    from qlean.utils.bound_check import compute_bound_check, dequantize_mxfp8

    reference = torch.full((1, 32), torch.finfo(torch.float32).max)
    raw = torch.full((1, 32), 0x78, dtype=torch.uint8)  # 256 in E4M3FN
    scales = torch.full((1, 1), 247, dtype=torch.uint8)  # 2**120
    if damage == "payload":
        raw[0, 0] = 0x7F  # E4M3FN NaN
    elif damage == "scale":
        scales.fill_(0xFF)  # E8M0 NaN
    reconstructed = dequantize_mxfp8(raw.view(torch.float8_e4m3fn), scales)

    if damage is None:
        torch.testing.assert_close(reconstructed, reference, rtol=0, atol=0)
    result = compute_bound_check(
        reference, reconstructed, 16.0, quant_mode="mxfp8", skip_tail_stats=True,
    )
    expected_nonfinite = {None: 0, "payload": 1, "scale": 32}[damage]
    assert result["violations"] == result["nonfinite"] == expected_nonfinite
    assert result["max_over_ratio"] == (-1.0 if damage == "scale" else 0.0)


def test_score_bound_handles_zero_bounds_without_a_denominator_floor():
    import torch
    from qlean.utils.bound_check import _score_bound

    exact = _score_bound(torch.zeros(1), torch.zeros(1), skip_tail_stats=True)
    assert exact["violations"] == 0 and exact["max_over_ratio"] == 0.0
    violation = _score_bound(torch.ones(1), torch.zeros(1), skip_tail_stats=True)
    assert violation["violations"] == 1
    assert violation["max_over_ratio"] == float("inf")


def test_nvfp4_bound_allows_clipping_and_catches_wrong_codes():
    import torch
    from qlean.utils.bound_check import compute_nvfp4_bound_check
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant

    # One group with local 1.0 / global 1.0: eff = 1.0, so the grid is E2M1.
    ref = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.5, -1.0, -2.0, -3.0, -4.0, -6.0, 8.0, 0.0]])
    packed = torch.tensor([[0x00, 0x32, 0x54, 0x76, 0xA9, 0xDC, 0xFE, 0x07]],
                          dtype=torch.uint8)
    local = torch.full((1, 1), 1.0, dtype=torch.float8_e4m3fn)
    global_scale = torch.tensor([1.0], dtype=torch.float32)

    recon = nvfp4_weight_dequant(packed, local, global_scale)
    assert recon[0, 14].item() == 6.0   # 8.0 clips to the 6*eff peak
    result = compute_nvfp4_bound_check(ref, recon, local, global_scale)
    assert result["violations"] == 0
    # error 2.0 against bound 1 + (8 - 6) = 3.0.
    assert result["max_over_ratio"] == pytest.approx(2.0 / 3.0)

    # Same reference, but the last group's code is 4 instead of 6: error 4 > bound 3.
    wrong = packed.clone()
    wrong[0, 7] = 0x04
    result = compute_nvfp4_bound_check(ref, nvfp4_weight_dequant(wrong, local, global_scale),
                                       local, global_scale)
    assert result["violations"] == 1


def test_nvfp4_zero_group_bound_is_the_0125_step():
    import torch
    from qlean.utils.bound_check import compute_nvfp4_bound_check

    ref = torch.zeros((1, 16), dtype=torch.float32)
    recon = torch.zeros((1, 16), dtype=torch.float32)
    local = torch.full((1, 1), 0.125, dtype=torch.float8_e4m3fn)
    result, bound = compute_nvfp4_bound_check(
        ref, recon, local, torch.tensor([1.0]), return_bound=True)
    torch.testing.assert_close(bound, torch.full((1, 16), 0.125), rtol=0, atol=0)
    assert result["violations"] == 0
    assert result["max_over_ratio"] == 0.0


@pytest.mark.parametrize("global_scale", [0.0, -1.0, float("nan")],
                         ids=["zero", "negative", "nan"])
def test_nvfp4_bound_rejects_invalid_global_scale(global_scale):
    import torch
    from qlean.utils.bound_check import compute_nvfp4_bound_check

    ref = torch.zeros((1, 16), dtype=torch.float32)
    local = torch.full((1, 1), 1.0, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="global scale"):
        compute_nvfp4_bound_check(ref, ref, local, torch.tensor([global_scale]))


def test_nvfp4_bound_rejects_zero_local_scale_on_nonempty_group():
    import torch
    from qlean.utils.bound_check import compute_nvfp4_bound_check
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant

    # A zero scale reconstructs zeros, so error == bound == |ref| and the ratio
    # check passes at 1.0; the zero scale must be rejected directly.
    ref = torch.tensor([[1.0, -2.0, 3.0] + [0.5] * 13])
    packed = torch.zeros((1, 8), dtype=torch.uint8)
    local = torch.zeros((1, 1), dtype=torch.float8_e4m3fn)
    global_scale = torch.tensor([1.0])
    result = compute_nvfp4_bound_check(
        ref, nvfp4_weight_dequant(packed, local, global_scale), local, global_scale)
    assert result["violations"] == 1


def test_nvfp4_bound_rejects_negative_local_scale():
    import torch
    from qlean.utils.bound_check import compute_nvfp4_bound_check
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant

    # A negative step widens the bound instead of shrinking it, so the ratio
    # check alone would pass; the scale itself must be rejected.
    ref = torch.ones((1, 16), dtype=torch.float32)
    packed = torch.full((1, 8), 0x33, dtype=torch.uint8)
    local = torch.full((1, 1), -1.0, dtype=torch.float8_e4m3fn)
    global_scale = torch.tensor([1.0])
    result = compute_nvfp4_bound_check(
        ref, nvfp4_weight_dequant(packed, local, global_scale), local, global_scale)
    assert result["violations"] >= 1


@pytest.mark.parametrize("byte, valid", [
    (0x80, False),  # -0.0 on a non-empty group
    (0xB8, False),  # -1.0
    (0x38, True),   # +1.0
])
def test_nvfp4_bound_decodes_uint8_local_scale_bytes(byte, valid):
    import torch
    from qlean.utils.bound_check import compute_nvfp4_bound_check
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant

    # uint8 carriers hold E4M3 bit patterns: reading them as integers would
    # accept 0x80 (-0.0) and 0xB8 (-1.0) as valid scales.
    ref = torch.ones((1, 16), dtype=torch.float32)
    packed = torch.full((1, 8), 0x33, dtype=torch.uint8)
    local = torch.tensor([[byte]], dtype=torch.uint8)
    global_scale = torch.tensor([1.0])
    result = compute_nvfp4_bound_check(
        ref, nvfp4_weight_dequant(packed, local, global_scale), local, global_scale)
    assert (result["violations"] == 0) is valid


def test_nvfp4_bound_accepts_encoder_scales_on_random_weight():
    import torch
    from qlean.utils.bound_check import compute_nvfp4_bound_check
    from qlean.utils.nvfp4_quant import nvfp4_weight_dequant, nvfp4_weight_quant

    # Groups far below the tensor amax round to the 0.125 floor; all must pass.
    torch.manual_seed(0)
    ref = torch.randn(64, 256) * 1e-3
    ref[0, :16] = 1e2
    packed, local, global_scale = nvfp4_weight_quant(ref)
    result = compute_nvfp4_bound_check(
        ref, nvfp4_weight_dequant(packed, local, global_scale), local, global_scale)
    assert result["violations"] == 0
    assert result["max_over_ratio"] <= 1.0


def test_unknown_bound_mode_fails(tensor_factory):
    from qlean.utils.bound_check import compute_bound_check

    weight = tensor_factory((1, 2))
    with pytest.raises(ValueError, match="Unknown quant_mode"):
        compute_bound_check(weight, weight, 0.5, quant_mode="unknown")
