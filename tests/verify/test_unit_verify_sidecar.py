# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verification status, quantized carriers, and sidecar output."""

import csv
import json
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]

_HEADER = ["tensor_name", "out_name", "op_kind", "scheme", "quant_mode", "numel",
           "violations", "boundary", "max_over_ratio", "status", "detail"]


@pytest.fixture
def verify_case(tmp_path, tensor_factory, monkeypatch):
    import torch
    from qlean.modifiers_engine._runtime import verify
    from qlean.modifiers_engine._runtime.context import ShardContext

    for name in ("_cur_file", "_cur_handle", "_cur_writer"):
        monkeypatch.setattr(verify, name, None)
    monkeypatch.setattr(verify, "_logged", set())
    monkeypatch.setattr(verify, "_device_label", lambda: "device=cpu")
    weight = tensor_factory((2, 4), pattern="zeros")
    weight[:, 0] = 127
    produced = [("x.weight", weight.to(torch.int8)),
                ("x.weight_scale", tensor_factory((2, 1), pattern="zeros").fill_(1))]
    case = SimpleNamespace(v=verify, ctx=ShardContext("cpu", str(tmp_path), {}, {}),
                           directory=tmp_path, weight=weight, produced=produced)
    try:
        yield case
    finally:
        verify.close_writer()
        case.ctx.close()


def _emit(case, op=("quant", "x.weight", "W8A8"), *, shard="a.safetensors", search=None):
    case.v.verify_op(op, case.weight, case.produced, case.ctx, shard, "x.weight",
                     out_dir=str(case.directory), search=search)


def _rows(case, shard="a.safetensors"):
    with open(case.v.sidecar_path(str(case.directory), shard), newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == _HEADER
        return list(reader)


@pytest.mark.parametrize("case_name, status, violations, boundary, ratio", [
    ("valid", "ok", 0, 0, "0"),
    ("boundary", "ok", 0, 1, "1.00003"),
    ("damaged_scale", "violation", 2, 0, "254"),
    ("bad_shape", "error_RuntimeError", -1, -1, "-1"),
])
def test_status_and_statistics_have_independent_expectations(
    verify_case, tensor_factory, case_name, status, violations, boundary, ratio,
):
    import torch

    case = verify_case
    if case_name == "boundary":
        case.weight[0, 1] = 0.5 - 2 ** -16
        case.produced[0][1][0, 1] = 1
    elif case_name == "damaged_scale":
        case.produced[1][1].mul_(2)
    elif case_name == "bad_shape":
        case.produced[1] = ("x.weight_scale", tensor_factory((2, 2), pattern="zeros").fill_(1))
    original_weight = case.weight.clone()
    original_outputs = [(name, tensor.clone()) for name, tensor in case.produced]

    _emit(case)

    rows = _rows(case)
    assert len(rows) == 1
    row = rows[0]
    detail = row.pop("detail")
    assert bool(detail) == (case_name == "bad_shape")
    assert row == {
        "tensor_name": "x.weight", "out_name": "x.weight", "op_kind": "quant",
        "scheme": "W8A8", "quant_mode": "int8", "numel": "8",
        "violations": str(violations), "boundary": str(boundary),
        "max_over_ratio": ratio, "status": status,
    }
    assert case.ctx.stats == ({"verify_rows": 1, "verify_errors": 1}
                              if case_name == "bad_shape" else {"verify_rows": 1})
    torch.testing.assert_close(case.weight, original_weight, rtol=0, atol=0)
    for (name, tensor), (old_name, old_tensor) in zip(case.produced, original_outputs):
        assert name == old_name
        torch.testing.assert_close(tensor, old_tensor, rtol=0, atol=0)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")],
                         ids=["nan", "positive-inf", "negative-inf"])
def test_nonfinite_scale_records_violation_and_failed_summary(verify_case, caplog, invalid):
    case = verify_case
    case.produced[1][1][0, 0] = invalid

    _emit(case)

    row, = _rows(case)
    assert row == {
        "tensor_name": "x.weight", "out_name": "x.weight", "op_kind": "quant",
        "scheme": "W8A8", "quant_mode": "int8", "numel": "8",
        "violations": "4", "boundary": "0", "max_over_ratio": "0",
        "status": "violation", "detail": "nonfinite=4",
    }
    assert case.ctx.stats == {"verify_rows": 1}
    case.v.close_writer()
    case.v.write_verify_summary(str(case.directory), [("a.safetensors", "unused")],
                                case.ctx.stats)
    info = json.loads((case.directory / "verify_run_info.json").read_text())
    assert info == {
        "coverage": {"covered_shards": 1, "total_shards": 1, "missing": []},
        "data_rows": 1, "error_rows": 0, "violation_shards": 1, "error_shards": 0,
        "cross_check": {"stats_verify_rows": 1, "stats_verify_errors": 0,
                        "rows_match": True, "errors_match": True},
        "by_scheme_status": {"W8A8|violation": 1},
    }
    with (case.directory / "verify_summary.csv").open(newline="", encoding="utf-8") as handle:
        summary, = csv.DictReader(handle)
    assert summary == {
        "scheme": "W8A8", "tensors": "1", "ok": "0", "violation": "1", "skipped": "0",
        "error": "0", "total_violations": "4", "total_boundary": "0",
        "worst_max_over_ratio": "0", "worst_tensor": "x.weight", "worst_shard": "a.safetensors",
    }
    assert "Result: FAILED" in caplog.text
    assert "Result: PASSED" not in caplog.text


@pytest.mark.parametrize("damage", ["scale_nan", "scale_posinf", "scale_neginf", "weight_nan"])
@pytest.mark.parametrize("via", ["ctx", "search"])
def test_fp8_mse_nonfinite_output_is_checked_not_skipped(verify_case, damage, via):
    import torch

    case = verify_case
    search = None
    if via == "ctx":
        case.ctx.transform_cfg["scale_search"] = "mse"
    else:
        search = {"scale_search": "mse", "mse_divisor_min": 224.0,
                  "mse_divisor_max": 448.0, "mse_divisor_step": 8.0}
    case.weight = torch.ones((2, 32), dtype=torch.float32)
    raw = torch.zeros((2, 32), dtype=torch.uint8)
    raw[:, 0] = torch.tensor([0x7E, 0xFE], dtype=torch.uint8)
    raw = raw.view(torch.float8_e4m3fn)
    scale = torch.tensor([[3.0], [5.0]], dtype=torch.float32)
    if damage.startswith("scale"):
        scale[0, 0] = {
            "scale_nan": float("nan"),
            "scale_posinf": float("inf"),
            "scale_neginf": float("-inf"),
        }[damage]
    else:
        raw[0, 1] = torch.tensor([0x7F], dtype=torch.uint8).view(torch.float8_e4m3fn)[0]
    case.produced = [("x.weight", raw), ("x.weight_scale", scale)]

    _emit(case, ("quant", "x.weight", "FP8_DYNAMIC"), search=search)

    row, = _rows(case)
    assert row["scheme"] == "FP8_DYNAMIC"
    assert row["quant_mode"] == "fp8"
    assert row["status"] == "violation"
    assert "nonfinite=" in row["detail"]
    assert case.ctx.stats == {"verify_rows": 1}


@pytest.mark.parametrize("case_name", ["weight-columns", "scale-columns", "scale-rows"])
def test_fp8_mse_malformed_shapes_record_error(verify_case, case_name):
    import torch

    case = verify_case
    case.ctx.transform_cfg["scale_search"] = "mse"
    case.weight = torch.zeros((2, 32), dtype=torch.float32)
    raw = torch.zeros((2, 32), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scale = torch.ones((2, 1), dtype=torch.float32)
    if case_name == "weight-columns":
        raw = torch.zeros((2, 31), dtype=torch.uint8).view(torch.float8_e4m3fn)
    elif case_name == "scale-columns":
        scale = torch.ones((2, 2), dtype=torch.float32)
    else:
        scale = torch.ones((3, 1), dtype=torch.float32)
    case.produced = [("x.weight", raw), ("x.weight_scale", scale)]

    _emit(case, ("quant", "x.weight", "FP8_DYNAMIC"))

    row, = _rows(case)
    assert row["scheme"] == "FP8_DYNAMIC"
    assert row["quant_mode"] == "fp8"
    assert row["numel"] == "64"
    assert row["status"] == "error_ValueError"
    assert row["violations"] == "-1"
    assert "shape" in row["detail"]
    assert case.ctx.stats == {"verify_rows": 1, "verify_errors": 1}


@pytest.mark.parametrize("scheme", ["FP8_DYNAMIC", "MXFP4"])
@pytest.mark.parametrize("damaged", [False, True], ids=["valid", "damaged-scale"])
@pytest.mark.parametrize("scale_search", ["absmax", "mse"])
def test_extended_formats_verify_scale_status(verify_case, scheme, damaged, scale_search):
    import torch

    case = verify_case
    case.ctx.transform_cfg["scale_search"] = scale_search
    maximum = 448 if scheme == "FP8_DYNAMIC" else 6
    case.weight = torch.zeros((2, 32), dtype=torch.float32)
    case.weight[:, 0] = torch.tensor([maximum, -2 * maximum], dtype=torch.float32)
    if scheme == "FP8_DYNAMIC":
        raw = torch.zeros((2, 32), dtype=torch.uint8)
        raw[:, 0] = torch.tensor([0x7E, 0xFE], dtype=torch.uint8)
        raw = raw.view(torch.float8_e4m3fn)
        scale = torch.tensor([[1], [2]], dtype=torch.float32)
        if damaged:
            scale.mul_(2)
    else:
        raw = torch.zeros((2, 16), dtype=torch.uint8)
        raw[:, 0] = torch.tensor([0x07, 0x0F], dtype=torch.uint8)
        scale = torch.tensor([[127], [128]], dtype=torch.uint8)
        if damaged:
            scale.add_(1)
    case.produced = [("x.weight", raw), ("x.weight_scale", scale)]
    before = [tensor.clone() for tensor in (case.weight, raw, scale)]

    _emit(case, ("quant", "x.weight", scheme))

    row, = _rows(case)
    ratio = (28 if scheme == "FP8_DYNAMIC" else 6) if damaged else 0
    skipped = scheme == "FP8_DYNAMIC" and damaged and scale_search == "mse"
    assert row == {
        "tensor_name": "x.weight", "out_name": "x.weight", "op_kind": "quant",
        "scheme": scheme, "quant_mode": "fp8" if scheme == "FP8_DYNAMIC" else "mxfp4",
        "numel": "64",
        "violations": "-1" if skipped else "2" if damaged else "0",
        "boundary": "-1" if skipped else "0",
        "max_over_ratio": "-1" if skipped else str(ratio),
        "status": "skipped_fp8_nonabsmax" if skipped else "violation" if damaged else "ok",
        "detail": "",
    }
    assert case.ctx.stats == {"verify_rows": 1}
    for actual, expected in zip((case.weight, raw, scale), before):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)


_MSE_SEARCH = {"scale_search": "mse", "mse_divisor_min": 224.0,
               "mse_divisor_max": 448.0, "mse_divisor_step": 8.0}


@pytest.mark.parametrize("ctx_search, search, damaged, status", [
    ("mse", {"scale_search": "absmax"}, True, "violation"),
    ("mse", {"scale_search": "absmax"}, False, "ok"),
    ("absmax", _MSE_SEARCH, True, "skipped_fp8_nonabsmax"),
    ("absmax", _MSE_SEARCH, False, "ok"),
    (None, _MSE_SEARCH, True, "skipped_fp8_nonabsmax"),
])
def test_verify_op_search_overrides_ctx_transform_cfg(
    verify_case, ctx_search, search, damaged, status,
):
    import torch

    case = verify_case
    if ctx_search is not None:
        case.ctx.transform_cfg["scale_search"] = ctx_search
    case.weight = torch.zeros((2, 32), dtype=torch.float32)
    case.weight[:, 0] = torch.tensor([448, -896], dtype=torch.float32)
    raw = torch.zeros((2, 32), dtype=torch.uint8)
    raw[:, 0] = torch.tensor([0x7E, 0xFE], dtype=torch.uint8)
    raw = raw.view(torch.float8_e4m3fn)
    scale = torch.tensor([[1], [2]], dtype=torch.float32)
    if damaged:
        scale.mul_(2)
    case.produced = [("x.weight", raw), ("x.weight_scale", scale)]

    _emit(case, ("quant", "x.weight", "FP8_DYNAMIC"), search=search)

    row, = _rows(case)
    assert row["scheme"] == "FP8_DYNAMIC"
    assert row["status"] == status
    if status == "violation":
        assert row["violations"] == "2"
        assert row["max_over_ratio"] == "28"
    elif status == "ok":
        assert row["violations"] == "0"
        assert row["max_over_ratio"] == "0"
    assert case.ctx.stats == {"verify_rows": 1}


_SEARCH_VERIFY_CALLS = []
_LEGACY_VERIFY_CALLS = []


def _search_verify(op, weight, produced, ctx, file_name, name, *, out_dir, search=None):
    from qlean.modifiers_engine._runtime import verify

    _SEARCH_VERIFY_CALLS.append(search)
    verify.verify_op(op, weight, produced, ctx, file_name, name,
                     out_dir=out_dir, search=search)


def _legacy_verify(op, weight, produced, ctx, file_name, name):
    _LEGACY_VERIFY_CALLS.append((op, file_name, name))


_REGION_CFG = {"_regions": [
    {"name": "fp8", "match": "*.weight", "dst": "FP8_DYNAMIC", **{
        "scale_search": "mse", "mse_divisor_min": 224.0,
        "mse_divisor_max": 448.0, "mse_divisor_step": 8.0}},
    {"name": "fallback", "match": "*"},
]}


def test_make_hooks_passes_region_search_to_verify_with_search_param(verify_case, tensor_factory):
    from functools import partial
    from qlean.modifiers_engine._runtime.plan import make_hooks
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn

    case = verify_case
    _SEARCH_VERIFY_CALLS.clear()
    case.ctx.transform_cfg = dict(_REGION_CFG)
    weight = tensor_factory((2, 8), seed=4)
    process, _ = make_hooks(
        spec_plan_fn, verify=partial(_search_verify, out_dir=str(case.directory)))

    process(case.ctx, "a.safetensors", "x.weight", weight)

    assert _SEARCH_VERIFY_CALLS == [{
        "scale_search": "mse", "mse_divisor_min": 224.0,
        "mse_divisor_max": 448.0, "mse_divisor_step": 8.0,
    }]

    row, = _rows(case)
    assert row["scheme"] == "FP8_DYNAMIC"
    assert row["status"] in ("ok", "skipped_fp8_nonabsmax")


def test_make_hooks_accepts_legacy_verify_without_search_param(verify_case, tensor_factory):
    from qlean.modifiers_engine._runtime.plan import make_hooks
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn

    case = verify_case
    _LEGACY_VERIFY_CALLS.clear()
    case.ctx.transform_cfg = dict(_REGION_CFG)
    weight = tensor_factory((2, 8), seed=4)
    process, _ = make_hooks(spec_plan_fn, verify=_legacy_verify)

    process(case.ctx, "a.safetensors", "x.weight", weight)

    (op, file_name, name), = _LEGACY_VERIFY_CALLS
    assert op == ("quant", "x.weight", "FP8_DYNAMIC", None)
    assert (file_name, name) == ("a.safetensors", "x.weight")


def test_make_hooks_detects_search_on_partial_verify_op(verify_case):
    import torch
    from functools import partial
    from qlean.modifiers_engine._runtime.plan import make_hooks
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn

    case = verify_case
    case.ctx.transform_cfg = dict(_REGION_CFG)
    weight = torch.ones((2, 32), dtype=torch.float32)
    weight[0, 1] = 3.0
    process, _ = make_hooks(
        spec_plan_fn, verify=partial(case.v.verify_op, out_dir=str(case.directory)))

    outputs = dict(process(case.ctx, "a.safetensors", "x.weight", weight))

    assert set(outputs) == {"x.weight", "x.weight_scale"}
    row, = _rows(case)
    assert row["scheme"] == "FP8_DYNAMIC"
    assert row["status"] in ("ok", "skipped_fp8_nonabsmax")


@pytest.mark.parametrize("scheme, batched, status, numel", [
    ("FP8_BLOCK", False, "skipped_scheme", -1),
    ("W8A8", True, "skipped_3d", 16),
])
def test_unsupported_checks_are_skipped_not_passed(verify_case, scheme, batched, status, numel):
    case = verify_case
    if batched:
        case.weight = case.weight.unsqueeze(0).expand(2, -1, -1)
    case.produced = []
    _emit(case, ("quant", "x.weight", scheme))
    row, = _rows(case)
    assert row["status"] == status
    assert int(row["numel"]) == numel
    assert int(row["violations"]) == int(row["boundary"]) == -1
    assert case.ctx.stats == {"verify_rows": 1}


@pytest.mark.parametrize("damaged", [False, True], ids=["valid", "damaged-expert"])
def test_mxfp8_fused_experts_are_bound_checked(verify_case, damaged):
    import torch

    case = verify_case
    case.weight = torch.zeros(2, 2, 32, dtype=torch.float32)
    case.weight[:, :, 0] = 448
    raw = torch.zeros_like(case.weight).to(torch.float8_e4m3fn)
    raw[:, :, 0] = 448
    scale = torch.full((2, 2, 1), 127, dtype=torch.uint8)
    if damaged:
        raw[1, 0, 0] = 0
    case.produced = [("x.weight", raw), ("x.weight_scale", scale)]

    _emit(case, ("quant", "x.weight", "MXFP8"))

    row, = _rows(case)
    assert row == {
        "tensor_name": "x.weight", "out_name": "x.weight", "op_kind": "quant",
        "scheme": "MXFP8", "quant_mode": "mxfp8", "numel": "128",
        "violations": "1" if damaged else "0", "boundary": "0",
        "max_over_ratio": "28" if damaged else "0",
        "status": "violation" if damaged else "ok", "detail": "",
    }
    assert case.ctx.stats == {"verify_rows": 1}


@pytest.mark.parametrize(
    "malformed", ["extra-weight-expert", "extra-scale-expert", "broadcast-scale"],
)
def test_mxfp8_fused_experts_reject_mismatched_output_shapes(verify_case, malformed):
    import torch

    case = verify_case
    case.weight = torch.zeros(2, 2, 32, dtype=torch.float32)
    case.weight[:, :, 0] = 448
    raw = torch.zeros_like(case.weight).to(torch.float8_e4m3fn)
    raw[:, :, 0] = 448
    scale = torch.full((2, 2, 1), 127, dtype=torch.uint8)
    if malformed == "extra-weight-expert":
        raw = torch.cat((raw, raw[:1]), dim=0)
    elif malformed == "extra-scale-expert":
        scale = torch.cat((scale, scale[:1]), dim=0)
    else:
        scale = torch.full((1, 1, 1), 127, dtype=torch.uint8)
    case.produced = [("x.weight", raw), ("x.weight_scale", scale)]

    _emit(case, ("quant", "x.weight", "MXFP8"))

    row, = _rows(case)
    assert row["status"] == "error_ValueError"
    assert row["violations"] == row["boundary"] == "-1"
    assert "shape" in row["detail"]
    assert case.ctx.stats == {"verify_rows": 1, "verify_errors": 1}


def test_bf16_passthrough_copy_is_verified(verify_case):
    case = verify_case
    case.produced = [("x.weight", case.weight.clone())]

    _emit(case, ("passthrough", "x.weight", "bf16", ("x.weight",)))
    row, = _rows(case)
    assert row["scheme"] == "passthrough_bf16" and row["quant_mode"] == "passthrough_bf16"
    assert row["status"] == "ok"


@pytest.mark.parametrize("damaged", [False, True], ids=["valid", "damaged-companion"])
@pytest.mark.parametrize("scalar_global", [False, True], ids=["vector-global", "scalar-global"])
def test_nvfp4_passthrough_compares_every_companion(verify_case, damaged, scalar_global):
    import torch

    case = verify_case
    packed = torch.full((2, 16), 0x31, dtype=torch.uint8)
    local = torch.full((2, 2), 0.5, dtype=torch.float8_e4m3fn)
    # Exporters store the global scale either as [1] or as a 0-dim scalar.
    global_scale = torch.tensor(2.0 if scalar_global else [2.0], dtype=torch.float32)
    stored = {"x.weight_scale": local, "x.weight_global_scale": global_scale}
    case.ctx.weight_map.update({"x.weight_scale": "b", "x.weight_global_scale": "c"})
    case.ctx.get_tensor_cpu = stored.__getitem__
    case.weight = packed
    produced_local = local.clone()
    if damaged:
        produced_local[0, 0] = 1.0
    case.produced = [("x.weight", packed), ("x.weight_scale", produced_local),
                     ("x.weight_global_scale", global_scale.clone())]

    _emit(case, ("passthrough", "x.weight", "nvfp4",
                 ("x.weight", "x.weight_scale", "x.weight_global_scale")))

    row, = _rows(case)
    assert row["scheme"] == "passthrough_nvfp4"
    assert row["status"] == ("violation" if damaged else "ok")
    assert int(row["violations"]) == (1 if damaged else 0)
    assert int(row["numel"]) == packed.numel()


def test_nvfp4_quant_is_bound_checked(verify_case):
    import torch
    from qlean.utils.nvfp4_quant import nvfp4_weight_quant

    case = verify_case
    case.weight = torch.arange(2 * 32, dtype=torch.float32).reshape(2, 32) - 16
    packed, local, global_scale = nvfp4_weight_quant(case.weight)
    case.produced = [("x.weight_packed", packed), ("x.weight_scale", local),
                     ("x.weight_global_scale", global_scale),
                     ("x.input_global_scale", torch.ones(1, dtype=torch.float32))]

    _emit(case, ("quant", "x.weight", "NVFP4"))

    row, = _rows(case)
    assert row["scheme"] == "NVFP4" and row["quant_mode"] == "nvfp4"
    assert row["status"] == "ok"
    assert int(row["numel"]) == 64
    assert int(row["violations"]) == 0


@pytest.mark.parametrize("carrier", ["quant_pack_acext", "expert_quant"])
@pytest.mark.parametrize("saved_scale, status", [(1.0, "ok"), (2.0, "skipped_int4_nonabsmax")])
def test_int4_carriers_distinguish_absmax_from_other_scales(
    verify_case, tensor_factory, carrier, saved_scale, status,
):
    import torch

    case = verify_case
    case.weight = tensor_factory((64, 64), pattern="zeros").fill_(7)
    if carrier == "expert_quant":
        case.weight = case.weight.unsqueeze(0).repeat(2, 1, 1)
        case.weight[0].zero_()
        op = ("expert_quant", "x.weight", 1, "full", False, "acext_int4")
    else:
        op = ("quant_pack_acext", "x.weight")
    case.produced = [
        ("x.weight", tensor_factory((64, 32), pattern="zeros", dtype=torch.uint8).fill_(0x77)),
        ("x.weight_scale", tensor_factory((64, 1), pattern="zeros").fill_(saved_scale)),
    ]
    _emit(case, op)
    row, = _rows(case)
    assert row["op_kind"] == carrier
    assert row["scheme"] == "acext_int4"
    assert row["quant_mode"] == "int4"
    assert row["status"] == status
    assert int(row["numel"]) == 4096
    assert int(row["violations"]) == int(row["boundary"]) == (0 if status == "ok" else -1)
    assert float(row["max_over_ratio"]) == (0.0 if status == "ok" else -1.0)
    assert case.ctx.stats == {"verify_rows": 1}


def test_copy_only_creates_header_and_close_is_idempotent(verify_case):
    case = verify_case
    _emit(case, ("copy", "x.weight"))
    assert _rows(case) == []
    assert case.ctx.stats == {"verify_rows": 0}
    case.v.close_writer()
    case.v.close_writer()
    assert case.v._cur_handle is case.v._cur_writer is case.v._cur_file is None


def test_shard_switch_and_retry_overwrite_instead_of_append(verify_case):
    from qlean.modifiers_engine._runtime.context import ShardContext

    case = verify_case
    _emit(case)
    _emit(case)
    _emit(case, shard="b.safetensors")
    assert len(_rows(case)) == 2
    assert len(_rows(case, "b.safetensors")) == 1
    assert case.ctx.stats == {"verify_rows": 3}
    case.ctx.close()
    case.ctx = ShardContext("cpu", str(case.directory), {}, {})
    _emit(case)
    assert len(_rows(case)) == 1
    assert len(_rows(case, "b.safetensors")) == 1
    assert case.ctx.stats == {"verify_rows": 1}


@pytest.mark.parametrize("scale_value", [0.0, -1.0], ids=["zero", "negative"])
def test_fp8_mse_nonpositive_scale_records_violation(verify_case, scale_value):
    import torch

    case = verify_case
    case.ctx.transform_cfg["scale_search"] = "mse"
    case.weight = torch.zeros((2, 32), dtype=torch.float32)
    raw = torch.zeros((2, 32), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scale = torch.full((2, 1), scale_value, dtype=torch.float32)
    case.produced = [("x.weight", raw), ("x.weight_scale", scale)]

    _emit(case, ("quant", "x.weight", "FP8_DYNAMIC"))

    row, = _rows(case)
    assert row["scheme"] == "FP8_DYNAMIC"
    assert row["quant_mode"] == "fp8"
    assert row["status"] == "violation"
    assert row["violations"] == "2"
    assert row["detail"] == "nonpositive_scales=2"
    assert case.ctx.stats == {"verify_rows": 1}


@pytest.mark.parametrize("damage_row", [None, 0, 2], ids=["valid", "damage-first", "damage-late"])
def test_fp8_mse_scale_state_checks_all_chunks(verify_case, monkeypatch, damage_row):
    import torch

    case = verify_case
    monkeypatch.setattr(case.v, "VERIFY_CHUNK_ELEMS", 32)
    case.ctx.transform_cfg["scale_search"] = "mse"
    weight = torch.zeros((4, 32), dtype=torch.float32)
    weight[:, 0] = torch.tensor([448.0, -896.0, 224.0, -112.0], dtype=torch.float32)
    raw = torch.zeros((4, 32), dtype=torch.uint8)
    raw[:, 0] = torch.tensor([0x7E, 0xFE, 0x7E, 0xFE], dtype=torch.uint8)
    raw = raw.view(torch.float8_e4m3fn)
    scale = (weight.abs().max(dim=1, keepdim=True)[0] / 448.0).float()
    if damage_row is not None:
        scale[damage_row] *= 2
    case.weight = weight
    case.produced = [("x.weight", raw), ("x.weight_scale", scale)]

    _emit(case, ("quant", "x.weight", "FP8_DYNAMIC"))

    row, = _rows(case)
    assert row["scheme"] == "FP8_DYNAMIC"
    assert row["numel"] == "128"
    assert row["status"] == ("skipped_fp8_nonabsmax" if damage_row is not None else "ok")
    assert case.ctx.stats == {"verify_rows": 1}


def test_streamed_lazy_weight_records_skip_row(verify_case):
    from qlean.modifiers_engine._runtime.context import LazyWeight

    case = verify_case
    weight = LazyWeight("x.weight", [4, 64], "F8_E4M3", 2)

    case.v.verify_op(
        ("quant", "x.weight", "FP8_DYNAMIC"), weight, [], case.ctx,
        "a.safetensors", "x.weight", out_dir=str(case.directory),
    )

    row, = _rows(case)
    assert row == {
        "tensor_name": "x.weight", "out_name": "x.weight", "op_kind": "quant",
        "scheme": "FP8_DYNAMIC", "quant_mode": "fp8", "numel": "256",
        "violations": "-1", "boundary": "-1", "max_over_ratio": "-1",
        "status": "skipped_streamed", "detail": "",
    }
    assert case.ctx.stats == {"verify_rows": 1}
    case.v.close_writer()
    case.v.write_verify_summary(
        str(case.directory), [("a.safetensors", "unused")], case.ctx.stats,
    )
    info = json.loads((case.directory / "verify_run_info.json").read_text())
    assert info["by_scheme_status"] == {"FP8_DYNAMIC|skipped_streamed": 1}
    assert info["cross_check"] == {
        "stats_verify_rows": 1, "stats_verify_errors": 0,
        "rows_match": True, "errors_match": True,
    }
    with (case.directory / "verify_summary.csv").open(newline="", encoding="utf-8") as handle:
        summary, = csv.DictReader(handle)
    assert summary["skipped"] == "1" and summary["violation"] == "0"


def test_streamed_chunk_path_calls_verify_and_records_skip(verify_case, monkeypatch):
    import torch
    from functools import partial
    from qlean.modifiers_engine._runtime import plan as plan_module
    from qlean.modifiers_engine._runtime.context import LazyWeight
    from qlean.modifiers_engine._runtime.plan import make_hooks
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn

    case = verify_case
    _SEARCH_VERIFY_CALLS.clear()
    case.ctx.transform_cfg = dict(_REGION_CFG)
    produced = [
        ("x.weight", torch.zeros((4, 64), dtype=torch.float8_e4m3fn)),
        ("x.weight_scale", torch.ones((4, 1), dtype=torch.float32)),
    ]
    monkeypatch.setattr(
        plan_module, "_stream_row_wise_quant", lambda ctx, name, weight, plan: produced,
    )
    process, _ = make_hooks(
        spec_plan_fn, verify=partial(_search_verify, out_dir=str(case.directory)),
    )
    weight = LazyWeight("x.weight", [4, 64], "F8_E4M3", 2)

    result = process(case.ctx, "a.safetensors", "x.weight", weight)

    assert result == produced
    assert _SEARCH_VERIFY_CALLS == [{
        "scale_search": "mse", "mse_divisor_min": 224.0,
        "mse_divisor_max": 448.0, "mse_divisor_step": 8.0,
    }]
    row, = _rows(case)
    assert row["scheme"] == "FP8_DYNAMIC"
    assert row["quant_mode"] == "fp8"
    assert row["numel"] == "256"
    assert row["status"] == "skipped_streamed"
    assert case.ctx.stats == {"verify_rows": 1}
