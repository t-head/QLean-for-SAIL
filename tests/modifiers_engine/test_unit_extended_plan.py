# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Groupwise INT4, quantized passthrough, and output contracts for all Plan ops."""

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def _pack_offset_words(rows):
    import torch

    words = []
    for row in rows:
        output = []
        for start in range(0, len(row), 8):
            word = sum((int(code) + 8) << (4 * i) for i, code in enumerate(row[start:start + 8]))
            output.append(word if word < 2 ** 31 else word - 2 ** 32)
        words.append(output)
    return torch.tensor(words, dtype=torch.int32)


@pytest.mark.parametrize("group_size", [32, -1])
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_groupwise_codes_scale_and_fixed_triplet(group_size, dtype_name):
    import torch
    from qlean.modifiers_engine._runtime.plan import execute_op, op_output_names

    row = [-7, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 7] * 4
    weight = torch.tensor([row + [v * 2 for v in row], [0] * 64], dtype=getattr(torch, dtype_name))
    first = [-7, -2, -2, 0, 0, 2, 2, 7] if group_size == 32 else [-4, -1, -1, 0, 0, 1, 1, 4]
    codes = [first * 4 + [-7, -2, -2, 0, 0, 2, 2, 7] * 4, [0] * 64]
    scales = [[1, 2], [2 ** -23, 2 ** -23]] if group_size == 32 else [[2], [2 ** -23]]
    op = ("quant_int4_groupwise", "x.weight", group_size)
    before = weight.clone()
    produced = execute_op(op, weight, {})
    assert [key for key, _ in produced] == op_output_names(op) == [
        "x.weight_packed", "x.weight_scale", "x.weight_shape"]
    packed, scale, shape = [v for _, v in produced]
    torch.testing.assert_close(packed, _pack_offset_words(codes), rtol=0, atol=0)
    torch.testing.assert_close(scale, torch.tensor(scales, dtype=torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(shape, torch.tensor([2, 64], dtype=torch.int64), rtol=0, atol=0)
    assert shape.device.type == "cpu"
    torch.testing.assert_close(weight, before, rtol=0, atol=0)


def test_groupwise_quantizes_before_bf16_scale_cast():
    import torch
    from qlean.modifiers_engine._runtime.plan import _int4_groupwise_weight_quant

    row = [1, 0.2141, -0.2141, 0, 0, 0, 0, 0] * 4
    raw = torch.tensor([row], dtype=torch.float32)
    packed, scale, _ = _int4_groupwise_weight_quant(raw, 32)
    expected = _pack_offset_words([[7, 1, -1, 0, 0, 0, 0, 0] * 4])
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)
    torch.testing.assert_close(scale, torch.tensor([[1 / 7]], dtype=torch.bfloat16), rtol=0, atol=0)
    assert round(0.2141 / float(scale[0, 0])) == 2


@pytest.mark.parametrize("target", ["fp32", "bf16"])
def test_groupwise_provider_decodes_independent_words(target):
    import torch
    from qlean.modifiers_engine._runtime.dequant_providers import int4_groupwise

    raw = torch.tensor([[0x76543210] * 4 + [0xFEDCBA98 - 2 ** 32] * 4], dtype=torch.int32)
    scales = torch.tensor([[0.5, 2]], dtype=torch.bfloat16)
    ctx = SimpleNamespace(weight_map={"x.weight_scale": "other.safetensors"},
                          transform_cfg={"dequant_dtype": target, "int4_group_size": 32},
                          get_tensor=lambda key: scales)
    dtype = torch.float32 if target == "fp32" else torch.bfloat16
    expected = torch.tensor([[v * 0.5 for v in range(-8, 0)] * 4
                              + [v * 2 for v in range(8)] * 4], dtype=dtype)
    torch.testing.assert_close(int4_groupwise(ctx, "x.weight_packed", raw), expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape, dtype_name, group_size", [
    ((2, 32), "float32", 0), ((2, 32), "float32", True),
    ((2, 32), "float32", 2.5), ((2, 32), "float32", -2),
    ((2, 33), "float32", 32), ((2, 7), "float32", -1),
    ((0, 32), "float32", 32), ((2, 0), "float32", 32),
    ((1, 2, 32), "float32", 32), ((2, 32), "int8", 32),
    ((2, 32), "float64", 32),
])
def test_groupwise_rejects_invalid_input(shape, dtype_name, group_size):
    import torch
    from qlean.modifiers_engine._runtime.plan import _int4_groupwise_weight_quant

    with pytest.raises(ValueError, match="INT4 groupwise"):
        _int4_groupwise_weight_quant(torch.zeros(shape, dtype=getattr(torch, dtype_name)), group_size)


@pytest.mark.parametrize("kind", ["fp8_block", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("naming", ["dot", "underscore"])
def test_passthrough_keeps_bytes_and_source_keys(monkeypatch, kind, naming):
    import torch
    from qlean.modifiers_engine._runtime import plan
    from qlean.modifiers_engine._runtime.region_router import normalize_regions, spec_plan_fn

    if kind == "mxfp4":
        raw = torch.full((2, 17), -15, dtype=torch.int8)
        scale = torch.tensor([[126, -128], [127, -127]], dtype=torch.int8)
        name, scale_name = "x.weight_packed", "x.weight_scale"
    else:
        raw = torch.tensor([[1, -2] * 17] * 2, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = (torch.tensor([[0.5]], dtype=torch.float32) if kind == "fp8_block"
                 else torch.tensor([[126, 128], [127, 129]], dtype=torch.uint8))
        name, scale_name = "x.weight", "x.weight_scale_inv" if kind == "fp8_block" else "x.scale"
    reads = []

    def get(key):
        reads.append(key)
        assert key == scale_name
        return scale

    def forbidden(*args, **kwargs):
        pytest.fail("Passthrough must not quantize")

    monkeypatch.setattr(plan, "weight_quant", forbidden)
    ctx = SimpleNamespace(weight_map={name: "a", scale_name: "b"}, get_tensor_cpu=get)
    cfg = {"_regions": normalize_regions([{"name": "pass", "match": "*", "src": kind, "dst": "passthrough"}]),
           "scale_naming": naming}
    op, = spec_plan_fn(name, list(raw.shape), cfg, weight_map=ctx.weight_map).ops
    before, scale_before = raw.view(torch.uint8).clone(), scale.view(torch.uint8).clone()
    actual = plan.execute_op(op, raw, cfg, ctx, src_name=name)
    # Verbatim: weight and scale keep their source keys regardless of scale_naming.
    assert [k for k, _ in actual] == plan.op_output_names(op) == [name, scale_name]
    torch.testing.assert_close(actual[0][1].view(torch.uint8), before, rtol=0, atol=0)
    torch.testing.assert_close(actual[1][1].view(torch.uint8), scale_before, rtol=0, atol=0)
    assert actual[0][1].dtype == raw.dtype
    assert actual[1][1].dtype == scale.dtype
    assert actual[0][1].data_ptr() == raw.data_ptr()
    assert reads == [scale_name]


@pytest.mark.parametrize("fault", ["ctx", "dtype", "shape"])
def test_passthrough_rejects_incomplete_contract(fault):
    import torch
    from qlean.modifiers_engine._runtime.plan import execute_op

    raw = torch.zeros((2, 16), dtype=torch.uint8)
    scale = torch.ones((2, 1), dtype=torch.uint8)
    if fault == "dtype":
        raw = raw.float()
    if fault == "shape":
        scale = torch.ones((1, 1), dtype=torch.uint8)
    ctx = SimpleNamespace(weight_map={"x.scale": "b"},
                          get_tensor_cpu=lambda key: scale)
    op = ("passthrough", "x.weight", "mxfp4", ("x.weight", "x.scale"))
    with pytest.raises(ValueError):
        execute_op(op, raw, {}, None if fault == "ctx" else ctx,
                   src_name="x.weight")


def test_passthrough_unknown_src_copies_verbatim():
    import torch
    from qlean.modifiers_engine._runtime.plan import execute_op

    # Copying does not reject unknown layouts: no scale contract to enforce.
    raw = torch.zeros((2, 16), dtype=torch.int8)
    produced = execute_op(("passthrough", "x.weight", "int8", ("x.weight",)),
                          raw, {}, SimpleNamespace(weight_map={}, get_tensor_cpu=None),
                          src_name="x.weight")
    assert produced == [("x.weight", raw)]


def test_nvfp4_quant_emits_four_tensor_layout():
    import torch
    from qlean.modifiers_engine._runtime.plan import execute_op, op_output_names

    weight = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64) - 2048.0
    op = ("quant", "x.weight", "NVFP4")
    produced = execute_op(op, weight, {})
    assert [key for key, _ in produced] == op_output_names(op) == [
        "x.weight_packed", "x.weight_scale", "x.weight_global_scale",
        "x.input_global_scale"]
    packed, local, global_scale, input_global = [value for _, value in produced]
    assert (packed.dtype, tuple(packed.shape)) == (torch.uint8, (64, 32))
    assert (local.dtype, tuple(local.shape)) == (torch.float8_e4m3fn, (64, 4))
    assert global_scale.dtype == torch.float32 and global_scale.numel() == 1
    torch.testing.assert_close(global_scale, torch.tensor([2688.0 / 2048.0]), rtol=0, atol=0)
    # Data-free activation global scale: neutral divisor, local scales stay runtime.
    assert input_global.dtype == torch.float32 and input_global.numel() == 1
    torch.testing.assert_close(input_global, torch.ones(1), rtol=0, atol=0)


@pytest.mark.parametrize("out_base, expected", [
    ("x.weight", "x.input_global_scale"),
    ("model.layers.0.mlp.down_proj.weight", "model.layers.0.mlp.down_proj.input_global_scale"),
    ("x.gate_up_proj", "x.input_global_scale"),
])
def test_nvfp4_input_global_scale_is_module_level(out_base, expected):
    from qlean.modifiers_engine._runtime.plan import op_output_names

    assert op_output_names(("quant", out_base, "NVFP4"))[-1] == expected


def test_nvfp4_expert_unpack_emits_per_expert_input_global_scale():
    import torch
    from qlean.modifiers_engine._runtime.plan import execute_op, op_output_names

    weight = torch.ones((2, 4, 64), dtype=torch.float32)
    op = ("expert_quant", "x.0.w1.weight", 0, "full", False, "NVFP4")
    produced = dict(execute_op(op, weight, {}))
    assert produced["x.0.w1.input_global_scale"].tolist() == [1.0]
    assert op_output_names(op)[-1] == "x.0.w1.input_global_scale"


def test_nvfp4_3d_fused_quant_matches_per_expert_2d():
    import torch
    from qlean.modifiers.utils import weight_quant
    from qlean.utils.nvfp4_quant import nvfp4_weight_quant

    torch.manual_seed(0)
    weight = torch.randn(3, 8, 64, dtype=torch.float32) * 3
    packed, local, global_scale = weight_quant(weight, "NVFP4")
    assert packed.shape == (3, 8, 32) and local.shape == (3, 8, 4)
    assert global_scale.shape == (3, 1)
    for e in range(3):
        p, s, g = nvfp4_weight_quant(weight[e])
        torch.testing.assert_close(packed[e], p, rtol=0, atol=0)
        torch.testing.assert_close(local[e], s, rtol=0, atol=0)
        torch.testing.assert_close(global_scale[e], g, rtol=0, atol=0)


@pytest.mark.parametrize("overrides, match", [
    ({"scale_naming": "dot"}, "scale_naming=underscore"),
    ({"scale_naming": "auto"}, "scale_naming=underscore"),
])
def test_nvfp4_region_rejects_incompatible_settings(overrides, match):
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    modifier = GeneralQuantEngineModifier(
        regions=[{"name": "weights", "match": "x.weight", "dst": "NVFP4"},
                 {"name": "fallback", "match": "*"}],
        primary_scheme="NVFP4", **overrides)
    with pytest.raises(ValueError, match=match):
        modifier.on_initialize(None)


@pytest.mark.parametrize("wa", [True, "true", "auto"])
def test_sglang_wa_is_noop_without_mxfp4(wa):
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    # The WA rewrite only targets the mxfp4 config flavor; without an MXFP4
    # destination or mxfp4 passthrough it must not block or alter the run.
    modifier = GeneralQuantEngineModifier(
        regions=[{"name": "weights", "match": "x.weight", "dst": "NVFP4"},
                 {"name": "fallback", "match": "*"}],
        primary_scheme="NVFP4", sglang_wa=wa)
    modifier.on_initialize(None)
    assert not modifier._sglang_wa_enabled()


def test_nvfp4_accepts_3d_fused_and_rejects_misaligned():
    from qlean.modifiers_engine._runtime.region_router import compile_region_to_ops

    region = {"name": "experts", "dst": "NVFP4"}
    assert compile_region_to_ops("m.experts.w1", [4, 64, 64], region, {}) == [
        ("quant", "m.experts.w1", "NVFP4", None)]
    with pytest.raises(ValueError, match="2D weights or 3D fused experts"):
        compile_region_to_ops("m.experts.w1", [2, 4, 64, 64], region, {})
    with pytest.raises(ValueError, match="divisible by 16"):
        compile_region_to_ops("m.proj.weight", [64, 72], region, {})
    assert compile_region_to_ops("m.proj.weight", [64, 128], region, {}) == [
        ("quant", "m.proj.weight", "NVFP4", None)]


@pytest.mark.parametrize("src, packed_cols, aligned", [
    ("mxfp4", 8, True),   # logical K = 16
    ("nvfp4", 8, True),
    ("int4", 2, True),    # logical K = 16
    ("mxfp4", 4, False),  # logical K = 8
    ("int4", 1, False),
])
def test_nvfp4_alignment_uses_logical_k_for_packed_sources(src, packed_cols, aligned):
    from qlean.modifiers_engine._runtime.region_router import compile_region_to_ops

    region = {"name": "packed", "match": "*.weight_packed", "src": src, "dst": "NVFP4"}
    if aligned:
        assert compile_region_to_ops("x.weight_packed", [128, packed_cols], region, {}) == [
            ("quant", "x.weight", "NVFP4", None)]
    else:
        with pytest.raises(ValueError, match="divisible by 16"):
            compile_region_to_ops("x.weight_packed", [128, packed_cols], region, {})


def test_nvfp4_unpack_transpose_uses_executor_shape():
    from qlean.modifiers_engine._runtime.plan import op_output_names
    from qlean.modifiers_engine._runtime.region_router import compile_region_to_ops

    # Planning sees the stored MXFP4 shape [2, 128, 64]; the executor re-plans on
    # the dequantized [2, 128, 128] and declares it decoded, where hidden matches N
    # and the transpose must be applied.
    region = {"name": "experts", "match": "x.down_proj", "src": "mxfp4",
              "dst": "NVFP4", "expert_mode": "unpack"}
    cfg = {"hidden_size": 128}
    planned = compile_region_to_ops("x.down_proj", [2, 128, 64], region, cfg)
    executed = compile_region_to_ops("x.down_proj", [2, 128, 128], region, cfg,
                                     decoded_shape=True)
    experts = [op for op in executed if op[0] == "expert_quant"]
    assert len(experts) == 2 and all(op[4] is True for op in experts)
    # Planning only derives output keys, which do not depend on the transpose.
    assert [op_output_names(op) for op in planned] == [op_output_names(op) for op in executed]

    # hidden 100 matches neither the stored K (64) nor the decoded K (128), so
    # both phases agree and the K%16 gate sees the decoded K=128.
    cfg = {"hidden_size": 100}
    for shape, decoded in (([2, 100, 64], False), ([2, 100, 128], True)):
        ops = compile_region_to_ops("x.down_proj", shape, region, cfg, decoded)
        experts = [op for op in ops if op[0] == "expert_quant"]
        assert len(experts) == 2 and all(op[4] is False for op in experts)

    # Stored K (64) equals hidden but the decoded K (128) does not: planning must
    # not reject on the stored-shape transpose dimension N=100.
    cfg = {"hidden_size": 64}
    planned = compile_region_to_ops("x.down_proj", [2, 100, 64], region, cfg)
    executed = compile_region_to_ops("x.down_proj", [2, 100, 128], region, cfg,
                                     decoded_shape=True)
    assert [op_output_names(op) for op in planned] == [op_output_names(op) for op in executed]
    experts = [op for op in executed if op[0] == "expert_quant"]
    assert len(experts) == 2 and all(op[4] is False for op in experts)


def test_nvfp4_unpack_gate_does_not_unfold_decoded_shape_twice():
    from qlean.modifiers_engine._runtime.region_router import compile_region_to_ops

    # Stored [2, 100, 32] decodes to [2, 100, 64]. Unfolding the decoded shape
    # again would give K=128 == hidden, flip the transpose and reject on N=100.
    region = {"name": "experts", "match": "x.down_proj", "src": "mxfp4",
              "dst": "NVFP4", "expert_mode": "unpack"}
    cfg = {"hidden_size": 128}
    planned = compile_region_to_ops("x.down_proj", [2, 100, 32], region, cfg)
    executed = compile_region_to_ops("x.down_proj", [2, 100, 64], region, cfg,
                                     decoded_shape=True)
    assert planned == executed
    assert all(op[4] is False for op in executed)
    with pytest.raises(ValueError, match="divisible by 16"):
        compile_region_to_ops("x.down_proj", [2, 100, 64], region, cfg)


def test_nvfp4_2d_gate_uses_the_declared_shape_phase():
    from qlean.modifiers_engine._runtime.region_router import compile_region_to_ops

    region = {"name": "packed", "match": "*.weight_packed", "src": "mxfp4", "dst": "NVFP4"}
    # Stored K=24 unfolds to the aligned 48 at planning; the decoded 48 must pass
    # as-is instead of being unfolded to 96.
    assert compile_region_to_ops("x.weight_packed", [128, 24], region, {}) == [
        ("quant", "x.weight", "NVFP4", None)]
    assert compile_region_to_ops("x.weight", [128, 48], region, {},
                                decoded_shape=True) == [("quant", "x.weight", "NVFP4", None)]
    with pytest.raises(ValueError, match="divisible by 16"):
        compile_region_to_ops("x.weight", [128, 40], region, {}, decoded_shape=True)


_RECORDED_PLANS = []


def _record_plan_fn(name, shape, cfg, weight_map=None, decoded_shape=False):
    _RECORDED_PLANS.append((name, list(shape), decoded_shape))
    return [("passthrough", name, "bf16", (name,))]


def test_execution_phase_declares_shapes_as_decoded():
    import torch
    from qlean.modifiers_engine._runtime.plan import make_hooks

    _RECORDED_PLANS.clear()
    process_tensor, expected_output_keys = make_hooks(_record_plan_fn)
    ctx = SimpleNamespace(weight_map={}, transform_cfg={})
    process_tensor(ctx, "a.safetensors", "x.weight_packed",
                   torch.zeros((2, 4), dtype=torch.uint8))
    assert _RECORDED_PLANS == [("x.weight_packed", [2, 4], True)]
    assert expected_output_keys({"x.weight_packed": {"shape": [2, 4]}}, {}) == [
        "x.weight_packed"]
    assert _RECORDED_PLANS[-1] == ("x.weight_packed", [2, 4], False)


def test_mxfp8_alignment_gate_uses_group_of_32():
    from qlean.modifiers_engine._runtime.region_router import compile_region_to_ops

    region = {"name": "experts", "dst": "MXFP8"}
    # 3D fused experts keep the fused key; K must be a multiple of the 32 group.
    assert compile_region_to_ops("m.experts.w1", [4, 64, 64], region, {}) == [
        ("quant", "m.experts.w1", "MXFP8", None)]
    with pytest.raises(ValueError, match="divisible by 32"):
        compile_region_to_ops("m.proj.weight", [64, 48], region, {})
    # Packed sources are checked on the decoded K (stored K x 2).
    region = {"name": "packed", "match": "*.weight_packed", "src": "mxfp4", "dst": "MXFP8"}
    assert compile_region_to_ops("x.weight_packed", [128, 16], region, {}) == [
        ("quant", "x.weight", "MXFP8", None)]
    with pytest.raises(ValueError, match="divisible by 32"):
        compile_region_to_ops("x.weight_packed", [128, 8], region, {})
    assert compile_region_to_ops("x.weight", [128, 32], region, {},
                                decoded_shape=True) == [
        ("quant", "x.weight", "MXFP8", None)]
    with pytest.raises(ValueError, match="divisible by 32"):
        compile_region_to_ops("x.weight", [128, 48], region, {}, decoded_shape=True)


def test_mxfp8_unpack_alignment_gate_uses_decoded_shape():
    from qlean.modifiers_engine._runtime.region_router import compile_region_to_ops

    region = {"name": "experts", "match": "x.down_proj", "src": "mxfp4",
              "dst": "MXFP8", "expert_mode": "unpack"}
    # Decoded K=48 is a multiple of 16 but not of the MXFP8 group.
    with pytest.raises(ValueError, match="divisible by 32"):
        compile_region_to_ops("x.down_proj", [2, 100, 24], region, {"hidden_size": 100})
    ops = compile_region_to_ops("x.down_proj", [2, 100, 32], region, {"hidden_size": 100})
    assert [(op[0], op[4], op[5]) for op in ops] == [("expert_quant", False, "MXFP8")] * 2

    # Stored K (32) is not hidden but the decoded K (64) is, so transpose selects
    # N=100 in both phases and rejects it.
    for shape, decoded in (([2, 100, 32], False), ([2, 100, 64], True)):
        with pytest.raises(ValueError, match="got K=100"):
            compile_region_to_ops("x.down_proj", shape, region,
                                  {"hidden_size": 64}, decoded_shape=decoded)

    # Unfolding the executor's decoded K=64 again would produce K=128 == hidden,
    # flip the transpose and incorrectly reject N=100.
    cfg = {"hidden_size": 128}
    planned = compile_region_to_ops("x.down_proj", [2, 100, 32], region, cfg)
    executed = compile_region_to_ops("x.down_proj", [2, 100, 64], region, cfg,
                                     decoded_shape=True)
    assert planned == executed
    assert all(op[4] is False for op in executed)


def test_bf16_passthrough_keeps_packed_looking_key():
    from qlean.modifiers_engine._runtime.region_router import compile_region_to_ops

    # Verbatim applies to bf16 too: no weight_packed -> weight normalization.
    region = {"name": "pass", "match": "*", "src": "bf16", "dst": "passthrough"}
    assert compile_region_to_ops("x.weight_packed", [2, 4], region, {}) == [
        ("passthrough", "x.weight_packed", "bf16")]


def test_nvfp4_passthrough_locates_global_scale_by_name():
    import torch
    from qlean.modifiers_engine._runtime import plan
    from qlean.modifiers_engine._runtime.region_router import normalize_regions, spec_plan_fn

    packed = torch.full((2, 32), 0x31, dtype=torch.uint8)
    local = torch.full((2, 4), 0.5, dtype=torch.float8_e4m3fn)
    # Insertion order puts another companion before the global scale.
    stored = {"x.weight_scale": local, "x.input_scale": torch.tensor([1.0]),
              "x.weight_global_scale": torch.tensor([2.0])}
    weight_map = {key: "a" for key in ("x.weight", *stored)}
    ctx = SimpleNamespace(weight_map=weight_map, get_tensor_cpu=stored.__getitem__)
    cfg = {"_regions": normalize_regions(
        [{"name": "pass", "match": "*", "src": "nvfp4", "dst": "passthrough"}])}
    op, = spec_plan_fn("x.weight", [2, 64], cfg, weight_map=weight_map).ops
    produced = plan.execute_op(op, packed, cfg, ctx, src_name="x.weight")
    assert dict(produced)["x.weight_global_scale"] is stored["x.weight_global_scale"]


def test_spec_plan_embeds_nvfp4_companion_names_verbatim():
    import torch
    from qlean.modifiers_engine._runtime import plan
    from qlean.modifiers_engine._runtime.region_router import normalize_regions, spec_plan_fn

    weight_map = {"x.weight": "a", "x.weight_scale": "b", "x.weight_scale_2": "c"}
    cfg = {"_regions": normalize_regions(
        [{"name": "pass", "match": "*", "src": "nvfp4", "dst": "passthrough"}])}
    op, = spec_plan_fn("x.weight", [4, 64], cfg, weight_map=weight_map).ops
    # '_scale_2' is a multiplier while '_global_scale' is a divisor; never rename it.
    assert op[3] == ("x.weight", "x.weight_scale", "x.weight_scale_2")
    assert plan.op_output_names(op) == list(op[3])


@pytest.mark.parametrize("shape", [(4, 64), (2, 4, 64)])
def test_nvfp4_passthrough_copies_all_companions(shape):
    import torch
    from qlean.modifiers_engine._runtime import plan
    from qlean.modifiers_engine._runtime.region_router import normalize_regions, spec_plan_fn

    packed = torch.full((*shape[:-1], shape[-1] // 2), 0x31, dtype=torch.uint8)
    local = torch.full((*shape[:-1], shape[-1] // 16), 0.5,
                       dtype=torch.float8_e4m3fn)
    global_scale = torch.tensor([2.0], dtype=torch.float32)
    stored = {"x.weight_scale": local, "x.weight_global_scale": global_scale}
    weight_map = {key: "a" for key in ("x.weight", *stored)}
    ctx = SimpleNamespace(weight_map=weight_map, get_tensor_cpu=stored.__getitem__)
    cfg = {"_regions": normalize_regions(
        [{"name": "pass", "match": "*", "src": "nvfp4", "dst": "passthrough"}])}
    op, = spec_plan_fn("x.weight", list(shape), cfg, weight_map=weight_map).ops
    before = {key: value.clone() for key, value in stored.items()}
    produced = plan.execute_op(op, packed, cfg, ctx, src_name="x.weight")
    assert [key for key, _ in produced] == [
        "x.weight", "x.weight_scale", "x.weight_global_scale"]
    assert produced[0][1].data_ptr() == packed.data_ptr()
    for (key, value), expected in zip(produced[1:], before.values()):
        assert value.dtype == expected.dtype
        torch.testing.assert_close(value.view(torch.uint8), expected.view(torch.uint8),
                                   rtol=0, atol=0)


@pytest.mark.parametrize("src, extra_key", [
    ("nvfp4", "x.input_global_scale"),
    ("nvfp4", "x.input_scale"),
    ("mxfp4", "x.weight_offset"),
])
def test_passthrough_carries_consumed_companions_verbatim(src, extra_key):
    import torch
    from qlean.modifiers_engine._runtime import plan
    from qlean.modifiers_engine._runtime.region_router import normalize_regions, spec_plan_fn

    if src == "nvfp4":
        raw = torch.full((4, 32), 0x31, dtype=torch.uint8)
        stored = {"x.weight_scale": torch.full((4, 4), 0.5, dtype=torch.float8_e4m3fn),
                  "x.weight_global_scale": torch.tensor([2.0], dtype=torch.float32)}
        name = "x.weight"
    else:
        raw = torch.full((4, 8), -15, dtype=torch.int8)
        stored = {"x.weight_scale": torch.full((4, 1), 126, dtype=torch.int8)}
        name = "x.weight_packed"
    stored[extra_key] = torch.tensor([1.0], dtype=torch.float32)
    weight_map = {key: "a" for key in (name, *stored)}
    ctx = SimpleNamespace(weight_map=weight_map, get_tensor_cpu=stored.__getitem__)
    cfg = {"_regions": normalize_regions(
        [{"name": "pass", "match": "*", "src": src, "dst": "passthrough"}])}
    op, = spec_plan_fn(name, list(raw.shape), cfg, weight_map=weight_map).ops
    produced = plan.execute_op(op, raw, cfg, ctx, src_name=name)
    # The source filter consumes these keys, so passthrough must emit them.
    assert [key for key, _ in produced] == plan.op_output_names(op)
    assert extra_key in [key for key, _ in produced]
    value = dict(produced)[extra_key]
    torch.testing.assert_close(value.view(torch.uint8),
                               stored[extra_key].view(torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize("with_shape", [True, False])
def test_int4_passthrough_keeps_packed_key_and_companions(with_shape):
    import torch
    from qlean.modifiers_engine._runtime import plan
    from qlean.modifiers_engine._runtime.region_router import normalize_regions, spec_plan_fn

    packed = torch.full((4, 8), 0x76543210, dtype=torch.int32)
    scale = torch.full((4, 2), 0.5, dtype=torch.bfloat16)
    weight_map = {"x.weight_packed": "a", "x.weight_scale": "b"}
    stored = {"x.weight_scale": scale}
    if with_shape:
        weight_map["x.weight_shape"] = "c"
        stored["x.weight_shape"] = torch.tensor([4, 64], dtype=torch.int64)
    ctx = SimpleNamespace(weight_map=weight_map, get_tensor_cpu=stored.__getitem__)
    cfg = {"_regions": normalize_regions(
        [{"name": "pass", "match": "*", "src": "int4", "dst": "passthrough"}])}
    op, = spec_plan_fn("x.weight_packed", [4, 64], cfg, weight_map=weight_map).ops
    produced = plan.execute_op(op, packed, cfg, ctx, src_name="x.weight_packed")
    expected_keys = ["x.weight_packed", "x.weight_scale"]
    if with_shape:
        expected_keys.append("x.weight_shape")
    assert [key for key, _ in produced] == expected_keys


@pytest.mark.parametrize("kind", ["cast", "quant", "expert_quant",
                                 "quant_pack_acext", "quant_int4_groupwise", "passthrough"])
def test_all_op_types_emit_predicted_keys(kind):
    import torch
    from qlean.modifiers_engine._runtime.plan import OP_TYPES, execute_op, op_output_names

    assert OP_TYPES == {"cast", "quant", "expert_quant", "quant_pack_acext",
                        "quant_int4_groupwise", "passthrough"}
    weight = torch.full((64, 64), 7.0, dtype=torch.float32)
    ctx = None
    if kind == "cast":
        op, expected = (kind, "x.weight", "bf16"), {"x.weight": weight.to(torch.bfloat16)}
    elif kind == "quant_int4_groupwise":
        op = (kind, "x.weight", 32)
        expected = {"x.weight_packed": torch.full((64, 8), -1, dtype=torch.int32),
                    "x.weight_scale": torch.ones((64, 2), dtype=torch.bfloat16),
                    "x.weight_shape": torch.tensor([64, 64], dtype=torch.int64)}
    elif kind == "passthrough":
        weight = torch.full((64, 32), 0x77, dtype=torch.uint8)
        scale = torch.full((64, 2), 127, dtype=torch.uint8)
        ctx = SimpleNamespace(weight_map={"x.scale": "b"}, get_tensor_cpu=lambda key: scale)
        # Plan time embeds the resolved verbatim output keys in the op.
        op = (kind, "x.weight", "mxfp4", ("x.weight", "x.scale"))
        expected = {"x.weight": weight, "x.scale": scale}
    elif kind == "quant":
        op = (kind, "x.weight", "FP8_DYNAMIC")
        expected = {"x.weight": torch.full((64, 64), 448, dtype=torch.float32),
                    "x.weight_scale": torch.full((64, 1), 1 / 64, dtype=torch.float32)}
    else:
        if kind == "expert_quant":
            weight = torch.full((1, 64, 128), 7.0, dtype=torch.float32)
            op = (kind, "x.weight", 0, "gate", True, "acext_int4")
        else:
            op = (kind, "x.weight")
        expected = {"x.weight": torch.full((64, 32), 0x77, dtype=torch.int8),
                    "x.weight_scale": torch.ones((64, 1), dtype=torch.float32)}
    actual = dict(execute_op(op, weight, {}, ctx, src_name="x.weight"))
    if kind == "quant":
        assert actual["x.weight"].dtype == torch.float8_e4m3fn
    assert set(actual) == set(expected) == set(op_output_names(op))
    for name in expected:
        value = actual[name].float() if kind == "quant" and name == "x.weight" else actual[name]
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


def test_unknown_op_rejected_explicitly():
    import torch
    from qlean.modifiers_engine._runtime.plan import execute_op

    with pytest.raises(ValueError, match="^Unknown op type 'unknown'; registered:"):
        execute_op(("unknown", "x.weight"), torch.ones((2, 4), dtype=torch.float32), {})
