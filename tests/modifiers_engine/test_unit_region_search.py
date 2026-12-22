# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Region-level FP8 MSE search schema, routing isolation, and recipe cleanup."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]

GRID = {"mse_divisor_min": 224.0, "mse_divisor_max": 448.0, "mse_divisor_step": 8.0}


@pytest.fixture
def quantizer_spy(monkeypatch):
    import torch
    from qlean.modifiers_engine._runtime import plan

    calls = []

    def record(tensor, scheme, cfg=None):
        codes = torch.zeros_like(tensor, dtype=torch.int8)
        scale = torch.ones((*tensor.shape[:-1], 1), dtype=torch.float32, device=tensor.device)
        calls.append(SimpleNamespace(tensor=tensor.clone(), scheme=scheme, cfg=cfg))
        return codes, scale

    monkeypatch.setattr(plan, "weight_quant", record)
    return plan, calls


def _regions(region, **fallback):
    from qlean.modifiers_engine._runtime.region_router import normalize_regions

    return normalize_regions([region, {"name": "fallback", "match": "*", **fallback}])


@pytest.mark.parametrize("dst", ["FP8_DYNAMIC", "FP8_BLOCK"])
@pytest.mark.parametrize("search", ["mse", "MSE"])
def test_fp8_region_mse_grid_plans_per_op_search(dst, search):
    from qlean.modifiers_engine._runtime.region_router import (
        region_search_cfg, spec_plan_fn, validate_regions,
    )

    regions = _regions({
        "name": "fp8", "match": "*.weight", "src": "NVFP4", "dst": dst,
        "scale_search": search, **GRID,
    })
    validate_regions(regions)
    assert regions[0]["scale_search"] == "mse"
    expected = {"scale_search": "mse", **GRID}
    assert region_search_cfg(regions[0]) == expected
    plan = spec_plan_fn("x.weight", [4, 16], {"_regions": regions})
    assert plan.meta["search"] == expected


def test_region_search_cfg_omits_zero_or_absent_refine_step():
    from qlean.modifiers_engine._runtime.region_router import region_search_cfg

    expected_base = {"scale_search": "mse", **GRID}
    for refine, expected in ((0.25, {"mse_refine_step": 0.25}), (0.0, {}), (None, {})):
        region = {"name": "fp8", "match": "*.weight", "dst": "FP8_DYNAMIC",
                  "scale_search": "mse", **GRID}
        if refine is not None:
            region["mse_refine_step"] = refine
        normalized = _regions(region)[0]
        assert region_search_cfg(normalized) == {**expected_base, **expected}


@pytest.mark.parametrize("dst", [None, "bf16", "passthrough", "acext_int4", "W8A8", "MXFP4", "NVFP4"])
def test_non_fp8_region_falls_back_to_transform_cfg(dst):
    from qlean.modifiers_engine._runtime.region_router import region_search_cfg

    region = {"name": "other", "match": "*"}
    if dst is not None:
        region["dst"] = dst
    assert region_search_cfg(region) is None


@pytest.mark.parametrize("dst", ["FP8_DYNAMIC", "FP8_BLOCK"])
@pytest.mark.parametrize("search", [None, "absmax"])
def test_fp8_region_absmax_isolates_top_level_int4_mse(dst, search):
    from qlean.modifiers_engine._runtime.region_router import region_search_cfg

    region = {"name": "fp8", "match": "*.weight", "dst": dst}
    if search is not None:
        region["scale_search"] = search
    assert region_search_cfg(_regions(region)[0]) == {"scale_search": "absmax"}


@pytest.mark.parametrize("dst", [None, "bf16", "passthrough", "acext_int4", "W8A8", "MXFP4", "NVFP4"])
@pytest.mark.parametrize("extra", [
    {"scale_search": "absmax"},
    {"scale_search": "mse", **GRID},
    {"mse_divisor_min": 224.0},
    {"mse_refine_step": 0.25},
])
def test_search_fields_require_fp8_dst(dst, extra):
    from qlean.modifiers_engine._runtime.region_router import validate_regions

    region = {"name": "target", "match": "*.weight", **extra}
    if dst is not None:
        region["dst"] = dst
    with pytest.raises(ValueError, match="require dst=FP8_DYNAMIC or dst=FP8_BLOCK") as error:
        validate_regions(_regions(region))
    if dst == "acext_int4":
        assert "modifier-level scale_search/mse_divisor_*" in str(error.value)


@pytest.mark.parametrize("missing", ["mse_divisor_min", "mse_divisor_max", "mse_divisor_step"])
def test_mse_requires_explicit_grid(missing):
    from qlean.modifiers_engine._runtime.region_router import validate_regions

    grid = {k: v for k, v in GRID.items() if k != missing}
    with pytest.raises(ValueError, match="scale_search: mse requires explicit"):
        validate_regions(_regions(
            {"name": "fp8", "match": "*.weight", "dst": "FP8_DYNAMIC",
             "scale_search": "mse", **grid}))


@pytest.mark.parametrize("grid", [
    {"mse_divisor_min": 0.0, "mse_divisor_max": 448.0, "mse_divisor_step": 8.0},
    {"mse_divisor_min": -8.0, "mse_divisor_max": 448.0, "mse_divisor_step": 8.0},
    {"mse_divisor_min": 448.0, "mse_divisor_max": 224.0, "mse_divisor_step": 8.0},
    {"mse_divisor_min": 224.0, "mse_divisor_max": 448.0, "mse_divisor_step": 0.0},
])
def test_invalid_mse_grid_rejected(grid):
    from qlean.modifiers_engine._runtime.region_router import validate_regions

    with pytest.raises(ValueError, match="Invalid MSE divisor grid: requires min > 0"):
        validate_regions(_regions(
            {"name": "fp8", "match": "*.weight", "dst": "FP8_BLOCK",
             "scale_search": "mse", **grid}))


@pytest.mark.parametrize("search", ["absmax", None])
def test_absmax_rejects_mse_grid_fields(search):
    from qlean.modifiers_engine._runtime.region_router import validate_regions

    region = {"name": "fp8", "match": "*.weight", "dst": "FP8_DYNAMIC", **GRID}
    if search is not None:
        region["scale_search"] = search
    with pytest.raises(ValueError, match="require scale_search: mse"):
        validate_regions(_regions(region))


def test_negative_refine_step_rejected():
    from qlean.modifiers_engine._runtime.region_router import validate_regions

    with pytest.raises(ValueError, match="mse_refine_step must be >= 0"):
        validate_regions(_regions(
            {"name": "fp8", "match": "*.weight", "dst": "FP8_DYNAMIC",
             "scale_search": "mse", **GRID, "mse_refine_step": -0.5}))


@pytest.mark.parametrize("field", ["mse_divisor_min", "mse_divisor_max",
                                   "mse_divisor_step", "mse_refine_step"])
@pytest.mark.parametrize("value", [True, False, "224", None, float("nan"),
                                   float("inf"), float("-inf")])
def test_non_numeric_search_fields_rejected_in_normalize(field, value):
    from qlean.modifiers_engine._runtime.region_router import normalize_regions

    with pytest.raises(ValueError, match="expected a finite number"):
        normalize_regions([
            {"name": "bad", "match": "*.weight", "dst": "FP8_DYNAMIC", field: value},
            {"name": "fallback", "match": "*"},
        ])


@pytest.mark.parametrize("value", [10 ** 400, -(10 ** 400)])
def test_overflowing_numeric_search_fields_rejected_in_normalize(value):
    from qlean.modifiers_engine._runtime.region_router import normalize_regions

    with pytest.raises(ValueError, match="expected a finite number"):
        normalize_regions([
            {"name": "bad", "match": "*.weight", "dst": "FP8_DYNAMIC",
             "mse_divisor_min": value},
            {"name": "fallback", "match": "*"},
        ])


@pytest.mark.parametrize("value", [123, "max", True, None, ["mse"]])
def test_invalid_scale_search_rejected_in_normalize(value):
    from qlean.modifiers_engine._runtime.region_router import normalize_regions

    with pytest.raises(ValueError, match="invalid scale_search"):
        normalize_regions([
            {"name": "bad", "match": "*.weight", "dst": "FP8_DYNAMIC", "scale_search": value},
            {"name": "fallback", "match": "*"},
        ])


def test_numeric_and_case_normalization_canonicalizes_region():
    from qlean.modifiers_engine._runtime.region_router import normalize_regions

    def normalize(minimum, search):
        return normalize_regions([
            {"name": "fp8", "match": "*.weight", "dst": "FP8_DYNAMIC",
             "scale_search": search, "mse_divisor_min": minimum,
             "mse_divisor_max": 448, "mse_divisor_step": 8},
            {"name": "fallback", "match": "*"},
        ])

    assert normalize(224, "MSE") == normalize(224.0, "mse")
    assert isinstance(normalize(224, "mse")[0]["mse_divisor_min"], float)


@pytest.mark.parametrize("field", [
    "fp8_mse_divisor_min", "fp8_mse_divisor_max",
    "fp8_mse_divisor_step", "fp8_mse_refine_step",
])
def test_retired_top_level_fp8_mse_fields_are_rejected(field):
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    with pytest.raises(ValueError, match="Retired modifier fields") as error:
        GeneralQuantEngineModifier(**{
            field: 224.0,
            "regions": [{"name": "fp8", "match": "*.weight", "dst": "FP8_DYNAMIC"},
                        {"name": "fallback", "match": "*"}],
        })
    message = str(error.value)
    assert "configure FP8 MSE per region" in message
    assert "acext_int4 only" in message


def test_top_level_mse_requires_acext_int4_region():
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    modifier = GeneralQuantEngineModifier(
        scale_search="mse",
        regions=[{"name": "fp8", "match": "*.weight", "src": "NVFP4",
                  "dst": "FP8_DYNAMIC", "scale_search": "mse", **GRID},
                 {"name": "fallback", "match": "*"}],
    )
    with pytest.raises(ValueError, match="at least one region with dst=acext_int4") as error:
        modifier.on_initialize(None)
    assert "FP8 MSE is configured per region" in str(error.value)


def test_top_level_mse_accepts_acext_int4_region():
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    modifier = GeneralQuantEngineModifier(
        primary_scheme="W8A8", scale_search="mse",
        regions=[{"name": "experts", "match": "*.weight", "dst": "acext_int4"},
                 {"name": "fallback", "match": "*"}],
    )
    modifier.on_initialize(None)
    assert modifier.initialized_ is True


def _run_on_start(monkeypatch, **params):
    import torch
    from qlean.modifiers_engine.generalQuantEngine import base

    weight_map = {"x.weight": "a.safetensors"}
    captured = {}

    def fake_run_engine(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(stats_by_scope={}, weight_maps_by_scope={})

    monkeypatch.setattr(base, "load_source_metadata",
                        lambda path, **kw: ({"hidden_size": 8}, weight_map))
    monkeypatch.setattr(base, "discover_source_layout", lambda path: SimpleNamespace(
        checkpoint_maps={"": weight_map}, headers={},
        source_files=[("a.safetensors", "source/a.safetensors")],
        shard_owners={"a.safetensors": ""},
    ))
    monkeypatch.setattr(base, "inspect_source_regions", lambda *a, **kw: {})
    monkeypatch.setattr(base, "run_engine", fake_run_engine)
    monkeypatch.setattr(base, "report_region_hits", lambda *a, **kw: None)
    monkeypatch.setattr(base, "copy_model_assets", lambda *a, **kw: None)
    monkeypatch.setattr(base, "finalize_checkpoint_configs", lambda *a, **kw: None)

    modifier = base.GeneralQuantEngineModifier(**params)
    modifier.on_initialize(None)
    state = SimpleNamespace(model=SimpleNamespace(path="source"), save_path="save")
    default_dtype = torch.get_default_dtype()
    try:
        modifier.on_start(state)
    finally:
        torch.set_default_dtype(default_dtype)
    return captured["transform_cfg"]


def test_on_start_keeps_int4_transform_cfg_and_region_search(monkeypatch):
    cfg = _run_on_start(
        monkeypatch, primary_scheme="W8A8",
        regions=[
            {"name": "experts", "match": "*.weight", "src": "NVFP4", "dst": "acext_int4"},
            {"name": "attn", "match": "attn.*.weight", "src": "mxfp8",
             "dst": "FP8_DYNAMIC", "scale_search": "mse", **GRID},
            {"name": "fallback", "match": "*"},
        ],
    )
    assert "scale_search" not in cfg
    assert not any(key.startswith("fp8_mse_") for key in cfg)
    assert cfg["_regions"][1]["scale_search"] == "mse"
    assert cfg["_regions"][1]["mse_divisor_min"] == 224.0


def test_on_start_writes_only_int4_top_level_mse_keys(monkeypatch):
    cfg = _run_on_start(
        monkeypatch, primary_scheme="W8A8", scale_search="mse",
        regions=[
            {"name": "experts", "match": "*.weight", "src": "NVFP4", "dst": "acext_int4"},
            {"name": "attn", "match": "attn.*.weight", "src": "mxfp8",
             "dst": "FP8_DYNAMIC", "scale_search": "mse", **GRID},
            {"name": "fallback", "match": "*"},
        ],
    )
    assert cfg["scale_search"] == "mse"
    assert (cfg["mse_divisor_min"], cfg["mse_divisor_max"], cfg["mse_divisor_step"]) == (
        4.0, 24.0, 0.25)
    assert not any(key.startswith("fp8_mse_") for key in cfg)
    assert cfg["_regions"][1]["mse_divisor_min"] == 224.0


@pytest.mark.parametrize("override, root_hidden, expected_nested", [
    (None, 8, 16),
    (4, 4, 4),
], ids=["from-nested-config", "explicit-override"])
def test_on_start_derives_nested_hidden_size_by_scope(
    monkeypatch, tmp_path, override, root_hidden, expected_nested,
):
    import json
    import torch
    from qlean.modifiers_engine.generalQuantEngine import base

    source = tmp_path / "source"
    (source / "draft").mkdir(parents=True)
    (source / "draft" / "config.json").write_text(
        json.dumps({"hidden_size": 16}), encoding="utf-8")
    weight_map = {"x.weight": "a.safetensors"}
    captured = {}

    def fake_run_engine(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(stats_by_scope={}, weight_maps_by_scope={})

    monkeypatch.setattr(base, "load_source_metadata",
                        lambda path, **kw: ({"hidden_size": 8}, weight_map))
    monkeypatch.setattr(base, "discover_source_layout", lambda path: SimpleNamespace(
        checkpoint_maps={"": weight_map, "draft": {"x.weight": "a.safetensors"}},
        headers={},
        source_files=[("a.safetensors", "source/a.safetensors")],
        shard_owners={"a.safetensors": ""},
    ))
    monkeypatch.setattr(base, "inspect_source_regions", lambda *a, **kw: {})
    monkeypatch.setattr(base, "run_engine", fake_run_engine)
    monkeypatch.setattr(base, "report_region_hits", lambda *a, **kw: None)
    monkeypatch.setattr(base, "copy_model_assets", lambda *a, **kw: None)
    monkeypatch.setattr(base, "finalize_checkpoint_configs", lambda *a, **kw: None)

    params = {
        "primary_scheme": "W8A8",
        "regions": [{"name": "fallback", "match": "*"}],
    }
    if override is not None:
        params["hidden_size"] = override
    modifier = base.GeneralQuantEngineModifier(**params)
    modifier.on_initialize(None)
    state = SimpleNamespace(model=SimpleNamespace(path=str(source)), save_path="save")
    default_dtype = torch.get_default_dtype()
    try:
        modifier.on_start(state)
    finally:
        torch.set_default_dtype(default_dtype)

    cfg = captured["transform_cfg"]
    assert cfg["hidden_size"] == root_hidden
    assert cfg["hidden_size_by_scope"] == {"draft": expected_nested}


def test_mixed_regions_isolate_search_cfg_in_plan_and_execution(quantizer_spy, monkeypatch):
    import torch
    from qlean.modifiers_engine._runtime.region_router import (
        normalize_regions, spec_plan_fn, validate_regions,
    )

    executor, calls = quantizer_spy
    regions = normalize_regions([
        {"name": "experts", "match": "experts.*", "src": "NVFP4", "dst": "acext_int4"},
        {"name": "attn_absmax", "match": "attn.*", "src": "mxfp8", "dst": "FP8_DYNAMIC"},
        {"name": "attn_mse", "match": "attn_mse.*", "src": "mxfp8", "dst": "FP8_DYNAMIC",
         "scale_search": "mse", "mse_divisor_min": 240.0, "mse_divisor_max": 448.0,
         "mse_divisor_step": 16.0},
        {"name": "block_mse", "match": "block.*", "src": "NVFP4", "dst": "FP8_BLOCK",
         "scale_search": "mse", **GRID, "mse_refine_step": 0.25},
        {"name": "fallback", "match": "*"},
    ])
    validate_regions(regions)
    int4_grid = {"mse_divisor_min": 4.0, "mse_divisor_max": 24.0, "mse_divisor_step": 0.25}
    top_cfg = {"_regions": regions, "scale_search": "mse", **int4_grid}
    before = deepcopy(top_cfg)

    plans = {
        name: spec_plan_fn(name, [64, 64], top_cfg)
        for name in ("experts.0.weight", "attn.0.weight",
                     "attn_mse.0.weight", "block.0.weight")
    }
    assert "search" not in plans["experts.0.weight"].meta
    assert plans["attn.0.weight"].meta["search"] == {"scale_search": "absmax"}
    assert plans["attn_mse.0.weight"].meta["search"] == {
        "scale_search": "mse", "mse_divisor_min": 240.0,
        "mse_divisor_max": 448.0, "mse_divisor_step": 16.0}
    assert plans["block.0.weight"].meta["search"] == {
        "scale_search": "mse", **GRID, "mse_refine_step": 0.25}

    int4_cfgs = []
    real_int4 = executor._int4_channel_weight_quant_for_cfg

    def spy_int4(tensor, cfg):
        int4_cfgs.append(cfg)
        return real_int4(tensor, cfg)

    monkeypatch.setattr(executor, "_int4_channel_weight_quant_for_cfg", spy_int4)
    ctx = SimpleNamespace(transform_cfg=top_cfg, weight_map={},
                          bump=lambda *a: None, append=lambda *a: None)
    process, _ = executor.make_hooks(spec_plan_fn)
    for name in ("experts.0.weight", "attn.0.weight",
                 "attn_mse.0.weight", "block.0.weight"):
        process(ctx, "a.safetensors", name, torch.zeros((64, 64)))

    assert int4_cfgs == [top_cfg]
    assert [call.cfg for call in calls] == [
        {"scale_search": "absmax"},
        {"scale_search": "mse", "mse_divisor_min": 240.0,
         "mse_divisor_max": 448.0, "mse_divisor_step": 16.0},
        {"scale_search": "mse", **GRID, "mse_refine_step": 0.25},
    ]
    assert top_cfg == before


def test_expert_unpack_applies_region_search_per_op(tensor_factory, monkeypatch):
    import torch
    from qlean.modifiers.utils import weight_quant as real_weight_quant
    from qlean.modifiers_engine._runtime import plan as plan_module
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn, validate_regions

    calls = []

    def recording_weight_quant(tensor, scheme, cfg=None):
        calls.append(cfg)
        return real_weight_quant(tensor, scheme, cfg)

    monkeypatch.setattr(plan_module, "weight_quant", recording_weight_quant)
    search = {"scale_search": "mse", **GRID}
    regions = _regions({
        "name": "experts", "match": "*.experts.gate_up_proj", "src": "NVFP4",
        "dst": "FP8_DYNAMIC", "expert_mode": "unpack", "split_gate_up": True,
        "transpose": False, **search,
    })
    validate_regions(regions)
    cfg = {"_regions": regions}
    weight = tensor_factory((4, 8), experts=2, pattern="zeros")
    weight[:] = torch.tensor([8.0, 1, 1, 1, 1, 1, 1, 1])
    plan = spec_plan_fn("model.experts.gate_up_proj", list(weight.shape), cfg, weight_map={})
    assert plan.meta["search"] == search
    assert len(plan.ops) == 4

    ctx = SimpleNamespace(transform_cfg=cfg, weight_map={},
                          bump=lambda *a: None, append=lambda *a: None)
    process, _ = plan_module.make_hooks(spec_plan_fn)
    outputs = dict(process(ctx, "a.safetensors", "model.experts.gate_up_proj", weight))

    assert calls == [search] * 4
    for op in plan.ops:
        input_view = plan_module.op_input_view(op, weight)
        expected_codes, expected_scale = real_weight_quant(input_view, "FP8_DYNAMIC", search)
        abs_codes, abs_scale = real_weight_quant(input_view, "FP8_DYNAMIC")
        out_name = op[1]
        torch.testing.assert_close(outputs[out_name].view(torch.uint8),
                                   expected_codes.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(outputs[f"{out_name}_scale"], expected_scale, rtol=0, atol=0)
        # Divisor 224 ties with absmax 448 at zero MSE and wins by first-improvement order.
        assert not torch.equal(expected_scale, abs_scale)


def _search_recipe():
    return {"quant_stage": {"quant_modifiers": {"GeneralQuantEngineModifier": {
        "primary_scheme": "FP8_DYNAMIC",
        "config_writer": "compressed_tensors",
        "regions": [
            {"name": "fp8", "match": "*.weight", "src": "NVFP4", "dst": "FP8_DYNAMIC",
             "scale_search": "mse", **GRID, "mse_refine_step": 0.25},
            {"name": "fallback", "match": "*"},
        ],
    }}}}


def test_retarget_engine_recipe_to_bf16_drops_search_fields():
    from qlean.core.auto_recipe import retarget_engine_recipe_to_bf16
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    recipe = _search_recipe()
    modifier = recipe["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    modifier.update(scale_search="mse", mse_divisor_min=4.0, mse_divisor_max=24.0,
                    mse_divisor_step=0.25, fp8_mse_divisor_min=224.0,
                    fp8_mse_divisor_max=448.0, fp8_mse_divisor_step=8.0,
                    fp8_mse_refine_step=0.25)

    assert retarget_engine_recipe_to_bf16(recipe) == 1

    for field in ("scale_search", "mse_divisor_min", "mse_divisor_max", "mse_divisor_step",
                  "fp8_mse_divisor_min", "fp8_mse_divisor_max", "fp8_mse_divisor_step",
                  "fp8_mse_refine_step"):
        assert field not in modifier
    region = modifier["regions"][0]
    assert region["dst"] == "bf16"
    for field in ("scale_search", "mse_divisor_min", "mse_divisor_max",
                  "mse_divisor_step", "mse_refine_step"):
        assert field not in region
    instance = GeneralQuantEngineModifier(**modifier)
    instance.on_initialize(None)


def test_update_scheme_drops_region_search_only_for_non_fp8_dst():
    from qlean.core.utils import update_scheme
    from qlean.modifiers_engine.generalQuantEngine.base import GeneralQuantEngineModifier

    def modifier_of(recipe):
        return recipe["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]

    rewritten = _search_recipe()
    update_scheme(rewritten, "W8A8")
    region = modifier_of(rewritten)["regions"][0]
    assert region["dst"] == "W8A8"
    assert "scale_search" not in region
    assert not any(key.startswith("mse_") for key in region)
    GeneralQuantEngineModifier(**modifier_of(rewritten)).on_initialize(None)

    preserved = _search_recipe()
    update_scheme(preserved, "FP8_DYNAMIC")
    region = modifier_of(preserved)["regions"][0]
    assert region["dst"] == "FP8_DYNAMIC"
    assert region["scale_search"] == "mse"
    assert region["mse_divisor_min"] == 224.0
    assert region["mse_refine_step"] == 0.25
    GeneralQuantEngineModifier(**modifier_of(preserved)).on_initialize(None)
