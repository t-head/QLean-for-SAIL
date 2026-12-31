# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for translation, legacy parameter semantics and the two explicit entries plus the automatic entry."""

from copy import deepcopy
import fnmatch
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def _checkpoint(root, shards, config):
    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    shards = shards if isinstance(shards, list) else [shards]
    mapping = {}
    for index, tensors in enumerate(shards):
        name = f"model-{index}.safetensors" if len(shards) > 1 else "model.safetensors"
        save_file(tensors, root / name)
        mapping.update({key: name for key in tensors})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    (root / "config.json").write_text(config if isinstance(config, str) else json.dumps(config))
    return root


@pytest.fixture
def source(tmp_path):
    import torch

    tensors = {
        "model.proj.weight": torch.ones((3, 8), dtype=torch.bfloat16),
        "model.proj.bias": torch.ones(3),
        "model.norm.weight": torch.ones(3, dtype=torch.bfloat16),
        "lm_head.weight": torch.ones((3, 8), dtype=torch.bfloat16),
        "model.embed_tokens.weight": torch.ones((8, 8), dtype=torch.bfloat16),
        "step": torch.tensor(2),
    }
    return _checkpoint(tmp_path / "source", tensors, '{"hidden_size": 8}')


@pytest.fixture
def recipe(recipe_factory):
    return recipe_factory(modifier="generalDay0Modifier", ignore=["re:.*lm_head", "model.embed_tokens", "re:absent"])


@pytest.mark.parametrize("scheme", ["W8A8", "FP8_BLOCK", "FP8_DYNAMIC", "MXFP4"])
def test_translation_matches_old_selection_and_does_not_mutate(source, recipe, scheme):
    recipe["quant_stage"]["quant_modifiers"]["generalDay0Modifier"]["scheme"] = scheme
    from qlean.core.legacy_compat import translate_legacy_recipe
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn

    before = deepcopy(recipe)
    snapshot = {p.name: p.read_bytes() for p in source.iterdir()}
    result, record = translate_legacy_recipe(recipe, source)
    params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    assert params["primary_scheme"] == scheme
    assert (params["scale_naming"], params["config_writer"], params["sglang_wa"]) == (
        "underscore", "compressed_tensors", scheme == "MXFP4")
    assert record["rule"] == f"general-bf16-regions-{scheme.lower()}-v2"
    assert record["ignore_patterns"] == ["re:.*lm_head", "model.embed_tokens", "re:absent"]
    assert record["layer_patterns"] == {}
    assert record["output_contract"] == {"kind": "general"}
    assert [r["name"] for r in record["region_summary"]] == [
        "legacy_experts", "legacy_ignore", "legacy_norm", "legacy_weights", "fallback"]
    for removed in ("quantized_tensors", "dequantized_only_tensors", "source_scales",
                    "ignore_matches", "empty_ignore_patterns", "layer_routing"):
        assert removed not in record
    assert record["chain"] == ["generalDay0Modifier"]
    assert [item["id"] for item in record["unsupported_chains"]] == []
    assert record["parameter_sources"] == {"scheme": "recipe", "ignore": "recipe"}
    assert set(record["normalized_params"]) <= set(record["parameter_sources"])
    cfg = {"_regions": params["regions"], "hidden_size": 8}
    assert spec_plan_fn("model.proj.weight", [3, 8], cfg).ops[0][:3] == ("quant", "model.proj.weight", scheme)
    for name in ("lm_head.weight", "model.norm.weight", "model.proj.bias", "step"):
        assert spec_plan_fn(name, [3, 8], cfg).ops[0][0] == "copy"
    assert recipe == before
    assert {p.name: p.read_bytes() for p in source.iterdir()} == snapshot
    params["regions"][0]["name"] = "changed"
    assert recipe == before


@pytest.mark.parametrize("name", ["x[0].weight", "x*?.weight", "re:x.weight", "x].weight"])
def test_exact_names_are_not_glob_patterns(name):
    from qlean.core.legacy_rules import literal_glob

    pattern = literal_glob(name)
    assert fnmatch.fnmatchcase(name, pattern)
    assert not fnmatch.fnmatchcase("x123.weight", pattern)
    assert not pattern.startswith("re:")


@pytest.mark.parametrize("pattern,param,tensor,expected", [
    ("model.mlp.gate", "weight", "model.mlp.gate.weight", True),
    ("model.mlp.gate", "weight", "model.mlp.gate.bias", False),
    ("model.mlp.gate", "weight", "model.mlp.gate.sub.weight", False),
    ("model.mlp.gate", "weight", "x.model.mlp.gate.weight", False),
    ("model.mlp.gate", None, "model.mlp.gate.weight", True),
    ("model.mlp.gate", None, "model.mlp.gate.bias", True),
    ("model.mlp.gate", None, "model.mlp.gate.gate_up_proj", True),
    ("model.mlp.gate", None, "model.mlp.gate.sub.weight", False),
    ("model[0]*.?gate", "weight", "model[0]*.?gate.weight", True),
    ("model[0]*.?gate", "weight", "model0abgate.weight", False),
    ("re:.*mlp\\.gate$", "weight", "model.layers.0.mlp.gate.weight", True),
    ("re:.*mlp\\.gate$", "weight", "model.layers.0.mlp.gate.bias", False),
    ("re:.*mlp\\.gate$", "weight", "model.layers.0.mlp.gate.up.weight", False),
    ("re:.*mlp\\.gate$", None, "model.layers.0.mlp.gate.gate_up_proj", True),
    ("re:(foo$|bar$)", "weight", "foo.weight", True),
    ("re:(foo$|bar$)", "weight", "bar.weight", True),
    ("re:(foo$|bar$)", "weight", "zfoo.weight", False),
    ("re:(foo$|bar$)", "weight", "foo.bias", False),
    ("re:.*\\$gate$", "weight", "model.$gate.weight", True),
    ("re:.*\\$gate$", "weight", "model.gate.weight", False),
    ("re:.*[$]gate$", "weight", "model.$gate.weight", True),
    ("re:.*[$]gate$", "weight", "model.gate.weight", False),
    ("re:.*mlp\\.gate\\Z", "weight", "model.mlp.gate.weight", True),
    ("re:.*mlp\\.gate\\Z", "weight", "model.mlp.gate.up.weight", False),
    ("re:.*weight", "weight", "model.proj.weight", False),
    ("re:.*weight", "weight", "model.weight.bias.weight", True),
    ("re:lm_head", "weight", "lm_head.weight", True),
    ("re:lm_head", "weight", "lm_head.extra.weight", True),
    ("re:lm_head", "weight", "x.lm_head.weight", False),
    ("re:foo|bar", "weight", "foo.weight", True),
    ("re:foo|bar", "weight", "foo.bias", False),
    ("re:foo(?!\\.)", "weight", "foo.weight", True),
    # Possessive quantifiers require Python 3.11+; the package also supports 3.10.
    pytest.param("re:.*+", "weight", "foo.weight", True,
                 marks=pytest.mark.skipif(sys.version_info < (3, 11),
                                          reason="possessive quantifiers need Python 3.11+")),
    ("re:(?:foo|bar)", "weight", "bar.weight", True),
])
def test_module_pattern_rewrite_matches_tensor_names(pattern, param, tensor, expected):
    from qlean.core.legacy_rules import _module_pattern_to_tensor_pattern
    from qlean.modifiers_engine._runtime.region_router import _match_single_pattern

    rewritten = _module_pattern_to_tensor_pattern(pattern, param=param)
    assert rewritten.startswith("modre:")
    assert _match_single_pattern(tensor, rewritten) is expected


@pytest.mark.parametrize("pattern,param", [("", "weight"), ("re:x", ""), ("re:x", ".weight")])
def test_module_pattern_rewrite_rejects_invalid_arguments(pattern, param):
    from qlean.core.legacy_rules import _module_pattern_to_tensor_pattern

    with pytest.raises(ValueError):
        _module_pattern_to_tensor_pattern(pattern, param=param)


@pytest.mark.parametrize("patch", [
    {"scheme": None}, {"scheme": "W8A8_BLOCK"}, {"scheme": {}},
    {"scheme": "INT8_W8A8"}, {"scheme": "BF16"},
    {"ignore": "lm_head"}, {"ignore": [1]}, {"ignore": ["re:["]},
    {"rotation": "hadamard"}, {"targets": ["Conv2d"]}, {"surprise": True},
    {"mxfp4_layers": ["a"]}, {"num_calibration_steps": 1},
])
def test_unsupported_params_fail_before_checkpoint_access(recipe, patch):
    from qlean.core.legacy_compat import translate_legacy_recipe

    recipe["quant_stage"]["quant_modifiers"]["generalDay0Modifier"].update(patch)
    with pytest.raises(ValueError, match="generalDay0Modifier"):
        translate_legacy_recipe(recipe, "/not/a/model")


def test_missing_scheme_is_not_invented(recipe):
    from qlean.core.legacy_compat import translate_legacy_recipe

    recipe["quant_stage"]["quant_modifiers"]["generalDay0Modifier"].pop("scheme")
    with pytest.raises(ValueError, match="scheme"):
        translate_legacy_recipe(recipe, "/not/a/model")


@pytest.mark.parametrize("chain", [
    ["fp8BasedDay0Modifier", "dequantModifier"],
    ["mixedPrecisionModifier", "generalDay0Modifier"],
    ["mixedPrecisionModifier", "GeneralQuantEngineModifier"],
    ["generalDay0Modifier", "GeneralQuantEngineModifier"],
])
def test_unsupported_chain_rejected_atomically(recipe, chain):
    from qlean.core.legacy_compat import translate_legacy_recipe

    recipe["quant_stage"]["quant_modifiers"] = {name: {} for name in chain}
    with pytest.raises(ValueError, match="does not support chain"):
        translate_legacy_recipe(recipe, "/not/a/model")


def test_cross_stage_is_not_fused(recipe):
    from qlean.core.legacy_compat import translate_legacy_recipe

    recipe["other_stage"] = deepcopy(recipe["quant_stage"])
    with pytest.raises(ValueError, match="does not support chain"):
        translate_legacy_recipe(recipe, "/not/a/model")


@pytest.mark.parametrize("defect", ["fp8-in-bf16", "missing-shard", "duplicate"])
def test_bad_source_rejected(source, recipe, defect):
    import torch
    from safetensors.torch import load_file, save_file
    from qlean.core.legacy_compat import translate_legacy_recipe
    from qlean.modifiers_engine._runtime.source_inspect import inspect_source_regions, read_source_index

    path = source / "model.safetensors"
    tensors = load_file(path)
    if defect == "fp8-in-bf16":
        tensors["model.proj.weight"] = tensors["model.proj.weight"].to(torch.float8_e4m3fn)
        tensors["model.proj.weight_scale_inv"] = torch.ones(1)
    elif defect == "duplicate":
        save_file({"model.proj.weight": tensors["model.proj.weight"]}, source / "extra.safetensors")
    save_file(tensors, path)
    mapping = {k: "missing.safetensors" if defect == "missing-shard" else path.name for k in tensors}
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    # Translation no longer reads the source; the engine source_inspect validates the source format before execution.
    result, _ = translate_legacy_recipe(recipe, source)
    params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    weight_map = read_source_index(str(source / "model.safetensors.index.json"))
    with pytest.raises((ValueError, FileNotFoundError)):
        inspect_source_regions(str(source), weight_map, params["regions"])


@pytest.mark.parametrize("param,shape,hidden,transpose,parts", [
    ("gate_up_proj", [2, 8, 6], 8, True, [("gate_proj", 3, 8), ("up_proj", 3, 8)]),
    ("gate_up_proj", [2, 6, 8], 8, False, [("gate_proj", 3, 8), ("up_proj", 3, 8)]),
    ("gate_up_proj", [2, 7, 8], 8, False, [("gate_proj", 3, 8), ("up_proj", 4, 8)]),
    ("down_proj", [2, 3, 8], 8, True, [("down_proj", 8, 3)]),
    ("down_proj", [2, 8, 3], 8, False, [("down_proj", 8, 3)]),
    ("gate_proj", [2, 3, 8], 8, True, [("gate_proj", 8, 3)]),
    ("up_proj", [2, 3, 8], 8, True, [("up_proj", 8, 3)]),
])
@pytest.mark.parametrize("scheme", ["W8A8", "FP8_BLOCK", "FP8_DYNAMIC", "MXFP4"])
def test_fused_expert_translation_matches_old_views_and_ignore(param, shape, hidden, transpose, parts, tmp_path, scheme):
    import torch
    from qlean.core.legacy_rules import general_quant_rule
    from qlean.core.legacy_outputs import finalize_legacy_config
    from qlean.modifiers_engine._runtime.region_router import PreparedRegionMatcher, spec_plan_fn
    from qlean.modifiers_engine._runtime.plan import op_input_view, op_output_names

    module = "model.layers.x[0].mlp.experts"
    name = f"{module}.{param}"
    params = {"scheme": scheme, "ignore": ["re:.*experts$", "kept", "re:absent"]}
    before = deepcopy(params)
    engine, record = general_quant_rule(params)
    assert params == before
    assert record["rule"] == f"general-bf16-regions-{scheme.lower()}-v2"
    assert record["ignore_patterns"] == params["ignore"]
    assert [r["name"] for r in record["region_summary"]] == [
        "legacy_experts", "legacy_ignore", "legacy_norm", "legacy_weights", "fallback"]
    assert "expert_tensors" not in record
    assert engine["scale_naming"] == "underscore"
    region = engine["regions"][0]
    assert (region["name"], region["expert_mode"], region["split_gate_up"],
            region["transpose"], region["optional"]) == (
        "legacy_experts", "unpack", True, "auto", True)
    cfg = {"_regions": engine["regions"], "hidden_size": hidden}
    matcher = PreparedRegionMatcher(engine["regions"])
    plan = spec_plan_fn(name, shape, cfg, matcher=matcher)
    weight = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape)
    expected_names = []
    for i in range(shape[0]):
        view = weight[i].t() if transpose else weight[i]
        offset = 0
        for role, rows, cols in parts:
            output = f"{module}.{i}.{role}.weight"
            expected_names.extend([output, output + "_scale"])
            op = plan.ops[i * len(parts) + parts.index((role, rows, cols))]
            assert (op[0], op[1], op[4], op[5]) == ("expert_quant", output, transpose, scheme)
            expected = view[offset:offset + rows] if param == "gate_up_proj" else view
            assert torch.equal(op_input_view(op, weight), expected)
            assert tuple(expected.shape) == (rows, cols)
            offset += rows
    assert [n for op in plan.ops for n in op_output_names(op)] == expected_names
    assert spec_plan_fn("kept.weight", [3, 8], cfg, matcher=matcher).ops == [("copy", "kept.weight")]
    path = tmp_path / "config.json"
    original = {"quantization_config": {"quant_method": "mxfp4" if scheme == "MXFP4" else "compressed-tensors"},
                "text_config": {"quantization_config": {}}}
    path.write_text(json.dumps(original))
    finalize_legacy_config(tmp_path, record)
    # The engine config of a quantization chain is kept as is; the legacy export layer no longer writes it back.
    assert json.loads(path.read_text()) == original



def test_native_recipe_needs_no_legacy_context(recipe_factory):
    from qlean.core.legacy_compat import translate_legacy_recipe

    recipe = recipe_factory()
    result, record = translate_legacy_recipe(recipe, None)
    assert result is recipe and record is None


def test_route_expansion_is_ordered_and_independent(recipe):
    from qlean.core.legacy_compat import expand_legacy_route

    before = deepcopy(recipe)
    result = expand_legacy_route(recipe, ("FP8", "INT8_W8A8"))
    mods = result["quant_stage"]["quant_modifiers"]
    assert list(mods) == ["dequantModifier", "fp8BasedDay0Modifier"]
    # Automatic routing leaves ignore only to the later fp8BasedDay0Modifier.
    assert "ignore" not in mods["dequantModifier"]
    assert mods["fp8BasedDay0Modifier"]["ignore"] == [
        "re:.*lm_head", "model.embed_tokens", "re:absent"]
    mods["fp8BasedDay0Modifier"]["ignore"].append("other")
    assert "ignore" not in mods["dequantModifier"]
    assert recipe == before


def test_route_expansion_keeps_ignore_for_other_chains():
    from qlean.core.legacy_compat import expand_legacy_route

    recipe = {"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "MXFP4", "ignore": ["lm_head"]}}}}
    result = expand_legacy_route(recipe, ("NVFP4", "MXFP4"))
    mods = result["quant_stage"]["quant_modifiers"]
    assert list(mods) == ["nvfp4DequantModifier", "nvfp4BasedMxfp4Day0Modifier"]
    assert mods["nvfp4DequantModifier"]["ignore"] == ["lm_head"]
    assert mods["nvfp4BasedMxfp4Day0Modifier"]["ignore"] == ["lm_head"]


@pytest.fixture
def factory_probe(monkeypatch):
    from qlean.modifiers import ModifierFactory

    monkeypatch.setattr(ModifierFactory, "_loaded", True)
    calls = []
    def create(name, **kwargs):
        calls.append(name)
        return type(name, (), {"params": kwargs})()
    monkeypatch.setattr(ModifierFactory, "create", create)
    return calls


@pytest.mark.parametrize("entry", ["day0", "custom", "auto"])
@pytest.mark.parametrize("scheme", ["W8A8", "FP8_BLOCK", "FP8_DYNAMIC", "MXFP4"])
def test_entry_translation_verify_metadata(source, recipe, tmp_path, monkeypatch, factory_probe, entry, scheme):
    recipe["quant_stage"]["quant_modifiers"]["generalDay0Modifier"]["scheme"] = scheme
    from qlean.args import ModelArguments
    from qlean.core import utils

    path = tmp_path / "Toy.yaml"
    path.write_text(json.dumps(recipe))
    args = ModelArguments("Toy", str(source), str(tmp_path / "out"),
                          recipe=None if entry == "auto" else str(path),
                          input_format="BF16", legacy_backend="engine", verify="bound")
    if entry == "auto":
        monkeypatch.setattr(utils, "resolve_recipe", lambda *a: path)
    else:
        # An explicit entry must not apply automatic routing or the CLI scheme.
        args.input_format, args.output_format = "FP8", "FP8_DYNAMIC"
    mods, meta = utils.get_modifiers_from_recipe("day0" if entry == "auto" else entry, args)
    assert factory_probe == ["GeneralQuantEngineModifier"]
    assert mods[0].params["verify"] == "bound"
    assert mods[0].params["primary_scheme"] == scheme
    assert mods[0].params["stage"] == mods[0].params["group"] == "quant"
    record = meta["legacy_compat"]
    assert record["original_recipe"] == recipe
    assert record["effective_recipe"] == meta["recipe_content"]
    assert record["cli_overrides"] == {"verify": "bound"}
    assert record["parameter_sources"]["scheme"] == "recipe"
    assert json.loads(path.read_text()) == recipe
    output = tmp_path / "out"
    output.mkdir()
    utils.save_qlean_metadata(str(output), args, **meta)
    assert json.loads((output / "qlean_config.json").read_text())["legacy_compat"] == record


@pytest.mark.parametrize("entry", ["auto", "recipe"])
def test_default_engine_translates_without_instantiating_old_modifiers(
        source, recipe, tmp_path, monkeypatch, factory_probe, entry):
    from qlean.args import ModelArguments
    from qlean.core import utils

    path = tmp_path / "Toy.yaml"
    path.write_text(json.dumps(recipe))
    args = ModelArguments("Toy", str(source), str(tmp_path / "out"),
                          recipe=None if entry == "auto" else str(path),
                          input_format="BF16")
    assert args.legacy_backend == "engine"
    if entry == "auto":
        monkeypatch.setattr(utils, "resolve_recipe", lambda *a: path)
    _, meta = utils.get_modifiers_from_recipe("day0", args)
    assert factory_probe == ["GeneralQuantEngineModifier"]
    assert meta["modifier_names"] == ["GeneralQuantEngineModifier"]
    record = meta["legacy_compat"]
    assert record["entry"] == ("automatic" if entry == "auto" else "explicit")
    assert record["chain"] == ["generalDay0Modifier"]
    assert [item["id"] for item in record["unsupported_chains"]] == []


def test_auto_fp8_chain_moves_ignore_to_quant_stage(
        source, recipe, tmp_path, monkeypatch, factory_probe):
    from qlean.args import ModelArguments
    from qlean.core import utils

    path = tmp_path / "Toy.yaml"
    path.write_text(json.dumps(recipe))
    monkeypatch.setattr(utils, "resolve_recipe", lambda *a: path)
    args = ModelArguments("Toy", str(source), str(tmp_path / "out"), input_format="FP8", legacy_backend="engine")
    _, meta = utils.get_modifiers_from_recipe("day0", args)
    assert factory_probe == ["GeneralQuantEngineModifier"]
    record = meta["legacy_compat"]
    assert record["chain"] == ["dequantModifier", "fp8BasedDay0Modifier"]
    assert record["rule"] == "fp8-block-2d-w8a8-chain-v1"
    expected_ignore = ["re:.*lm_head", "model.embed_tokens", "re:absent"]
    assert record["ignore_patterns"] == expected_ignore
    mods = record["expanded_recipe"]["quant_stage"]["quant_modifiers"]
    assert mods["dequantModifier"] == {"scheme": "W8A8"}
    assert mods["fp8BasedDay0Modifier"] == {"scheme": "W8A8", "ignore": expected_ignore}
    assert record["parameter_sources"] == {
        "dequantModifier": {"scheme": "recipe", "ignore": "legacy_default"},
        "fp8BasedDay0Modifier": {"scheme": "recipe", "ignore": "recipe"},
    }
    assert [r["name"] for r in record["region_summary"]] == [
        "legacy_ignore", "legacy_fp8_weights", "fallback"]


@pytest.mark.parametrize("missing_backend", [False, True], ids=["explicit-legacy", "missing-backend"])
def test_legacy_backend_skips_translation_without_changing_native_recipes(
        source, recipe, tmp_path, recipe_factory, factory_probe, missing_backend):
    from qlean.args import ModelArguments
    from qlean.core import utils

    path = tmp_path / "old.yaml"
    path.write_text(json.dumps(recipe))
    args = ModelArguments("Toy", str(source), str(tmp_path / "out"),
                          recipe=str(path), legacy_backend="legacy")
    if missing_backend:
        args = SimpleNamespace(**{k: v for k, v in vars(args).items() if k != "legacy_backend"})
        assert not hasattr(args, "legacy_backend")
    _, meta = utils.get_modifiers_from_recipe("day0", args)
    assert factory_probe == ["generalDay0Modifier"] and "legacy_compat" not in meta

    path.write_text(json.dumps(recipe_factory()))
    _, meta = utils.get_modifiers_from_recipe("day0", args)
    assert factory_probe == ["generalDay0Modifier", "GeneralQuantEngineModifier"]
    assert "legacy_compat" not in meta


@pytest.mark.parametrize("name", [
    "Qwen3-235B-A22B-Instruct-2507",
    "Qwen3-235B-A22B",
    "Qwen3-Coder-480B-A35B-Instruct",
    "Qwen3-VL-235B-A22B-Instruct",
])
def test_builtin_mixed_recipes_keep_postprocessor(name):
    import yaml
    from qlean.core.legacy_compat import translate_legacy_recipe

    path = (Path(__file__).resolve().parents[2] / "src/qlean/configs/day0"
            / f"{name}.yaml")
    recipe = yaml.safe_load(path.read_text())
    result, record = translate_legacy_recipe(
        recipe, "/not/a/model", route=("BF16", "INT8_W8A8"))
    original = recipe["quant_stage"]["quant_modifiers"]["mixedPrecisionModifier"]
    modifiers = result["quant_stage"]["quant_modifiers"]
    assert list(modifiers) == ["GeneralQuantEngineModifier", "mixedPrecisionModifier"]
    assert modifiers["GeneralQuantEngineModifier"]["primary_scheme"] == "W8A8"
    assert modifiers["mixedPrecisionModifier"] == original
    assert record["retained_modifiers"] == ["mixedPrecisionModifier"]


def test_default_preserves_native_engine_mixed_recipe(tmp_path, recipe_factory, factory_probe):
    from qlean.args import ModelArguments
    from qlean.core import utils

    recipe = recipe_factory()
    modifiers = recipe["quant_stage"]["quant_modifiers"]
    modifiers["mixedPrecisionModifier"] = {"layers": ["0"], "num_layers": 2}
    path = tmp_path / "native-mixed.yaml"
    path.write_text(json.dumps(recipe))
    args = ModelArguments(
        "Toy", str(tmp_path / "source"), str(tmp_path / "out"), recipe=str(path),
        mix_path=str(tmp_path / "mix"),
    )
    assert args.legacy_backend == "engine"

    _, meta = utils.get_modifiers_from_recipe("day0", args)

    assert factory_probe == meta["modifier_names"] == list(modifiers)
    assert meta["recipe_content"] == recipe
    assert "legacy_compat" not in meta


def test_engine_keeps_mixed_postprocessor(source, tmp_path, factory_probe):
    from qlean.args import ModelArguments
    from qlean.core import utils

    mixed = {"layers": ["0-1"], "num_layers": 2, "ifDebug": False}
    path = tmp_path / "mixed.yaml"
    path.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8", "ignore": []},
        "mixedPrecisionModifier": mixed,
    }}}))
    args = ModelArguments(
        "Toy", str(source), str(tmp_path / "out"), recipe=str(path),
        mix_path=str(tmp_path / "mix"), legacy_backend="engine",
    )
    mods, meta = utils.get_modifiers_from_recipe("day0", args)

    assert factory_probe == ["GeneralQuantEngineModifier", "mixedPrecisionModifier"]
    assert mods[0].params["primary_scheme"] == "W8A8"
    assert mods[1].params == {**mixed, "stage": "quant", "group": "quant"}
    record = meta["legacy_compat"]
    assert record["chain"] == ["generalDay0Modifier", "mixedPrecisionModifier"]
    assert record["retained_modifiers"] == ["mixedPrecisionModifier"]
    assert record["output_contract"] == {"kind": "mixed_precision_legacy_postprocess"}
    assert record["effective_recipe"]["quant_stage"]["quant_modifiers"][
        "mixedPrecisionModifier"] == mixed
    assert record["parameter_sources"] == {
        "generalDay0Modifier": {"scheme": "recipe", "ignore": "recipe"},
        "mixedPrecisionModifier": {key: "recipe" for key in mixed},
    }


def test_automatic_default_keeps_mixed_postprocessor(
        source, tmp_path, monkeypatch, factory_probe):
    from qlean.args import ModelArguments
    from qlean.core import utils

    path = tmp_path / "Toy.yaml"
    path.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8", "ignore": []},
        "mixedPrecisionModifier": {"layers": ["0"], "num_layers": 2},
    }}}))
    monkeypatch.setattr(utils, "resolve_recipe", lambda *args: path)
    args = ModelArguments(
        "Toy", str(source), str(tmp_path / "out"), input_format="BF16",
        output_format="INT8_W8A8", mix_path=str(tmp_path / "mix"),
    )
    mods, meta = utils.get_modifiers_from_recipe("day0", args)

    assert factory_probe == ["GeneralQuantEngineModifier", "mixedPrecisionModifier"]
    assert mods[0].params["primary_scheme"] == "W8A8"
    record = meta["legacy_compat"]
    assert record["entry"] == "automatic"
    assert record["cli_overrides"] == {}
    assert record["parameter_sources"]["generalDay0Modifier"]["scheme"] == "recipe"
    assert record["retained_modifiers"] == ["mixedPrecisionModifier"]


def test_explicit_legacy_keeps_mixed_recipe_on_old_modifiers(source, tmp_path, factory_probe):
    from qlean.args import ModelArguments
    from qlean.core import utils

    path = tmp_path / "mixed.yaml"
    path.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8"},
        "mixedPrecisionModifier": {"layers": ["0-1"], "num_layers": 2},
    }}}))
    args = ModelArguments("Toy", str(source), str(tmp_path / "out"),
                          recipe=str(path), legacy_backend="legacy")
    _, meta = utils.get_modifiers_from_recipe("day0", args)
    assert factory_probe == ["generalDay0Modifier", "mixedPrecisionModifier"]
    assert "legacy_compat" not in meta


def test_engine_runs_postprocessor_only_recipe_unchanged(source, tmp_path, factory_probe):
    from qlean.args import ModelArguments
    from qlean.core import utils

    mixed = {"layers": ["0-1"], "num_layers": 2}
    path = tmp_path / "mixed-only.yaml"
    path.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "mixedPrecisionModifier": mixed,
    }}}))
    args = ModelArguments(
        "Toy", str(source), str(tmp_path / "out"), recipe=str(path),
        mix_path=str(tmp_path / "mix"), legacy_backend="engine",
    )
    mods, meta = utils.get_modifiers_from_recipe("day0", args)

    assert factory_probe == ["mixedPrecisionModifier"]
    assert mods[0].params == {**mixed, "stage": "quant", "group": "quant"}
    assert "legacy_compat" not in meta


@pytest.mark.parametrize("target_kind", ["same", "inside-source", "parent", "symlink", "old-output"])
def test_unsafe_outputs_fail_before_factory(source, recipe, tmp_path, factory_probe, target_kind):
    from qlean.args import ModelArguments
    from qlean.core import utils

    targets = {"same": source, "inside-source": source / "out", "parent": source.parent,
               "symlink": tmp_path / "alias", "old-output": tmp_path / "old-output"}
    target = targets[target_kind]
    message = "not to contain each other"
    if target_kind == "symlink":
        target.symlink_to(source, target_is_directory=True)
    if target_kind == "old-output":
        target.mkdir()
        (target / "model.safetensors").write_bytes(b"legacy weights")
        message = "no engine fingerprint"
    path = tmp_path / "old.yaml"
    path.write_text(json.dumps(recipe))
    args = ModelArguments("Toy", str(source), str(target), recipe=str(path))
    with pytest.raises(ValueError, match=message):
        utils.get_modifiers_from_recipe("day0", args)
    assert not factory_probe
    if target_kind == "old-output":
        assert {p.name: p.read_bytes() for p in target.iterdir()} == {"model.safetensors": b"legacy weights"}


@pytest.mark.parametrize("scheme,output_format", [("FP8_BLOCK", "FP8_BLOCK"),
                                                  ("FP8_DYNAMIC", "FP8_DYNAMIC"), ("MXFP4", "MXFP4")])
def test_bf16_auto_cli_target_overrides_recipe_without_mutation(source, recipe, tmp_path, monkeypatch, factory_probe, scheme, output_format):
    from qlean.args import ModelArguments
    from qlean.core import utils

    path = tmp_path / "Toy.yaml"
    path.write_text(json.dumps(recipe))
    before = path.read_bytes()
    monkeypatch.setattr(utils, "resolve_recipe", lambda *a: path)
    args = ModelArguments("Toy", str(source), str(tmp_path / "out"), input_format="BF16",
                          output_format=output_format, legacy_backend="engine")
    mods, meta = utils.get_modifiers_from_recipe("day0", args)
    assert factory_probe == ["GeneralQuantEngineModifier"]
    assert mods[0].params["primary_scheme"] == scheme
    assert meta["legacy_compat"]["parameter_sources"]["scheme"] == "cli_output_format"
    assert path.read_bytes() == before and recipe["quant_stage"]["quant_modifiers"]["generalDay0Modifier"]["scheme"] == "W8A8"


def test_auto_default_output_does_not_override_recipe_scheme(source, recipe, tmp_path, monkeypatch, factory_probe):
    from qlean.args import ModelArguments
    from qlean.core import utils

    recipe["quant_stage"]["quant_modifiers"]["generalDay0Modifier"]["scheme"] = "FP8_BLOCK"
    path = tmp_path / "Toy.yaml"
    path.write_text(json.dumps(recipe))
    monkeypatch.setattr(utils, "resolve_recipe", lambda *a: path)
    args = ModelArguments("Toy", str(source), str(tmp_path / "out"), input_format="BF16", legacy_backend="engine")
    mods, _ = utils.get_modifiers_from_recipe("day0", args)
    assert factory_probe == ["GeneralQuantEngineModifier"]
    assert mods[0].params["primary_scheme"] == "FP8_BLOCK"


@pytest.mark.parametrize("failure", [False, True])
def test_legacy_config_export_is_atomic_and_preserves_nonquant_fields(tmp_path, monkeypatch, failure):
    from qlean.core import legacy_outputs

    source = tmp_path / "source"
    source.mkdir()
    original = {"hidden_size": 8, "sentinel": 42,
                "text_config": {"quantization_config": {"kept": True}},
                "quantization_config": {"quant_method": "fp8"}}
    (source / "config.json").write_text(json.dumps(original))
    output = tmp_path / "out"
    output.mkdir()
    contract = {"source_model": str(source), "output_contract": {"kind": "fp8_dequant"}}
    before = deepcopy(contract)
    expected = {k: v for k, v in original.items() if k != "quantization_config"}
    if failure:
        def fail(*args):
            raise OSError("publish failed for the test")
        monkeypatch.setattr(legacy_outputs.os, "replace", fail)
        with pytest.raises(OSError, match="publish failed for the test"):
            legacy_outputs.finalize_legacy_config(output, contract)
        assert not (output / "config.json").exists()
    else:
        legacy_outputs.finalize_legacy_config(output, contract)
        assert json.loads((output / "config.json").read_text()) == expected
    assert contract == before
    assert sorted(p.name for p in output.iterdir()) == (["config.json"] if not failure else [])


@pytest.fixture
def nvfp4_source(tmp_path):
    import torch

    tensors = {"model.proj.weight": torch.arange(48, dtype=torch.uint8).reshape(3, 16),
               "lm_head.weight": torch.zeros((2, 16), dtype=torch.uint8),
               "lm_head.bias": torch.ones(2, dtype=torch.bfloat16),
               "plain.weight": torch.ones((3, 32), dtype=torch.bfloat16),
               "model.proj.weight_scale": torch.ones((3, 2)).to(torch.float8_e4m3fn),
               "model.proj.weight_scale_2": torch.tensor(0.13, dtype=torch.float32),
               "lm_head.weight_scale": torch.ones((2, 2)).to(torch.float8_e4m3fn),
               "lm_head.weight_scale_2": torch.tensor(0.27, dtype=torch.float32)}
    config = {"hidden_size": 32, "quantization_config": {"old": True},
              "text_config": {"hidden_size": 32, "quantization_config": {"kept": True}}}
    return _checkpoint(tmp_path / "nvfp4-source", tensors, config)


@pytest.mark.parametrize("output_format", ["BF16", "MXFP4"])
@pytest.mark.parametrize("entry", ["day0", "custom", "auto"])
def test_nvfp4_both_chains_entry_plan_and_parameter_sources(nvfp4_source, tmp_path, monkeypatch, factory_probe, entry, output_format):
    import torch
    from qlean.args import ModelArguments
    from qlean.core import utils
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn, derive_filter_source_key

    monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.float32)
    mods = {"nvfp4DequantModifier": {"ignore": ["model.proj"]}}
    if output_format == "MXFP4":
        mods["nvfp4BasedMxfp4Day0Modifier"] = {"scheme": "MXFP4", "ignore": ["lm_head"]}
    recipe = tmp_path / "nvfp4.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": mods}}))
    if entry == "auto":
        recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {"generalDay0Modifier": {"scheme": "W8A8"}}}}))
        monkeypatch.setattr(utils, "resolve_recipe", lambda *a: recipe)
    before = recipe.read_bytes()
    source_before = {p.name: p.read_bytes() for p in nvfp4_source.iterdir()}
    args = ModelArguments("Toy", str(nvfp4_source), str(tmp_path / "out"),
                          recipe=None if entry == "auto" else str(recipe), input_format="NVFP4",
                          output_format=output_format, legacy_backend="engine", verify="off")
    _, meta = utils.get_modifiers_from_recipe("custom" if entry == "custom" else "day0", args)
    assert factory_probe == ["GeneralQuantEngineModifier"]
    record = meta["legacy_compat"]
    params = record["effective_recipe"]["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    weight_map = json.loads((nvfp4_source / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = {"_regions": params["regions"]}
    expected_op = "quant" if output_format == "MXFP4" else "cast"
    assert spec_plan_fn("model.proj.weight", [3, 16], cfg, weight_map).ops[0][0] == expected_op
    assert spec_plan_fn("plain.weight", [3, 32], cfg, weight_map).ops == [("copy", "plain.weight")]
    assert record["legacy_intermediate_dtype"] == "fp32"
    assert params["dequant_dtype"] == "bf16" and params["nvfp4_group_size"] == 16
    assert params["scale_naming"] == "underscore"
    expected_kind = "nvfp4_chain" if output_format == "MXFP4" else "nvfp4_dequant"
    expected_rule = ("nvfp4-packed-2d-mxfp4-chain-v1" if output_format == "MXFP4"
                     else "nvfp4-packed-2d-bf16-dequant-v1")
    assert record["output_contract"] == {"kind": expected_kind}
    assert record["rule"] == expected_rule
    for removed in ("quantized_tensors", "dequantized_only_tensors", "source_scales",
                    "ignore_matches", "empty_ignore_patterns", "consumed_source_tensors",
                    "layer_routing"):
        assert removed not in record
    keep_key = derive_filter_source_key(params["regions"])
    assert not keep_key("model.proj.weight_scale") and not keep_key("model.proj.weight_scale_2")
    if output_format == "MXFP4":
        assert record["parameter_sources"]["nvfp4BasedMxfp4Day0Modifier"]["scheme"] == (
            "cli_output_format" if entry == "auto" else "recipe")
        expected_ignore = [] if entry == "auto" else ["lm_head"]
        assert record["ignore_patterns"] == expected_ignore
        assert [r["name"] for r in record["region_summary"]] == (
            (["legacy_ignore"] if expected_ignore else []) +
            ["legacy_norm", "legacy_nvfp4_weights", "fallback"])
    else:
        assert params["primary_scheme"] is None
        assert record["ignore_patterns"] == []
        assert [r["name"] for r in record["region_summary"]] == [
            "legacy_nvfp4_dequant", "fallback"]
    assert recipe.read_bytes() == before
    assert source_before == {p.name: p.read_bytes() for p in nvfp4_source.iterdir()}


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_nvfp4_non_fp32_default_fails_without_reading_source(monkeypatch, dtype):
    import torch
    from qlean.core import legacy_compat

    monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.bfloat16 if dtype == "bf16" else torch.float16)
    with pytest.raises(ValueError, match="intermediate precision"):
        legacy_compat.translate_legacy_recipe({"quant_stage": {"quant_modifiers": {"nvfp4DequantModifier": {}}}}, "unused")


@pytest.mark.parametrize("scheme", ["W8A8", "FP8_BLOCK", "FP8_DYNAMIC", "MXFP4"])
def test_per_expert_2d_weights_use_same_target_without_unpack(scheme):
    from qlean.core.legacy_rules import general_quant_rule
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn

    name = "model.mlp.experts.0.down_proj.weight"
    engine, details = general_quant_rule({"scheme": scheme})
    assert details["rule"] == f"general-bf16-regions-{scheme.lower()}-v2"
    assert "expert_tensors" not in details
    assert spec_plan_fn(name, [128, 128], {"_regions": engine["regions"], "hidden_size": 8}).ops[0][:3] == (
        "quant", name, scheme)


@pytest.mark.parametrize("entry", ["day0", "custom"])
@pytest.mark.parametrize("scheme", ["W8A8", "FP8_BLOCK", "FP8_DYNAMIC"])
def test_fp8_explicit_entries_preserve_recipe_target(fp8_source, fp8_recipe, tmp_path, factory_probe, entry, scheme):
    from qlean.args import ModelArguments
    from qlean.core import utils

    fp8_recipe["quant_stage"]["quant_modifiers"]["fp8BasedDay0Modifier"]["scheme"] = scheme
    path = tmp_path / "old-fp8.yaml"
    path.write_text(json.dumps(fp8_recipe))
    args = ModelArguments("Toy", str(fp8_source), str(tmp_path / "out"), recipe=str(path),
                          input_format="BF16", output_format="MXFP4", legacy_backend="engine")
    mods, meta = utils.get_modifiers_from_recipe(entry, args)
    assert factory_probe == ["GeneralQuantEngineModifier"]
    assert mods[0].params["primary_scheme"] == scheme
    assert meta["legacy_compat"]["parameter_sources"]["fp8BasedDay0Modifier"]["scheme"] == "recipe"
    assert json.loads(path.read_text()) == fp8_recipe


@pytest.mark.parametrize("entry", ["day0", "custom", "auto"])
def test_fp8_pure_dequant_entry_and_plan_preserve_source_without_quant(fp8_source, tmp_path, monkeypatch, factory_probe, entry):
    from qlean.args import ModelArguments
    from qlean.core import utils
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn, derive_dequant_map, derive_filter_source_key

    recipe = {"quant_stage": {"quant_modifiers": {"dequantModifier": {"ignore": ["z", "re:absent"]}}}}
    if entry == "auto":
        recipe = {"quant_stage": {"quant_modifiers": {"generalDay0Modifier": {"scheme": "W8A8"}}}}
    path = tmp_path / "Toy.yaml"
    path.write_text(json.dumps(recipe))
    monkeypatch.setattr(utils, "resolve_recipe", lambda *a: path)
    before = {p.name: p.read_bytes() for p in fp8_source.iterdir()}
    args = ModelArguments("Toy", str(fp8_source), str(tmp_path / "out"),
                          recipe=None if entry == "auto" else str(path), input_format="FP8",
                          output_format="BF16", legacy_backend="engine")
    mods, meta = utils.get_modifiers_from_recipe("day0" if entry == "auto" else entry, args)
    params = mods[0].params
    assert factory_probe == ["GeneralQuantEngineModifier"]
    assert params["primary_scheme"] is None and params["config_writer"] == "none"
    assert params["dequant_dtype"] == "bf16"
    record = meta["legacy_compat"]
    assert record["rule"] == "fp8-block-2d-bf16-dequant-v1"
    assert record["output_contract"] == {"kind": "fp8_dequant"}
    expected_ignore = [] if entry == "auto" else ["z", "re:absent"]
    assert record["ignore_patterns"] == expected_ignore
    assert [r["name"] for r in record["region_summary"]] == (
        (["legacy_ignore"] if expected_ignore else []) +
        ["legacy_fp8_dequant", "fallback"])
    for removed in ("quantized_tensors", "dequantized_only_tensors", "source_scales",
                    "ignore_matches", "empty_ignore_patterns", "layer_routing"):
        assert removed not in record
    weight_map = json.loads((fp8_source / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = {"_regions": params["regions"]}
    assert spec_plan_fn("model.proj.weight", [129, 130], cfg, weight_map).ops == [
        ("cast", "model.proj.weight", "bf16")]
    assert spec_plan_fn("z.weight", [2, 8], cfg, weight_map).ops == [("copy", "z.weight")]
    derived = derive_dequant_map(params["regions"])
    assert derived["re:.*"] == "fp8_block" and derived["*"] is None
    filter_key = derive_filter_source_key(params["regions"])
    assert not filter_key("model.proj.weight_scale_inv") and filter_key("model.proj.weight")
    assert {p.name: p.read_bytes() for p in fp8_source.iterdir()} == before
    assert json.loads(path.read_text()) == recipe


def test_pure_dequant_covers_scaled_tensors_without_weight_suffix(tmp_path):
    import torch
    from qlean.core.legacy_rules import fp8_dequant_rule
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn, derive_dequant_map
    from qlean.modifiers_engine._runtime.source_inspect import inspect_source_regions

    # A scaled 3D fused expert has no .weight suffix; the has_source_scale gate, not the name, selects dequantization.
    tensors = {
        "model.layers.0.mlp.experts.gate_up_proj": torch.ones((2, 129, 130)).to(torch.float8_e4m3fn),
        "model.layers.0.mlp.experts.gate_up_proj_scale_inv": torch.ones((2, 2, 2)),
        "model.proj.weight": torch.ones((129, 130)).to(torch.float8_e4m3fn),
        "model.proj.weight_scale_inv": torch.ones((2, 2)),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }
    source = _checkpoint(tmp_path / "source", tensors, '{"hidden_size": 8}')
    engine, _ = fp8_dequant_rule({"ignore": []})
    weight_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = {"_regions": engine["regions"]}
    assert spec_plan_fn("model.layers.0.mlp.experts.gate_up_proj", [2, 129, 130], cfg, weight_map).ops == [
        ("cast", "model.layers.0.mlp.experts.gate_up_proj", "bf16")]
    assert spec_plan_fn("model.norm.weight", [8], cfg, weight_map).ops == [("copy", "model.norm.weight")]
    derived = derive_dequant_map(engine["regions"])
    assert derived["re:.*"] == "fp8_block" and derived["*"] is None
    # Source inspection rejected the fused expert before the match was widened.
    stats = inspect_source_regions(str(source), weight_map, engine["regions"])
    assert stats["legacy_fp8_dequant"]["count"] == 2


def test_fp8_chain_covers_scaled_tensors_without_weight_suffix(tmp_path):
    import torch
    from qlean.core.legacy_rules import fp8_quant_chain_rule
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn, derive_dequant_map
    from qlean.modifiers_engine._runtime.source_inspect import inspect_source_regions

    # The legacy FP8 chain requantizes any scaled tensor, not just .weight names.
    tensors = {
        "model.mlp.experts.gate_up_proj": torch.ones((129, 130)).to(torch.float8_e4m3fn),
        "model.mlp.experts.gate_up_proj_scale_inv": torch.ones((2, 2)),
        "model.proj.weight": torch.ones((129, 130)).to(torch.float8_e4m3fn),
        "model.proj.weight_scale_inv": torch.ones((2, 2)),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }
    source = _checkpoint(tmp_path / "source", tensors, '{"hidden_size": 8}')
    engine, _ = fp8_quant_chain_rule({}, {"scheme": "W8A8", "ignore": []})
    weight_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = {"_regions": engine["regions"]}
    # A scaled tensor without a .weight suffix is requantized, not sent to the BF16 fallback.
    assert spec_plan_fn("model.mlp.experts.gate_up_proj", [129, 130], cfg, weight_map).ops == [
        ("quant", "model.mlp.experts.gate_up_proj", "W8A8", None)]
    assert spec_plan_fn("model.norm.weight", [8], cfg, weight_map).ops == [("copy", "model.norm.weight")]
    derived = derive_dequant_map(engine["regions"])
    assert derived["re:.*"] == "fp8_block" and derived["*"] is None
    stats = inspect_source_regions(str(source), weight_map, engine["regions"])
    assert stats["legacy_fp8_weights"]["count"] == 2


@pytest.fixture
def int4_source(tmp_path):
    import torch

    tensors = {
        "model.layers.0.mlp.experts.0.up_proj.weight_packed": torch.zeros((2, 4), dtype=torch.int32),
        "model.layers.0.mlp.experts.0.up_proj.weight_scale": torch.ones((2, 1), dtype=torch.float32),
        "model.layers.0.mlp.experts.0.up_proj.weight_shape": torch.tensor([2, 32], dtype=torch.int32),
        "model.layers.0.self_attn.q_proj.weight": torch.ones((2, 32), dtype=torch.bfloat16),
        "lm_head.weight": torch.ones((2, 32), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(32, dtype=torch.bfloat16),
    }
    return _checkpoint(tmp_path / "int4-source", tensors, '{"hidden_size": 32}')


def test_int4_general_chain_translation_and_plan(int4_source):
    from qlean.core.legacy_compat import translate_legacy_recipe
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn
    from qlean.modifiers_engine._runtime.source_inspect import inspect_source_regions

    recipe = {"quant_stage": {"quant_modifiers": {
        "int4DequantModifier": {},
        "generalDay0Modifier": {"scheme": "W8A8", "ignore": ["lm_head", "re:absent"]}}}}
    before = deepcopy(recipe)
    snapshot = {p.name: p.read_bytes() for p in int4_source.iterdir()}
    result, record = translate_legacy_recipe(recipe, int4_source)
    params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    assert record["chain"] == ["int4DequantModifier", "generalDay0Modifier"]
    assert record["rule"] == "int4-general-regions-w8a8-v1"
    assert record["ignore_patterns"] == ["lm_head", "re:absent"]
    assert record["layer_patterns"] == {}
    assert record["output_contract"] == {"kind": "general"}
    assert record["parameter_sources"] == {
        "int4DequantModifier": {},
        "generalDay0Modifier": {"scheme": "recipe", "ignore": "recipe"}}
    assert (params["primary_scheme"], params["dequant_dtype"], params["int4_group_size"]) == (
        "W8A8", "bf16", 32)
    assert (params["scale_naming"], params["config_writer"], params["sglang_wa"]) == (
        "underscore", "compressed_tensors", False)
    weight_map = json.loads((int4_source / "model.safetensors.index.json").read_text())["weight_map"]
    report = inspect_source_regions(str(int4_source), weight_map, params["regions"])
    assert report["legacy_int4_weights"]["quant"] == 1
    cfg = {"scale_naming": params["scale_naming"], "_regions": params["regions"], "hidden_size": 32}
    assert spec_plan_fn("model.layers.0.mlp.experts.0.up_proj.weight_packed", [2, 4],
                        cfg, weight_map).ops[0][:3] == (
        "quant", "model.layers.0.mlp.experts.0.up_proj.weight", "W8A8")
    assert spec_plan_fn("lm_head.weight", [2, 32], cfg, weight_map).ops == [("copy", "lm_head.weight")]
    assert spec_plan_fn("model.norm.weight", [32], cfg, weight_map).ops == [("copy", "model.norm.weight")]
    assert recipe == before
    assert snapshot == {p.name: p.read_bytes() for p in int4_source.iterdir()}


@pytest.fixture
def fp8_general_source(tmp_path):
    import torch

    def fp8_weight():
        return torch.ones((2, 32)).to(torch.float8_e4m3fn)
    tensors = {
        "model.layers.0.block_sparse_moe.experts.0.w1.weight": fp8_weight(),
        "model.layers.0.block_sparse_moe.experts.0.w1.weight_scale_inv": torch.ones((1, 1)),
        "model.layers.0.self_attn.q_proj.weight": fp8_weight(),
        "model.layers.0.self_attn.q_proj.weight_scale_inv": torch.ones((1, 1)),
        "model.layers.0.block_sparse_moe.gate.weight": fp8_weight(),
        "model.layers.0.block_sparse_moe.gate.weight_scale_inv": torch.ones((1, 1)),
        "model.layers.0.mlp.down_proj.weight": torch.ones((2, 32), dtype=torch.bfloat16),
        "lm_head.weight": torch.ones((2, 32), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(32, dtype=torch.bfloat16),
    }
    return _checkpoint(tmp_path / "fp8-general-source", tensors, '{"hidden_size": 32}')


def test_fp8_general_chain_translation_and_plan(fp8_general_source):
    from qlean.core.legacy_compat import translate_legacy_recipe
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn
    from qlean.modifiers_engine._runtime.source_inspect import inspect_source_regions

    recipe = {"quant_stage": {"quant_modifiers": {
        "dequantModifier": {},
        "generalDay0Modifier": {
            "scheme": "MXFP4",
            "ignore": ["re:.*lm_head", "re:.*gate.*"],
            "fp8_channelwise_layers": ["re:.*self_attn.*"],
            "mxfp4_layers": ["re:.*block_sparse_moe.experts.*"]}}}}
    before = deepcopy(recipe)
    snapshot = {p.name: p.read_bytes() for p in fp8_general_source.iterdir()}
    result, record = translate_legacy_recipe(recipe, fp8_general_source)
    params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    assert record["chain"] == ["dequantModifier", "generalDay0Modifier"]
    assert record["rule"] == "fp8-general-mixed-mxfp4-v1"
    assert record["ignore_patterns"] == ["re:.*lm_head", "re:.*gate.*"]
    assert record["layer_patterns"] == {
        "fp8_channelwise_layers": ["re:.*self_attn.*"],
        "mxfp4_layers": ["re:.*block_sparse_moe.experts.*"]}
    assert record["output_contract"] == {"kind": "general"}
    assert record["parameter_sources"] == {
        "dequantModifier": {"ignore": "legacy_default"},
        "generalDay0Modifier": {"scheme": "recipe", "ignore": "recipe",
                               "fp8_channelwise_layers": "recipe", "mxfp4_layers": "recipe"}}
    assert (params["primary_scheme"], params["dequant_dtype"], params["dequant_block_size"]) == (
        "MXFP4", "bf16", 128)
    assert (params["scale_naming"], params["config_writer"], params["sglang_wa"]) == (
        "underscore", "compressed_tensors", True)
    weight_map = json.loads((fp8_general_source / "model.safetensors.index.json").read_text())["weight_map"]
    report = inspect_source_regions(str(fp8_general_source), weight_map, params["regions"])
    assert report["legacy_fp8_mxfp4"]["quant"] == 1
    assert report["legacy_fp8_channelwise"]["quant"] == 1
    assert report["legacy_fp8_ignore"]["dst"] == "bf16"
    cfg = {"scale_naming": params["scale_naming"], "_regions": params["regions"],
           "hidden_size": 32, "dequant_block_size": params["dequant_block_size"]}
    expert = "model.layers.0.block_sparse_moe.experts.0.w1.weight"
    assert spec_plan_fn(expert, [2, 32], cfg, weight_map).ops == [("quant", expert, "MXFP4", None)]
    attn = "model.layers.0.self_attn.q_proj.weight"
    assert spec_plan_fn(attn, [2, 32], cfg, weight_map).ops == [("quant", attn, "FP8_DYNAMIC", None)]
    gate = "model.layers.0.block_sparse_moe.gate.weight"
    assert spec_plan_fn(gate, [2, 32], cfg, weight_map).ops == [("cast", gate, "bf16")]
    assert spec_plan_fn("lm_head.weight", [2, 32], cfg, weight_map).ops == [("copy", "lm_head.weight")]
    assert spec_plan_fn("model.layers.0.mlp.down_proj.weight", [2, 32], cfg, weight_map).ops == [
        ("copy", "model.layers.0.mlp.down_proj.weight")]
    assert recipe == before
    assert snapshot == {p.name: p.read_bytes() for p in fp8_general_source.iterdir()}


def test_fp8_general_chain_rejects_nonempty_dequant_ignore():
    from qlean.core.legacy_compat import translate_legacy_recipe

    recipe = {"quant_stage": {"quant_modifiers": {
        "dequantModifier": {"ignore": ["lm_head"]},
        "generalDay0Modifier": {"scheme": "MXFP4"}}}}
    with pytest.raises(ValueError, match=r"dequantModifier\.ignore"):
        translate_legacy_recipe(recipe, "/not/a/model")


@pytest.fixture
def fp8_source(tmp_path):
    import torch

    shards = [{
        "model.proj.weight": torch.ones((129, 130)).to(torch.float8_e4m3fn),
        "lm_head.weight": torch.ones((2, 8)).to(torch.float8_e4m3fn),
        "z.weight": torch.ones((2, 8), dtype=torch.bfloat16),
    }, {
        "model.proj.weight_scale_inv": torch.ones((2, 2)),
        "lm_head.weight_scale_inv": torch.ones((1, 1), dtype=torch.bfloat16),
        "a.weight": torch.ones((2, 8), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }]
    config = {"hidden_size": 8,
              "text_config": {"hidden_size": 8, "quantization_config": {"old": True}}}
    return _checkpoint(tmp_path / "fp8-source", shards, config)


@pytest.fixture
def fp8_recipe():
    return {"quant_stage": {"quant_modifiers": {
        "dequantModifier": {"ignore": []},
        "fp8BasedDay0Modifier": {"scheme": "W8A8", "ignore": ["lm_head", "re:absent"]},
    }}}


@pytest.mark.parametrize("scheme", ["W8A8", "FP8_BLOCK", "FP8_DYNAMIC"])
def test_fp8_chain_joint_translation_is_pure(fp8_source, fp8_recipe, factory_probe, scheme):
    fp8_recipe["quant_stage"]["quant_modifiers"]["fp8BasedDay0Modifier"]["scheme"] = scheme
    from qlean.core.legacy_compat import translate_legacy_recipe
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn

    before = deepcopy(fp8_recipe)
    snapshot = {p.name: p.read_bytes() for p in fp8_source.iterdir()}
    result, record = translate_legacy_recipe(fp8_recipe, fp8_source)
    params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    assert params["dequant_dtype"] == "bf16" and params["dequant_block_size"] == 128
    assert record["rule"] == f"fp8-block-2d-{scheme.lower()}-chain-v1"
    assert record["output_contract"] == {"kind": "fp8_chain"}
    assert record["ignore_patterns"] == ["lm_head", "re:absent"]
    for removed in ("quantized_tensors", "dequantized_only_tensors", "source_scales",
                    "ignore_matches", "empty_ignore_patterns", "layer_routing"):
        assert removed not in record
    assert record["parameter_sources"]["fp8BasedDay0Modifier"]["scheme"] == "recipe"
    weight_map = json.loads((fp8_source / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = {"scale_naming": params["scale_naming"], "_regions": params["regions"]}
    assert params["primary_scheme"] == scheme
    # Translation does not scan the source; scale naming is decided at runtime by auto from the source scale suffix (here weight_scale_inv -> underscore).
    assert params["scale_naming"] == "auto"
    assert spec_plan_fn("model.proj.weight", [129, 130], cfg, weight_map).ops[0][:3] == (
        "quant", "model.proj.weight", scheme)
    assert spec_plan_fn("lm_head.weight", [2, 8], cfg, weight_map).ops[0] == (
        "cast", "lm_head.weight", "bf16")
    assert spec_plan_fn("z.weight", [2, 8], cfg, weight_map).ops[0] == ("copy", "z.weight")
    assert fp8_recipe == before and not factory_probe
    assert snapshot == {p.name: p.read_bytes() for p in fp8_source.iterdir()}


def test_fp8_chain_dot_scale_naming_follows_source(tmp_path):
    """When the source scale uses xxx.scale the legacy chain writes dot naming; the engine must follow it and must not hardcode underscore."""
    import torch
    from qlean.core.legacy_compat import translate_legacy_recipe

    root = _checkpoint(tmp_path / "dot-source", {
        "model.proj.weight": torch.ones((129, 130)).to(torch.float8_e4m3fn),
        "model.proj.scale": torch.ones((2, 2)),
    }, {"hidden_size": 8, "text_config": {"hidden_size": 8, "quantization_config": {"old": True}}})
    recipe = {"quant_stage": {"quant_modifiers": {
        "dequantModifier": {"ignore": []},
        "fp8BasedDay0Modifier": {"scheme": "W8A8", "ignore": []},
    }}}
    from qlean.modifiers_engine._runtime.region_router import spec_plan_fn

    result, record = translate_legacy_recipe(recipe, root)
    params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    assert params["scale_naming"] == "auto"
    assert record["rule"] == "fp8-block-2d-w8a8-chain-v1"
    assert record["output_contract"] == {"kind": "fp8_chain"}
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = {"scale_naming": params["scale_naming"], "_regions": params["regions"]}
    assert spec_plan_fn("model.proj.weight", [129, 130], cfg, weight_map).ops == [
        ("quant", "model.proj.weight", "W8A8", "model.proj.scale")]


@pytest.mark.parametrize("modifier,patch,expect", [
    ("dequantModifier", {"ignore": ["lm_head"]}, r"dequantModifier\.ignore"),
    ("dequantModifier", {"ignore": None}, r"dequantModifier\.ignore"),
    ("dequantModifier", {"unknown": True}, "dequantModifier unsupported parameters"),
    ("dequantModifier", {"scheme": "MXFP4"}, r"dequantModifier\.scheme"),
    ("dequantModifier", {"targets": ["Conv1D"]}, r"dequantModifier\.targets only accepts the routing default"),
    ("fp8BasedDay0Modifier", {"scheme": None}, r"fp8BasedDay0Modifier\.scheme must be explicitly set"),
    ("fp8BasedDay0Modifier", {"ignore": ["re:["]}, r"fp8BasedDay0Modifier\.ignore invalid regex"),
    # rotation is not accepted even with its default value in the joint FP8 chain, so it takes the unknown branch, not the default-value branch.
    ("fp8BasedDay0Modifier", {"rotation": None}, "fp8BasedDay0Modifier unsupported parameters"),
])
def test_fp8_invalid_parameters_fail_before_source_access(fp8_recipe, modifier, patch, expect):
    """Assert on the specific field, so a source-read failure is not mistaken for passing parameter validation."""
    from qlean.core.legacy_compat import translate_legacy_recipe

    fp8_recipe["quant_stage"]["quant_modifiers"][modifier].update(patch)
    with pytest.raises(ValueError, match=expect):
        translate_legacy_recipe(fp8_recipe, "/not/a/model")


def test_fp8_chain_source_scale_contract_is_delegated_to_engine(fp8_source):
    from qlean.core.legacy_compat import translate_legacy_recipe
    from qlean.modifiers_engine._runtime.source_inspect import inspect_source_regions, read_source_index

    recipe = {"quant_stage": {"quant_modifiers": {
        "dequantModifier": {"ignore": []},
        "fp8BasedDay0Modifier": {"scheme": "W8A8", "ignore": []}}}}
    result, record = translate_legacy_recipe(recipe, fp8_source)
    params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
    assert params["scale_naming"] == "auto"
    assert record["region_summary"][-2]["when"] == "has_source_scale"
    # A source FP8 weight without a scale is no longer checked per tensor at translation time; the engine source_inspect rejects it.
    weight_map = read_source_index(str(fp8_source / "model.safetensors.index.json"))
    weight_map = {k: v for k, v in weight_map.items() if k != "model.proj.weight_scale_inv"}
    with pytest.raises(ValueError, match="falls into src=bf16"):
        inspect_source_regions(str(fp8_source), weight_map, params["regions"])


def test_fp8_chain_cannot_cross_groups(fp8_recipe):
    from qlean.core.legacy_compat import translate_legacy_recipe

    mods = fp8_recipe["quant_stage"]["quant_modifiers"]
    fp8_recipe["quant_stage"]["other_modifiers"] = {"fp8BasedDay0Modifier": mods.pop("fp8BasedDay0Modifier")}
    with pytest.raises(ValueError, match="does not support chain"):
        translate_legacy_recipe(fp8_recipe, "/not/a/model")


@pytest.mark.parametrize("scheme,output_format", [("W8A8", "INT8_W8A8"), ("FP8_BLOCK", "FP8_BLOCK"),
                                                  ("FP8_DYNAMIC", "FP8_DYNAMIC")])
def test_fp8_auto_route_preserves_empty_dequant_ignore(fp8_source, tmp_path, monkeypatch, factory_probe, scheme, output_format):
    from qlean.args import ModelArguments
    from qlean.core import utils

    path = tmp_path / "Toy.yaml"
    path.write_text(json.dumps({"quant_stage": {"quant_modifiers": {"generalDay0Modifier": {"scheme": "W8A8"}}}}))
    monkeypatch.setattr(utils, "resolve_recipe", lambda *a: path)
    args = ModelArguments("Toy", str(fp8_source), str(tmp_path / "out"), input_format="FP8",
                          output_format=output_format, legacy_backend="engine", verify="bound")
    mods, meta = utils.get_modifiers_from_recipe("day0", args)
    assert factory_probe == ["GeneralQuantEngineModifier"]
    assert mods[0].params["verify"] == "bound"
    record = meta["legacy_compat"]
    assert mods[0].params["primary_scheme"] == scheme
    assert record["inactive_dequant_parameters"] == {"scheme": scheme}
    assert record["parameter_sources"]["fp8BasedDay0Modifier"]["scheme"] == (
        "recipe" if output_format == "INT8_W8A8" else "cli_output_format")
    assert record["parameter_sources"]["dequantModifier"]["ignore"] == "legacy_default"
    assert mods[0].params["scale_naming"] == "auto"
    assert record["rule"] == f"fp8-block-2d-{scheme.lower()}-chain-v1"
    assert record["output_contract"] == {"kind": "fp8_chain"}
    assert record["ignore_patterns"] == []
    assert [r["name"] for r in record["region_summary"]] == [
        "legacy_fp8_weights", "fallback"]


@pytest.mark.parametrize("kind", [
    "general", "fp8_chain", "nvfp4_chain", "mixed_precision_legacy_postprocess",
])
def test_quant_chain_finalize_keeps_engine_config(tmp_path, kind):
    from qlean.core import legacy_outputs

    engine_config = {"hidden_size": 8, "text_config": {"hidden_size": 8},
                     "quantization_config": {"ignore": ["model.norm"], "config_groups": {"W8A8": {}}}}
    contract = {"output_contract": {"kind": kind}, "config_ignore": ["z"]}
    before = deepcopy((engine_config, contract))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(engine_config))
    legacy_outputs.finalize_legacy_config(tmp_path, contract)
    assert json.loads(path.read_text()) == engine_config
    assert (engine_config, contract) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]
