# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pattern-rule and config-contract tests; it does not replace real dependencies, the engine plan or CLI numeric comparison."""

from copy import deepcopy
import fnmatch
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


# Markers are optional so these files also run under plain unittest.
try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = [pytest.mark.unit, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
GENERAL = ("W8A8", "FP8_BLOCK", "FP8_DYNAMIC", "MXFP4")
FP8 = ("W8A8", "FP8_BLOCK", "FP8_DYNAMIC")
FAKE_TORCH = SimpleNamespace(float32="fp32", get_default_dtype=lambda: "fp32")
NVFP4_SKIP_SUFFIXES = ("input_scale", "weight_scale", "weight_scale_2",
                      "q_scale", "k_scale", "v_scale")


def load(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem + "_format_rules", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pattern_matches(pattern, name):
    if pattern.startswith("modre:"):
        _, param, regex = pattern.split(":", 2)
        module, dot, last = name.rpartition(".")
        if not dot or (param and last != param):
            return False
        return re.match(regex, module) is not None
    if pattern.startswith("re:"):
        return re.match(pattern[3:], name) is not None
    return fnmatch.fnmatchcase(name, pattern)


def region_matches(region, name):
    patterns = region["match"]
    patterns = patterns if isinstance(patterns, list) else [patterns]
    return any(pattern_matches(pattern, name) for pattern in patterns)


def first_matching_region(regions, name):
    for region in regions:
        if region_matches(region, name):
            return region
    return None


class LegacyFormatRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = load("src/qlean/core/legacy_rules.py")
        cls.outputs = load("src/qlean/core/legacy_outputs.py")
        cls.audit = load("tests/compat/compare_checkpoints.py")

    def general(self, params):
        return self.rules.general_quant_rule(params)

    def fp8(self, dequant, quant):
        return self.rules.fp8_quant_chain_rule(dequant, quant)

    def int4(self, dequant, quant):
        return self.rules.int4_general_chain_rule(dequant, quant)

    def fp8_general(self, dequant, quant):
        return self.rules.fp8_general_chain_rule(dequant, quant)

    def dequant(self, params):
        return self.rules.fp8_dequant_rule(params)

    def inventories(self):
        source = {name: self.audit.TensorBytes(ROOT / "unused-header-only", info["dtype"],
                                              tuple(info["shape"]), 0, info["size"])
                  for name, info in self.tensors().items()}
        output = {name: (self.audit.TensorBytes(entry.path, "BF16", entry.shape, entry.offset, 2 * entry.size)
                         if entry.dtype == "F8_E4M3" else entry)
                  for name, entry in source.items()
                  if not name.endswith(("_scale_inv", ".scale"))}
        return source, output

    def tensors(self, naming="underscore"):
        suffix = (lambda name: name + "_scale_inv") if naming == "underscore" else (
            lambda name: name.removesuffix(".weight") + ".scale")
        result = {"model.proj.weight": {"dtype": "F8_E4M3", "shape": [129, 130], "size": 16770},
                  "lm_head.weight": {"dtype": "F8_E4M3", "shape": [2, 8], "size": 16},
                  "z.weight": {"dtype": "BF16", "shape": [2, 8], "size": 32},
                  "a.weight": {"dtype": "BF16", "shape": [2, 8], "size": 32}}
        for name, shape in (("model.proj.weight", [2, 2]), ("lm_head.weight", [1, 1])):
            result[suffix(name)] = {"dtype": "F32", "shape": shape, "size": 4 * shape[0] * shape[1]}
        return result

    def test_general_all_targets_emit_pattern_regions_and_ignore(self):
        for scheme in GENERAL:
            with self.subTest(scheme=scheme):
                params = {"scheme": scheme, "ignore": ["lm_head", "absent"]}
                before = deepcopy(params)
                engine, details = self.general(params)
                self.assertEqual((engine["primary_scheme"], engine["scale_naming"]), (scheme, "underscore"))
                self.assertEqual(engine["config_writer"], "compressed_tensors")
                self.assertEqual(engine["sglang_wa"], scheme == "MXFP4")
                self.assertEqual([r["name"] for r in engine["regions"]],
                                 ["legacy_experts", "legacy_ignore", "legacy_norm",
                                  "legacy_weights", "fallback"])
                experts = engine["regions"][0]
                self.assertEqual((experts["src"], experts["dst"], experts["expert_mode"],
                                  experts["split_gate_up"], experts["transpose"], experts["optional"]),
                                 ("bf16", scheme, "unpack", True, "auto", True))
                self.assertTrue(region_matches(experts, "model.mlp.experts.gate_up_proj"))
                self.assertTrue(region_matches(experts, "model.mlp.experts.down_proj"))
                self.assertFalse(region_matches(experts, "model.mlp.experts.0.down_proj.weight"))
                ignore = engine["regions"][1]
                self.assertEqual((ignore["src"], ignore.get("dst"), ignore["optional"]), ("bf16", None, True))
                self.assertTrue(region_matches(ignore, "lm_head.weight"))
                self.assertTrue(region_matches(ignore, "lm_head.bias"))
                self.assertFalse(region_matches(ignore, "model.lm_head.weight"))
                norm = engine["regions"][2]
                self.assertEqual((norm["src"], norm.get("dst"), norm["optional"]), ("bf16", None, True))
                self.assertTrue(region_matches(norm, "model.norm.weight"))
                self.assertFalse(region_matches(norm, "model.norm.bias"))
                weights = engine["regions"][3]
                self.assertEqual((weights["src"], weights["dst"], weights.get("optional", False)),
                                 ("bf16", scheme, False))
                self.assertTrue(region_matches(weights, "model.proj.weight"))
                self.assertTrue(region_matches(weights, "model.mlp.experts.0.down_proj.weight"))
                self.assertFalse(region_matches(weights, "model.proj.bias"))
                self.assertEqual(engine["regions"][-1],
                                 {"name": "fallback", "match": "*", "when": "always", "src": "bf16"})
                self.assertEqual(details["rule"], f"general-bf16-regions-{scheme.lower()}-v2")
                self.assertEqual(details["normalized_params"], params)
                self.assertEqual(details["ignore_patterns"], ["lm_head", "absent"])
                self.assertEqual(details["layer_patterns"], {})
                self.assertEqual([r["name"] for r in details["region_summary"]],
                                 ["legacy_experts", "legacy_ignore", "legacy_norm",
                                  "legacy_weights", "fallback"])
                self.assertEqual(details["output_contract"], {"kind": "general"})
                self.assertEqual(params, before)

    def test_general_experts_region_precedes_ignore_and_norm(self):
        engine, _ = self.general({"scheme": "W8A8", "ignore": ["model.mlp.experts"]})
        self.assertEqual([r["name"] for r in engine["regions"]][:3],
                         ["legacy_experts", "legacy_ignore", "legacy_norm"])
        # The legacy expert branch is evaluated before the ignore skip: an expert that matches ignore is still quantized by the expert region.
        region = first_matching_region(engine["regions"], "model.mlp.experts.gate_up_proj")
        self.assertEqual((region["name"], region["dst"]), ("legacy_experts", "W8A8"))

    def test_general_layer_lists_emit_ordered_mxfp4_regions(self):
        params = {"scheme": "MXFP4", "fp8_blockwise_layers": ["block"],
                  "fp8_channelwise_layers": ["channel"], "mxfp4_layers": ["four"]}
        engine, details = self.general(params)
        self.assertEqual([r["name"] for r in engine["regions"]],
                         ["legacy_experts", "legacy_norm", "legacy_blockwise",
                          "legacy_channelwise", "legacy_mxfp4", "fallback"])
        expected = (("legacy_blockwise", "FP8_BLOCK", "block.weight"),
                    ("legacy_channelwise", "FP8_DYNAMIC", "channel.weight"),
                    ("legacy_mxfp4", "MXFP4", "four.weight"))
        by_name = {r["name"]: r for r in engine["regions"]}
        for name, dst, sample in expected:
            region = by_name[name]
            self.assertEqual((region["src"], region["dst"], region["optional"]),
                             ("bf16", dst, True))
            self.assertTrue(region_matches(region, sample))
            self.assertFalse(region_matches(region, sample.replace(".weight", ".bias")))
            self.assertFalse(region_matches(region, sample.replace(".weight", ".sub.weight")))
        self.assertEqual(details["rule"], "general-bf16-mixed-mxfp4-v2")
        self.assertEqual(details["layer_patterns"],
                         {"fp8_blockwise_layers": ["block"],
                          "fp8_channelwise_layers": ["channel"],
                          "mxfp4_layers": ["four"]})
        self.assertEqual(details["normalized_params"], {**params, "ignore": []})
        self.assertEqual(details["output_contract"], {"kind": "general"})

    def test_general_mxfp4_empty_layer_list_defaults_to_mxfp4_region(self):
        params = {"scheme": "MXFP4", "fp8_blockwise_layers": ["block"], "mxfp4_layers": []}
        engine, details = self.general(params)
        names = [r["name"] for r in engine["regions"]]
        self.assertEqual(names, ["legacy_experts", "legacy_norm",
                                 "legacy_blockwise", "legacy_mxfp4_default", "fallback"])
        default = engine["regions"][-2]
        self.assertEqual((default["src"], default["dst"], default["optional"]),
                         ("bf16", "MXFP4", True))
        self.assertTrue(region_matches(default, "any.weight"))
        self.assertEqual(details["normalized_params"],
                         {"scheme": "MXFP4", "ignore": [], "fp8_blockwise_layers": ["block"]})
        self.assertEqual(details["layer_patterns"], {"fp8_blockwise_layers": ["block"]})
        # An empty layer list does not trigger the mixed rule path.
        _, plain = self.general({"scheme": "MXFP4"})
        self.assertEqual([r["name"] for r in plain["region_summary"]],
                         ["legacy_experts", "legacy_norm", "legacy_weights", "fallback"])
        self.assertEqual(plain["rule"], "general-bf16-regions-mxfp4-v2")

    def test_general_parameter_range_not_expanded_with_targets(self):
        for scheme in GENERAL:
            with self.subTest(scheme=scheme), self.assertRaises(ValueError):
                self.rules.normalize_general_params({"scheme": scheme, "rotation": "hadamard"})
        # The three layer lists only take effect under MXFP4; other targets still reject them, so legacy parameters are never silently ignored.
        for scheme in GENERAL:
            for key in ("mxfp4_layers", "fp8_channelwise_layers", "fp8_blockwise_layers"):
                params = {"scheme": scheme, key: ["x"]}
                with self.subTest(scheme=scheme, key=key):
                    if scheme == "MXFP4":
                        self.assertEqual(self.rules.normalize_general_params(params)[key], ["x"])
                    else:
                        with self.assertRaises(ValueError):
                            self.rules.normalize_general_params(params)
        for scheme in ("BF16", "W8A8_BLOCK", "INT8_W8A8", "MXFP8", {}, None):
            with self.subTest(scheme=scheme), self.assertRaises(ValueError):
                self.rules.normalize_general_params({"scheme": scheme})

    def test_fp8_chain_emits_auto_scale_and_has_source_scale_regions(self):
        for scheme in FP8:
            for ignore in ([], ["lm_head"]):
                with self.subTest(scheme=scheme, ignore=ignore):
                    dequant, params = {"scheme": scheme}, {"scheme": scheme, "ignore": ignore}
                    before = deepcopy((dequant, params))
                    engine, details = self.fp8(dequant, params)
                    self.assertEqual(engine["primary_scheme"], scheme)
                    self.assertEqual(engine["scale_naming"], "auto")
                    self.assertEqual((engine["dequant_dtype"], engine["dequant_block_size"]),
                                     ("bf16", 128))
                    self.assertEqual((engine["config_writer"], engine["sglang_wa"]),
                                     ("compressed_tensors", False))
                    names = [r["name"] for r in engine["regions"]]
                    self.assertEqual(names, (["legacy_ignore", "legacy_fp8_weights", "fallback"]
                                             if ignore else ["legacy_fp8_weights", "fallback"]))
                    by_name = {r["name"]: r for r in engine["regions"]}
                    weights = by_name["legacy_fp8_weights"]
                    self.assertEqual((weights["src"], weights["dst"], weights["when"],
                                      weights.get("optional", False)),
                                     ("fp8_block", scheme, "has_source_scale", False))
                    self.assertTrue(region_matches(weights, "model.proj.weight"))
                    # The match is name-agnostic; the has_source_scale gate, not the name, excludes unscaled parameters.
                    self.assertTrue(region_matches(weights, "model.proj.bias"))
                    if ignore:
                        region = by_name["legacy_ignore"]
                        self.assertEqual((region["src"], region["dst"], region["when"],
                                          region["optional"]),
                                         ("fp8_block", "bf16", "has_source_scale", True))
                        self.assertTrue(region_matches(region, "lm_head.weight"))
                    self.assertEqual(engine["regions"][-1],
                                     {"name": "fallback", "match": "*", "when": "always", "src": "bf16"})
                    self.assertEqual(details["rule"], f"fp8-block-2d-{scheme.lower()}-chain-v1")
                    self.assertEqual(details["normalized_params"]["fp8BasedDay0Modifier"]["scheme"], scheme)
                    self.assertEqual(details["ignore_patterns"], ignore)
                    self.assertEqual(details["layer_patterns"], {})
                    self.assertEqual(details["inactive_dequant_parameters"],
                                     {k: v for k, v in dequant.items() if k != "ignore"})
                    self.assertEqual(details["output_contract"], {"kind": "fp8_chain"})
                    for removed in ("quantized_tensors", "dequantized_only_tensors", "source_scales",
                                    "ignore_matches", "empty_ignore_patterns"):
                        self.assertNotIn(removed, details)
                    self.assertEqual((dequant, params), before)

    def test_inactive_dequant_scheme_never_overrides_quant_target(self):
        for scheme in FP8:
            engine, _ = self.fp8({"scheme": "W8A8"}, {"scheme": scheme})
            self.assertEqual(engine["primary_scheme"], scheme)
            with self.assertRaises(ValueError):
                self.fp8({"ignore": ["lm_head"]}, {"scheme": scheme})
        with self.assertRaises(ValueError):
            self.fp8({}, {"scheme": "MXFP4"})

    def test_int4_general_chain_w8a8_regions_and_engine_settings(self):
        dequant, params = {}, {"scheme": "W8A8", "ignore": ["lm_head", "re:.*mlp.gate$"]}
        before = deepcopy((dequant, params))
        engine, details = self.int4(dequant, params)
        self.assertEqual((engine["primary_scheme"], engine["int4_group_size"]), ("W8A8", 32))
        self.assertEqual((engine["dequant_dtype"], engine["scale_naming"]),
                         ("bf16", "underscore"))
        self.assertEqual((engine["config_writer"], engine["sglang_wa"]),
                         ("compressed_tensors", False))
        self.assertEqual([r["name"] for r in engine["regions"]],
                         ["legacy_experts", "legacy_int4_ignore", "legacy_ignore",
                          "legacy_norm", "legacy_int4_weights", "legacy_weights", "fallback"])
        by_name = {r["name"]: r for r in engine["regions"]}
        int4_ignore = by_name["legacy_int4_ignore"]
        self.assertEqual((int4_ignore["src"], int4_ignore["dst"], int4_ignore["when"]),
                         ("int4", "bf16", "has_source_scale"))
        self.assertTrue(region_matches(int4_ignore, "lm_head.weight_packed"))
        self.assertFalse(region_matches(int4_ignore, "lm_head.weight"))
        weights = by_name["legacy_int4_weights"]
        self.assertEqual((weights["src"], weights["dst"], weights["when"]),
                         ("int4", "W8A8", "has_source_scale"))
        self.assertTrue(region_matches(weights, "model.mlp.up_proj.weight_packed"))
        self.assertFalse(region_matches(weights, "model.mlp.up_proj.weight"))
        self.assertEqual(by_name["legacy_weights"]["src"], "bf16")
        self.assertTrue(region_matches(by_name["legacy_weights"], "model.mlp.up_proj.weight"))
        self.assertEqual(details["rule"], "int4-general-regions-w8a8-v1")
        self.assertEqual(details["ignore_patterns"], params["ignore"])
        self.assertEqual(details["layer_patterns"], {})
        self.assertEqual(details["normalized_params"]["int4DequantModifier"], {})
        self.assertEqual(details["output_contract"], {"kind": "general"})
        self.assertEqual((dequant, params), before)

    def test_int4_general_chain_mxfp4_layer_lists_mix_sources(self):
        params = {"scheme": "MXFP4", "ignore": ["lm_head"],
                  "fp8_channelwise_layers": ["self_attn"],
                  "mxfp4_layers": ["mlp.experts"]}
        engine, details = self.int4({}, params)
        self.assertTrue(engine["sglang_wa"])
        self.assertEqual([r["name"] for r in engine["regions"]],
                         ["legacy_experts", "legacy_int4_ignore", "legacy_ignore",
                          "legacy_norm", "legacy_int4_channelwise", "legacy_int4_mxfp4",
                          "legacy_bf16_channelwise", "legacy_bf16_mxfp4",
                          "legacy_int4_bf16", "fallback"])
        by_name = {r["name"]: r for r in engine["regions"]}
        channel = by_name["legacy_int4_channelwise"]
        self.assertEqual((channel["src"], channel["dst"], channel["when"]),
                         ("int4", "FP8_DYNAMIC", "has_source_scale"))
        self.assertTrue(region_matches(channel, "self_attn.weight_packed"))
        self.assertFalse(region_matches(channel, "self_attn.weight"))
        bf16_channel = by_name["legacy_bf16_channelwise"]
        self.assertEqual((bf16_channel["src"], bf16_channel["dst"], bf16_channel.get("when")),
                         ("bf16", "FP8_DYNAMIC", None))
        self.assertTrue(region_matches(bf16_channel, "self_attn.weight"))
        self.assertEqual(by_name["legacy_int4_mxfp4"]["dst"], "MXFP4")
        self.assertEqual(by_name["legacy_bf16_mxfp4"]["dst"], "MXFP4")
        unmatched = by_name["legacy_int4_bf16"]
        self.assertEqual((unmatched["src"], unmatched["dst"], unmatched["when"]),
                         ("int4", "bf16", "has_source_scale"))
        self.assertTrue(region_matches(unmatched, "other.weight_packed"))
        self.assertEqual(details["rule"], "int4-general-mixed-mxfp4-v1")
        self.assertEqual(details["layer_patterns"],
                         {"fp8_channelwise_layers": ["self_attn"],
                          "mxfp4_layers": ["mlp.experts"]})
        engine_default, _ = self.int4({}, {"scheme": "MXFP4", "fp8_blockwise_layers": ["attn"]})
        self.assertEqual([r["name"] for r in engine_default["regions"]],
                         ["legacy_experts", "legacy_norm", "legacy_int4_blockwise",
                          "legacy_int4_mxfp4_default", "legacy_bf16_blockwise",
                          "legacy_bf16_mxfp4_default", "fallback"])

    def test_int4_general_chain_parameter_validation(self):
        for dequant in ({"ignore": []}, {"scheme": "W8A8"}, None, "x"):
            with self.subTest(dequant=dequant), self.assertRaises(ValueError):
                self.int4(dequant, {"scheme": "W8A8"})
        for quant in ({"scheme": "BF16"}, {"scheme": "W8A8", "mxfp4_layers": ["x"]},
                      {"scheme": "W8A8", "surprise": 1}, {"scheme": "MXFP4", "ignore": "x"}):
            with self.subTest(quant=quant), self.assertRaises(ValueError):
                self.int4({}, quant)

    def test_fp8_general_chain_mxfp4_layer_lists_mix_sources(self):
        dequant, params = {}, {
            "scheme": "MXFP4", "ignore": ["re:.*lm_head", "re:.*gate.*"],
            "fp8_channelwise_layers": ["re:.*self_attn.*"],
            "mxfp4_layers": ["re:.*block_sparse_moe.experts.*"]}
        before = deepcopy((dequant, params))
        engine, details = self.fp8_general(dequant, params)
        self.assertEqual((engine["primary_scheme"], engine["dequant_dtype"],
                          engine["dequant_block_size"]), ("MXFP4", "bf16", 128))
        self.assertEqual((engine["scale_naming"], engine["config_writer"], engine["sglang_wa"]),
                         ("underscore", "compressed_tensors", True))
        self.assertEqual([r["name"] for r in engine["regions"]],
                         ["legacy_experts", "legacy_fp8_ignore", "legacy_ignore",
                          "legacy_norm", "legacy_fp8_channelwise", "legacy_fp8_mxfp4",
                          "legacy_bf16_channelwise", "legacy_bf16_mxfp4",
                          "legacy_fp8_bf16", "fallback"])
        by_name = {r["name"]: r for r in engine["regions"]}
        for name, dst in (("legacy_fp8_ignore", "bf16"),
                          ("legacy_fp8_channelwise", "FP8_DYNAMIC"),
                          ("legacy_fp8_mxfp4", "MXFP4"),
                          ("legacy_fp8_bf16", "bf16")):
            region = by_name[name]
            self.assertEqual((region["src"], region["dst"], region["when"]),
                             ("fp8_block", dst, "has_source_scale"))
        self.assertTrue(region_matches(by_name["legacy_fp8_mxfp4"],
                                       "model.layers.0.block_sparse_moe.experts.0.w1.weight"))
        channel = by_name["legacy_fp8_channelwise"]
        self.assertTrue(region_matches(channel, "model.layers.0.self_attn.q_proj.weight"))
        self.assertFalse(region_matches(channel, "model.layers.0.self_attn.q_proj.bias"))
        bf16_channel = by_name["legacy_bf16_channelwise"]
        self.assertEqual((bf16_channel["src"], bf16_channel["dst"], bf16_channel.get("when")),
                         ("bf16", "FP8_DYNAMIC", None))
        self.assertEqual(details["rule"], "fp8-general-mixed-mxfp4-v1")
        self.assertEqual(details["normalized_params"]["dequantModifier"], {"ignore": []})
        self.assertEqual(details["ignore_patterns"], params["ignore"])
        self.assertEqual(details["layer_patterns"],
                         {"fp8_channelwise_layers": ["re:.*self_attn.*"],
                          "mxfp4_layers": ["re:.*block_sparse_moe.experts.*"]})
        self.assertEqual(details["output_contract"], {"kind": "general"})
        self.assertEqual((dequant, params), before)
        plain, plain_details = self.fp8_general({}, {"scheme": "W8A8", "ignore": ["lm_head"]})
        self.assertEqual([r["name"] for r in plain["regions"]],
                         ["legacy_experts", "legacy_fp8_ignore", "legacy_ignore",
                          "legacy_norm", "legacy_fp8_weights", "legacy_weights", "fallback"])
        self.assertEqual(plain_details["rule"], "fp8-general-regions-w8a8-v1")
        self.assertFalse(plain["sglang_wa"])

    def test_fp8_general_chain_parameter_validation(self):
        for dequant in ({"ignore": ["lm_head"]}, {"ignore": None}, {"scheme": "W8A8"}, None):
            with self.subTest(dequant=dequant), self.assertRaises(ValueError):
                self.fp8_general(dequant, {"scheme": "MXFP4"})
        self.assertEqual(self.fp8_general({"ignore": []}, {"scheme": "MXFP4"})[1]
                         ["normalized_params"]["dequantModifier"], {"ignore": []})
        for quant in ({"scheme": "BF16"}, {"scheme": "W8A8", "mxfp4_layers": ["x"]},
                      {"scheme": "W8A8", "surprise": 1}, {"scheme": "MXFP4", "ignore": "x"}):
            with self.subTest(quant=quant), self.assertRaises(ValueError):
                self.fp8_general({}, quant)

    def test_fp8_dequant_emits_ignore_norm_free_regions(self):
        params = {"scheme": None, "ignore": ["z", "absent"]}
        before = deepcopy(params)
        engine, details = self.dequant(params)
        self.assertEqual((engine["primary_scheme"], engine["config_writer"], engine["sglang_wa"]),
                         (None, "none", False))
        self.assertEqual((engine["scale_naming"], engine["dequant_dtype"], engine["dequant_block_size"]),
                         ("underscore", "bf16", 128))
        self.assertEqual([r["name"] for r in engine["regions"]],
                         ["legacy_ignore", "legacy_fp8_dequant", "fallback"])
        ignore = engine["regions"][0]
        self.assertEqual((ignore["src"], ignore.get("dst"), ignore.get("when"),
                          ignore["optional"]), ("bf16", None, None, True))
        self.assertTrue(region_matches(ignore, "z.weight"))
        self.assertTrue(region_matches(ignore, "z.bias"))
        region = engine["regions"][1]
        self.assertEqual((region["src"], region["dst"], region["when"], region.get("optional", False)),
                         ("fp8_block", "bf16", "has_source_scale", False))
        self.assertTrue(region_matches(region, "model.proj.weight"))
        # The match is name-agnostic; the has_source_scale gate, not the name, excludes unscaled parameters.
        self.assertTrue(region_matches(region, "model.proj.bias"))
        self.assertEqual(details["rule"], "fp8-block-2d-bf16-dequant-v1")
        self.assertEqual(details["normalized_params"], {"ignore": ["z", "absent"]})
        self.assertEqual(details["ignore_patterns"], ["z", "absent"])
        self.assertEqual(details["layer_patterns"], {})
        self.assertEqual(details["inactive_dequant_parameters"],
                         {k: v for k, v in params.items() if k != "ignore"})
        self.assertEqual(details["output_contract"], {"kind": "fp8_dequant"})
        self.assertNotIn("source_config", details["output_contract"])
        self.assertEqual(params, before)
        _, plain = self.dequant({})
        self.assertEqual([r["name"] for r in plain["region_summary"]],
                         ["legacy_fp8_dequant", "fallback"])

    def test_pure_dequant_parameters_and_active_fp8_ignore_are_explicitly_rejected(self):
        for patch_params in ({"ignore": None}, {"ignore": "x"}, {"ignore": [1]}, {"ignore": ["re:["]},
                             {"rotation": None}, {"scheme": {}}, {"scheme": "BF16"}, {"surprise": 1}):
            with self.subTest(patch=patch_params), self.assertRaises(ValueError):
                self.rules.normalize_fp8_dequant_params(patch_params)
        for scheme in (None, *GENERAL):
            self.assertEqual(self.rules.normalize_fp8_dequant_params({"scheme": scheme}), {"ignore": []})
        # An ignore that matches FP8 is now rejected by the engine source_inspect: the pattern must declare a bf16 source with no dst copy.
        engine, _ = self.dequant({"ignore": ["lm_head"]})
        ignore = engine["regions"][0]
        self.assertEqual((ignore["name"], ignore["src"], ignore.get("dst")),
                         ("legacy_ignore", "bf16", None))
        self.assertEqual((ignore["match"], ignore["optional"]),
                         (["modre::^lm_head$"], True))

    def test_pure_dequant_config_restores_source_and_atomic_failure_preserves_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            source_config = {"sentinel": 42, "expert_dtype": "fp8",
                             "quantization_config": {"old": True},
                             "text_config": {"quantization_config": {"kept": True}}}
            (source / "config.json").write_text(json.dumps(source_config))
            save_path = root / "output"
            save_path.mkdir()
            path = save_path / "config.json"
            path.write_text('{"engine": true}')
            compat = {"output_contract": {"kind": "fp8_dequant"}, "source_model": str(source)}
            before = deepcopy(compat)
            self.outputs.finalize_legacy_config(save_path, compat)
            expected = {"sentinel": 42, "expert_dtype": "fp8",
                        "text_config": {"quantization_config": {"kept": True}}}
            self.assertEqual(json.loads(path.read_text()), expected)
            with patch.object(self.outputs.os, "replace", side_effect=OSError("publish failed for the test")):
                with self.assertRaises(OSError):
                    self.outputs.finalize_legacy_config(save_path, compat)
            self.assertEqual(json.loads(path.read_text()), expected)
            self.assertEqual([p.name for p in save_path.iterdir()], ["config.json"])
            self.assertEqual(json.loads((source / "config.json").read_text()), source_config)
            self.assertEqual(compat, before)
            with self.assertRaises(ValueError):
                self.outputs.finalize_legacy_config(save_path, {"output_contract": {"kind": "fp8_dequant"}})

    def test_quant_chain_finalize_preserves_engine_config_and_rejects_unknown_kind(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "config.json"
            path.write_text('{"engine": true}')
            for kind in ("general", "fp8_chain", "nvfp4_chain"):
                with self.subTest(kind=kind):
                    self.outputs.finalize_legacy_config(root, {"output_contract": {"kind": kind}})
                    self.assertEqual(json.loads(path.read_text()), {"engine": True})
            with self.assertRaises(ValueError):
                self.outputs.finalize_legacy_config(root, {"output_contract": {"kind": "unknown"}})
            with self.assertRaises(ValueError):
                self.outputs.finalize_legacy_config(root, {})

    def test_mxfp4_output_contract_is_minimal_pattern_summary(self):
        engine, details = self.general({"scheme": "MXFP4"})
        self.assertEqual(details["output_contract"], {"kind": "general"})
        self.assertEqual(engine["sglang_wa"], True)
        for scheme in FP8:
            _, details = self.fp8({}, {"scheme": scheme})
            self.assertEqual(details["output_contract"], {"kind": "fp8_chain"})
            self.assertNotIn("sglang_fp8_layers", details["output_contract"])

    def test_pure_dequant_audit_independently_checks_complete_coverage(self):
        source, output = self.inventories()
        report = self.audit.check_fp8_dequant_inventory(source, output)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["checked_outputs"], 4)
        self.assertEqual((report["expected_outputs"], report["output_tensors"], report["source_tensors"]),
                         (4, 4, len(source)))
        self.assertEqual(report["dequantized_tensors"], ["lm_head.weight", "model.proj.weight"])
        self.assertEqual(report["consumed_scales"], ["lm_head.weight_scale_inv", "model.proj.weight_scale_inv"])
        self.assertEqual(report["errors"], [])

    def test_pure_dequant_audit_catches_output_and_source_faults_without_translator(self):
        for defect in ("missing-output", "extra-output", "kept-scale", "fp8-output", "shape", "size",
                       "copied-dtype", "missing-scale", "orphan-scale", "ambiguous-scale", "scale-dtype",
                       "scale-size", "source-size", "empty"):
            with self.subTest(defect=defect):
                source, output = self.inventories()
                name, scale = "model.proj.weight", "model.proj.weight_scale_inv"
                if defect == "missing-output":
                    output.pop(name)
                elif defect == "extra-output":
                    output["invented.weight"] = output[name]
                elif defect == "kept-scale":
                    output[scale] = source[scale]
                elif defect == "fp8-output":
                    output[name] = source[name]
                elif defect == "shape":
                    output[name] = self.audit.TensorBytes(output[name].path, output[name].dtype,
                                                         (130, 129), output[name].offset, output[name].size)
                elif defect == "size":
                    output[name] = self.audit.TensorBytes(output[name].path, output[name].dtype,
                                                         output[name].shape, output[name].offset, 1)
                elif defect == "copied-dtype":
                    output["z.weight"] = self.audit.TensorBytes(output["z.weight"].path, "F32",
                                                               output["z.weight"].shape,
                                                               output["z.weight"].offset,
                                                               output["z.weight"].size)
                elif defect == "missing-scale":
                    source.pop(scale)
                elif defect == "orphan-scale":
                    source["orphan.scale"] = source[scale]
                elif defect == "ambiguous-scale":
                    source["model.proj.scale"] = source[scale]
                elif defect == "scale-dtype":
                    source[scale] = self.audit.TensorBytes(source[scale].path, "F64",
                                                           source[scale].shape,
                                                           source[scale].offset, source[scale].size)
                elif defect == "scale-size":
                    source[scale] = self.audit.TensorBytes(source[scale].path, source[scale].dtype,
                                                           source[scale].shape,
                                                           source[scale].offset, 4)
                elif defect == "source-size":
                    source[name] = self.audit.TensorBytes(source[name].path, source[name].dtype,
                                                         source[name].shape, source[name].offset, 1)
                else:
                    source = {"z.weight": source["z.weight"]}
                    output = {"z.weight": output["z.weight"]}
                self.assertFalse(self.audit.check_fp8_dequant_inventory(source, output)["ok"])


class LegacyNvfp4Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = load("src/qlean/core/legacy_rules.py")
        cls.outputs = load("src/qlean/core/legacy_outputs.py")
        cls.audit = load("tests/compat/compare_checkpoints.py")

    def nv_tensors(self):
        result = {"model.proj.weight": {"dtype": "U8", "shape": [3, 16], "size": 48},
                  "lm_head.weight": {"dtype": "U8", "shape": [2, 16], "size": 32},
                  "lm_head.bias": {"dtype": "BF16", "shape": [2], "size": 4},
                  "plain.weight": {"dtype": "BF16", "shape": [3, 32], "size": 192}}
        for name, rows in (("model.proj.weight", 3), ("lm_head.weight", 2)):
            result[name + "_scale"] = {"dtype": "F8_E4M3", "shape": [rows, 2], "size": rows * 2}
            result[name + "_scale_2"] = {"dtype": "F32", "shape": [], "size": 4}
        result["model.proj.input_scale"] = {"dtype": "F32", "shape": [], "size": 4}
        return result

    def nv(self, dequant, quant):
        with patch.dict(sys.modules, {"torch": FAKE_TORCH}):
            return self.rules.nvfp4_rule(dequant, quant)

    def test_nvfp4_both_chains_preserve_source_scale_selection_and_separate_ignore(self):
        for quant in (None, {"scheme": "MXFP4", "ignore": ["lm_head", "absent"]}):
            with self.subTest(quant=quant):
                dequant = {"ignore": ["model.proj"]}
                before = deepcopy((dequant, quant))
                engine, record = self.nv(dequant, quant)
                self.assertEqual((engine["dequant_dtype"], engine["nvfp4_group_size"]), ("bf16", 16))
                self.assertEqual(engine["scale_naming"], "underscore")
                self.assertEqual(record["legacy_intermediate_dtype"], "fp32")
                self.assertEqual(record["layer_patterns"], {})
                self.assertEqual(record["inactive_dequant_parameters"], dequant)
                for removed in ("quantized_tensors", "dequantized_only_tensors", "source_scales",
                                "ignore_matches", "empty_ignore_patterns",
                                "consumed_source_tensors"):
                    self.assertNotIn(removed, record)
                if quant is None:
                    self.assertEqual((engine["primary_scheme"], engine["config_writer"],
                                      engine["sglang_wa"]), (None, "none", False))
                    self.assertEqual([r["name"] for r in engine["regions"]],
                                     ["legacy_nvfp4_dequant", "fallback"])
                    region = engine["regions"][0]
                    self.assertEqual((region["src"], region["dst"], region["when"],
                                      region.get("optional", False)),
                                     ("nvfp4", "bf16", "has_source_scale", False))
                    self.assertEqual(record["ignore_patterns"], [])
                    self.assertEqual(record["output_contract"], {"kind": "nvfp4_dequant"})
                else:
                    self.assertEqual((engine["primary_scheme"], engine["config_writer"],
                                      engine["sglang_wa"]), ("MXFP4", "compressed_tensors", True))
                    self.assertEqual([r["name"] for r in engine["regions"]],
                                     ["legacy_ignore", "legacy_norm", "legacy_nvfp4_weights", "fallback"])
                    by_name = {r["name"]: r for r in engine["regions"]}
                    ignore = by_name["legacy_ignore"]
                    self.assertEqual((ignore["src"], ignore["dst"], ignore["when"], ignore["optional"]),
                                     ("nvfp4", "bf16", "has_source_scale", True))
                    norm = by_name["legacy_norm"]
                    self.assertEqual((norm["src"], norm["dst"], norm["when"], norm["optional"]),
                                     ("nvfp4", "bf16", "has_source_scale", True))
                    self.assertTrue(region_matches(norm, "model.norm.weight"))
                    weights = by_name["legacy_nvfp4_weights"]
                    self.assertEqual((weights["src"], weights["dst"], weights["when"],
                                      weights.get("optional", False)),
                                     ("nvfp4", "MXFP4", "has_source_scale", False))
                    self.assertTrue(region_matches(weights, "model.proj.weight"))
                    # The norm/ignore regions come before the weight region, so the first match is the main region.
                    self.assertEqual(first_matching_region(engine["regions"], "model.norm.weight")["name"],
                                     "legacy_norm")
                    self.assertEqual(first_matching_region(engine["regions"], "lm_head.weight")["name"],
                                     "legacy_ignore")
                    self.assertEqual(record["ignore_patterns"], ["lm_head", "absent"])
                    self.assertEqual(record["output_contract"], {"kind": "nvfp4_chain"})
                self.assertEqual((dequant, quant), before)

    def test_nvfp4_parameter_and_default_dtype_guards_do_not_mutate_environment(self):
        for bad in ({"scheme": "W8A8"}, {"scheme": "MXFP4", "rotation": None},
                    {"scheme": "MXFP4", "ignore": ["re:["]}, {"scheme": "MXFP4", "targets": ["Conv2d"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.rules.normalize_nvfp4_params({}, bad)
        for dtype in ("fp32", "bf16", "fp16"):
            fake = SimpleNamespace(float32="fp32", get_default_dtype=lambda: dtype)
            with patch.dict(sys.modules, {"torch": fake}):
                if dtype == "fp32":
                    self.rules.validate_nvfp4_default_dtype()
                else:
                    with self.assertRaisesRegex(ValueError, "intermediate precision"):
                        self.rules.validate_nvfp4_default_dtype()
                with self.assertRaisesRegex(ValueError, "intermediate precision") if dtype != "fp32" else \
                        self.subTest(dtype=dtype):
                    engine, _ = self.rules.nvfp4_rule({}, None)
                    self.assertEqual(engine["primary_scheme"], None)

    def test_nvfp4_source_contract_is_deferred_to_engine_patterns(self):
        dequant, quant = {}, {"scheme": "MXFP4", "ignore": ["model.proj"]}
        engine, record = self.nv(dequant, quant)
        by_name = {r["name"]: r for r in engine["regions"]}
        # A missing source dtype/scale, multi-dimensional packed tensors and orphan scales are validated by the engine source_inspect per src.
        for name in ("legacy_ignore", "legacy_norm", "legacy_nvfp4_weights"):
            self.assertEqual((by_name[name]["src"], by_name[name]["when"]),
                             ("nvfp4", "has_source_scale"))
        self.assertEqual(record["normalized_params"]["nvfp4BasedMxfp4Day0Modifier"]["scheme"], "MXFP4")
        with self.assertRaises(ValueError):
            self.rules.normalize_nvfp4_params({}, {"scheme": "MXFP4", "ignore": ["re:["]})
        with self.assertRaises(ValueError):
            self.nv({}, {"scheme": "MXFP4", "rotation": None})

    def test_nvfp4_configs_restore_original_fields_and_preserve_duplicate_ignore(self):
        source_config = {"sentinel": 42, "text_config": {"quantization_config": {"kept": True}},
                         "quantization_config": {"old": True}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "config.json").write_text(json.dumps(source_config))
            save_path = root / "output"
            save_path.mkdir()
            path = save_path / "config.json"
            path.write_text('{"engine": {"quantization_config": {"ignore": ["lm_head"]}}}')
            _, record = self.nv({}, None)
            self.outputs.finalize_legacy_config(
                save_path, {**record, "source_model": str(source)})
            self.assertEqual(json.loads(path.read_text()),
                             {"sentinel": 42, "text_config": {"quantization_config": {"kept": True}}})
            path.write_text('{"engine": {"quantization_config": {"ignore": ["lm_head"]}}}')
            _, record = self.nv({}, {"scheme": "MXFP4", "ignore": ["lm_head"]})
            self.outputs.finalize_legacy_config(
                save_path, {**record, "source_model": str(source)})
            self.assertEqual(json.loads(path.read_text()),
                             {"engine": {"quantization_config": {"ignore": ["lm_head"]}}})

    def test_nvfp4_independent_output_audit_checks_logical_shape_and_all_scale_consumption(self):
        source = {name: self.audit.TensorBytes(ROOT / "unused-header-only", info["dtype"],
                                             tuple(info["shape"]), 0, info["size"])
                  for name, info in self.nv_tensors().items()}
        output = {name: self.audit.TensorBytes(entry.path, "BF16",
                                              (entry.shape[0], entry.shape[1] * 2),
                                              entry.offset, entry.size * 4)
                  if entry.dtype == "U8" else entry
                  for name, entry in source.items()
                  if not name.endswith(NVFP4_SKIP_SUFFIXES)}
        report = self.audit.check_nvfp4_dequant_inventory(source, output)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["checked_outputs"], 4)
        self.assertEqual((report["expected_outputs"], report["output_tensors"], report["source_tensors"]),
                         (4, 4, len(source)))
        self.assertEqual(len(report["consumed_scales"]), 5)
        for defect in ("missing", "extra", "kept-scale", "packed", "shape", "source-size",
                       "global-size", "scale-missing"):
            with self.subTest(defect=defect):
                left, right = dict(source), dict(output)
                name = "model.proj.weight"
                if defect == "missing":
                    right.pop(name)
                elif defect == "extra":
                    right["invented.weight"] = right[name]
                elif defect == "kept-scale":
                    right[name + "_scale"] = left[name + "_scale"]
                elif defect == "packed":
                    right[name] = left[name]
                elif defect == "shape":
                    entry = right[name]
                    right[name] = self.audit.TensorBytes(entry.path, entry.dtype, (3, 16),
                                                         entry.offset, entry.size)
                elif defect == "source-size":
                    entry = left[name]
                    left[name] = self.audit.TensorBytes(entry.path, entry.dtype, entry.shape,
                                                         entry.offset, 1)
                elif defect == "global-size":
                    entry = left[name + "_scale_2"]
                    left[name + "_scale_2"] = self.audit.TensorBytes(
                        entry.path, entry.dtype, entry.shape, entry.offset, 8)
                else:
                    left.pop(name + "_scale")
                self.assertFalse(self.audit.check_nvfp4_dequant_inventory(left, right)["ok"])


if __name__ == "__main__":
    unittest.main()
