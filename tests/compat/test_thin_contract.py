# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Thin-translation contract for legacy recipes: strict numeric criteria plus a config semantics checklist; standard library only, unimplemented items are registered with expectedFailure."""

import importlib.util
from pathlib import Path
import sys
import types
import unittest


# Markers are optional so these files also run under plain unittest.
try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = [pytest.mark.unit, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
SCALE_UTILS_FILE = "src/qlean/modifiers_engine/_runtime/scale_utils.py"
LEGACY_RULES_FILE, ROUTES_FILE = "src/qlean/core/legacy_rules.py", "src/qlean/core/routes.py"
LEGACY_COMPAT_FILE = "src/qlean/core/legacy_compat.py"
REGION_ROUTER_FILE = "src/qlean/modifiers_engine/_runtime/region_router.py"

def load_file(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_SCALE_UTILS = load_file(SCALE_UTILS_FILE, "thin_contract_scale_utils")

def load_legacy_compat():
    """Assemble the qlean.core namespace from standard-library-only files, so the torch-dependent qlean package is never imported."""
    names = ("qlean", "qlean.core", "qlean.core.legacy_rules", "qlean.core.routes")
    saved = {name: sys.modules.get(name) for name in names}
    try:
        package, core = types.ModuleType("qlean"), types.ModuleType("qlean.core")
        package.__path__, core.__path__ = [str(ROOT / "src/qlean")], [str(ROOT / "src/qlean/core")]
        sys.modules.update({"qlean": package, "qlean.core": core,
                            "qlean.core.legacy_rules": load_file(LEGACY_RULES_FILE, "qlean.core.legacy_rules"),
                            "qlean.core.routes": load_file(ROUTES_FILE, "qlean.core.routes")})
        return load_file(LEGACY_COMPAT_FILE, "thin_contract_legacy_compat")
    finally:
        for name, module in saved.items():
            sys.modules.pop(name, None) if module is None else sys.modules.__setitem__(name, module)

def scale_candidates(weight, names):
    for strip, add in (item for group in _SCALE_UTILS.SCALE_RULES_BY_KIND.values() for item in group):
        if not strip or weight.endswith(strip):
            base = weight[:-len(strip)] if strip else weight
            if base + add in names:
                yield base + add

def strict_tensor_violations(reference, candidate):
    """Strict criteria: name set, dtype, shape and raw bytes must be equal per tensor; numeric approximation is not a substitute."""
    violations = [f"missing tensor: {n}" for n in sorted(set(reference) - set(candidate))]
    violations += [f"extra tensor: {n}" for n in sorted(set(candidate) - set(reference))]
    for name in sorted(set(reference) & set(candidate)):
        left, right = reference[name], candidate[name]
        for field in ("dtype", "shape", "bytes"):
            a, b = (tuple(left[field]), tuple(right[field])) if field == "shape" else (
                (bytes(left[field]), bytes(right[field])) if field == "bytes" else (left[field], right[field]))
            if a != b:
                violations.append(f"{name}: {field} {a!r} != {b!r}")
    return violations

def strict_index_violations(shards, weight_map):
    violations, actual = [], {}
    for shard, names in shards.items():
        for name in names:
            if name in actual:
                violations.append(f"tensor {name} appears in both shard {actual[name]} and {shard}")
            actual[name] = shard
    violations += [f"index missing tensor: {n}" for n in sorted(set(actual) - set(weight_map))]
    violations += [f"index registers a nonexistent tensor: {n}" for n in sorted(set(weight_map) - set(actual))]
    violations += [f"{n}: index points to {weight_map[n]}, actually in {actual[n]}"
                   for n in sorted(set(actual) & set(weight_map)) if weight_map[n] != actual[n]]
    return violations

def scale_naming_violations(entries):
    names, claimed, violations = set(entries), set(), []
    for name in sorted(n for n in names if n.endswith(".weight")):
        hits = sorted(set(scale_candidates(name, names)))
        if len(hits) > 1:
            violations.append(f"{name}: paired with multiple scales {tuple(hits)}")
        claimed.update(hits)
    adds = {add for group in _SCALE_UTILS.SCALE_RULES_BY_KIND.values() for _, add in group}
    violations += [f"orphan scale: {n}" for n in sorted(names)
                   if n not in claimed and any(n.endswith(add) for add in adds)]
    return violations

def quantized_tensors(entries):
    names = set(entries)
    return {n for n in names if n.endswith(".weight") and any(scale_candidates(n, names))}

def quant_config(config):
    if not isinstance(config, dict):
        return {}
    section = config.get("quantization_config")
    if isinstance(section, dict):
        return section
    text = config.get("text_config")
    nested = text.get("quantization_config") if isinstance(text, dict) else None
    return nested if isinstance(nested, dict) else {}

def config_semantic_violations(old_config, new_config, old_entries, new_entries):
    """Config is checked for functional semantics only: quant_method, the actually quantized tensor set and scale pairing."""
    old_q, new_q = quant_config(old_config), quant_config(new_config)
    violations = [] if old_q.get("quant_method") == new_q.get("quant_method") else [
        f"quant_method: {old_q.get('quant_method')!r} != {new_q.get('quant_method')!r}"]
    if quantized_tensors(old_entries) != quantized_tensors(new_entries):
        violations.append("actually quantized tensor sets differ")
    violations += [f"old artifact {v}" for v in scale_naming_violations(old_entries)]
    violations += [f"new artifact {v}" for v in scale_naming_violations(new_entries)]
    return violations

def entry(dtype="BF16", shape=(2, 2), data=b"\x00" * 8):
    return {"dtype": dtype, "shape": shape, "bytes": data}

def paired_entries():
    return {"model.layers.0.mlp.up_proj.weight": entry("F8_E4M3", (2, 2), b"\x01" * 4),
            "model.layers.0.mlp.up_proj.weight_scale_inv": entry("F32", (1,), b"\x02" * 4),
            "model.layers.0.mlp.down_proj.weight": entry("BF16", (2, 2)),
            "model.layers.0.mlp.down_proj.scale": entry("F32", (1,), b"\x03" * 4)}

def rejected_as_unsupported_chain(compat, recipe):
    try:
        compat.translate_legacy_recipe(recipe, str(ROOT))
    except Exception as exc:  # A missing model file still means translation was entered, so it is not a whole rejection
        return "does not support chain" in str(exc)
    return False

class ThinContractCriteria(unittest.TestCase):
    def test_strict_tensor_criteria_requires_metadata_and_raw_bytes_equal(self):
        base = paired_entries()
        self.assertEqual(strict_tensor_violations(base, dict(base)), [])
        missing = {k: v for k, v in base.items() if k != "model.layers.0.mlp.down_proj.weight"}
        for candidate in (missing, dict(base, **{"lm_head.weight": entry()})):
            self.assertTrue(strict_tensor_violations(base, candidate))
        for key, value in (("bytes", b"\x01\x01\x01\x00"), ("shape", (4, 1)), ("dtype", "F32")):
            drifted = {k: dict(v) for k, v in base.items()}
            drifted["model.layers.0.mlp.up_proj.weight"][key] = value
            self.assertTrue(strict_tensor_violations(base, drifted))

    def test_strict_index_criteria_requires_complete_and_exact_mapping(self):
        shards = {"s1.safetensors": ["a.weight", "b.weight"], "s2.safetensors": ["c.weight"]}
        weight_map = {"a.weight": "s1.safetensors", "b.weight": "s1.safetensors", "c.weight": "s2.safetensors"}
        self.assertEqual(strict_index_violations(shards, weight_map), [])
        missing, extra = dict(weight_map), dict(weight_map, **{"d.weight": "s2.safetensors"})
        missing.pop("c.weight")
        for bad in (missing, extra, dict(weight_map, **{"c.weight": "s1.safetensors"})):
            self.assertTrue(strict_index_violations(shards, bad))
        duplicate = {"s1.safetensors": ["a.weight"], "s2.safetensors": ["a.weight"]}
        self.assertTrue(strict_index_violations(duplicate, {"a.weight": "s1.safetensors"}))

    def test_config_semantics_accept_equivalent_and_reject_drift(self):
        entries = paired_entries()
        config = {"quantization_config": {"quant_method": "fp8"}}
        old = {"quantization_config": {"quant_method": "fp8", "ignore": ["lm_head"]}}
        new = {"text_config": {"quantization_config": {
            "quant_method": "fp8", "ignore": ["lm_head", "model.embed_tokens"]}}}
        self.assertEqual(config_semantic_violations(old, new, entries, paired_entries()), [])
        other_q = {"quantization_config": {"quant_method": "mxfp4"}}
        self.assertTrue(config_semantic_violations(config, other_q, entries, entries))
        more = dict(entries, **{"lm_head.weight": entry(), "lm_head.weight_scale_inv": entry("F32", (1,))})
        self.assertTrue(any("actually quantized tensor sets" in v for v in config_semantic_violations(config, config, entries, more)))
        orphan = dict(entries, **{"extra.weight_scale_inv": entry("F32", (1,))})
        self.assertTrue(any("orphan scale" in v for v in config_semantic_violations(config, config, orphan, orphan)))
        both = dict(entries, **{"model.layers.0.mlp.up_proj.scale": entry("F32", (1,))})
        self.assertTrue(any("multiple scales" in v for v in config_semantic_violations(config, config, both, both)))

    def test_rejection_list_covers_five_categories_with_registered_messages(self):
        compat = load_legacy_compat()
        def recipe(modifiers):
            return {"quant_stage": {"quant_modifiers": modifiers}}
        cases = [
            (recipe({"unknownModifier": {}}), "does not support chain"),
            (recipe({"generalDay0Modifier": {"scheme": "W8A8", "surprise": 1}}), "unsupported parameters"),
            (recipe({"generalDay0Modifier": {"scheme": "W8A8", "targets": ["Other"]}}), "only supports the default value"),
            ({"quant_stage": {"quant_modifiers": {"dequantModifier": {}}},
              "post_stage": {"quant_modifiers": {"fp8BasedDay0Modifier": {"scheme": "W8A8"}}}},
             "does not support chain"),
            (recipe({"dpskV4mixDequantModifier": {}, "dpskV4mixGeneralDay0Modifier": {}}),
             "has been migrated to the new engine recipe.*configs/day0/DeepSeek-V4-Flash-0731.yaml"),
            (recipe({"dpskV4mix2Mxfp4Fp8ChannelModifier": {}}),
             "has been migrated to the new engine recipe.*configs/mxfp4/DeepSeek-V4-Flash-0731.yaml"),
        ]
        for item, message in cases:
            with self.subTest(recipe=item):
                with self.assertRaisesRegex(ValueError, message):
                    compat.translate_legacy_recipe(item, str(ROOT))

    def test_int4_dequant_general_chain_translates_to_single_engine_recipe(self):
        compat = load_legacy_compat()
        for quant in ({"scheme": "W8A8", "ignore": ["lm_head"]},
                      {"scheme": "MXFP4", "ignore": ["lm_head"],
                       "fp8_channelwise_layers": ["self_attn"],
                       "mxfp4_layers": ["mlp.experts"]}):
            with self.subTest(scheme=quant["scheme"]):
                recipe = {"quant_stage": {"quant_modifiers": {
                    "int4DequantModifier": {}, "generalDay0Modifier": quant}}}
                self.assertFalse(rejected_as_unsupported_chain(compat, recipe))
                result, record = compat.translate_legacy_recipe(recipe, str(ROOT))
                params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
                self.assertEqual(record["chain"], ["int4DequantModifier", "generalDay0Modifier"])
                self.assertEqual(params["primary_scheme"], quant["scheme"])
                self.assertEqual((params["dequant_dtype"], params["int4_group_size"]),
                                 ("bf16", 32))
                self.assertEqual((params["config_writer"], params["scale_naming"]),
                                 ("compressed_tensors", "underscore"))
                self.assertEqual(params["sglang_wa"], quant["scheme"] == "MXFP4")
                self.assertEqual(record["parameter_sources"], {
                    "int4DequantModifier": {},
                    "generalDay0Modifier": {k: "recipe" for k in quant}})
                int4_regions = [r for r in params["regions"] if r.get("src") == "int4"]
                self.assertTrue(int4_regions)
                for region in int4_regions:
                    self.assertEqual(region["when"], "has_source_scale")
                self.assertEqual(int4_regions[0]["dst"], "bf16")
                dst_by_name = {r["name"]: r["dst"] for r in int4_regions}
                if quant["scheme"] == "MXFP4":
                    self.assertEqual(dst_by_name["legacy_int4_mxfp4"], "MXFP4")
                    self.assertEqual(dst_by_name["legacy_int4_bf16"], "bf16")
                else:
                    self.assertEqual(dst_by_name["legacy_int4_weights"], "W8A8")

    def test_dequant_general_chain_translates_to_single_engine_recipe(self):
        compat = load_legacy_compat()
        for quant in ({"scheme": "W8A8", "ignore": ["lm_head"]},
                      {"scheme": "MXFP4", "ignore": ["re:.*lm_head", "re:.*gate.*"],
                       "fp8_channelwise_layers": ["re:.*self_attn.*"],
                       "mxfp4_layers": ["re:.*block_sparse_moe.experts.*"]}):
            with self.subTest(scheme=quant["scheme"]):
                recipe = {"quant_stage": {"quant_modifiers": {
                    "dequantModifier": {}, "generalDay0Modifier": quant}}}
                self.assertFalse(rejected_as_unsupported_chain(compat, recipe))
                result, record = compat.translate_legacy_recipe(recipe, str(ROOT))
                params = result["quant_stage"]["quant_modifiers"]["GeneralQuantEngineModifier"]
                self.assertEqual(record["chain"], ["dequantModifier", "generalDay0Modifier"])
                self.assertEqual(params["primary_scheme"], quant["scheme"])
                self.assertEqual((params["dequant_dtype"], params["dequant_block_size"]),
                                 ("bf16", 128))
                self.assertEqual((params["config_writer"], params["scale_naming"]),
                                 ("compressed_tensors", "underscore"))
                self.assertEqual(params["sglang_wa"], quant["scheme"] == "MXFP4")
                self.assertEqual(record["parameter_sources"], {
                    "dequantModifier": {"ignore": "legacy_default"},
                    "generalDay0Modifier": {k: "recipe" for k in quant}})
                names = [r["name"] for r in params["regions"]]
                self.assertIn("legacy_fp8_ignore", names)
                self.assertIn("legacy_ignore", names)
                for region in params["regions"]:
                    if region.get("src") == "fp8_block":
                        self.assertEqual(region["when"], "has_source_scale")
                if quant["scheme"] == "MXFP4":
                    self.assertEqual(record["rule"], "fp8-general-mixed-mxfp4-v1")
                    self.assertIn("legacy_fp8_channelwise", names)
                    self.assertIn("legacy_fp8_mxfp4", names)
                    self.assertIn("legacy_fp8_bf16", names)
                else:
                    self.assertEqual(record["rule"], "fp8-general-regions-w8a8-v1")
                    self.assertEqual(names, ["legacy_experts", "legacy_fp8_ignore",
                                             "legacy_ignore", "legacy_norm",
                                             "legacy_fp8_weights", "legacy_weights", "fallback"])

    def test_new_engine_supports_regex_ignore(self):
        source = (ROOT / REGION_ROUTER_FILE).read_text(encoding="utf-8")
        self.assertNotIn("regex 're:' syntax is not supported", source, "the engine should support re: regex ignore")

    def test_legacy_compat_layer_does_not_scan_source(self):
        source = (ROOT / LEGACY_COMPAT_FILE).read_text(encoding="utf-8")
        for forbidden in ("_source_tensors", "safe_open", "inspect_source_regions"):
            self.assertNotIn(forbidden, source)

    def test_translation_record_has_seven_frozen_fields(self):
        compat = load_legacy_compat()
        saved_rule = compat.general_quant_rule
        compat.general_quant_rule = lambda params: (
            {"regions": [{"name": "fallback", "match": "*", "when": "always", "src": "bf16"}]},
            {"rule": "general-bf16-regions-w8a8-v2", "normalized_params": params,
             "ignore_patterns": [], "layer_patterns": {},
             "region_summary": [{"name": "fallback"}],
             "output_contract": {"kind": "general"}, "parameter_sources": {}})
        try:
            _, record = compat.translate_legacy_recipe(
                {"quant_stage": {"quant_modifiers": {"generalDay0Modifier": {"scheme": "W8A8"}}}}, str(ROOT))
        finally:
            compat.general_quant_rule = saved_rule
        required = {"version", "backend", "rule", "chain", "normalized_params", "parameter_sources", "unsupported_chains"}
        self.assertTrue(required <= set(record), f"translation record misses fields: {sorted(required - set(record))}")
        self.assertEqual((record["version"], record["backend"]), (1, "engine"))
        self.assertEqual(record["chain"], ["generalDay0Modifier"])
        self.assertEqual(record["parameter_sources"]["scheme"], "recipe")
        self.assertEqual([item["id"] for item in record["unsupported_chains"]], [])
        self.assertTrue(set(record["normalized_params"]) <= set(record["parameter_sources"]))

    def test_deepseek_v4_recipes_match_native_templates(self):
        compat = load_legacy_compat()
        for group, stem, template in (
                ("day0", "DeepSeek-V4-Flash", "DeepSeek-V4-Flash-0731"),
                ("day0", "DeepSeek-V4-Pro", "DeepSeek-V4-Pro-0813"),
                ("mxfp4", "DeepSeek-V4-Flash", "DeepSeek-V4-Flash-0731"),
                ("mxfp4", "DeepSeek-V4-Pro", "DeepSeek-V4-Pro-0813")):
            with self.subTest(group=group, recipe=stem):
                path = ROOT / f"src/qlean/configs/{group}/{stem}.yaml"
                expected = ROOT / f"src/qlean/configs/{group}/{template}.yaml"
                text = path.read_text(encoding="utf-8")
                self.assertEqual(text, expected.read_text(encoding="utf-8"))
                self.assertIn("quantization_modifiers:", text)
                self.assertIn("GeneralQuantEngineModifier:", text)
                native = {"quant_stage": {"quantization_modifiers": {
                    "GeneralQuantEngineModifier": {"primary_scheme": "W8A8"}}}}
                result, record = compat.translate_legacy_recipe(native, str(ROOT))
                self.assertEqual(result, native)
                self.assertIsNone(record)

    def test_migrated_chain_rejection_points_to_native_template(self):
        compat = load_legacy_compat()
        for modifiers, reference in (
                ({"dpskV4mixDequantModifier": {}, "dpskV4mixGeneralDay0Modifier": {}},
                 "configs/day0/DeepSeek-V4-Flash-0731.yaml"),
                ({"dpskV4mix2Mxfp4Fp8ChannelModifier": {}},
                 "configs/mxfp4/DeepSeek-V4-Flash-0731.yaml")):
            with self.subTest(reference=reference):
                recipe = {"quant_stage": {"quant_modifiers": modifiers}}
                with self.assertRaises(ValueError) as ctx:
                    compat.translate_legacy_recipe(recipe, str(ROOT))
                message = str(ctx.exception)
                self.assertIn("has been migrated to the new engine recipe", message)
                self.assertIn(f"see {reference} for the reference layout", message)
                self.assertIn("adjust its regions", message)
                self.assertIn("instead of copying it verbatim", message)
                self.assertNotIn("original entry", message)
                self.assertIn("does not fall back to the legacy engine", message)
        with self.assertRaisesRegex(ValueError, "does not support chain"):
            compat.translate_legacy_recipe(
                {"quant_stage": {"quant_modifiers": {"unknownModifier": {}}}}, str(ROOT))

    def test_native_gptq_recipe_passes_through(self):
        compat = load_legacy_compat()
        recipe = {"quant_stage": {"quant_modifiers": {"GPTQModifier": {"scheme": "MXFP4"}}}}
        result, record = compat.translate_legacy_recipe(recipe, str(ROOT))
        self.assertEqual(result, recipe)
        self.assertIsNone(record)

if __name__ == "__main__":
    unittest.main()
