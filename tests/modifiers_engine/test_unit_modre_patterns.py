# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The 'modre:' pattern matches the module part of a tensor name with the original legacy regex and checks the parameter name separately."""

import sys

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


@pytest.mark.parametrize("pattern,name,expected", [
    ("modre:weight:foo|bar", "foo.weight", True),
    ("modre:weight:foo|bar", "foo.bias", False),
    ("modre:weight:foo|bar", "bar.weight", True),
    ("modre:weight:foo(?!\\.)", "foo.weight", True),
    # Possessive quantifiers require Python 3.11+; the package also supports 3.10.
    pytest.param("modre:weight:.*+", "foo.weight", True,
                 marks=pytest.mark.skipif(sys.version_info < (3, 11),
                                          reason="possessive quantifiers need Python 3.11+")),
    ("modre::.*mtp.*", "model.mtp.layers.0.gate.bias", True),
    ("modre:weight:^lm_head$", "lm_head.weight", True),
    ("modre:weight:^lm_head$", "x.lm_head.weight", False),
    ("modre:weight:foo", "foo", False),
    ("modre:weight:foo:bar", "foo:bar.weight", True),
])
def test_match_single_pattern_module_semantics(pattern, name, expected):
    from qlean.modifiers_engine._runtime.region_router import _match_single_pattern

    assert _match_single_pattern(name, pattern) is expected


@pytest.mark.parametrize("pattern", ["modre:weight:[", "modre:weight", "modre:"])
def test_validate_rejects_malformed_modre(pattern):
    from qlean.modifiers_engine._runtime.region_router import _validate_match_pattern

    with pytest.raises(ValueError):
        _validate_match_pattern(pattern)


def test_prepared_matcher_modre_agrees_with_slow_path():
    from qlean.modifiers_engine._runtime import region_router as router

    regions = [
        {"name": "ignore", "match": ["modre:weight:.*mtp.*", "modre::^lm_head$"],
         "optional": True},
        {"name": "quant", "match": "modre:weight:.*", "dst": "W8A8"},
        {"name": "fallback", "match": "*"},
    ]
    matcher = router.PreparedRegionMatcher(regions)
    names = ["model.mtp.layers.0.gate.weight", "model.mtp.layers.0.gate.bias",
             "lm_head.weight", "model.layers.0.mlp.gate_proj.weight", "image_start"]
    for name in names:
        expected = [(ri, pi) for ri, region in enumerate(regions)
                    for pi, pattern in enumerate(router.region_patterns(region))
                    if router._match_pattern(name, pattern)]
        assert matcher.match_positions(name) == expected, name


def test_modre_patterns_resolve_in_dequant_map():
    from qlean.modifiers_engine._runtime import engine, region_router as router

    regions = [
        {"name": "fp8_mtp", "match": "modre:weight:.*mtp.*", "src": "fp8_block",
         "dst": "FP8_DYNAMIC", "when": "has_source_scale"},
        {"name": "fallback", "match": "*", "src": "bf16"},
    ]
    dequant_map = router.derive_dequant_map(regions)
    assert engine._resolve_dequant("model.mtp.layers.0.gate.weight", dequant_map) is not None
    assert engine._resolve_dequant("model.mtp.layers.0.gate.bias", dequant_map) is None


def test_translation_emits_modre_patterns():
    from qlean.core.legacy_rules import _module_pattern_to_tensor_pattern

    assert _module_pattern_to_tensor_pattern("re:foo|bar", param="weight") == "modre:weight:foo|bar"
    assert _module_pattern_to_tensor_pattern("lm_head") == "modre::^lm_head$"