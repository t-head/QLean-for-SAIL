# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The engine region matching supports the 're:' regex ignore of legacy recipes, with the same semantics as the legacy _match_name."""

import fnmatch
import re

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def _legacy_match_name(name, target):
    """The legacy compressed_tensors _match_name convention (renamed to match_name in 0.18, semantics unchanged)."""
    if target.startswith("re:"):
        return re.match(target.removeprefix("re:"), name) is not None
    return target == name


def _unused_callback(*args, **kwargs):
    raise AssertionError("Regex ignore tests must not run conversion callbacks")


_NAMES = [
    "lm_head.weight",
    "model.embed_tokens.weight",
    "model.norm.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.experts.gate_up_proj",
    "model.layers.10.self_attn.q_proj.weight",
    "model.layers.2.self_attn.k_proj.weight",
    "model.visual.proj.weight",
    "model.[0].weight",
    "re:literal.weight",
]

_PATTERNS = [
    "re:.*lm_head",
    "re:lm_head",
    "re:lm_head$",
    "re:.*lm_head$",
    r"re:model\.layers\.\d+\.mlp\..*",
    r"re:^model\.embed_tokens$",
    "re:.*attn.*",
    "re:.*experts$",
    "re:",
    "lm_head.weight",
    "model.embed_tokens.weight",
    "model.layers.10.self_attn.q_proj.weight",
]


def _expected_match(name, pattern):
    # The legacy _match_name only accepts 're:' or an exact name; glob is an engine extension and is no longer compared against the legacy semantics.
    if pattern.startswith("re:") or not any(char in pattern for char in "*?["):
        return _legacy_match_name(name, pattern)
    return fnmatch.fnmatchcase(name, pattern)


@pytest.mark.parametrize("pattern", _PATTERNS)
def test_match_pattern_matches_legacy_match_name(pattern):
    from qlean.modifiers_engine._runtime import region_router as router

    for name in _NAMES:
        assert router._match_pattern(name, pattern) == _legacy_match_name(name, pattern), (
            name, pattern)


def test_regex_uses_prefix_match_not_fullmatch_or_search():
    from qlean.modifiers_engine._runtime import region_router as router

    assert router._match_pattern("lm_head.weight", "re:lm_head")
    assert not router._match_pattern("lm_head.weight", "re:lm_head$")
    assert not router._match_pattern("x.lm_head.weight", "re:lm_head")
    assert router._match_pattern("x.lm_head.weight", "re:.*lm_head")


def test_list_patterns_mix_regex_glob_and_exact():
    from qlean.modifiers_engine._runtime import region_router as router

    patterns = ["re:.*lm_head", "model.embed_tokens.weight", "*.norm.weight"]
    for name in _NAMES:
        expected = any(_expected_match(name, p) for p in patterns)
        assert router._match_pattern(name, patterns) == expected


def test_validate_regions_accepts_regex_and_rejects_invalid_regex():
    from qlean.modifiers_engine._runtime import region_router as router

    valid = [
        {"name": "ignored", "match": ["re:.*lm_head", r"re:model\.layers\.\d+\.mlp\..*"],
         "dst": "W8A8"},
        {"name": "fallback", "match": "*"},
    ]
    router.validate_regions(valid)
    with pytest.raises(ValueError, match="region 'ignored'.*regex"):
        router.validate_regions([
            {"name": "ignored", "match": "re:[", "dst": "W8A8"},
            {"name": "fallback", "match": "*"},
        ])


def test_prepared_matcher_rejects_invalid_regex_with_region_name():
    from qlean.modifiers_engine._runtime import region_router as router

    with pytest.raises(ValueError, match="region 'first'.*regex"):
        router.PreparedRegionMatcher([
            {"name": "first", "match": ["*.weight", "re:(unclosed"], "dst": "W8A8"},
            {"name": "fallback", "match": "*"},
        ])


@pytest.mark.parametrize("name", [
    "lm_head.weight",
    "model.embed_tokens.weight",
    "model.layers.0.mlp.experts.gate_up_proj",
    "model.layers.3.self_attn.q_proj.weight",
])
@pytest.mark.parametrize("has_scale", [False, True])
def test_prepared_matcher_preserves_regex_order_and_when(name, has_scale):
    from qlean.modifiers_engine._runtime import region_router as router

    regions = [
        {"name": "regex_cond", "match": r"re:model\.layers\.\d+\.self_attn\..*", "src": "fp8_block",
         "dst": "FP8_DYNAMIC", "when": "has_source_scale"},
        {"name": "regex_ignore", "match": ["re:.*lm_head", "re:.*experts$"], "dst": "bf16"},
        # Fused expert weights with scales must not fall through to a silent copy.
        {"name": "fused_expert", "match": r"re:.*experts\.gate_up_proj$", "dst": "bf16"},
        {"name": "glob", "match": "*.weight", "dst": "W8A8"},
        {"name": "fallback", "match": "*"},
    ]
    weight_map = {name: "model.safetensors"}
    if has_scale:
        weight_map[name + "_scale_inv"] = "model.safetensors"
    cfg = {"_regions": regions}
    matcher = router.PreparedRegionMatcher(regions)
    expected_positions = [(ri, pi) for ri, region in enumerate(regions)
                          for pi, pattern in enumerate(router.region_patterns(region))
                          if router._match_pattern(name, pattern)]
    assert matcher.match_positions(name) == expected_positions

    expected = router.spec_plan_fn(name, [2, 4], cfg, weight_map)
    actual = router.spec_plan_fn(name, [2, 4], cfg, weight_map, matcher=matcher)
    assert (actual.ops, actual.meta, actual.tag) == (expected.ops, expected.meta, expected.tag)

    matched_region, matched_pattern = matcher.select(name, weight_map)
    expected_region = router.match_region(name, [2, 4], weight_map, regions)
    assert matched_region == expected_region
    assert matched_pattern == router.match_patterns(name, expected_region)[0]


def test_prepared_regex_queries_do_not_recompile_or_revalidate(monkeypatch):
    from qlean.modifiers_engine._runtime import region_router as router

    regions = [
        {"name": "regex", "match": [rf"re:model\.{i}\.weight" for i in range(64)],
         "dst": "W8A8"},
        {"name": "fallback", "match": "*"},
    ]
    matcher = router.PreparedRegionMatcher(regions)
    calls = []
    original = router.fnmatch.fnmatchcase

    def no_validation(pattern):
        raise AssertionError("matching queries must not validate the pattern again")

    def no_compile(*args, **kwargs):
        raise AssertionError("matching queries must not compile the regex again")

    def record(name, pattern):
        calls.append(pattern)
        return original(name, pattern)

    monkeypatch.setattr(router, "_validate_match_pattern", no_validation)
    monkeypatch.setattr(router.re, "compile", no_compile)
    monkeypatch.setattr(router.fnmatch, "fnmatchcase", record)
    for i in range(8):
        result = router.spec_plan_fn(f"model.{i}.weight", [2, 4], {"_regions": regions},
                                     matcher=matcher)
        assert result.meta["region"] == "regex"
    assert calls == ["*"] * 8


def test_shard_run_spec_validates_and_resolves_regex_maps(tmp_path):
    from qlean.modifiers_engine._runtime import engine

    params = dict(model_path=str(tmp_path / "source"), save_path=str(tmp_path / "output"),
                  source_files=[], weight_map={}, process_tensor=_unused_callback,
                  expected_output_keys=_unused_callback, finalize=_unused_callback)
    spec = engine.ShardRunSpec(
        **params,
        dequant_map={"re:.*lm_head": None, "*.weight": "fp8_block"},
        stream_map={"re:.*experts.*": 4},
    )
    assert engine._resolve_dequant("lm_head.weight", spec.dequant_map) is None
    assert engine._resolve_dequant("model.layers.0.mlp.weight", spec.dequant_map) is not None
    assert engine._resolve_stream("model.layers.0.mlp.experts.gate_up_proj", spec.stream_map) == 4
    assert engine._resolve_stream("model.layers.0.self_attn.weight", spec.stream_map) is None
    with pytest.raises(ValueError, match=r"ShardRunSpec\.dequant_map\['re:\['\].*regex"):
        engine.ShardRunSpec(**params, dequant_map={"re:[": None})
    with pytest.raises(ValueError, match=r"ShardRunSpec\.stream_map\['re:\['\].*regex"):
        engine.ShardRunSpec(**params, stream_map={"re:[": 4})


def test_source_inspect_counts_regex_hits(tmp_path, monkeypatch):
    from qlean.modifiers_engine._runtime import source_inspect as inspect

    names = ["model.layers.0.mlp.weight", "model.layers.1.mlp.weight", "lm_head.weight"]
    regions = [
        {"name": "ignore", "match": r"re:lm_head\.weight$"},
        {"name": "quant", "match": [r"re:model\.layers\.\d+\.mlp\.weight"], "dst": "W8A8"},
        {"name": "fallback", "match": "*"},
    ]
    weight_map = {name: "model.safetensors" for name in names}
    (tmp_path / "model.safetensors").touch()
    header = {name: {"dtype": "BF16", "shape": [2, 4]} for name in names}
    monkeypatch.setattr(inspect, "_read_safetensors_header", lambda path: header)
    stats = inspect.inspect_source_regions(str(tmp_path), weight_map, regions)
    assert {k: v["count"] for k, v in stats.items()} == {"ignore": 1, "quant": 2}
