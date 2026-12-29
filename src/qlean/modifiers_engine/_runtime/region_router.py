# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import fnmatch
import functools
import logging
import math
import re
from copy import deepcopy
from typing import Callable, Optional, Sequence, Union

from qlean.modifiers_engine._runtime.plan import (
    Plan, ROW_WISE_SCHEMES, has_scaled_companion, passthrough_source_keys,
)
from qlean.modifiers_engine._runtime.scale_utils import (
    find_scale_name, output_scale_name, output_weight_name,
)

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_ROWS = 1024 * 1024


def module_name(name: str) -> str:
    if "." not in name:
        return name
    return name.rsplit(".", 1)[0]


def param_name(name: str) -> str:
    # Dotless keys (e.g. multimodal markers such as "image_start") are their own param.
    return name.rsplit(".", 1)[-1]


SRC_KINDS = ("bf16", "fp8_block", "nvfp4", "int4", "mxfp4", "mxfp8")
DST_KINDS = ("bf16", "W8A8", "MXFP4", "MXFP8", "NVFP4", "FP8_DYNAMIC",
             "FP8_BLOCK", "acext_int4", "passthrough")
WHEN_KINDS = ("always", "has_source_scale", "no_source_scale")
EXPERT_MODES = ("none", "unpack")
FP8_SEARCH_DSTS = frozenset({"FP8_DYNAMIC", "FP8_BLOCK"})
REGION_SEARCH_FIELDS = frozenset({
    "scale_search", "mse_divisor_min", "mse_divisor_max",
    "mse_divisor_step", "mse_refine_step",
})
REGION_SEARCH_NUMERIC_FIELDS = (
    "mse_divisor_min", "mse_divisor_max", "mse_divisor_step", "mse_refine_step",
)
SCALE_SEARCH_KINDS = ("absmax", "mse")
REGION_FIELDS = frozenset({"name", "match", "when", "dst", "expert_mode",
                           "split_gate_up", "transpose", "src",
                           "chunked", "chunk_rows", "optional", *REGION_SEARCH_FIELDS})
# Fused MoE weights that lack a ".weight" suffix.
_FUSED_EXPERT_PARAMS = frozenset({"gate_up_proj", "down_proj"})

SRC_PROVIDER = {
    "bf16": None,
    "fp8_block": "fp8_block",
    "nvfp4": "nvfp4",
    "int4": "int4",
    "mxfp4": "mxfp4",
    "mxfp8": "mxfp8",
}

SRC_KIND = {"fp8_block": "fp8", "nvfp4": "nvfp4", "int4": "int4",
            "mxfp4": "mxfp4", "mxfp8": "mxfp8"}

CONSUMED_SOURCE_SUFFIXES = {
    "bf16": (),
    "fp8_block": ("_scale_inv", ".scale", "weight_scale"),
    "nvfp4": ("_scale", "_scale_2"),
    "int4": ("weight_scale", "weight_shape"),
    "mxfp4": (".scale", "weight_scale", "weight_offset", "weight_shape", "scale_bias"),
    "mxfp8": (".scale", "weight_scale", "_scale_inv"),
}

_ENGINE_DEFAULT_SCALE_SUFFIXES = ("_scale_inv", ".scale")

# A shared global scalar cannot express conflicting per-source values.
SRC_GLOBAL_PARAMS = {
    "fp8_block": ("dequant_block_size",),
    "nvfp4": ("nvfp4_group_size",),
    "int4": ("int4_group_size",),
}


def normalize_regions(regions: list) -> list:
    if not isinstance(regions, list) or not regions:
        raise ValueError("regions must be a nonempty list")

    normalized = []
    for i, region in enumerate(regions):
        if not isinstance(region, dict):
            raise ValueError(
                f"regions[{i}] must be a dict, got {type(region).__name__}"
            )
        copied = deepcopy(region)
        for field, kinds in (("src", SRC_KINDS), ("dst", DST_KINDS)):
            value = region.get(field)
            if value is None:
                continue
            canonical = {kind.lower(): kind for kind in kinds}
            if not isinstance(value, str) or value.lower() not in canonical:
                raise ValueError(
                    f"regions[{i}] (region {region.get('name')!r}): "
                    f"invalid {field} {value!r}; allowed: {kinds} "
                    f"(case-insensitive)"
                )
            copied[field] = canonical[value.lower()]
        if "scale_search" in region:
            search = region["scale_search"]
            canonical = {kind.lower(): kind for kind in SCALE_SEARCH_KINDS}
            if not isinstance(search, str) or search.lower() not in canonical:
                raise ValueError(
                    f"regions[{i}] (region {region.get('name')!r}): "
                    f"invalid scale_search {search!r}; allowed: {SCALE_SEARCH_KINDS} "
                    f"(case-insensitive)"
                )
            copied["scale_search"] = canonical[search.lower()]
        for field in REGION_SEARCH_NUMERIC_FIELDS:
            if field not in region:
                continue
            value = region[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"regions[{i}] (region {region.get('name')!r}): "
                    f"invalid {field} {value!r}; expected a finite number"
                )
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(
                    f"regions[{i}] (region {region.get('name')!r}): "
                    f"invalid {field} {value!r}; expected a finite number"
                )
            copied[field] = float(value)
        normalized.append(copied)
    return normalized


def _parse_module_pattern(pattern: str) -> tuple:
    """Split 'modre:<param>:<regex>'; an empty param matches any parameter name."""
    parts = pattern.split(":", 2)
    if len(parts) != 3:
        raise ValueError(
            f"match pattern {pattern!r} must be 'modre:<param>:<regex>' "
            "(empty param matches any parameter name)"
        )
    return parts[1], parts[2]


def _validate_match_pattern(pattern: str) -> None:
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"match pattern {pattern!r} must be a nonempty glob, 're:' regex or 'modre:' module regex string")
    if pattern.startswith("modre:"):
        _, regex = _parse_module_pattern(pattern)
        try:
            re.compile(regex)
        except re.error as exc:
            raise ValueError(
                f"match pattern {pattern!r}: invalid regex in 'modre:' pattern: {exc}"
            ) from exc
    elif pattern.startswith("re:"):
        try:
            re.compile(pattern[3:])
        except re.error as exc:
            raise ValueError(
                f"match pattern {pattern!r}: invalid regex in 're:' pattern: {exc}"
            ) from exc


def _validate_region_search(region: dict, name: str) -> None:
    search = region.get("scale_search", "absmax")
    if search not in SCALE_SEARCH_KINDS:
        raise ValueError(
            f"region {name!r}: invalid scale_search {search!r}; "
            f"allowed: {SCALE_SEARCH_KINDS}"
        )
    mse_fields = sorted(
        field for field in REGION_SEARCH_FIELDS
        if field != "scale_search" and field in region
    )
    if search == "absmax":
        if mse_fields:
            raise ValueError(
                f"region {name!r}: {mse_fields} require scale_search: mse"
            )
        return
    grid_fields = ("mse_divisor_min", "mse_divisor_max", "mse_divisor_step")
    missing = [field for field in grid_fields if field not in region]
    if missing:
        raise ValueError(
            f"region {name!r}: scale_search: mse requires explicit "
            f"mse_divisor_min, mse_divisor_max, mse_divisor_step"
        )
    divisor_min, divisor_max, divisor_step = (region[f] for f in grid_fields)
    if divisor_min <= 0 or divisor_max < divisor_min or divisor_step <= 0:
        raise ValueError(
            f"region {name!r}: Invalid MSE divisor grid: requires min > 0, "
            f"max >= min, step > 0, got min={divisor_min}, "
            f"max={divisor_max}, step={divisor_step}"
        )
    refine = region.get("mse_refine_step")
    if refine is not None and refine < 0:
        raise ValueError(
            f"region {name!r}: mse_refine_step must be >= 0 (0 disables the "
            f"two-stage refinement); got {refine}"
        )


def validate_regions(regions: list) -> None:
    if not isinstance(regions, list) or not regions:
        raise ValueError("regions must be a nonempty list")

    seen = set()
    for i, region in enumerate(regions):
        if not isinstance(region, dict):
            raise ValueError(
                f"regions[{i}] must be a dict, got {type(region).__name__}"
            )
        unknown = set(region) - REGION_FIELDS
        if unknown:
            raise ValueError(
                f"regions[{i}] has unknown fields: {sorted(unknown, key=repr)}; "
                f"allowed: {sorted(REGION_FIELDS)}"
            )

        name = region.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"regions[{i}] requires name (nonempty str)")
        if name in seen:
            raise ValueError(
                f"Duplicate region name: {name!r}; hit counts would be merged"
            )
        seen.add(name)

        patterns = region_patterns(region)
        if not patterns:
            raise ValueError(f"region {name!r}: match must be a nonempty list[str]")
        for pattern in patterns:
            try:
                _validate_match_pattern(pattern)
            except ValueError as exc:
                raise ValueError(f"region {name!r}: {exc}") from exc

        when = region.get("when", "always")
        if when not in WHEN_KINDS:
            raise ValueError(
                f"region {name!r}: invalid when {when!r}; allowed: {WHEN_KINDS}"
            )

        dst = region.get("dst")
        if dst is not None and dst not in DST_KINDS:
            raise ValueError(
                f"region {name!r}: invalid dst {dst!r}; allowed: {DST_KINDS} (omit for passthrough)"
            )

        src = region.get("src")
        if src is not None and src not in SRC_KINDS:
            raise ValueError(
                f"region {name!r}: invalid src {src!r}; allowed: {SRC_KINDS}"
            )

        present = sorted(REGION_SEARCH_FIELDS & set(region))
        if present and dst not in FP8_SEARCH_DSTS:
            raise ValueError(
                f"region {name!r}: scale search fields {present} require "
                f"dst=FP8_DYNAMIC or dst=FP8_BLOCK, got dst={dst!r}; "
                f"acext_int4 MSE is configured with modifier-level "
                f"scale_search/mse_divisor_*"
            )
        if dst in FP8_SEARCH_DSTS:
            _validate_region_search(region, name)

        eff_src = effective_src(region)
        if dst is None and eff_src != "bf16":
            raise ValueError(
                f"region {name!r}: missing dst with src={eff_src!r}. "
                f"Without a cast, dequantized output keeps dequant_dtype. "
                f"Set dst: bf16 to dequantize to bf16, "
                f"or dst: passthrough to preserve source weights and scales "
                f"without dequantization or requantization. "
                f"dst is required for config scheme / ignore / expert_dtype"
            )
        if dst == "bf16" and eff_src == "bf16":
            raise ValueError(
                f"region {name!r}: dst: bf16 with src: bf16 is a no-op; "
                f"omit dst for passthrough"
            )

        expert_mode = region.get("expert_mode", "none")
        if expert_mode not in EXPERT_MODES:
            raise ValueError(
                f"region {name!r}: invalid expert_mode {expert_mode!r}; "
                f"allowed: {EXPERT_MODES}"
            )

        split_gate_up = region.get("split_gate_up", False)
        if not isinstance(split_gate_up, bool):
            raise ValueError(
                f"region {name!r}: split_gate_up must be bool, got {split_gate_up!r}"
            )

        transpose = region.get("transpose", "auto")
        if transpose not in ("auto", True, False):
            raise ValueError(
                f"region {name!r}: invalid transpose {transpose!r}; "
                f"allowed: 'auto' | true | false"
            )

        optional = region.get("optional", False)
        if not isinstance(optional, bool):
            raise ValueError(
                f"region {name!r}: optional must be bool, got {optional!r}"
            )

        chunked = region.get("chunked", False)
        if not isinstance(chunked, bool):
            raise ValueError(
                f"region {name!r}: chunked must be bool, got {chunked!r}"
            )
        chunk_rows = region.get("chunk_rows")
        if chunk_rows is not None and not (
            isinstance(chunk_rows, int) and not isinstance(chunk_rows, bool)
            and chunk_rows > 0
        ):
            raise ValueError(
                f"region {name!r}: chunk_rows must be a positive integer, got {chunk_rows!r}"
            )
        if not chunked and chunk_rows is not None:
            raise ValueError(
                f"region {name!r}: chunk_rows requires chunked: true"
            )
        if chunked:
            # Streaming requires row-independent source scales and quantization without layout changes.
            if dst not in ROW_WISE_SCHEMES:
                raise ValueError(
                    f"region {name!r}: chunked requires a row-wise dst in "
                    f"{sorted(ROW_WISE_SCHEMES)}, got dst={dst!r}; "
                    f"chunk boundaries can split 128x128 quantization blocks."
                )
            if eff_src != "mxfp8":
                raise ValueError(
                    f"region {name!r}: chunked requires src=mxfp8 (fp8 weights + "
                    f"e8m0 scales grouped by 32 along K, independent along M), "
                    f"got src={eff_src!r}; fp8_block scales also span M, "
                    f"so chunk boundaries can split scale blocks."
                )
            if expert_mode != "none":
                raise ValueError(
                    f"region {name!r}: chunked does not support expert_mode={expert_mode!r} "
                    f"(unpacking changes layout; streaming requires a single 2D tensor)."
                )
            if split_gate_up:
                raise ValueError(
                    f"region {name!r}: chunked does not support split_gate_up."
                )

        if dst == "passthrough":
            if expert_mode != "none" or split_gate_up or transpose is True:
                raise ValueError(
                    f"region {name!r}: passthrough cannot unpack, split or transpose weights"
                )

    last = regions[-1]
    last_match = last.get("match", "*")
    if last_match != "*" or last.get("when", "always") != "always":
        raise ValueError(
            "regions must end with an explicit fallback "
            "{name: fallback, match: '*', when: always}; "
            "do not rely on implicit copy when nothing matches"
        )


def effective_src(region: dict) -> str:
    # YAML src: null must use the default too.
    return region.get("src") or "bf16"


def is_passthrough(region: dict) -> bool:
    return region.get("dst") == "passthrough"


def spec_lazy_input(name: str, shape: list, cfg: dict, weight_map=None, *,
                    matcher=None) -> bool:
    if "." not in name:
        return False
    region = match_region(name, shape, weight_map, cfg["_regions"], matcher=matcher)
    return region is not None and is_passthrough(region)


def validate_region_srcs(regions: list) -> None:
    param_owner = {}
    for region in regions:
        src = effective_src(region)
        for param in SRC_GLOBAL_PARAMS.get(src, ()):
            owner = param_owner.get(param)
            if owner is not None and owner != src:
                raise NotImplementedError(
                    f"src {owner!r} and src {src!r} share global parameter {param!r}; "
                    f"conflicting scalar values require a future per-region "
                    f"src {{kind, params}} schema"
                )
            param_owner[param] = src


def _region_when_ok(name: str, weight_map: Optional[dict],
                    region: dict) -> bool:
    when = region.get("when", "always")
    if when == "always":
        return True

    src = effective_src(region)
    if src == "bf16" or weight_map is None:
        has = False
    else:
        has = find_scale_name(
            name, weight_map, kind=SRC_KIND[src]
        ) is not None

    return has if when == "has_source_scale" else not has


def _match_single_pattern(name: str, pattern: str) -> bool:
    if pattern.startswith("modre:"):
        # Legacy module-name semantics: regex prefix match on the module part,
        # with the parameter name checked separately.
        param, regex = _parse_module_pattern(pattern)
        module, dot, last = name.rpartition(".")
        if not dot or (param and last != param):
            return False
        return re.match(regex, module) is not None
    if pattern.startswith("re:"):
        # Legacy _match_name semantics: regex prefix match, not fullmatch/search.
        return re.match(pattern[3:], name) is not None
    return fnmatch.fnmatchcase(name, pattern)


def _match_pattern(name: str, pattern: Union[str, list]) -> bool:
    patterns = pattern if isinstance(pattern, list) else [pattern]
    if not patterns:
        raise ValueError("match must be a nonempty list[str]")
    for item in patterns:
        _validate_match_pattern(item)
    return any(_match_single_pattern(name, item) for item in patterns)


def region_patterns(region: dict) -> list:
    match = region.get("match", "*")
    return list(match) if isinstance(match, list) else [match]


def match_patterns(name: str, region: dict) -> list:
    """Ignore when to distinguish pattern misses from condition rejections."""
    return [p for p in region_patterns(region) if _match_pattern(name, p)]


class PreparedRegionMatcher:
    """Standalone matching snapshot; prepare it again after the configuration changes, it is never written into transform_cfg."""

    def __init__(self, regions: list):
        self.regions = deepcopy(regions)
        self.patterns = []
        self._exact = {}
        self._globs = []
        self._regexes = []
        self._module_regexes = []
        for ri, region in enumerate(self.regions):
            patterns = tuple(region_patterns(region))
            if not patterns:
                raise ValueError(f"region {region.get('name')!r}: match must be a nonempty list[str]")
            self.patterns.append(patterns)
            for pi, pattern in enumerate(patterns):
                try:
                    _validate_match_pattern(pattern)
                except ValueError as exc:
                    raise ValueError(f"region {region.get('name')!r}: {exc}") from exc
                if pattern.startswith("modre:"):
                    param, regex = _parse_module_pattern(pattern)
                    self._module_regexes.append((ri, pi, param, re.compile(regex)))
                elif pattern.startswith("re:"):
                    self._regexes.append((ri, pi, re.compile(pattern[3:])))
                elif any(char in pattern for char in "*?["):
                    self._globs.append((ri, pi, pattern))
                else:
                    self._exact.setdefault(pattern, []).append((ri, pi))

    def match_positions(self, name: str) -> list:
        hits = list(self._exact.get(name, ()))
        hits.extend((ri, pi) for ri, pi, pattern in self._globs
                    if fnmatch.fnmatchcase(name, pattern))
        hits.extend((ri, pi) for ri, pi, regex in self._regexes
                    if regex.match(name) is not None)
        if self._module_regexes:
            module, dot, last = name.rpartition(".")
            if dot:
                hits.extend((ri, pi) for ri, pi, param, regex in self._module_regexes
                            if (not param or last == param) and regex.match(module) is not None)
        return sorted(hits)

    def select(self, name: str, weight_map=None, *, matches=None):
        if matches is None:
            matches = self.match_positions(name)
        previous = None
        for ri, pi in matches:
            if ri == previous:
                continue
            previous = ri
            region = self.regions[ri]
            if _region_when_ok(name, weight_map, region):
                return region, self.patterns[ri][pi]
        return None, None


def match_region(name: str, shape: list,
                 weight_map: Optional[dict], regions: list, *, matcher=None):
    if matcher is not None:
        return matcher.select(name, weight_map)[0]
    for region in regions:
        if not _match_pattern(name, region.get("match", "*")):
            continue
        if not _region_when_ok(name, weight_map, region):
            continue
        return region
    return None


def _resolve_transpose(name: str, shape: list, region: dict, cfg: dict) -> bool:
    transpose = region.get("transpose", "auto")
    if transpose is True or transpose is False:
        return transpose
    hidden = cfg.get("hidden_size")
    if hidden is None:
        raise ValueError(
            "transpose: auto requires hidden_size, got None; "
            "check recipe hidden_size or config.json "
            "text_config.hidden_size / hidden_size"
        )
    # Compare against the shape as given (stored at planning time).
    if param_name(name) == "gate_up_proj":
        return hidden == shape[1]
    return hidden == shape[-1]


# Packed sources store fewer columns (int4: 8 codes per i32, mxfp4/nvfp4: 2 per
# byte). Planning sees stored shapes and must unfold them; the executor re-plans on
# the already decoded shape and passes decoded_shape=True so nothing is unfolded twice.
_PACKED_COL_FACTOR = {"int4": 8, "mxfp4": 2, "nvfp4": 2}


def _logical_shape(shape: list, region: dict, decoded_shape: bool = False) -> list:
    if decoded_shape:
        return shape
    factor = _PACKED_COL_FACTOR.get(effective_src(region), 1)
    if factor == 1 or not shape:
        return shape
    return [*shape[:-1], shape[-1] * factor]


# Grouped destinations: K must be a multiple of the group on the decoded shape.
_DST_GROUP_SIZE = {"NVFP4": 16, "MXFP8": 32}


def _scale_spec(out_base: str, cfg: dict, *, name=None, region=None,
                weight_map=None):
    if out_base.endswith("weight_packed"):
        raise ValueError(
            f"_scale_spec received an unnormalized packed output key {out_base!r}; use"
            f" output_weight_name first to produce *.weight "
            f"and avoid unsupported weight_packed/weight_scale pairs"
        )
    naming = cfg.get("scale_naming", "underscore")
    if naming == "underscore":
        return None
    if naming == "dot":
        return output_scale_name(out_base, ".scale")
    if naming == "auto":
        if name is None or region is None or weight_map is None:
            raise ValueError(
                "scale_naming='auto' requires source tensor name, region and weight_map"
            )
        src = effective_src(region)
        if src == "bf16" or src not in SRC_KIND:
            raise ValueError(
                f"scale_naming='auto' requires a quantized source region, "
                f"got src={src!r} for {name}"
            )
        scale_name = find_scale_name(name, weight_map, kind=SRC_KIND[src])
        if scale_name is None:
            raise ValueError(
                f"scale_naming='auto' cannot find a source scale for {name} "
                f"(src={src!r})"
            )
        old_output = (scale_name.removesuffix("_scale_inv") + "_scale"
                      if scale_name.endswith("_scale_inv") else scale_name)
        if old_output == name + "_scale":
            return None
        if old_output == name.removesuffix(".weight") + ".scale":
            return output_scale_name(out_base, ".scale")
        raise ValueError(
            f"scale_naming='auto' cannot preserve the source scale naming for "
            f"{name}: {scale_name!r}"
        )
    raise ValueError(
        f"Unknown scale_naming: {naming!r}, allowed: 'underscore' | 'dot' | 'auto'"
    )


def compile_region_to_ops(name: str, shape: list, region: dict,
                          cfg: dict, decoded_shape: bool = False,
                          weight_map=None) -> list:
    dst = region.get("dst")
    expert_mode = region.get("expert_mode", "none")

    def scale(out_base):
        return _scale_spec(out_base, cfg, name=name, region=region, weight_map=weight_map)

    if expert_mode == "unpack" and len(shape) != 3:
        raise ValueError(
            f"region {region.get('name')!r}: expert_mode={expert_mode} "
            f"requires 3D, but {name} is {len(shape)}D "
            f"(shape={list(shape)}); refusing a silent 2D fallback"
        )
    if dst not in (None, "bf16") and len(shape) < 2 and not (
            is_passthrough(region) and effective_src(region) == "bf16"):
        raise ValueError(
            f"region {region.get('name')!r}: dst={dst} requires at least 2D, "
            f"but {name} is {len(shape)}D (shape={list(shape)})"
        )

    if dst is None:
        if has_scaled_companion(name, weight_map):
            raise ValueError(
                f"{name}: companion scale tensors present but no dst given; "
                "scaled weights need an explicit region with src/dst, not a silent copy"
            )
        return [("passthrough", name, "bf16")]

    if dst == "bf16":
        return [("cast", output_weight_name(name), "bf16")]

    if is_passthrough(region):
        src = effective_src(region)
        # Every source is copied unchanged, bf16 included.
        return [("passthrough", name, src)]

    if expert_mode == "unpack":
        # The K gate and the transpose share one unfolded layout decision.
        logical = _logical_shape(shape, region, decoded_shape)
        transpose = _resolve_transpose(name, logical, region, cfg)
        if dst in _DST_GROUP_SIZE:
            k = logical[2] if not transpose else logical[1]
            if k % _DST_GROUP_SIZE[dst]:
                raise ValueError(
                    f"region {region.get('name')!r}: dst={dst} requires K divisible "
                    f"by {_DST_GROUP_SIZE[dst]} after unpack/transpose, got K={k} for {name}"
                )
        split_gate_up = region.get("split_gate_up", False)
        pn = param_name(name)
        mname = module_name(name)
        ops = []
        for i in range(shape[0]):
            if split_gate_up and pn == "gate_up_proj":
                for role, proj in (("gate", "gate_proj"), ("up", "up_proj")):
                    out_base = f"{mname}.{i}.{proj}.weight"
                    ops.append(("expert_quant", out_base, i, role,
                                transpose, dst, scale(out_base)))
            else:
                out_base = f"{mname}.{i}.{pn}.weight"
                ops.append(("expert_quant", out_base, i, "full",
                            transpose, dst, scale(out_base)))
        return ops

    if dst in _DST_GROUP_SIZE:
        group = _DST_GROUP_SIZE[dst]
        if len(shape) not in (2, 3):
            raise ValueError(
                f"region {region.get('name')!r}: dst={dst} requires 2D weights or "
                f"3D fused experts, but {name} is {len(shape)}D (shape={list(shape)})"
            )
        k_logical = _logical_shape(shape, region, decoded_shape)[-1]
        if k_logical % group:
            raise ValueError(
                f"region {region.get('name')!r}: dst={dst} requires K divisible by {group}, "
                f"got K={k_logical} for {name}"
            )
    out_base = output_weight_name(name)
    if dst == "acext_int4":
        return [("quant_pack_acext", out_base, scale(out_base))]
    return [("quant", out_base, dst, scale(out_base))]


def region_search_cfg(region: dict) -> Optional[dict]:
    """Effective per-op quant cfg for a region; None falls back to transform_cfg."""
    if region.get("dst") not in FP8_SEARCH_DSTS:
        return None
    if region.get("scale_search", "absmax") != "mse":
        # Explicit absmax also isolates FP8 regions from legacy int4 MSE transform_cfg.
        return {"scale_search": "absmax"}
    cfg = {
        "scale_search": "mse",
        "mse_divisor_min": region["mse_divisor_min"],
        "mse_divisor_max": region["mse_divisor_max"],
        "mse_divisor_step": region["mse_divisor_step"],
    }
    refine = region.get("mse_refine_step")
    if refine is not None and refine > 0:
        cfg["mse_refine_step"] = refine
    return cfg


def spec_plan_fn(name: str, shape: list, cfg: dict, weight_map=None,
                 decoded_shape: bool = False, *, matcher=None) -> Plan:
    if "." not in name:
        return Plan([("passthrough", name, "bf16", (name,))], tag="TOP")

    meta = {"module_name": module_name(name)}

    region = match_region(name, shape, weight_map, cfg["_regions"], matcher=matcher)
    if region is None:
        if has_scaled_companion(name, weight_map):
            raise ValueError(
                f"{name}: companion scale tensors present but no region matched; "
                "scaled weights need an explicit region with src/dst, not a silent copy"
            )
        return Plan([("passthrough", name, "bf16", (name,))], tag="COPY", meta=meta)

    ops = compile_region_to_ops(name, shape, region, cfg, decoded_shape,
                                weight_map=weight_map)
    # Resolve passthrough keys at plan time (clear missing-key errors).
    resolved = []
    for op in ops:
        if op[0] == "passthrough":
            keys = passthrough_source_keys(op, name, weight_map)
            op = op + (tuple(keys),)
        resolved.append(op)
    ops = resolved
    meta["region"] = region["name"]
    meta["dst"] = region.get("dst")
    meta["src"] = effective_src(region)
    search = region_search_cfg(region)
    if search is not None:
        meta["search"] = search
    return Plan(ops, tag=region["name"].upper(), meta=meta)


def spec_on_plan(name: str, plan: Plan, ctx) -> None:
    # Use region metadata, not tags, to avoid COPY/TOP name collisions.
    meta = plan.meta or {}
    rname = meta.get("region")
    dst = meta.get("dst")
    passthrough = dst == "passthrough"
    kept = (rname is None or dst is None or dst == "bf16"
            or (passthrough and meta.get("src") == "bf16"))

    if rname is not None:
        ctx.bump(f"hit_{rname.lower()}")
    ctx.bump("kept_as_is" if kept or passthrough else "quant_count")

    # Only kept weights belong in config.ignore.
    if kept and (any(op[1].endswith(".weight") for op in plan.ops)
                 or param_name(name) in _FUSED_EXPERT_PARAMS):
        ctx.append("bf16_unquantized", meta.get("module_name"))

    if passthrough:
        ctx.bump("passthrough_count")

    for op in plan.ops:
        if op[0] == "quant" and op[2] == "FP8_DYNAMIC":
            ctx.append("fp8_channelwise_found", meta.get("module_name"))
            break
        if op[0] == "expert_quant" and op[5] == "FP8_DYNAMIC":
            ctx.append("fp8_channelwise_found", meta.get("module_name"))
            break
        if ((op[0] == "quant" and op[2] == "FP8_BLOCK")
                or (op[0] == "expert_quant" and op[5] == "FP8_BLOCK")
                or (op[0] == "passthrough" and op[2] == "fp8_block")):
            # Broad region patterns may include experts handled by an earlier region.
            ctx.append("fp8_blockwise_found", module_name(op[1]))


def derive_dequant_map(regions: list = ()):
    """Keep None entries to preserve first-match masking and packed passthrough inputs."""
    dequant_map = {}
    for region in regions:
        match = region.get("match", "*")
        patterns = match if isinstance(match, list) else [match]
        provider = (None if is_passthrough(region)
                    else SRC_PROVIDER[effective_src(region)])
        for pattern in patterns:
            if pattern in dequant_map and dequant_map[pattern] != provider:
                raise ValueError(
                    f"match {pattern!r} has conflicting dequantization providers "
                    f"({dequant_map[pattern]!r} vs {provider!r}; "
                    f"effective src or passthrough differs); dequant_map cannot represent this"
                )
            dequant_map[pattern] = provider
    if not dequant_map or all(v is None for v in dequant_map.values()):
        return None
    return dequant_map


def derive_stream_map(regions: list = ()):
    stream_map = {}
    for region in regions:
        if not region.get("chunked", False):
            continue
        chunk_rows = region.get("chunk_rows", DEFAULT_CHUNK_ROWS)
        match = region.get("match", "*")
        patterns = match if isinstance(match, list) else [match]
        for pattern in patterns:
            if pattern in stream_map and stream_map[pattern] != chunk_rows:
                raise ValueError(
                    f"match {pattern!r} has conflicting chunk_rows "
                    f"({stream_map[pattern]} vs {chunk_rows}); stream_map cannot represent this"
                )
            stream_map[pattern] = chunk_rows
    return stream_map or None


def _spec_filter_source_key(key: str, suffixes: tuple) -> bool:
    return not any(key.endswith(s) for s in suffixes)


def derive_filter_source_key(regions: list = ()):
    suffix_set = set()
    for region in regions:
        suffix_set.update(CONSUMED_SOURCE_SUFFIXES[effective_src(region)])
    if not suffix_set or suffix_set == set(_ENGINE_DEFAULT_SCALE_SUFFIXES):
        return None
    return functools.partial(_spec_filter_source_key,
                             suffixes=tuple(sorted(suffix_set)))


def report_region_hits(regions: list, stats: dict) -> None:
    """Use global hits to catch bad patterns without false misses from expert-only shards."""
    zero = []
    last = len(regions) - 1
    for i, region in enumerate(regions):
        rname = region["name"]
        count = stats.get(f"hit_{rname.lower()}", 0)
        if i == last and count == 0:
            logger.info(
                f"[region hits] {rname}: 0 (fallback unused; earlier regions "
                f"covered all tensors, as expected)"
            )
            continue
        logger.info(f"[region hits] {rname}: {count}")
        if count == 0:
            if region.get("optional", False):
                logger.info(f"[region hits] {rname}: 0 (optional region; allowed)")
                continue
            zero.append(rname)
    if zero:
        raise ValueError(
            f"Regions with 0 hits (check match patterns; tensors may have been "
            f"silently copied by the fallback): {zero}"
        )
