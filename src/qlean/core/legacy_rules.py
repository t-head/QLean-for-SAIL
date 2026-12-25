# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared rules that map legacy parameters to standard regions; translation only, no source inspection and no quantization."""

from copy import deepcopy
import re


# Only the legacy defaults of these fields are accepted; invalid legacy parameters are not turned into new features.
_DEFAULT_ONLY = {
    "config_groups": None, "targets": ["Linear"], "kv_cache_scheme": None,
    "num_calibration_steps": None, "rotation": None, "mxfp4_layers": [],
    "fp8_channelwise_layers": [], "fp8_blockwise_layers": [],
}


# Only the MXFP4 general rule interprets these three lists; other modifiers still accept empty values only.
_LAYER_LIST_KEYS = ("mxfp4_layers", "fp8_channelwise_layers", "fp8_blockwise_layers")

_GENERAL_SCHEMES = ("W8A8", "FP8_BLOCK", "FP8_DYNAMIC", "MXFP4")
_FP8_CHAIN_SCHEMES = ("W8A8", "FP8_BLOCK", "FP8_DYNAMIC")


def _validate_layer_list(params, modifier, key):
    """Validate layer lists with the legacy module-name matching semantics; a bare string is valid, the re: prefix is not required."""
    value = params.get(key, [])
    if not isinstance(value, list) or any(not isinstance(p, str) or not p for p in value):
        raise ValueError(f"{modifier}.{key} must be a list of non-empty strings")
    for pattern in value:
        if pattern.startswith("re:"):
            try:
                re.compile(pattern[3:])
            except re.error as exc:
                raise ValueError(f"{modifier}.{key} invalid regex {pattern!r}: {exc}") from exc
    return list(value)


def _normalize_quant_params(params, modifier, defaults, schemes, *, layer_lists=False):
    if not isinstance(params, dict):
        raise ValueError(f"{modifier} parameters must be a dict")
    unknown = set(params) - {"scheme", "ignore"} - defaults.keys()
    if unknown:
        raise ValueError(f"{modifier} unsupported parameters: {sorted(unknown)}")
    for key, default in defaults.items():
        if layer_lists and key in _LAYER_LIST_KEYS:
            continue
        if key in params and params[key] != default:
            raise ValueError(f"{modifier}.{key} only supports the default value {default!r}")
    # A legacy scheme defaults to None; do not invent a target or treat a routing key as a scheme.
    scheme = params.get("scheme")
    if not isinstance(scheme, str) or scheme not in schemes:
        raise ValueError(f"{modifier}.scheme must be explicitly set to a registered target {schemes!r}")
    ignore = params.get("ignore", [])
    if not isinstance(ignore, list) or any(not isinstance(p, str) or not p for p in ignore):
        raise ValueError(f"{modifier}.ignore must be a list of non-empty strings")
    for pattern in ignore:
        if pattern.startswith("re:"):
            try:
                re.compile(pattern[3:])
            except re.error as exc:
                raise ValueError(f"{modifier}.ignore invalid regex {pattern!r}: {exc}") from exc
    normalized = {"scheme": scheme, "ignore": list(ignore)}
    if layer_lists:
        for key in _LAYER_LIST_KEYS:
            normalized[key] = _validate_layer_list(params, modifier, key)
    return normalized


def normalize_general_params(params):
    normalized = _normalize_quant_params(
        params, "generalDay0Modifier", _DEFAULT_ONLY, _GENERAL_SCHEMES, layer_lists=True)
    # The legacy chain reads these three lists only in the MXFP4 branch; silently ignoring them for other schemes would invent new semantics.
    if normalized["scheme"] != "MXFP4":
        for key in _LAYER_LIST_KEYS:
            if normalized[key]:
                raise ValueError(f"generalDay0Modifier.{key} only takes effect when scheme=MXFP4")
    return normalized


def normalize_fp8_chain_params(dequant, quant):
    """Validate both stages first; automatic routing may pass dequant parameters that have no effect."""
    if not isinstance(dequant, dict):
        raise ValueError("dequantModifier parameters must be a dict")
    defaults = {k: v for k, v in _DEFAULT_ONLY.items()
                if k not in ("rotation", "mxfp4_layers", "fp8_channelwise_layers", "fp8_blockwise_layers")}
    unknown = set(dequant) - {"ignore", "scheme"} - defaults.keys()
    if unknown:
        raise ValueError(f"dequantModifier unsupported parameters: {sorted(unknown)}")
    if dequant.get("ignore", []) != []:
        raise ValueError("dequantModifier.ignore must be empty; the ignore lists of the two stages cannot be merged")
    # Automatic routing copies the target scheme to dequant; the legacy stage does not use it, so it must not change the later target.
    if "scheme" in dequant and dequant["scheme"] not in _FP8_CHAIN_SCHEMES:
        raise ValueError(f"dequantModifier.scheme only accepts registered routing values {_FP8_CHAIN_SCHEMES!r}")
    for key, default in defaults.items():
        if key in dequant and dequant[key] != default:
            raise ValueError(f"dequantModifier.{key} only accepts the routing default {default!r}")
    return {"dequantModifier": {"ignore": []},
            "fp8BasedDay0Modifier": _normalize_quant_params(
                quant, "fp8BasedDay0Modifier", defaults, _FP8_CHAIN_SCHEMES)}


def normalize_fp8_dequant_params(params):
    """A single dequantization does not invent a quantization target; the scheme copied by routing is only registered as an inactive parameter."""
    if not isinstance(params, dict):
        raise ValueError("dequantModifier parameters must be a dict")
    scheme = params.get("scheme")
    if scheme is not None and (not isinstance(scheme, str) or scheme not in _GENERAL_SCHEMES):
        raise ValueError("dequantModifier.scheme only accepts None or a registered routing value")
    defaults = {k: v for k, v in _DEFAULT_ONLY.items()
                if k not in ("rotation", "mxfp4_layers", "fp8_channelwise_layers", "fp8_blockwise_layers")}
    normalized = _normalize_quant_params(
        {**params, "scheme": "W8A8"}, "dequantModifier", defaults, ("W8A8",))
    return {"ignore": normalized["ignore"]}


def normalize_nvfp4_params(dequant, quant=None):
    """The leading NVFP4 parameters do not take part in dequantization; the trailing stage only accepts the legacy MXFP4 default parameter range."""
    if not isinstance(dequant, dict):
        raise ValueError("nvfp4DequantModifier parameters must be a dict")
    defaults = {k: v for k, v in _DEFAULT_ONLY.items()
                if k not in ("rotation", "mxfp4_layers", "fp8_channelwise_layers", "fp8_blockwise_layers")}
    scheme = dequant.get("scheme")
    if scheme is not None and (not isinstance(scheme, str) or scheme not in _GENERAL_SCHEMES):
        raise ValueError("nvfp4DequantModifier.scheme only accepts None or a registered routing value")
    normalized = _normalize_quant_params(
        {**dequant, "scheme": "MXFP4"}, "nvfp4DequantModifier", defaults, ("MXFP4",))
    result = {"nvfp4DequantModifier": {"ignore": normalized["ignore"]}}
    if quant is not None:
        result["nvfp4BasedMxfp4Day0Modifier"] = _normalize_quant_params(
            quant, "nvfp4BasedMxfp4Day0Modifier", defaults, ("MXFP4",))
    return result


def validate_nvfp4_default_dtype():
    """Legacy intermediate tensors are allocated with the default dtype; global settings are not changed and no device is initialized."""
    import torch

    if torch.get_default_dtype() != torch.float32:
        raise ValueError("the legacy NVFP4 intermediate precision is not FP32; the existing provider cannot guarantee equivalence, so translation is rejected")


def literal_glob(name):
    """Escape character by character so that glob metacharacters in a full tensor name do not widen the match range."""
    escaped = "".join({"[": "[[]", "*": "[*]", "?": "[?]"}.get(c, c) for c in name)
    # The engine treats the re: prefix as a regex, so a literal name must be escaped into a glob literal.
    return "[r]" + escaped[1:] if escaped.startswith("re:") else escaped


def _rewrite_end_anchors(regex, suffix):
    out = []
    i = 0
    in_class = False
    class_first = False
    while i < len(regex):
        char = regex[i]
        if in_class:
            if char == "\\" and i + 1 < len(regex):
                out.append(regex[i:i + 2])
                i += 2
                class_first = False
            elif char == "]" and not class_first:
                in_class = False
                out.append(char)
                i += 1
            else:
                if class_first and char != "^":
                    class_first = False
                out.append(char)
                i += 1
            continue
        if char == "\\" and i + 1 < len(regex):
            if regex[i + 1] == "Z":
                out.append("(?=" + suffix + ")")
                i += 2
                continue
            out.append(regex[i:i + 2])
            i += 2
            continue
        if char == "[":
            in_class = True
            class_first = True
            out.append(char)
            i += 1
            continue
        if char == "$":
            out.append("(?=" + suffix + ")")
            i += 1
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _module_pattern_to_tensor_pattern(pattern, *, param=None):
    """Rewrite a legacy module-name pattern into a re: pattern that the engine matches against full tensor names.

    When param is None any last-segment parameter name matches; otherwise only that parameter name (such as "weight") matches.
    """
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("module match pattern must be a non-empty string")
    if param is not None and (not isinstance(param, str) or not param or "." in param):
        raise ValueError("parameter name must be a non-empty string without dots")
    suffix = r"\." + (re.escape(param) if param is not None else r"[^.]+") + "$"
    if not pattern.startswith("re:"):
        return "re:" + re.escape(pattern) + suffix
    body = _rewrite_end_anchors(pattern[3:], suffix)
    return "re:" + body + "(?=.*" + suffix + ")"


_FALLBACK_REGION = {"name": "fallback", "match": "*", "when": "always", "src": "bf16"}


def _module_region(name, patterns, *, optional=True, param=None, **fields):
    region = {
        "name": name,
        "match": [_module_pattern_to_tensor_pattern(p, param=param) for p in patterns],
        "optional": optional,
    }
    region.update(fields)
    return region


def _region_summary(regions):
    return [{
        "name": region["name"],
        "match": deepcopy(region.get("match")),
        "src": region.get("src", "bf16"),
        "dst": region.get("dst"),
        "expert_mode": region.get("expert_mode", "none"),
        "when": region.get("when", "always"),
        "optional": region.get("optional", False),
    } for region in regions]


def _source_layer_regions(params, *, prefix, source, source_param, when):
    """Ordered regions generated by the MXFP4 layer lists for a single source; empty for non-MXFP4."""
    if params["scheme"] != "MXFP4":
        return []
    regions = []
    for suffix, key, dst in (
        ("blockwise", "fp8_blockwise_layers", "FP8_BLOCK"),
        ("channelwise", "fp8_channelwise_layers", "FP8_DYNAMIC"),
        ("mxfp4", "mxfp4_layers", "MXFP4"),
    ):
        if params[key]:
            region = {
                "name": f"{prefix}_{suffix}",
                "match": [_module_pattern_to_tensor_pattern(p, param=source_param)
                          for p in params[key]],
                "src": source, "dst": dst, "optional": True,
            }
            if when is not None:
                region["when"] = when
            regions.append(region)
    if not params["mxfp4_layers"]:
        region = {
            "name": f"{prefix}_mxfp4_default",
            "match": rf"re:.*\.{re.escape(source_param)}$",
            "src": source, "dst": "MXFP4", "optional": True,
        }
        if when is not None:
            region["when"] = when
        regions.append(region)
    return regions


def general_quant_rule(params):
    """Unified rule for registered BF16 targets; it only generates patterned regions, without reading the source or splitting per tensor."""
    params = normalize_general_params(params)
    scheme = params["scheme"]
    ignore = params["ignore"]
    # The legacy MXFP4 branch picks the target for 2D weights by blockwise > channelwise > mxfp4 > default.
    layer_lists = any(params[key] for key in _LAYER_LIST_KEYS)
    regions = [{
        "name": "legacy_experts",
        "match": r"re:.*experts\.(?:gate_up_proj|down_proj|gate_proj|up_proj)$",
        "src": "bf16", "dst": scheme, "expert_mode": "unpack",
        "split_gate_up": True, "transpose": "auto", "optional": True,
    }]
    if ignore:
        regions.append(_module_region("legacy_ignore", ignore, src="bf16"))
    regions.append({
        "name": "legacy_norm", "match": r"re:.*norm\.weight$",
        "src": "bf16", "optional": True,
    })
    if scheme == "MXFP4" and layer_lists:
        regions.extend(_source_layer_regions(
            params, prefix="legacy", source="bf16", source_param="weight", when=None))
    else:
        regions.append({
            "name": "legacy_weights", "match": r"re:.*\.weight$",
            "src": "bf16", "dst": scheme,
        })
    regions.append(deepcopy(_FALLBACK_REGION))
    engine = {
        "regions": regions, "primary_scheme": scheme,
        "config_writer": "compressed_tensors", "scale_naming": "underscore",
        "sglang_wa": scheme == "MXFP4",
    }
    details = {
        "rule": (f"general-bf16-mixed-{scheme.lower()}-v2" if layer_lists
                 else f"general-bf16-regions-{scheme.lower()}-v2"),
        # Pure MXFP4 keeps the original field set; only non-empty layer lists appear in details.
        "normalized_params": {k: v for k, v in deepcopy(params).items()
                              if k not in _LAYER_LIST_KEYS or v},
        "ignore_patterns": list(ignore),
        "layer_patterns": {k: list(params[k]) for k in _LAYER_LIST_KEYS if params[k]},
        "region_summary": _region_summary(regions),
        "output_contract": {"kind": "general"},
    }
    return engine, details


def _mixed_general_regions(params, *, prefix, source, source_param, when):
    """Mixed-source regions for a leading dequantization plus generalDay0; the first match wins."""
    scheme = params["scheme"]
    layer_lists = scheme == "MXFP4" and any(params[k] for k in _LAYER_LIST_KEYS)
    regions = [{
        "name": "legacy_experts",
        "match": r"re:.*experts\.(?:gate_up_proj|down_proj|gate_proj|up_proj)$",
        "src": "bf16", "dst": scheme, "expert_mode": "unpack",
        "split_gate_up": True, "transpose": "auto", "optional": True,
    }]
    if params["ignore"]:
        regions.append(_module_region(
            f"{prefix}_ignore", params["ignore"], src=source, dst="bf16",
            when=when, param=source_param, optional=True))
        regions.append(_module_region("legacy_ignore", params["ignore"],
                                      src="bf16", optional=True))
    regions.append({
        "name": "legacy_norm", "match": r"re:.*norm\.weight$",
        "src": "bf16", "optional": True,
    })
    if layer_lists:
        regions.extend(_source_layer_regions(
            params, prefix=prefix, source=source, source_param=source_param, when=when))
        regions.extend(_source_layer_regions(
            params, prefix="legacy_bf16", source="bf16",
            source_param="weight", when=None))
        if params["mxfp4_layers"]:
            regions.append({
                "name": f"{prefix}_bf16",
                "match": rf"re:.*\.{re.escape(source_param)}$",
                "src": source, "when": when, "dst": "bf16", "optional": True,
            })
    else:
        regions.append({
            "name": f"{prefix}_weights",
            "match": rf"re:.*\.{re.escape(source_param)}$",
            "src": source, "when": when, "dst": scheme, "optional": True,
        })
        regions.append({
            "name": "legacy_weights", "match": r"re:.*\.weight$",
            "src": "bf16", "dst": scheme, "optional": True,
        })
    regions.append(deepcopy(_FALLBACK_REGION))
    engine = {
        "regions": regions, "primary_scheme": scheme,
        "config_writer": "compressed_tensors", "scale_naming": "underscore",
        "sglang_wa": scheme == "MXFP4", "dequant_dtype": "bf16",
    }
    return regions, engine


def _mixed_general_details(params, quant_params, regions, prefix):
    scheme = quant_params["scheme"]
    layer_lists = scheme == "MXFP4" and any(quant_params[k] for k in _LAYER_LIST_KEYS)
    return {
        "rule": (f"{prefix}-mixed-{scheme.lower()}-v1" if layer_lists
                 else f"{prefix}-regions-{scheme.lower()}-v1"),
        "normalized_params": params,
        "ignore_patterns": list(quant_params["ignore"]),
        "layer_patterns": {k: list(quant_params[k]) for k in _LAYER_LIST_KEYS
                           if quant_params[k]},
        "region_summary": _region_summary(regions),
        "output_contract": {"kind": "general"},
    }


def normalize_int4_general_chain_params(dequant, quant):
    if not isinstance(dequant, dict):
        raise ValueError("int4DequantModifier parameters must be a dict")
    if dequant:
        raise ValueError(f"int4DequantModifier unsupported parameters: {sorted(dequant)}")
    return {"int4DequantModifier": {},
            "generalDay0Modifier": normalize_general_params(quant)}


def int4_general_chain_rule(dequant, quant):
    """int4Dequant + generalDay0: int4 packed and BF16 mixed sources mapped to regions."""
    params = normalize_int4_general_chain_params(dequant, quant)
    quant_params = params["generalDay0Modifier"]
    regions, engine = _mixed_general_regions(
        quant_params, prefix="legacy_int4", source="int4",
        source_param="weight_packed", when="has_source_scale")
    engine["int4_group_size"] = 32
    return engine, _mixed_general_details(params, quant_params, regions, "int4-general")


def normalize_fp8_general_chain_params(dequant, quant):
    """dequantModifier only accepts an empty ignore; generalDay0Modifier reuses the day0 normalization."""
    if not isinstance(dequant, dict):
        raise ValueError("dequantModifier parameters must be a dict")
    unknown = set(dequant) - {"ignore"}
    if unknown:
        raise ValueError(f"dequantModifier unsupported parameters: {sorted(unknown)}")
    if dequant.get("ignore", []) != []:
        raise ValueError("dequantModifier.ignore must be empty; the ignore lists of the two stages cannot be merged")
    return {"dequantModifier": {"ignore": []},
            "generalDay0Modifier": normalize_general_params(quant)}


def fp8_general_chain_rule(dequant, quant):
    """dequant + generalDay0: FP8 blockwise and BF16 mixed sources mapped to regions."""
    params = normalize_fp8_general_chain_params(dequant, quant)
    quant_params = params["generalDay0Modifier"]
    regions, engine = _mixed_general_regions(
        quant_params, prefix="legacy_fp8", source="fp8_block",
        source_param="weight", when="has_source_scale")
    engine["dequant_block_size"] = 128
    return engine, _mixed_general_details(params, quant_params, regions, "fp8-general")


def fp8_quant_chain_rule(dequant, quant):
    """Translate the registered legacy FP8 two-stage targets together; it only generates patterned regions and does not read the source."""
    params = normalize_fp8_chain_params(dequant, quant)
    scheme = params["fp8BasedDay0Modifier"]["scheme"]
    ignore = params["fp8BasedDay0Modifier"]["ignore"]
    regions = []
    if ignore:
        regions.append(_module_region(
            "legacy_ignore", ignore, when="has_source_scale",
            src="fp8_block", dst="bf16", optional=True))
    regions.append({
        "name": "legacy_fp8_weights", "match": r"re:.*\.weight$",
        "when": "has_source_scale", "src": "fp8_block", "dst": scheme,
    })
    regions.append(deepcopy(_FALLBACK_REGION))
    engine = {
        "regions": regions, "primary_scheme": scheme,
        "config_writer": "compressed_tensors", "scale_naming": "auto",
        "sglang_wa": False, "dequant_dtype": "bf16", "dequant_block_size": 128,
    }
    details = {
        "rule": f"fp8-block-2d-{scheme.lower()}-chain-v1",
        "normalized_params": params,
        "ignore_patterns": list(ignore),
        "layer_patterns": {},
        "region_summary": _region_summary(regions),
        "inactive_dequant_parameters": {
            k: deepcopy(v) for k, v in dequant.items() if k != "ignore"},
        "output_contract": {"kind": "fp8_chain"},
    }
    return engine, details


def fp8_dequant_rule(params):
    """Single FP8 dequantization rule; it only generates patterned regions, without reading the source or writing the legacy config adaptation."""
    normalized = normalize_fp8_dequant_params(params)
    ignore = normalized["ignore"]
    regions = []
    if ignore:
        # The ignore region must use a bf16 source: a hit on an FP8 weight is rejected by the engine source_inspect.
        regions.append(_module_region("legacy_ignore", ignore, src="bf16", optional=True))
    regions.append({
        "name": "legacy_fp8_dequant", "match": r"re:.*\.weight$",
        "when": "has_source_scale", "src": "fp8_block", "dst": "bf16",
    })
    regions.append(deepcopy(_FALLBACK_REGION))
    engine = {
        "regions": regions, "primary_scheme": None, "config_writer": "none",
        "sglang_wa": False, "dequant_dtype": "bf16", "dequant_block_size": 128,
        "scale_naming": "underscore",
    }
    details = {
        "rule": "fp8-block-2d-bf16-dequant-v1",
        "normalized_params": normalized,
        "ignore_patterns": list(ignore),
        "layer_patterns": {},
        "region_summary": _region_summary(regions),
        "inactive_dequant_parameters": {
            k: deepcopy(v) for k, v in params.items() if k != "ignore"},
        "output_contract": {"kind": "fp8_dequant"},
    }
    return engine, details


def nvfp4_rule(dequant, quant):
    """Single dequantization or the MXFP4 joint chain; it only generates patterned regions and does not read the source."""
    validate_nvfp4_default_dtype()
    params = normalize_nvfp4_params(dequant, quant)
    if quant is not None:
        ignore = params["nvfp4BasedMxfp4Day0Modifier"]["ignore"]
        regions = []
        if ignore:
            regions.append(_module_region(
                "legacy_ignore", ignore, when="has_source_scale",
                src="nvfp4", dst="bf16", optional=True))
        regions.append({
            "name": "legacy_norm", "match": r"re:.*norm\.weight$",
            "when": "has_source_scale", "src": "nvfp4", "dst": "bf16", "optional": True,
        })
        regions.append({
            "name": "legacy_nvfp4_weights", "match": r"re:.*\.weight$",
            "when": "has_source_scale", "src": "nvfp4", "dst": "MXFP4",
        })
        regions.append(deepcopy(_FALLBACK_REGION))
        engine = {
            "regions": regions, "primary_scheme": "MXFP4",
            "config_writer": "compressed_tensors", "sglang_wa": True,
            "scale_naming": "underscore", "dequant_dtype": "bf16",
            "nvfp4_group_size": 16,
        }
        rule = "nvfp4-packed-2d-mxfp4-chain-v1"
        kind = "nvfp4_chain"
    else:
        ignore = []
        regions = [{
            "name": "legacy_nvfp4_dequant", "match": r"re:.*\.weight$",
            "when": "has_source_scale", "src": "nvfp4", "dst": "bf16",
        }, deepcopy(_FALLBACK_REGION)]
        engine = {
            "regions": regions, "primary_scheme": None, "config_writer": "none",
            "sglang_wa": False, "scale_naming": "underscore",
            "dequant_dtype": "bf16", "nvfp4_group_size": 16,
        }
        rule = "nvfp4-packed-2d-bf16-dequant-v1"
        kind = "nvfp4_dequant"
    details = {
        "rule": rule,
        "normalized_params": params,
        "ignore_patterns": list(ignore),
        "layer_patterns": {},
        "region_summary": _region_summary(regions),
        "inactive_dequant_parameters": deepcopy(dequant),
        "legacy_intermediate_dtype": "fp32",
        "output_contract": {"kind": kind},
    }
    return engine, details
