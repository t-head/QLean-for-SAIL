# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Translate legacy CLI/YAML quantization stages without invoking legacy lifecycle hooks."""

from copy import deepcopy
import logging
from pathlib import Path

from qlean.core.legacy_rules import (
    general_quant_rule, fp8_quant_chain_rule, fp8_dequant_rule, nvfp4_rule,
    int4_general_chain_rule, fp8_general_chain_rule,
)
from qlean.core.routes import MODIFIER_REPLACEMENT

logger = logging.getLogger(__name__)
ENGINE = "GeneralQuantEngineModifier"
_MIGRATED_CHAINS = {
    ("dpskV4mixDequantModifier", "dpskV4mixGeneralDay0Modifier"):
        "configs/day0/DeepSeek-V4-Flash-0731.yaml",
    ("dpskV4mix2Mxfp4Fp8ChannelModifier",):
        "configs/mxfp4/DeepSeek-V4-Flash-0731.yaml",
}


def _blocks(recipe):
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be a dict")
    for stage, groups in recipe.items():
        if not isinstance(stage, str) or not stage.endswith("_stage"):
            continue
        if not isinstance(groups, dict):
            raise ValueError(f"{stage} must be a dict")
        for group, modifiers in groups.items():
            if not isinstance(group, str) or not group.endswith("_modifiers"):
                continue
            if not isinstance(modifiers, dict):
                raise ValueError(f"{stage}.{group} must be a dict")
            for name, params in modifiers.items():
                yield stage, group, name, params


def _expanded_stage_params(target, params, replacement):
    """Narrow the fields that do not apply to the target stage when automatic routing copies generalDay0Modifier parameters.

    The legacy engine passes the whole parameter set (including a non-empty ignore) to both
    dequantModifier and fp8BasedDay0Modifier; the new FP8 chain only allows an empty
    dequantModifier.ignore, so ignore is carried solely by the later fp8BasedDay0Modifier.
    """
    copied = deepcopy(params)
    if (target == "dequantModifier" and "fp8BasedDay0Modifier" in replacement
            and isinstance(copied, dict)):
        copied.pop("ignore", None)
    return copied


def expand_legacy_route(recipe, route):
    """Expand the ordered chain with the routing table; no modifier instance is created yet."""
    result = deepcopy(recipe)
    if route is None:
        return result
    replacement = MODIFIER_REPLACEMENT.get(route)
    if replacement is None:
        return result
    groups = {(stage, group) for stage, group, _, _ in _blocks(result)}
    for stage, group in groups:
        expanded = {}
        for name, params in result[stage][group].items():
            names = replacement if name == "generalDay0Modifier" else [name]
            for target in names:
                if target in expanded:
                    raise ValueError(f"{stage}.{group} has a duplicate modifier after route expansion: {target}")
                expanded[target] = _expanded_stage_params(target, params, replacement)
        result[stage][group] = expanded
    return result


def translate_legacy_recipe(recipe, model_path, *, route=None):
    """Return (final recipe, translation record); a native new recipe returns an empty record."""
    names = tuple(name for _, _, name, _ in _blocks(recipe))
    if names and all(name in (ENGINE, "GPTQModifier") for name in names):
        return recipe, None
    # Mixed post-processing needs no translation on its own or after the native engine.
    if names in (("mixedPrecisionModifier",), (ENGINE, "mixedPrecisionModifier")):
        return recipe, None
    expanded = expand_legacy_route(recipe, route)
    blocks = list(_blocks(expanded))
    chain = [name for _, _, name, _ in blocks]
    int4_chain = chain == ["int4DequantModifier", "generalDay0Modifier"]
    fp8_chain = chain == ["dequantModifier", "fp8BasedDay0Modifier"]
    fp8_general_chain = chain == ["dequantModifier", "generalDay0Modifier"]
    fp8_dequant = chain == ["dequantModifier"]
    nvfp4_chain = chain == ["nvfp4DequantModifier", "nvfp4BasedMxfp4Day0Modifier"]
    nvfp4_dequant = chain == ["nvfp4DequantModifier"]
    mixed_chain = chain == ["generalDay0Modifier", "mixedPrecisionModifier"]
    migrated = _MIGRATED_CHAINS.get(tuple(chain))
    if migrated is not None:
        raise ValueError(
            f"legacy compatibility chain {chain!r} has been migrated to the new engine recipe; "
            "use quantization_modifiers.GeneralQuantEngineModifier instead, see "
            f"{migrated} for the reference layout, and adjust its regions (ignore patterns, "
            "scheme, source and destination formats) to fit your model instead of copying "
            "it verbatim; it does not fall back to the legacy engine"
        )
    if (chain != ["generalDay0Modifier"] and not int4_chain and not fp8_chain
            and not fp8_general_chain and not fp8_dequant and not nvfp4_chain
            and not nvfp4_dequant and not mixed_chain
            or len({(stage, group) for stage, group, _, _ in blocks}) != 1):
        raise ValueError(
            f"legacy compatibility does not support chain {chain!r}; only a single "
            "generalDay0Modifier, a single mixedPrecisionModifier, "
            "generalDay0Modifier + mixedPrecisionModifier, "
            "int4DequantModifier + generalDay0Modifier, a single dequantModifier, "
            "dequantModifier + fp8BasedDay0Modifier, dequantModifier + generalDay0Modifier, "
            "a single nvfp4DequantModifier or nvfp4DequantModifier + "
            "nvfp4BasedMxfp4Day0Modifier within one stage/group is supported; "
            "it does not fall back to the legacy engine"
        )
    stage, group, name, params = blocks[0]
    params = {} if params is None else params
    quant_params = (blocks[-1][3] if blocks[-1][3] is not None else {})
    try:
        if mixed_chain:
            engine, details = general_quant_rule(params)
        elif int4_chain:
            engine, details = int4_general_chain_rule(params, quant_params)
        elif fp8_chain:
            engine, details = fp8_quant_chain_rule(params, quant_params)
        elif fp8_general_chain:
            engine, details = fp8_general_chain_rule(params, quant_params)
        elif fp8_dequant:
            engine, details = fp8_dequant_rule(params)
        elif nvfp4_chain or nvfp4_dequant:
            engine, details = nvfp4_rule(params, quant_params if nvfp4_chain else None)
        else:
            engine, details = general_quant_rule(params)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{stage}.{group}.{name}: {exc}") from exc
    result = deepcopy(expanded)
    translated = {ENGINE: engine}
    if mixed_chain:
        translated["mixedPrecisionModifier"] = deepcopy(blocks[1][3])
    result[stage][group] = translated
    details.update(
        version=1, backend="engine", stage=stage, group=group,
        chain=list(chain),
        unsupported_chains=[],
        source_model=str(Path(model_path).resolve()),
        original_recipe=deepcopy(recipe), expanded_recipe=expanded,
        parameter_sources={key: "recipe" for key in params},
    )
    if mixed_chain:
        general_sources = {key: "recipe" for key in params}
        if "ignore" not in params:
            general_sources["ignore"] = "legacy_default"
        mixed_values = blocks[1][3] if isinstance(blocks[1][3], dict) else {}
        details["parameter_sources"] = {
            "generalDay0Modifier": general_sources,
            "mixedPrecisionModifier": {key: "recipe" for key in mixed_values},
        }
        details["retained_modifiers"] = ["mixedPrecisionModifier"]
        details["output_contract"] = {"kind": "mixed_precision_legacy_postprocess"}
    elif int4_chain or fp8_chain or fp8_general_chain or nvfp4_chain or nvfp4_dequant:
        stages = [(name, params if index == 0 else quant_params)
                  for index, name in enumerate(chain)]
        details["parameter_sources"] = {
            modifier: {**{key: "recipe" for key in values},
                       **({} if modifier == "int4DequantModifier" or "ignore" in values
                          else {"ignore": "legacy_default"})}
            for modifier, values in stages
        }
    elif "ignore" not in params:
        details["parameter_sources"]["ignore"] = "legacy_default"
    logger.info("legacy config translated: %s, %d regions, %d ignore patterns",
                details["rule"], len(details["region_summary"]),
                len(details["ignore_patterns"]))
    return result, details
