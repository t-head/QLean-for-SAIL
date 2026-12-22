# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import os
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Callable, Optional

from pydantic import Field

from qlean.core.event import Event, EventType
from qlean.modifiers.save_utils import (
    normalize_sglang_expert_ignore,
    sglang_expert_ignore_aliases,
)
from qlean.modifiers_engine._runtime.engine import ShardEngine, ShardRunSpec
from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout
from qlean.utils.ct_compat import match_name

logger = logging.getLogger(__name__)


def load_source_metadata(model_path: str, *, strip_quant_config: bool = True) -> tuple:
    source = Path(model_path)
    with (source / "config.json").open("r", encoding="utf-8") as f:
        config = json.load(f)
    if strip_quant_config:
        config.pop("quantization_config", None)
        if "text_config" in config:
            config["text_config"].pop("quantization_config", None)

    layout = discover_source_layout(model_path)
    return config, layout.checkpoint_maps[""]


def copy_model_assets(model_path: str, save_path: str) -> None:
    excluded = {
        "README.md", "LICENSE", "safetensors-md5sum.txt", "hf_quant_config.json",
        "model.safetensors.index.json",
    }
    root_excluded = {
        "config.json", ".qlean_engine_fingerprint.json", "qlean_config.json", "qlean_verify",
    }
    source = Path(model_path)
    target = Path(save_path)
    for root, dirs, filenames in os.walk(source):
        root_path = Path(root)
        excluded_names = excluded | root_excluded if root_path == source else excluded
        dirs[:] = [
            name for name in dirs
            if name not in excluded_names and not name.startswith(".")
        ]
        target_dir = target / root_path.relative_to(source)
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            if (filename.endswith(".safetensors") or filename in excluded_names
                    or filename.startswith(".")):
                continue
            shutil.copy2(root_path / filename, target_dir / filename)
    logger.info(f"non-weight files copied to {save_path}")


def _scope_quant_config_to_tensors(
    quant_config: dict, tensor_names, aliases: dict | None = None
) -> dict:
    scoped = deepcopy(quant_config)
    targets = set(tensor_names)
    for name in tuple(targets):
        while "." in name:
            name = name.rsplit(".", 1)[0]
            targets.add(name)
    targets.update(normalize_sglang_expert_ignore(list(targets), aliases))
    for key in (
        "ignore", "ignored_layers", "fp8_channelwise_layers", "fp8_blockwise_layers",
    ):
        patterns = scoped.get(key)
        if isinstance(patterns, list):
            scoped[key] = [
                pattern for pattern in patterns
                if pattern in targets
                or (isinstance(pattern, str) and pattern.startswith("re:")
                    and any(match_name(name, pattern) for name in targets))
            ]
    return scoped


def _write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=True)


def _expert_dtype_paths(config: dict) -> list:
    paths = []
    for path, section in (((), config), (("text_config",), config.get("text_config"))):
        if not isinstance(section, dict):
            continue
        if "expert_dtype" in section:
            paths.append((*path, "expert_dtype"))
        quant_config = section.get("quantization_config")
        if isinstance(quant_config, dict) and "expert_dtype" in quant_config:
            paths.append((*path, "quantization_config", "expert_dtype"))
    return paths


def finalize_checkpoint_configs(
    model_path: str,
    save_path: str,
    root_config: dict,
    *,
    stats_by_scope: dict,
    weight_maps_by_scope: dict,
    write_quant_config: Callable[[str, dict], None],
    update_root_text_quant_config: bool = False,
    finalize_root_config: Optional[Callable[[str], None]] = None,
    finalize_scope_config: Optional[Callable[[str, list], None]] = None,
    preserve_source_config: bool = False,
) -> None:
    """Write root and nested checkpoint configs from their own per-scope statistics."""
    target = Path(save_path)
    root_file = target / "config.json"
    _write_json(root_file, root_config)
    if preserve_source_config:
        return

    root_map = weight_maps_by_scope.get("", {})
    write_quant_config(str(root_file), stats_by_scope.get("", {}))
    if update_root_text_quant_config:
        with root_file.open("r", encoding="utf-8") as f:
            config = json.load(f)
        if "quantization_config" in config and isinstance(config.get("text_config"), dict):
            config["text_config"]["quantization_config"] = deepcopy(config["quantization_config"])
            _write_json(root_file, config)
    if finalize_root_config is not None:
        finalize_root_config(str(root_file))

    with root_file.open("r", encoding="utf-8") as f:
        root_final = json.load(f)
    expert_ignore_aliases = sglang_expert_ignore_aliases(root_final)
    for key in (None, "text_config"):
        section = root_final if key is None else root_final.get(key)
        if not isinstance(section, dict) or "quantization_config" not in section:
            continue
        section["quantization_config"] = _scope_quant_config_to_tensors(
            section["quantization_config"], root_map, expert_ignore_aliases,
        )
    _write_json(root_file, root_final)

    root_quant = root_final.get("quantization_config")
    if not isinstance(root_quant, dict):
        root_quant = None
    layout = discover_source_layout(model_path)
    for scope in sorted(layout.checkpoint_maps):
        if not scope:
            continue
        output_map = weight_maps_by_scope.get(scope, {})
        independently_owned = any(
            owner == scope for owner in layout.shard_owners.values()
        )
        if independently_owned and not output_map:
            raise ValueError(f"Nested checkpoint {scope!r} has no output shards")
        if not output_map:
            continue

        nested_file = target / scope / "config.json"
        with nested_file.open("r", encoding="utf-8") as f:
            nested_config = json.load(f)
        nested_marker_paths = _expert_dtype_paths(nested_config)
        nested_text = nested_config.get("text_config")
        nested_text_quant = (
            isinstance(nested_text, dict) and "quantization_config" in nested_text
        )
        nested_config.pop("quantization_config", None)
        if isinstance(nested_text, dict):
            nested_text.pop("quantization_config", None)
        _write_json(nested_file, nested_config)

        write_quant_config(str(nested_file), stats_by_scope.get(scope, {}))
        with nested_file.open("r", encoding="utf-8") as f:
            nested_config = json.load(f)
        if nested_text_quant and isinstance(nested_config.get("text_config"), dict):
            text_section = nested_config["text_config"]
            template = nested_config.get("quantization_config")
            if template is None:
                root_text = root_final.get("text_config")
                template = (root_text.get("quantization_config")
                            if isinstance(root_text, dict) else None)
                if template is None:
                    template = root_quant
            if template is not None:
                template = deepcopy(template)
                # Markers belong to each scope's own config and are finalized below.
                template.pop("expert_dtype", None)
                text_section["quantization_config"] = template
            else:
                text_section.pop("quantization_config", None)

        nested_aliases = sglang_expert_ignore_aliases(nested_config)
        for key in (None, "text_config"):
            section = nested_config if key is None else nested_config.get("text_config")
            if not isinstance(section, dict):
                continue
            quant_config = section.get("quantization_config")
            if isinstance(quant_config, dict):
                section["quantization_config"] = _scope_quant_config_to_tensors(
                    quant_config, output_map, nested_aliases,
                )
        _write_json(nested_file, nested_config)
        if finalize_scope_config is not None:
            finalize_scope_config(str(nested_file), nested_marker_paths)


def _default_finalize(save_path, stats, transform_cfg):
    int_stats = {k: v for k, v in stats.items() if isinstance(v, int)}
    logger.info(f"Engine completed: {int_stats}")


def run_engine(
    model_path: str,
    save_path: str,
    source_files: list,
    weight_map: dict,
    *,
    process_tensor: Callable,
    expected_output_keys: Callable,
    transform_cfg: dict,
    finalize: Optional[Callable] = None,
    filter_source_key: Optional[Callable] = None,
    dequant_map: Optional[dict] = None,
    stream_map: Optional[dict] = None,
    lazy_input: Optional[Callable] = None,
    num_gpus: int = 0,
    resume: bool = True,
    force_rerun: bool = False,
    verify_dir: Optional[str] = None,
    checkpoint_maps: Optional[dict] = None,
    shard_owners: Optional[dict] = None,
    shard_members: Optional[dict] = None,
) -> dict:
    """Maps use first-match, case-sensitive full-name globs; '*' spans dots, 're:' is unsupported."""
    spec = ShardRunSpec(
        model_path=model_path,
        save_path=save_path,
        source_files=source_files,
        weight_map=weight_map,
        process_tensor=process_tensor,
        expected_output_keys=expected_output_keys,
        finalize=finalize if finalize is not None else _default_finalize,
        transform_cfg=transform_cfg,
        num_gpus=num_gpus,
        dequant_map=dequant_map,
        stream_map=stream_map,
        lazy_input=lazy_input,
        resume=resume,
        force_rerun=force_rerun,
        filter_source_key=filter_source_key,
        verify_dir=verify_dir,
        checkpoint_maps=checkpoint_maps,
        shard_owners=shard_owners,
        shard_members=shard_members,
    )
    return ShardEngine().run(spec)


class EngineModifierMixin:
    """Place before Modifier in the MRO to forward lifecycle events."""

    num_gpus: int = Field(default=0, description="GPUs to use; 0 = all visible")
    resume: bool = Field(default=True, description="Resume from completed shards")
    force_rerun: bool = Field(default=False, description="Rerun without prompting")

    def on_event(self, state, event: Event, **kwargs):
        if event.type_ == EventType.CALIBRATION_EPOCH_START:
            if not self.started_:
                self.on_start(state)
        if event.type_ == EventType.CALIBRATION_EPOCH_END:
            if not self.ended_:
                self.on_end(state)
