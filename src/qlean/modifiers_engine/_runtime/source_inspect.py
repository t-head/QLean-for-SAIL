# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import os
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from qlean.modifiers_engine._runtime.scale_utils import (
    SCALE_RULES_BY_KIND,
    find_scale_name,
)
from qlean.modifiers_engine._runtime.region_router import (
    CONSUMED_SOURCE_SUFFIXES,
    SRC_KIND,
    effective_src,
    is_passthrough,
    match_patterns,
    match_region,
    region_patterns,
)

logger = logging.getLogger(__name__)

_QUANT_DTYPES = frozenset({"I8", "U8", "I32", "F8_E4M3", "F8_E5M2"})

_SRC_EXPECT_DTYPE = {
    "fp8_block": frozenset({"F8_E4M3"}),
    "mxfp4": frozenset({"I8", "U8"}),
    "mxfp8": frozenset({"F8_E4M3", "F8_E5M2"}),
    "nvfp4": frozenset({"U8"}),
    "int4": frozenset({"I32"}),
}

# Source auxiliary keys are filtered before engine routing.
_SCALE_KEY_SUFFIXES = frozenset(
    suffix for suffixes in CONSUMED_SOURCE_SUFFIXES.values() for suffix in suffixes
)


def read_source_index(index_path: str) -> dict:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate key {key!r} in source index {index_path}")
            result[key] = value
        return result

    with open(index_path, "r", encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=unique_object)["weight_map"]


def _read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError(f"Incomplete safetensors header: {path}")
        (n,) = struct.unpack("<Q", raw)
        header = json.loads(f.read(n).decode("utf-8"))
    header.pop("__metadata__", None)
    return header


def _is_scale_key(name: str) -> bool:
    return any(name.endswith(s) for s in _SCALE_KEY_SUFFIXES)


def _local_name_for_scope(file_name: str, scope: str) -> str:
    if not scope:
        return file_name
    prefix = scope + "/"
    return file_name[len(prefix):] if file_name.startswith(prefix) else file_name


def _associated_aux_keys(weight_name: str, header: dict) -> list:
    """Return auxiliary scale keys present in header that belong to weight_name."""
    found = []
    seen = set()
    for kind in SCALE_RULES_BY_KIND:
        candidate = find_scale_name(weight_name, header, kind=kind)
        if candidate is None or candidate == weight_name or candidate in seen:
            continue
        seen.add(candidate)
        found.append(candidate)
    for strip, add in SCALE_RULES_BY_KIND["nvfp4"]:
        if strip and not weight_name.endswith(strip):
            continue
        base = weight_name[:-len(strip)] if strip else weight_name
        scale_name = base + add
        if not scale_name.endswith("_scale"):
            continue
        globals_ = (f"{scale_name}_2",
                    f"{scale_name[:-len('_scale')]}_global_scale")
        for candidate in globals_:
            if candidate in header and candidate not in seen:
                seen.add(candidate)
                found.append(candidate)
    return found


def config_hidden_size(config: dict):
    """Effective hidden size from a checkpoint config; text_config wins when present."""
    if not isinstance(config, dict):
        return None
    text_config = config.get("text_config")
    if isinstance(text_config, dict) and text_config.get("hidden_size") is not None:
        return text_config["hidden_size"]
    return config.get("hidden_size")


@dataclass
class SourceLayout:
    """Checkpoint-scoped tensor namespaces and their source shard ownership."""

    checkpoint_maps: dict
    shard_owners: dict
    source_files: list
    headers: dict
    shard_members: dict = None


def _index_shard_name(scope: str, file_name: str, index_path: Path) -> str:
    path = Path(file_name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe shard path {file_name!r} in source index {index_path}")
    relative = Path(scope) / path if scope else path
    return relative.as_posix()


def discover_source_layout(model_path: str) -> SourceLayout:
    """Discover root and nested checkpoints without merging their tensor keys."""
    source = Path(model_path)
    source_files = []
    checkpoint_dirs = {""}
    for root, dirs, filenames in os.walk(source, followlinks=False):
        root_path = Path(root)
        dirs[:] = sorted(
            name for name in dirs
            if not name.startswith(".") and not (root_path / name).is_symlink()
        )
        relative_dir = root_path.relative_to(source)
        scope = "" if relative_dir == Path(".") else relative_dir.as_posix()
        if "config.json" in filenames:
            checkpoint_dirs.add(scope)
        for filename in filenames:
            if not filename.startswith(".") and filename.endswith(".safetensors"):
                file_name = (relative_dir / filename).as_posix()
                source_files.append((file_name, str(root_path / filename)))
    source_files.sort()
    if not source_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")

    checkpoint_maps = {scope: {} for scope in sorted(checkpoint_dirs)}
    shard_owners = {}
    shard_members = {}

    def declare_member(file_name: str, scope: str) -> None:
        members = shard_members.setdefault(file_name, [])
        if scope not in members:
            members.append(scope)

    def declare_index(scope: str) -> None:
        directory = source / scope if scope else source
        index_path = directory / "model.safetensors.index.json"
        if not index_path.is_file():
            return
        for key, indexed_name in read_source_index(str(index_path)).items():
            file_name = _index_shard_name(scope, indexed_name, index_path)
            # Normalize local names such as "./model.safetensors" for header matching.
            local_name = _index_shard_name("", indexed_name, index_path)
            # The root index is declared first and owns shared physical shards, while
            # nested indexes keep their own membership and tensor namespace.
            shard_owners.setdefault(file_name, scope)
            declare_member(file_name, scope)
            previous = checkpoint_maps[scope].get(key)
            if previous is not None and previous != local_name:
                raise ValueError(
                    f"[source inspect] Duplicate tensor {key!r} in shards "
                    f"{previous!r} and {local_name!r} of checkpoint {scope!r}"
                )
            checkpoint_maps[scope][key] = local_name

    declare_index("")
    for scope in sorted(checkpoint_dirs - {""}):
        declare_index(scope)

    headers = {}
    for file_name, resolved_path in source_files:
        scope = shard_owners.get(file_name)
        if scope is None:
            candidates = [
                candidate for candidate in checkpoint_dirs if candidate
                and file_name.startswith(candidate + "/")
            ]
            scope = max(candidates, key=len) if candidates else ""
            shard_owners[file_name] = scope
        declare_member(file_name, scope)
        local_name = (
            file_name[len(scope) + 1:] if scope else file_name
        )
        header = _read_safetensors_header(resolved_path)
        headers[file_name] = header
        weight_map = checkpoint_maps[scope]
        for key in header:
            previous = weight_map.get(key)
            if previous is not None and previous != local_name:
                raise ValueError(
                    f"[source inspect] Duplicate tensor {key!r} in shards "
                    f"{previous!r} and {local_name!r} of checkpoint {scope!r}"
                )
            weight_map[key] = local_name
        # Fill omitted auxiliary keys only for tensors each member already declares
        # in this shard; unrelated header tensors stay out of that namespace.
        for member_scope in list(shard_members.get(file_name, [])):
            if member_scope == scope:
                continue
            member_map = checkpoint_maps[member_scope]
            member_local = _local_name_for_scope(file_name, member_scope)
            member_keys = [
                key for key, value in member_map.items()
                if value == member_local and not _is_scale_key(key)
            ]
            for key in member_keys:
                for aux in _associated_aux_keys(key, header):
                    previous = member_map.get(aux)
                    if previous is not None and previous != member_local:
                        raise ValueError(
                            f"[source inspect] Duplicate tensor {aux!r} in shards "
                            f"{previous!r} and {member_local!r} of checkpoint "
                            f"{member_scope!r}"
                        )
                    member_map[aux] = member_local

    return SourceLayout(checkpoint_maps, shard_owners, source_files, headers, shard_members)


def inspect_source_regions(model_path: str, weight_map: dict, regions: list,
                           *, checkpoint_maps: dict = None,
                           headers: dict = None) -> dict:
    stats = {}
    problems = []
    # Raw hits ignore routing order and when; attributed hits count the winning pattern.
    raw = Counter()
    attributed = Counter()

    if checkpoint_maps is None:
        layout = discover_source_layout(model_path)
        checkpoint_maps = dict(layout.checkpoint_maps)
        root_map = checkpoint_maps.get("", {})
        for key, file_name in root_map.items():
            weight_map.setdefault(key, file_name)
        checkpoint_maps[""] = weight_map
        headers = layout.headers
    headers = headers or {}

    for scope, scoped_map in checkpoint_maps.items():
        scoped_headers = {}
        for file_name in sorted(set(scoped_map.values())):
            relative_name = f"{scope}/{file_name}" if scope else file_name
            path = os.path.join(model_path, relative_name)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"[source inspect] Shard referenced by weight_map does not exist: {path}"
                )
            if relative_name not in headers:
                headers[relative_name] = _read_safetensors_header(path)
            scoped_headers[file_name] = headers[relative_name]

        for key, file_name in scoped_map.items():
            if "." not in key or _is_scale_key(key):
                continue
            info = scoped_headers[file_name].get(key)
            if info is None:
                problems.append(f"{key}: not found in shard {file_name}'s header")
                continue
            shape = info.get("shape", [])

            hits = {}
            for r in regions:
                patterns = match_patterns(key, r)
                if patterns:
                    hits[r["name"]] = patterns
                    for p in patterns:
                        raw[(r["name"], p)] += 1

            region = match_region(key, shape, scoped_map, regions)
            src = effective_src(region) if region is not None else "bf16"
            dst = region.get("dst") if region is not None else None
            rname = region["name"] if region is not None else "(no region matched)"
            if region is not None:
                attributed[(rname, hits[rname][0])] += 1

            st = stats.setdefault(
                rname, {"src": src, "dst": dst, "count": 0, "dtypes": Counter(),
                        "quant": 0, "scale_ok": 0})
            st["count"] += 1
            dtype = info.get("dtype", "?")
            st["dtypes"][dtype] += 1

            if dtype not in _QUANT_DTYPES:
                continue
            st["quant"] += 1
            if src == "bf16":
                problems.append(
                    f"{key}: quantized dtype {dtype} falls into src=bf16 region {rname!r}"
                    f" (for mixed checkpoints, declare region src for this region)"
                )
                continue
            expect = _SRC_EXPECT_DTYPE.get(src)
            if expect is not None and dtype not in expect:
                problems.append(
                    f"{key}: declares src={src} but received quantized dtype {dtype}"
                    f" (missing or incorrect region src declaration?)"
                )
                continue
            scale_name = find_scale_name(key, scoped_map, kind=SRC_KIND[src])
            if scale_name is None:
                problems.append(
                    f"{key}: dtype {dtype} + src={src} but the scale name cannot be resolved"
                    f" (source index is incomplete or scale naming is not covered by {src} rules)"
                )
            else:
                st["scale_ok"] += 1
                if src in ("mxfp4", "mxfp8"):
                    scale_info = scoped_headers[scoped_map[scale_name]].get(scale_name, {})
                    scale_dtype = scale_info.get("dtype", "?")
                    if scale_dtype not in ("I8", "U8", "F8_E8M0"):
                        problems.append(
                            f"{key}: src={src} requires e8m0 scale bytes, "
                            f"but {scale_name} has dtype {scale_dtype}"
                        )

    passthrough_names = {r["name"] for r in regions if is_passthrough(r)}

    for rname, st in stats.items():
        dt = ", ".join(f"{d}×{c}" for d, c in sorted(st["dtypes"].items()))
        dst_desc = st["dst"] or "passthrough"
        if rname in passthrough_names:
            dst_desc += " (CPU copy: normalized keys, no dequantization or requantization)"
        line = (f"[source inspect] region={rname} src={st['src']} "
                f"dst={dst_desc} "
                f"count={st['count']} dtype: {dt}")
        if st["src"] != "bf16" and st["quant"]:
            line += f" | scales resolved {st['scale_ok']}/{st['quant']}"
        logger.info(line)

    # Use raw hits to detect dead patterns without rejecting valid overlapping patterns.
    for region in regions:
        rname = region["name"]
        for p in region_patterns(region):
            if raw[(rname, p)] == 0:
                problems.append(
                    f"region {rname!r} pattern {p!r} matches no tensor names"
                    f" (region.match matches full tensor names, not module names; "
                    f"replace patterns like `*conv1d` with `*conv1d.*`; "
                    f"if this checkpoint has no such structure, remove the pattern from the recipe)"
                )
            elif attributed[(rname, p)] == 0:
                logger.info(
                    f"[source inspect] region={rname} pattern={p!r} "
                    f"has {raw[(rname, p)]} raw hits but 0 attributed hits"
                    f" (shadowed by earlier patterns / regions)"
                )

    if problems:
        shown = "\n  ".join(problems[:20])
        more = f"\n  …{len(problems)} problems total" if len(problems) > 20 else ""
        raise ValueError(
            f"[source inspect] Source format inspection failed (stopped before execution; see "
            f"source_inspect.py):\n  {shown}{more}"
        )
    return stats
