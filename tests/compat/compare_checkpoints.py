# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare every raw byte by logical tensor name, independent of the shard layout or float tolerances."""

import argparse
from bisect import bisect_right
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
import time


@dataclass(frozen=True)
class TensorBytes:
    path: Path
    dtype: str
    shape: tuple
    offset: int
    size: int


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=_unique_object)


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def checkpoint_inventory(directory):
    """Validate every shard and the index, read only the file headers, and return the tensor byte positions."""
    from safetensors import safe_open

    root = Path(directory)
    shards = sorted(root.rglob("*.safetensors"))
    if any(path.parent != root for path in shards):
        raise ValueError(f"nested safetensors directories are not supported, their tensors cannot be ignored: {root}")
    if not shards:
        raise ValueError(f"no safetensors shard found: {root}")
    entries, stamps = {}, {}
    for shard in shards:
        stamps[shard] = _stamp(shard)
        with shard.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                raise ValueError(f"incomplete file header: {shard}")
            length = struct.unpack("<Q", raw)[0]
            if length > 100_000_000 or length > stamps[shard][0] - 8:
                raise ValueError(f"illegal file header length: {shard}")
            header = json.loads(handle.read(length), object_pairs_hook=_unique_object)
        header.pop("__metadata__", None)
        # Let safetensors itself validate dtype, shape, offset, truncation and trailing bytes.
        with safe_open(shard, framework="pt", device="cpu") as handle:
            if set(handle.keys()) != set(header):
                raise ValueError(f"file header key set mismatch: {shard}")
        for name, info in header.items():
            if name in entries:
                raise ValueError(f"duplicate tensor across shards: {name}")
            start, end = info["data_offsets"]
            entries[name] = TensorBytes(shard, info["dtype"], tuple(info["shape"]),
                                        8 + length + start, end - start)
    if not entries:
        raise ValueError(f"checkpoint has no tensor: {root}")
    index = root / "model.safetensors.index.json"
    if index.exists():
        stamps[index] = _stamp(index)
        weight_map = _json(index).get("weight_map")
        actual = {name: entry.path.name for name, entry in entries.items()}
        if weight_map != actual:
            raise ValueError(f"index does not match all actual tensors (missing key, extra key or wrong shard): {index}")
    elif len(shards) != 1:
        raise ValueError(f"multi-shard checkpoint is missing its index: {root}")
    return entries, stamps


def fp8_dequant_expected_metadata(source_entries):
    """Derive the single FP8 dequantization coverage independently from the source header, without the translator, the Plan or the quantization auditor."""
    scales = {name for name in source_entries if name.endswith(("_scale_inv", ".scale"))}
    expected, consumed, converted = {}, set(), []
    for name, entry in source_entries.items():
        if name in scales:
            continue
        if entry.dtype == "F8_E4M3":
            if not name.endswith(".weight") or len(entry.shape) != 2 or min(entry.shape) <= 0:
                raise ValueError(f"the pure dequantization audit only supports a non-empty 2D FP8 .weight: {name}")
            candidates = [key for key in (name + "_scale_inv", name.removesuffix(".weight") + ".scale")
                          if key in source_entries]
            if len(candidates) != 1:
                raise ValueError(f"the pure dequantization source scale is missing or ambiguous: {name}")
            scale_name = candidates[0]
            scale = source_entries[scale_name]
            scale_shape = tuple((n + 127) // 128 for n in entry.shape)
            item_size = {"F16": 2, "BF16": 2, "F32": 4}.get(scale.dtype)
            if (scale.shape != scale_shape or item_size is None
                    or scale.size != item_size * math.prod(scale_shape)
                    or entry.size != math.prod(entry.shape) or scale_name in consumed):
                raise ValueError(f"the pure dequantization source block128 scale/weight protocol is invalid: {name}")
            consumed.add(scale_name)
            converted.append(name)
            expected[name] = ("BF16", entry.shape, 2 * math.prod(entry.shape))
        else:
            expected[name] = (entry.dtype, entry.shape, entry.size)
    if not converted or consumed != scales:
        raise ValueError("the pure dequantization audit requires non-empty FP8 coverage and a unique owner for every scale, an empty set cannot pass")
    return expected, sorted(converted), sorted(consumed)


def nvfp4_dequant_expected_metadata(source_entries):
    """Independently audit the legacy NVFP4 group16, the two-level multiplicative scale and the unpacked BF16 coverage."""
    skip = ("input_scale", "weight_scale", "weight_scale_2", "q_scale", "k_scale", "v_scale")
    expected, consumed, converted = {}, set(), []
    owned = set()
    for name, entry in source_entries.items():
        if name.endswith(skip):
            consumed.add(name)
            continue
        if entry.dtype != "U8":
            if name + "_scale" in source_entries or name + "_scale_2" in source_entries:
                raise ValueError(f"NVFP4 non-packed source carries a scale: {name}")
            expected[name] = (entry.dtype, entry.shape, entry.size)
            continue
        if (not name.endswith(".weight") or len(entry.shape) != 2 or min(entry.shape) <= 0
                or (2 * entry.shape[1]) % 16 or entry.size != math.prod(entry.shape)):
            raise ValueError(f"NVFP4 packed U8/group16 protocol is invalid: {name}")
        local_name, global_name = name + "_scale", name + "_scale_2"
        if local_name not in source_entries or global_name not in source_entries:
            raise ValueError(f"NVFP4 source is missing a two-level scale: {name}")
        local, scalar = source_entries[local_name], source_entries[global_name]
        shape = (entry.shape[0], entry.shape[1] // 8)
        local_size = {"F8_E4M3": 1, "F16": 2, "BF16": 2, "F32": 4}.get(local.dtype)
        scalar_size = {"F16": 2, "BF16": 2, "F32": 4}.get(scalar.dtype)
        if (local.shape != shape or local_size is None or local.size != local_size * math.prod(shape)
                or scalar_size is None or math.prod(scalar.shape) != 1 or scalar.size != scalar_size):
            raise ValueError(f"NVFP4 local/global scale metadata is invalid: {name}")
        owned.update((local_name, global_name))
        converted.append(name)
        logical_shape = (entry.shape[0], 2 * entry.shape[1])
        expected[name] = ("BF16", logical_shape, 2 * math.prod(logical_shape))
    scale_pairs = {n for n in source_entries if n.endswith((".weight_scale", ".weight_scale_2"))}
    if not converted or owned != scale_pairs:
        raise ValueError("the NVFP4 audit requires a non-empty packed set and a unique owner for every two-level scale")
    return expected, sorted(converted), sorted(consumed)


def check_fp8_dequant_inventory(source_entries, output_entries):
    return _check_dequant_inventory(source_entries, output_entries, "fp8_dequant", fp8_dequant_expected_metadata)


def check_nvfp4_dequant_inventory(source_entries, output_entries):
    return _check_dequant_inventory(source_entries, output_entries, "nvfp4_dequant", nvfp4_dequant_expected_metadata)


def _check_dequant_inventory(source_entries, output_entries, kind, expected_metadata):
    """Audit only the complete metadata and the scale consumption; the values still need a raw-byte comparison of every tensor."""
    report = {"ok": False, "kind": kind, "errors": [], "missing": [], "extra": [],
              "mismatches": [], "checked_outputs": 0, "dequantized_tensors": [], "consumed_scales": [],
              "scope": "complete output name/dtype/shape/size and source scale consumption; not a numeric bound"}
    try:
        expected, converted, consumed = expected_metadata(source_entries)
        report.update(expected_outputs=len(expected), output_tensors=len(output_entries),
                      source_tensors=len(source_entries),
                      dequantized_tensors=converted, consumed_scales=consumed,
                      missing=sorted(expected.keys() - output_entries.keys()),
                      extra=sorted(output_entries.keys() - expected.keys()))
        for name in sorted(expected.keys() & output_entries.keys()):
            entry = output_entries[name]
            actual = (entry.dtype, entry.shape, entry.size)
            if actual != expected[name]:
                report["mismatches"].append({"name": name, "expected": expected[name], "actual": actual})
            else:
                report["checked_outputs"] += 1
        report["ok"] = (not report["missing"] and not report["extra"] and not report["mismatches"]
                        and report["checked_outputs"] == len(expected) == len(output_entries))
    except (ValueError, KeyError, TypeError) as exc:
        report["errors"].append(str(exc))
    return report


def check_fp8_dequant_outputs(candidate, source_entries):
    return _check_dequant_outputs(candidate, source_entries, check_fp8_dequant_inventory)


def check_nvfp4_dequant_outputs(candidate, source_entries):
    return _check_dequant_outputs(candidate, source_entries, check_nvfp4_dequant_inventory)


def _check_dequant_outputs(candidate, source_entries, audit):
    """Real auditor entry point: validate the complete shards and index first, then run the independent metadata coverage check."""
    if not (Path(candidate) / "model.safetensors.index.json").is_file():
        raise ValueError("the pure dequantization output is missing the required index")
    entries, stamps = checkpoint_inventory(candidate)
    report = audit(source_entries, entries)
    for path, before in stamps.items():
        if _stamp(path) != before:
            report["errors"].append(f"file changed during the pure dequantization audit: {path}")
            report["ok"] = False
    return report


class _ReaderCache:
    """Bounded reuse of data handles; both sides use independent cursors even when the paths are equal."""

    def __init__(self, limit, stats):
        self.limit, self.stats = limit, stats
        self.handles = OrderedDict()

    def get(self, side, path):
        key = (side, path)
        if key in self.handles:
            self.handles.move_to_end(key)
            return self.handles[key]
        if len(self.handles) >= self.limit:
            self.handles.popitem(last=False)[1].close()
        handle = path.open("rb")
        self.handles[key] = handle
        self.stats["data_file_opens"] += 1
        return handle

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()


def _first_difference(left, right):
    """The bytes are known to differ; locate the first difference by prefix bisection instead of a Python byte-by-byte scan."""
    lo, hi = 0, len(left)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if left[lo:mid] == right[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def _stream_layout(group, left, right):
    a_end, b_end = left[group[0]].offset, right[group[0]].offset
    for name in group:
        a, b = left[name], right[name]
        if a.offset != a_end or b.offset != b_end:
            return False
        a_end += a.size
        b_end += b.size
    return True


def _ignore_progress(_phase):
    """There is no progress callback inside a worker process; this placeholder avoids an emptiness check on every round."""


def _compare_group(group, left, right, readers, stats, chunk_bytes, notify):
    """Compare one shard pair; only accumulate the local counters in stats so the serial and the parallel path can share it."""
    progress = notify or _ignore_progress
    first = group[0]
    fa = readers.get(0, left[first].path)
    fb = readers.get(1, right[first].path)
    differences = {}
    if _stream_layout(group, left, right):
        stats["io"]["streamed_shard_pairs"] += 1
        a_start, b_start = left[first].offset, right[first].offset
        starts = [left[n].offset - a_start for n in group]
        ends = [s + left[n].size for s, n in zip(starts, group)]
        total, offset, completed = ends[-1], 0, stats["compared_tensors"]
        fa.seek(a_start)
        fb.seek(b_start)
        while offset < total:
            size = min(chunk_bytes, total - offset)
            ba, bb = fa.read(size), fb.read(size)
            if len(ba) != size or len(bb) != size:
                raise ValueError(f"incomplete tensor read: {first}")
            if ba != bb:
                i = bisect_right(ends, offset)
                while i < len(group) and starts[i] < offset + size:
                    name = group[i]
                    lo, hi = max(starts[i], offset) - offset, min(ends[i], offset + size) - offset
                    if name not in differences and ba[lo:hi] != bb[lo:hi]:
                        differences[name] = offset + lo - starts[i] + _first_difference(ba[lo:hi], bb[lo:hi])
                    i += 1
            offset += size
            stats["compared_bytes"] += size
            stats["compared_tensors"] = completed + bisect_right(ends, offset)
            progress("weights")
        stats["compared_tensors"] = completed + len(group)
    else:
        stats["io"]["fallback_tensors"] += len(group)
        for name in group:
            a, b = left[name], right[name]
            fa.seek(a.offset)
            fb.seek(b.offset)
            offset = 0
            while offset < a.size:
                size = min(chunk_bytes, a.size - offset)
                ba, bb = fa.read(size), fb.read(size)
                if len(ba) != size or len(bb) != size:
                    raise ValueError(f"incomplete tensor read: {name}")
                if ba != bb and name not in differences:
                    differences[name] = offset + _first_difference(ba, bb)
                offset += size
                stats["compared_bytes"] += size
                progress("weights")
            stats["compared_tensors"] += 1
    stats["equal_tensors"] += len(group) - len(differences)
    stats["mismatches"].extend({"name": n, "reason": "bytes", "first_byte": v}
                               for n, v in differences.items())
    progress("weights")


def _empty_stats():
    return {"compared_bytes": 0, "compared_tensors": 0, "equal_tensors": 0, "mismatches": [],
            "io": {"streamed_shard_pairs": 0, "fallback_tensors": 0, "data_file_opens": 0}}


def _merge_stats(report, stats):
    report["compared_bytes"] += stats["compared_bytes"]
    report["compared_tensors"] += stats["compared_tensors"]
    report["equal_tensors"] += stats["equal_tensors"]
    report["mismatches"].extend(stats["mismatches"])
    for key in ("streamed_shard_pairs", "fallback_tensors", "data_file_opens"):
        report["io"][key] += stats["io"][key]


def _compare_group_task(job, chunk_bytes, max_open_files):
    """Worker entry point: build its own handles and return only the local counters, without referencing parent process objects."""
    group, left, right = job
    stats = _empty_stats()
    readers = _ReaderCache(max_open_files, stats["io"])
    try:
        _compare_group(group, left, right, readers, stats, chunk_bytes, None)
    finally:
        readers.close()
    return stats


def _compare_groups_parallel(ordered, left, right, report, chunk_bytes, max_open_files,
                             workers, notify):
    """Dispatch the shard pairs to several processes; the merge order does not change the result (sorted by name and summed at the end)."""
    jobs = []
    for _pair, group in ordered:
        group.sort(key=lambda n: (left[n].offset, left[n].size != 0, n))
        jobs.append((group, {n: left[n] for n in group}, {n: right[n] for n in group}))
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(_compare_group_task, job, chunk_bytes, max_open_files)
                   for job in jobs]
        for future in as_completed(futures):
            _merge_stats(report, future.result())
            notify("weights")


def print_progress(event):
    print("[compare] " + json.dumps(event, ensure_ascii=False), file=sys.stderr, flush=True)


def compare_checkpoints(reference, candidate, *, chunk_bytes=8 * 1024 * 1024,
                        max_open_files=32, progress=None, progress_interval=10.0, require_index=False,
                        workers=1, ignore_config=False):
    """Compare the data segments in order when the layout matches; otherwise align by logical name and reuse handles. workers=1 runs serially."""
    if type(require_index) is not bool:
        raise ValueError("require_index must be an explicit bool")
    if type(ignore_config) is not bool:
        raise ValueError("ignore_config must be an explicit bool")
    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be a positive integer")
    if type(max_open_files) is not int or max_open_files < 2:
        raise ValueError("max_open_files must be an integer of at least 2")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if (not isinstance(progress_interval, (int, float)) or not math.isfinite(progress_interval)
            or progress_interval < 0 or progress is not None and not callable(progress)):
        raise ValueError("progress must be callable and progress_interval must be a non-negative finite number")
    report = {
        "reference": str(reference), "candidate": str(candidate),
        "reference_tensors": 0, "candidate_tensors": 0,
        "compared_tensors": 0, "equal_tensors": 0, "compared_bytes": 0,
        "reference_bytes": 0, "candidate_bytes": 0, "indices_valid": False,
        "coverage": 0.0, "missing": [], "extra": [], "mismatches": [],
        "errors": [], "tensors_equal": False, "config_equal": False, "ok": False,
        "timings": {}, "io": {"streamed_shard_pairs": 0, "fallback_tensors": 0,
                               "data_file_opens": 0, "max_open_files": max_open_files},
    }
    started = time.perf_counter()
    weight_started, last_notice, total_bytes, total_tensors = None, started, 0, 0

    def notify(phase, force=False):
        nonlocal last_notice
        if progress is None:
            return
        now = time.perf_counter()
        if not force and now - last_notice < progress_interval:
            return
        last_notice = now
        elapsed = now - weight_started if weight_started is not None else 0
        rate = report["compared_bytes"] / elapsed if elapsed > 0 else 0
        progress({"phase": phase, "elapsed_seconds": round(now - started, 3),
                  "compared_tensors": report["compared_tensors"], "total_tensors": total_tensors,
                  "compared_bytes": report["compared_bytes"], "total_bytes": total_bytes,
                  "mib_per_second": round(rate / 1024 ** 2, 2),
                  "eta_seconds": round((total_bytes - report["compared_bytes"]) / rate, 1) if rate else None})

    try:
        notify("inventory", True)
        config_paths = [Path(p) / "config.json" for p in (reference, candidate)]
        config_stamps = {p: _stamp(p) for p in config_paths}
        left, stamps_left = checkpoint_inventory(reference)
        right, stamps_right = checkpoint_inventory(candidate)
        report.update(reference_tensors=len(left), candidate_tensors=len(right),
                      reference_bytes=sum(e.size for e in left.values()),
                      candidate_bytes=sum(e.size for e in right.values()),
                      indices_valid=all(Path(root) / "model.safetensors.index.json" in stamps
                                        for root, stamps in ((reference, stamps_left), (candidate, stamps_right))),
                      missing=sorted(left.keys() - right.keys()),
                      extra=sorted(right.keys() - left.keys()))
        if require_index and not report["indices_valid"]:
            raise ValueError("the full acceptance comparison requires a validated required index on both sides")
        groups = {}
        for name in sorted(left.keys() & right.keys()):
            a, b = left[name], right[name]
            if (a.dtype, a.shape, a.size) != (b.dtype, b.shape, b.size):
                report["mismatches"].append({
                    "name": name, "reason": "dtype/shape/size",
                    "reference": [a.dtype, a.shape, a.size],
                    "candidate": [b.dtype, b.shape, b.size],
                })
                continue
            groups.setdefault((a.path, b.path), []).append(name)
            total_bytes += a.size
            total_tensors += 1
        weight_started = time.perf_counter()
        report["timings"]["inventory_seconds"] = weight_started - started
        notify("weights", True)
        ordered = sorted(groups.items())
        if workers == 1:
            with closing(_ReaderCache(max_open_files, report["io"])) as readers:
                for _pair, group in ordered:
                    group.sort(key=lambda n: (left[n].offset, left[n].size != 0, n))
                    _compare_group(group, left, right, readers, report, chunk_bytes, notify)
        else:
            _compare_groups_parallel(ordered, left, right, report, chunk_bytes,
                                     max_open_files, workers, notify)
        report["timings"]["weights_seconds"] = time.perf_counter() - weight_started
        config_started = time.perf_counter()
        notify("config", True)
        configs = [_json(p) for p in config_paths]
        report["config_equal"] = configs[0] == configs[1]
        if not report["config_equal"]:
            report["config_differences"] = _config_differences(*configs)
        report["timings"]["config_seconds"] = time.perf_counter() - config_started
        integrity_started = time.perf_counter()
        notify("integrity", True)
        for root, stamps in ((reference, stamps_left), (candidate, stamps_right)):
            if set(Path(root).rglob("*.safetensors")) != {p for p in stamps if p.suffix == ".safetensors"}:
                raise ValueError(f"the shard set was modified during the comparison: {root}")
        for path, before in {**stamps_left, **stamps_right, **config_stamps}.items():
            if _stamp(path) != before:
                raise ValueError(f"a file was modified during the comparison: {path}")
        report["coverage"] = report["compared_tensors"] / len(left.keys() | right.keys())
        report["tensors_equal"] = (
            not report["missing"] and not report["extra"] and not report["mismatches"]
            and report["compared_tensors"] == len(left) == len(right)
        )
        report["ok"] = report["tensors_equal"] and (ignore_config or report["config_equal"])
        report["timings"]["integrity_seconds"] = time.perf_counter() - integrity_started
        notify("complete", True)
    except Exception as exc:
        report["ok"] = False
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    report["mismatches"].sort(key=lambda row: row["name"])
    report["timings"]["total_seconds"] = time.perf_counter() - started
    return report


def _config_differences(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(left.keys() | right.keys()):
            child = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                result.append(child)
            else:
                result.extend(_config_differences(left[key], right[key], child))
        return result
    return [] if left == right else [path]


def _verify_expectations(expected, entries, hidden_size, *, source_format=None):
    """Derive the expectations independently from the source shapes and the legacy split protocol, without the translation rules or the engine Plan."""
    if source_format not in (None, "nvfp4"):
        raise ValueError(f"the independent audit does not support the source format: {source_format!r}")
    nv_metadata = nvfp4_dequant_expected_metadata(entries)[0] if source_format == "nvfp4" else None
    rows = {}
    outputs = set()
    for name in sorted(expected):
        entry = entries[name]
        module, param = name.rsplit(".", 1) if "." in name else (name, "")
        if nv_metadata is not None:
            if entry.dtype != "U8" or name not in nv_metadata:
                raise ValueError(f"the NVFP4 quantization audit set contains a non-packed weight: {name}")
            parts = [(name, "quant", math.prod(nv_metadata[name][1]))]
        elif not module.endswith("experts"):
            parts = [(name, "quant", math.prod(entry.shape))]
        else:
            if (entry.dtype != "BF16" or len(entry.shape) != 3 or min(entry.shape) <= 0
                    or param not in ("gate_up_proj", "down_proj", "gate_proj", "up_proj")
                    or type(hidden_size) is not int or hidden_size <= 0):
                raise ValueError(f"the independent expert audit does not support the source layout or hidden_size is missing: {name}")
            count, a, b = entry.shape
            transpose = hidden_size == (a if param == "gate_up_proj" else b)
            height, width = (b, a) if transpose else (a, b)
            roles = [(param, height)]
            if param == "gate_up_proj":
                if height < 2:
                    raise ValueError(f"the independent audit found an empty gate/up: {name}")
                roles = [("gate_proj", height // 2), ("up_proj", height - height // 2)]
            parts = [(f"{module}.{i}.{role}.weight", "expert_quant", n * width)
                     for i in range(count) for role, n in roles]
        for output, kind, numel in parts:
            if output in outputs:
                raise ValueError(f"the independent audit expected output keys collide: {output}")
            outputs.add(output)
            rows[(name, output)] = (kind, numel)
    return rows


# Only list the bound implementations this repository has; a missing FP8_BLOCK must not relax the audit into passing.
_VERIFY_MODES = {"W8A8": "int8", "FP8_DYNAMIC": "fp8", "MXFP4": "mxfp4", "MXFP8": "mxfp8"}


def _empty_output_shard(directory, shard) -> bool:
    """The output shard exists but holds no tensor: that shard has nothing to verify."""
    path = Path(directory) / shard
    if not path.exists():
        return False
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        return not list(handle.keys())


def check_verify_report(directory, expected_tensors, source_entries, *, hidden_size=None,
                        scheme="W8A8", source_format=None):
    """Recheck the quantization coverage against the explicit target; W8A8 by default, pure dequantization cannot pass with an empty set."""
    report = {"ok": False, "checked_tensors": 0, "errors": []}
    try:
        if scheme not in _VERIFY_MODES:
            raise ValueError(f"this repository has no auditable bound target: {scheme!r}")
        quant_mode = _VERIFY_MODES[scheme]
        root = Path(directory) / "qlean_verify"
        shards = {e.path.name for e in source_entries.values()}
        expected = set(expected_tensors)
        if not expected or len(expected) != len(expected_tensors):
            raise ValueError("the expected quantization set is empty or has duplicates")
        if not expected <= source_entries.keys():
            raise ValueError("the expected quantization set contains a tensor missing from the source")
        if source_format == "nvfp4" and scheme != "MXFP4":
            raise ValueError("the legacy NVFP4 quantization chain only audits the MXFP4 target")
        expected_rows = _verify_expectations(expected, source_entries, hidden_size, source_format=source_format)
        # A source shard with an empty output and no expected output has nothing to verify, so it does not need its own sidecar.
        expected_shards = {source_entries[name].path.name for name in expected}
        blank = {s for s in shards - expected_shards if _empty_output_shard(directory, s)}
        verifiable = shards - blank
        files = {p.name for p in root.glob("*.csv")}
        required = {Path(s).stem + ".csv" for s in verifiable} | {"verify_summary.csv"}
        if files != required:
            raise ValueError(f"verify shard coverage is incomplete or has extra reports: {files ^ required}")
        seen, statuses, boundary = set(), Counter(), 0
        copy_seen = set()
        for shard in sorted(verifiable):
            with (root / (Path(shard).stem + ".csv")).open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                required_fields = {"tensor_name", "out_name", "op_kind", "scheme", "quant_mode",
                                   "numel", "violations", "boundary", "max_over_ratio", "status", "detail"}
                if set(reader.fieldnames or ()) != required_fields:
                    raise ValueError(f"verify CSV header is incomplete: {shard}")
                for row in reader:
                    name = row["tensor_name"]
                    pair = (name, row["out_name"])
                    if (row["op_kind"] in ("copy", "passthrough")
                            and (row["scheme"] == "copy" or row["scheme"].startswith("passthrough_"))):
                        # Explicit passthrough copies (bf16 or quantized sources) are
                        # byte-compared by the engine; accept them as legal records.
                        entry = source_entries[name]
                        if (pair in copy_seen
                                or row["status"] != "ok" or int(row["violations"]) != 0
                                or row["detail"] or int(row["numel"]) != math.prod(entry.shape)):
                            raise ValueError(f"verify copy record is abnormal: {name}: {row}")
                        copy_seen.add(pair)
                        statuses[f'{row["scheme"]}|{row["status"]}'] += 1
                        continue
                    if pair not in expected_rows or pair in seen:
                        raise ValueError(f"verify has an extra, wrong or duplicated record: {pair}")
                    entry = source_entries[name]
                    if entry.path.name != shard:
                        raise ValueError(f"verify tensor belongs to the wrong shard: {name}")
                    kind, expected_numel = expected_rows[pair]
                    if (row["scheme"], row["op_kind"], row["quant_mode"]) != (scheme, kind, quant_mode):
                        raise ValueError(f"verify operator does not match the expectation: {name}")
                    if row["status"] != "ok" or int(row["violations"]) != 0 or row["detail"]:
                        raise ValueError(f"verify has a violation/skipped/error row or an abnormal detail: {name}: {row}")
                    numel, count = int(row["numel"]), int(row["boundary"])
                    ratio = float(row["max_over_ratio"])
                    # Zero violations implies ratio <= the runtime noise threshold
                    # (bound_check.FP_NOISE_THRESHOLD = 1.0001); a larger ratio contradicts it.
                    if (numel != expected_numel or not 0 <= count <= numel
                            or not math.isfinite(ratio) or not 0 <= ratio <= 1.0001):
                        raise ValueError(f"verify element coverage or statistics are illegal: {name}")
                    seen.add(pair)
                    statuses[f'{row["scheme"]}|{row["status"]}'] += 1
                    boundary += count
        if seen != expected_rows.keys():
            raise ValueError(f"verify is missing outputs: {sorted(expected_rows.keys() - seen)}")
        info = _json(root / "verify_run_info.json")
        coverage = info["coverage"]
        if (coverage["covered_shards"] != len(verifiable) or coverage["total_shards"] != len(shards)
                or set(coverage["missing"]) != blank):
            raise ValueError("verify summary shard coverage does not match")
        if (info["data_rows"] != len(seen) + len(copy_seen) or info["by_scheme_status"] != dict(statuses)
                or any(info[k] != 0 for k in ("error_rows", "violation_shards", "error_shards"))
                or info["cross_check"] != {"stats_verify_rows": len(seen) + len(copy_seen), "stats_verify_errors": 0,
                                           "rows_match": True, "errors_match": True}):
            raise ValueError("verify JSON summary does not match the per-row results")
        with (root / "verify_summary.csv").open(newline="", encoding="utf-8") as f:
            summary = list(csv.DictReader(f))
        scheme_rows = [r for r in summary if r["scheme"] == scheme]
        copy_rows = [r for r in summary if r["scheme"] == "copy" or r["scheme"].startswith("passthrough_")]
        if len(scheme_rows) != 1 or len(scheme_rows) + len(copy_rows) != len(summary):
            raise ValueError("verify CSV summary scheme does not match")
        if any(int(r["violation"]) or int(r["error"]) or int(r["total_violations"])
               for r in copy_rows):
            raise ValueError("verify CSV copy summary is abnormal")
        row = scheme_rows[0]
        expected_counts = {"tensors": len(seen), "ok": len(seen), "violation": 0, "skipped": 0,
                           "error": 0, "total_violations": 0, "total_boundary": boundary}
        if any(int(row[k]) != value for k, value in expected_counts.items()):
            raise ValueError("verify CSV summary does not match the per-row results")
        report.update(ok=True, checked_tensors=len(expected), checked_outputs=len(seen),
                      expected_outputs=len(expected_rows), checked_numel=sum(row[1] for row in expected_rows.values()),
                      covered_shards=len(verifiable), boundary=boundary)
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--chunk-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--max-open-files", type=int, default=32)
    parser.add_argument("--progress-seconds", type=float, default=10.0)
    parser.add_argument("--require-index", action="store_true", help="require a complete valid index on both sides for acceptance")
    parser.add_argument("--ignore-config", action="store_true",
                        help="judge ok by weights only, config differences are still recorded in the report")
    parser.add_argument("--workers", type=int, default=1,
                        help="number of parallel processes; 1 is serial, >1 dispatches the shard pairs to several processes")
    parser.add_argument("--output", type=Path, help="a new independent JSON report, never overwrites an existing file")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("--output already exists, it must not overwrite a historical report")
    result = compare_checkpoints(args.reference, args.candidate, chunk_bytes=args.chunk_bytes,
                                 max_open_files=args.max_open_files,
                                 progress=print_progress if args.progress_seconds != 0 else None,
                                 progress_interval=args.progress_seconds, require_index=args.require_index,
                                 workers=args.workers, ignore_config=args.ignore_config)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
