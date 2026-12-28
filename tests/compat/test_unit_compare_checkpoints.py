# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The comparator must find value, structure and file integrity problems."""

import csv
import json
import os
import random
import struct

import pytest

from compare_checkpoints import checkpoint_inventory, check_verify_report, compare_checkpoints

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


@pytest.fixture
def checkpoint(tmp_path):
    def make(name, shards):
        from safetensors.torch import save_file

        path = tmp_path / name
        path.mkdir()
        weight_map = {}
        for i, tensors in enumerate(shards):
            filename = f"model-{i}.safetensors"
            save_file(tensors, path / filename)
            weight_map.update({key: filename for key in tensors})
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        (path / "config.json").write_text('{"hidden_size": 8}')
        return path
    return make


def test_all_bytes_with_different_shards_and_small_chunks(checkpoint):
    import torch

    tensors = {
        "w": torch.arange(32, dtype=torch.bfloat16),
        "scale": torch.tensor([0.125, float("nan"), -0.0]),
        "step": torch.tensor(7),
        "empty": torch.empty(0),
    }
    a = checkpoint("a", [tensors])
    b = checkpoint("b", [{"w": tensors["w"]}, {k: v for k, v in tensors.items() if k != "w"}])
    result = compare_checkpoints(a, b, chunk_bytes=3)
    assert result["ok"], result
    assert result["coverage"] == 1
    assert result["equal_tensors"] == result["compared_tensors"] == 4
    assert result["compared_bytes"] == sum(t.numel() * t.element_size() for t in tensors.values())


@pytest.mark.parametrize("defect", ["value", "missing", "extra", "dtype", "shape", "negative-zero", "nan-bits"])
def test_every_tensor_and_raw_bits_checked(checkpoint, defect):
    import torch

    original = {"w": torch.zeros(100), "scale": torch.ones(1), "nan": torch.tensor([float("nan")])}
    changed = {k: v.clone() for k, v in original.items()}
    if defect == "value":
        changed["w"][-1] = 1
    elif defect == "missing":
        changed.pop("scale")
    elif defect == "extra":
        changed["extra"] = torch.tensor(1)
    elif defect == "dtype":
        changed["w"] = changed["w"].to(torch.int32)
    elif defect == "shape":
        changed["w"] = changed["w"].reshape(10, 10)
    elif defect == "negative-zero":
        changed["w"][-1] = -0.0
    else:
        changed["nan"].view(torch.int32)[0] ^= 1
    a, b = checkpoint("a", [original]), checkpoint("b", [changed])
    result = compare_checkpoints(a, b, chunk_bytes=7)
    assert not result["ok"] and not result["tensors_equal"], result
    assert not result["errors"]
    assert result["missing"] or result["extra"] or result["mismatches"]


@pytest.mark.parametrize("defect", ["duplicate-tensor", "duplicate-index", "duplicate-header", "wrong-index", "truncated", "extra-bytes", "huge-header"])
def test_invalid_checkpoint_never_passes(checkpoint, defect):
    import torch
    from safetensors.torch import save_file

    tensors = {"w": torch.zeros(4)}
    a, b = checkpoint("a", [tensors]), checkpoint("b", [tensors])
    shard = b / "model-0.safetensors"
    index = b / "model.safetensors.index.json"
    if defect == "duplicate-tensor":
        save_file(tensors, b / "extra.safetensors")
    elif defect == "duplicate-index":
        index.write_text('{"weight_map":{"w":"model-0.safetensors","w":"model-0.safetensors"}}')
    elif defect == "wrong-index":
        index.write_text('{"weight_map":{"w":"missing.safetensors"}}')
    elif defect == "truncated":
        shard.write_bytes(shard.read_bytes()[:-1])
    elif defect == "extra-bytes":
        shard.write_bytes(shard.read_bytes() + b"x")
    elif defect == "huge-header":
        shard.write_bytes(struct.pack("<Q", 2 ** 63))
    else:
        entry = '"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}'
        header = ("{" + entry + "," + entry + "}").encode()
        header += b" " * (-len(header) % 8)
        shard.write_bytes(struct.pack("<Q", len(header)) + header + bytes(16))
    result = compare_checkpoints(a, b)
    assert not result["ok"] and result["errors"], result


def test_valid_empty_shard_is_included_in_inventory(checkpoint):
    import torch

    a = checkpoint("a", [{"w": torch.ones(1)}])
    b = checkpoint("b", [{}, {"w": torch.ones(1)}])
    entries, stamps = checkpoint_inventory(b)
    assert len(entries) == 1
    assert b / "model-0.safetensors" in stamps
    report = compare_checkpoints(a, b)
    assert report["ok"] and report["coverage"] == 1, report


def test_empty_shard_added_during_compare_is_rejected(checkpoint, monkeypatch):
    import torch
    from safetensors.torch import save_file
    import compare_checkpoints as module

    a = checkpoint("a", [{"w": torch.ones(1)}])
    b = checkpoint("b", [{"w": torch.ones(1)}])
    original = module._json
    def change_after_inventory(path):
        if path == b / "config.json":
            save_file({}, b / "late.safetensors")
        return original(path)
    monkeypatch.setattr(module, "_json", change_after_inventory)
    report = compare_checkpoints(a, b)
    assert not report["ok"] and "shard set" in report["errors"][0]


def test_config_checked_separately(checkpoint):
    import torch

    a = checkpoint("a", [{"w": torch.ones(1)}])
    b = checkpoint("b", [{"w": torch.ones(1)}])
    (b / "config.json").write_text('{"hidden_size": 9}')
    result = compare_checkpoints(a, b)
    assert result["tensors_equal"] and result["coverage"] == 1
    assert not result["config_equal"] and not result["ok"]


def test_cli_failure_has_nonzero_exit(checkpoint, monkeypatch, capsys):
    import torch
    import compare_checkpoints as module

    a = checkpoint("a", [{"w": torch.ones(1)}])
    b = checkpoint("b", [{"w": torch.zeros(1)}])
    monkeypatch.setattr("sys.argv", ["compare", str(a), str(b)])
    assert module.main() == 1
    assert not json.loads(capsys.readouterr().out)["ok"]


@pytest.mark.parametrize("side", ["reference", "candidate"])
@pytest.mark.parametrize("defect", ["missing", "wrong", "duplicate"])
def test_cli_required_index_rejects_each_invalid_side(checkpoint, monkeypatch, capsys, side, defect):
    import torch
    import compare_checkpoints as module

    a = checkpoint("a", [{"w": torch.ones(1)}])
    b = checkpoint("b", [{"w": torch.ones(1)}])
    index = (a if side == "reference" else b) / "model.safetensors.index.json"
    if defect == "missing":
        index.rename(index.with_suffix(".absent"))
    elif defect == "wrong":
        index.write_text('{"weight_map":{"w":"missing.safetensors"}}')
    else:
        index.write_text('{"weight_map":{"w":"model-0.safetensors","w":"model-0.safetensors"}}')
    monkeypatch.setattr("sys.argv", ["compare", str(a), str(b), "--require-index", "--progress-seconds", "0"])
    assert module.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["errors"]
    assert report["compared_bytes"] == 0


def test_cli_required_index_valid_and_default_single_shard_behavior(checkpoint, monkeypatch, capsys):
    import torch
    import compare_checkpoints as module

    a = checkpoint("a", [{"w": torch.ones(1)}])
    b = checkpoint("b", [{"w": torch.ones(1)}])
    monkeypatch.setattr("sys.argv", ["compare", str(a), str(b), "--require-index", "--progress-seconds", "0"])
    assert module.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["indices_valid"] is True and report["coverage"] == 1
    for root in (a, b):
        index = root / "model.safetensors.index.json"
        index.rename(index.with_suffix(".absent"))
    monkeypatch.setattr("sys.argv", ["compare", str(a), str(b), "--progress-seconds", "0"])
    assert module.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True and report["indices_valid"] is False


def test_nested_shard_cannot_be_silently_omitted(checkpoint):
    import torch
    from safetensors.torch import save_file

    a = checkpoint("a", [{"w": torch.ones(1)}])
    b = checkpoint("b", [{"w": torch.ones(1)}])
    (b / "nested").mkdir()
    save_file({"hidden": torch.ones(1)}, b / "nested/extra.safetensors")
    result = compare_checkpoints(a, b)
    assert not result["ok"] and "nested" in result["errors"][0]


@pytest.fixture
def raw_checkpoint(tmp_path):
    """Write the U8 data in the given physical order independently, so the expectation is not generated by the comparator."""
    def make(name, shards, metadata=None):
        root = tmp_path / name
        root.mkdir()
        weight_map = {}
        for i, tensors in enumerate(shards):
            header, payload = {}, bytearray()
            if metadata is not None:
                header["__metadata__"] = metadata
            for key, value in tensors:
                start = len(payload)
                payload.extend(value)
                header[key] = {"dtype": "U8", "shape": [len(value)],
                               "data_offsets": [start, len(payload)]}
                weight_map[key] = f"model-{i}.safetensors"
            encoded = json.dumps(header).encode()
            encoded += b" " * (-len(encoded) % 8)
            (root / f"model-{i}.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        (root / "config.json").write_text('{"hidden_size": 8}')
        return root
    return make


@pytest.mark.parametrize("empty_only", [False, True])
def test_stream_ignores_header_metadata_and_counts_empty_tensors(raw_checkpoint, empty_only):
    tensors = [("zero-start", b""), ("z", b"" if empty_only else b"abcdef"),
               ("zero-mid", b""), ("a", b"" if empty_only else b"xyz"), ("zero-end", b"")]
    a = raw_checkpoint("a", [tensors])
    b = raw_checkpoint("b", [tensors], {"format": "pt", "stats": "different header length"})
    assert (a / "model-0.safetensors").read_bytes() != (b / "model-0.safetensors").read_bytes()
    result = compare_checkpoints(a, b, chunk_bytes=4)
    assert result["ok"] and result["compared_tensors"] == result["equal_tensors"] == 5, result
    assert result["compared_bytes"] == sum(len(v) for _, v in tensors)
    assert result["io"]["streamed_shard_pairs"] == 1
    assert result["io"]["fallback_tensors"] == 0 and result["io"]["data_file_opens"] == 2


@pytest.mark.parametrize("layout", ["same", "reordered", "resharded", "self"])
@pytest.mark.parametrize("chunk_bytes", [1, 3, 17, 64])
def test_optimized_comparison_matches_independent_byte_oracle(raw_checkpoint, layout, chunk_bytes):
    rng = random.Random(31415)
    original = {f"tensor-{i:02}": rng.randbytes(rng.randrange(0, 40)) for i in range(24)}
    changed = dict(original)
    if layout != "self":
        for i, (name, value) in enumerate(original.items()):
            if value and i % 3 == 0:
                data = bytearray(value)
                data[min(2, len(data) - 1)] ^= 1
                data[-1] ^= 2
                changed[name] = bytes(data)
    a = raw_checkpoint("a", [list(original.items())])
    if layout == "self":
        b = a
    else:
        items = list(changed.items())
        if layout == "reordered":
            items.reverse()
        shards = [items] if layout != "resharded" else [items[i::4] for i in range(4)]
        b = raw_checkpoint("b", shards, {"format": "pt"})
    expected = [{"name": name, "reason": "bytes",
                 "first_byte": next(i for i, (x, y) in enumerate(zip(value, changed[name])) if x != y)}
                for name, value in sorted(original.items()) if value != changed[name]]
    result = compare_checkpoints(a, b, chunk_bytes=chunk_bytes, max_open_files=2)
    assert result["mismatches"] == expected, result
    assert result["ok"] is (not expected) and not result["errors"]
    assert result["equal_tensors"] == len(original) - len(expected)
    assert result["compared_tensors"] == len(original) and result["coverage"] == 1
    assert result["compared_bytes"] == sum(map(len, original.values()))
    if layout == "reordered":
        assert result["io"]["fallback_tensors"] == len(original)
    elif layout in ("same", "self"):
        assert result["io"]["streamed_shard_pairs"] == 1 and result["io"]["data_file_opens"] == 2


@pytest.mark.parametrize("limit", [2, 3, 32])
def test_reader_cache_is_bounded_reuses_and_closes_handles(raw_checkpoint, monkeypatch, limit):
    import compare_checkpoints as module

    tensors = [(f"w{i}", bytes([i]) * 7) for i in range(8)]
    a = raw_checkpoint("a", [tensors])
    b = raw_checkpoint("b", [tensors[i:i + 2] for i in range(0, 8, 2)])
    original, handles, sizes = module._ReaderCache.get, [], []
    def track(self, side, path):
        handle = original(self, side, path)
        handles.append(handle)
        sizes.append(len(self.handles))
        return handle
    monkeypatch.setattr(module._ReaderCache, "get", track)
    result = compare_checkpoints(a, b, max_open_files=limit, chunk_bytes=5)
    assert result["ok"], result
    assert result["io"]["data_file_opens"] == 5
    assert len({id(h) for h in handles}) == 5 and max(sizes) <= limit
    assert all(h.closed for h in handles)


@pytest.mark.parametrize("defect", ["truncate", "modify", "callback"])
def test_stream_mutation_and_exception_fail_closed(raw_checkpoint, monkeypatch, defect):
    import compare_checkpoints as module

    a = raw_checkpoint("a", [[("w", b"abcdef"), ("x", b"xyz")]])
    b = raw_checkpoint("b", [[("w", b"abcdef"), ("x", b"xyz")]])
    original, handles = module._ReaderCache.get, []
    def track(self, side, path):
        handle = original(self, side, path)
        handles.append(handle)
        return handle
    monkeypatch.setattr(module._ReaderCache, "get", track)
    changed = False
    def mutate(event):
        nonlocal changed
        if changed:
            return
        shard = b / "model-0.safetensors"
        if defect == "truncate" and event["phase"] == "weights":
            shard.write_bytes(shard.read_bytes()[:-1])
        elif defect == "modify" and event["phase"] == "config":
            before = shard.stat()
            data = bytearray(shard.read_bytes())
            data[-1] ^= 1
            shard.write_bytes(data)
            # Explicitly advance mtime so a same-size rewrite also reliably trips the change check on mounted filesystems.
            os.utime(shard, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        elif defect == "callback" and event["compared_bytes"]:
            raise RuntimeError("test progress callback raised")
        else:
            return
        changed = True
    result = compare_checkpoints(a, b, progress=mutate, progress_interval=0, chunk_bytes=3)
    assert not result["ok"] and result["errors"], result
    assert handles and all(h.closed for h in handles)
    if defect == "modify":
        assert "file was modified" in result["errors"][0]
    elif defect == "truncate":
        assert "incomplete tensor read" in result["errors"][0]


def test_progress_and_timings_include_final_coverage(raw_checkpoint):
    tensors = [("a", b"abcdefgh"), ("empty", b""), ("b", b"ijklm")]
    a, b = raw_checkpoint("a", [tensors]), raw_checkpoint("b", [tensors])
    events = []
    result = compare_checkpoints(a, b, chunk_bytes=3, progress=events.append, progress_interval=0)
    assert result["ok"], result
    phases = [e["phase"] for e in events]
    assert phases[0] == "inventory" and phases[-3:] == ["config", "integrity", "complete"]
    assert events[-1]["compared_bytes"] == events[-1]["total_bytes"] == 13
    assert events[-1]["compared_tensors"] == events[-1]["total_tensors"] == 3
    assert events[-1]["eta_seconds"] == 0
    assert [e["compared_bytes"] for e in events] == sorted(e["compared_bytes"] for e in events)
    assert set(result["timings"]) == {"inventory_seconds", "weights_seconds", "config_seconds",
                                      "integrity_seconds", "total_seconds"}
    assert all(v >= 0 for v in result["timings"].values())
    throttled = []
    compare_checkpoints(a, b, chunk_bytes=1, progress=throttled.append, progress_interval=10 ** 6)
    assert [e["phase"] for e in throttled] == ["inventory", "weights", "config", "integrity", "complete"]


@pytest.mark.parametrize("kwargs", [{"chunk_bytes": 0}, {"chunk_bytes": True}, {"chunk_bytes": 1.5},
                                    {"max_open_files": 1}, {"max_open_files": True},
                                    {"progress_interval": -1}, {"progress_interval": float("nan")},
                                    {"progress_interval": float("inf")}, {"progress": 1}])
def test_invalid_comparison_options_rejected(kwargs):
    with pytest.raises(ValueError):
        compare_checkpoints("unused-a", "unused-b", **kwargs)


def test_cli_output_is_new_and_progress_is_only_stderr(raw_checkpoint, tmp_path, monkeypatch, capsys):
    import compare_checkpoints as module

    a, b = raw_checkpoint("a", [[("w", b"hello")]]), raw_checkpoint("b", [[("w", b"hello")]])
    output = tmp_path / "report/comparison.json"
    monkeypatch.setattr("sys.argv", ["compare", str(a), str(b), "--output", str(output)])
    assert module.main() == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["ok"] and json.loads(output.read_text()) == result
    events = [json.loads(line.removeprefix("[compare] ")) for line in captured.err.splitlines()]
    assert events[-1]["phase"] == "complete"
    before = output.read_bytes()
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2 and output.read_bytes() == before
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["compare", str(a), str(b), "--progress-seconds", "0"])
    assert module.main() == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"] and not captured.err


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("defect", [None, "missing-up", "duplicate", "role", "kind", "numel", "hidden", "summary"])
def test_expert_verify_requires_every_expanded_output(checkpoint, transposed, defect):
    import torch
    from qlean.modifiers_engine._runtime.verify import CSV_HEADER, write_verify_summary

    gate = "model.mlp.experts.gate_up_proj"
    down = "model.mlp.experts.down_proj"
    source = checkpoint("expert-source", [
        {gate: torch.ones((2, 8, 6) if transposed else (2, 6, 8), dtype=torch.bfloat16),
         "model.proj.weight": torch.ones((3, 8), dtype=torch.bfloat16)},
        {down: torch.ones((2, 8, 3), dtype=torch.bfloat16)},
    ])
    entries, _ = checkpoint_inventory(source)
    rows = [[gate, f"model.mlp.experts.{i}.{role}.weight", "expert_quant", "W8A8", "int8", 24, 0, 0, 1, "ok", ""]
            for i in range(2) for role in ("gate_proj", "up_proj")]
    rows.append(["model.proj.weight", "model.proj.weight", "quant", "W8A8", "int8", 24, 0, 0, 1, "ok", ""])
    other = [[down, f"model.mlp.experts.{i}.down_proj.weight", "expert_quant", "W8A8", "int8", 24, 0, 0, 1, "ok", ""]
             for i in range(2)]
    if defect == "missing-up":
        rows.pop(1)
    elif defect == "duplicate":
        rows.append(rows[0])
    elif defect == "role":
        rows[0][1] = "model.mlp.experts.0.gate_proj.weight_scale"
    elif defect == "kind":
        rows[0][2] = "quant"
    elif defect == "numel":
        rows[0][5] = 48
    report_dir = source / "qlean_verify"
    report_dir.mkdir()
    for i, data in enumerate((rows, other)):
        with (report_dir / f"model-{i}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_HEADER)
            writer.writerows(data)
    total = len(rows) + len(other)
    write_verify_summary(str(report_dir), [(f"model-{i}.safetensors", "") for i in range(2)], {"verify_rows": total})
    if defect == "summary":
        path = report_dir / "verify_run_info.json"
        info = json.loads(path.read_text())
        info["data_rows"] = 3
        path.write_text(json.dumps(info))
    report = check_verify_report(source, [gate, down, "model.proj.weight"], entries,
                                 hidden_size=None if defect == "hidden" else 8)
    assert report["ok"] is (defect is None), report
    if defect is None:
        assert report["checked_tensors"] == 3 and report["checked_outputs"] == 7
        assert report["covered_shards"] == 2


# The remaining bad-row/summary defect matrix is covered by test_verify_report_safety.py; only the real inventory chain cases stay here.
@pytest.mark.parametrize("defect", [None, "header", "wrong-shard", "missing-info"])
def test_verify_requires_exact_coverage_and_clean_reports(checkpoint, defect):
    import torch
    from qlean.modifiers_engine._runtime.verify import CSV_HEADER, write_verify_summary

    source = checkpoint("source", [{"model.a.weight": torch.ones((2, 4))}, {"norm": torch.ones(4)}])
    entries, _ = checkpoint_inventory(source)
    report_dir = source / "qlean_verify"
    report_dir.mkdir()
    # Zero violations require the ratio to stay within the runtime noise threshold (1.0001).
    row = ["model.a.weight", "model.a.weight", "quant", "W8A8", "int8", 8, 0, 2, 1.00001, "ok", ""]
    if defect == "wrong-shard":
        row[0] = "norm"
    target = report_dir / "model-0.csv"
    with target.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerow(row)
    with (report_dir / "model-1.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
    write_verify_summary(str(report_dir), [(f"model-{i}.safetensors", "") for i in range(2)], {"verify_rows": 1})
    if defect == "header":
        target.write_text("bad_header\n")
    elif defect == "missing-info":
        (report_dir / "verify_run_info.json").rename(report_dir / "missing.json")
    report = check_verify_report(source, ["model.a.weight"], entries)
    assert report["ok"] is (defect is None), report
    if defect is None:
        assert report["checked_tensors"] == 1 and report["covered_shards"] == 2
        assert report["boundary"] == 2
    else:
        assert report["errors"]
