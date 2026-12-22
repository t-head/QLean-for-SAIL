# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reject unsafe paths before preflight, worker startup, or writes."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def _unused_callback(*args, **kwargs):
    raise AssertionError("Path safety tests must not run conversion callbacks")


@pytest.mark.parametrize("relation, message", [
    ("same", "save_path equals model_path"),
    ("child", "is inside model_path"),
    ("parent", "is inside save_path"),
    ("symlink", "save_path equals model_path"),
])
def test_dangerous_paths_leave_source_untouched(tmp_path, monkeypatch, relation, message):
    from qlean.modifiers_engine._runtime import engine

    source = tmp_path / "source"
    source.mkdir()
    sentinel = source / "weights.safetensors"
    sentinel.write_bytes(b"source-must-not-change")
    if relation == "same":
        target = source
    elif relation == "child":
        target = source / "output"
    elif relation == "parent":
        target = tmp_path
    else:
        target = tmp_path / "alias"
        target.symlink_to(source, target_is_directory=True)

    def unexpected_preflight(*args, **kwargs):
        pytest.fail("Unsafe paths must be rejected before preflight")

    monkeypatch.setattr(engine, "preflight", unexpected_preflight)
    spec = engine.ShardRunSpec(
        model_path=str(source), save_path=str(target), source_files=[], weight_map={},
        process_tensor=_unused_callback, expected_output_keys=_unused_callback,
        finalize=_unused_callback,
    )
    with pytest.raises(ValueError, match=message):
        engine.ShardEngine().run(spec)
    assert sentinel.read_bytes() == b"source-must-not-change"
    assert set(source.iterdir()) == {sentinel}


@pytest.mark.parametrize("field", [
    "process_tensor", "expected_output_keys", "finalize", "filter_source_key", "lazy_input",
])
def test_unpickleable_callback_fails_before_worker(tmp_path, field):
    from qlean.modifiers_engine._runtime.engine import ShardRunSpec

    params = dict(model_path=str(tmp_path / "source"), save_path=str(tmp_path / "output"),
                  source_files=[], weight_map={}, process_tensor=_unused_callback,
                  expected_output_keys=_unused_callback, finalize=_unused_callback)
    params[field] = lambda *args: []
    with pytest.raises(TypeError, match=f"{field} must be a pickleable"):
        ShardRunSpec(**params)
    assert list(tmp_path.iterdir()) == []


def test_unpickleable_dequant_provider_fails_before_worker(tmp_path):
    from qlean.modifiers_engine._runtime.engine import ShardRunSpec

    with pytest.raises(TypeError, match="dequant_map.*callable provider.*pickleable"):
        ShardRunSpec(
            model_path=str(tmp_path / "source"), save_path=str(tmp_path / "output"),
            source_files=[], weight_map={}, process_tensor=_unused_callback,
            expected_output_keys=_unused_callback, finalize=_unused_callback,
            dequant_map={"*.weight": lambda *args: None},
        )
    assert list(tmp_path.iterdir()) == []


def test_module_callbacks_and_plain_configuration_are_pickleable(tmp_path):
    import pickle
    from qlean.modifiers_engine._runtime.engine import ShardRunSpec

    spec = ShardRunSpec(
        model_path=str(tmp_path / "source"), save_path=str(tmp_path / "output"),
        source_files=[], weight_map={}, process_tensor=_unused_callback,
        expected_output_keys=_unused_callback, finalize=_unused_callback,
        filter_source_key=_unused_callback, lazy_input=_unused_callback,
        dequant_map={"*.weight": _unused_callback}, transform_cfg={"nested": {"values": [1, 2]}},
    )
    restored = pickle.loads(pickle.dumps(spec))
    for field in ("process_tensor", "expected_output_keys", "finalize", "filter_source_key", "lazy_input"):
        assert getattr(restored, field) is _unused_callback
    assert restored.dequant_map["*.weight"] is _unused_callback
    assert restored.transform_cfg == spec.transform_cfg


@pytest.mark.parametrize("link_kind", ["directory", "file"])
def test_output_shard_symlink_cannot_escape_save_path(tmp_path, link_kind):
    from qlean.modifiers_engine._runtime import engine

    source = tmp_path / "source"
    nested = source / "nested"
    nested.mkdir(parents=True)
    sentinel = nested / "weights.safetensors"
    sentinel.write_bytes(b"source-must-not-change")
    output = tmp_path / "output"
    output.mkdir()
    if link_kind == "directory":
        (output / "nested").symlink_to(nested, target_is_directory=True)
    else:
        (output / "nested").mkdir()
        (output / "nested" / "weights.safetensors").symlink_to(sentinel)
    spec = engine.ShardRunSpec(
        model_path=str(source), save_path=str(output),
        source_files=[("nested/weights.safetensors", str(sentinel))], weight_map={},
        process_tensor=_unused_callback, expected_output_keys=_unused_callback,
        finalize=_unused_callback,
    )

    with pytest.raises(ValueError, match="resolves outside save_path"):
        engine.ShardEngine().run(spec)
    assert sentinel.read_bytes() == b"source-must-not-change"


def test_cleanup_never_follows_output_symlinks(tmp_path):
    from qlean.modifiers_engine._runtime import engine

    source = tmp_path / "source"
    source.mkdir()
    sentinel = source / "weights.safetensors"
    sentinel.write_bytes(b"source-must-not-change")
    output = tmp_path / "output"
    output.mkdir()
    stale = output / "stale.safetensors"
    stale.write_bytes(b"stale")
    (output / "linked-source").symlink_to(source, target_is_directory=True)
    (output / "qlean_verify").symlink_to(source, target_is_directory=True)

    engine._clean_outputs(str(output))

    assert sentinel.read_bytes() == b"source-must-not-change"
    assert not stale.exists()
    assert (output / "linked-source").is_symlink()
    assert not (output / "qlean_verify").exists()


def test_cleanup_removes_stale_nested_indexes_and_skips_hidden(tmp_path):
    from qlean.modifiers_engine._runtime import engine

    source = tmp_path / "source"
    source.mkdir()
    sentinel = source / "weights.safetensors"
    sentinel.write_bytes(b"source-must-not-change")
    output = tmp_path / "output"
    (output / "draft").mkdir(parents=True)
    (output / ".cache").mkdir()
    (output / "draft" / "model.safetensors.index.json").write_text("{}")
    (output / "model.safetensors.index.json").write_text("{}")
    stale = output / "draft" / "stale.safetensors"
    stale.write_bytes(b"stale")
    hidden = output / ".hidden.safetensors"
    hidden.write_bytes(b"hidden")
    cached = output / ".cache" / "cached.safetensors"
    cached.write_bytes(b"cached")
    (output / "linked-source").symlink_to(source, target_is_directory=True)

    assert engine._existing_outputs(str(output)) == [str(stale)]
    engine._clean_outputs(str(output))

    assert sentinel.read_bytes() == b"source-must-not-change"
    assert not stale.exists()
    assert not (output / "draft" / "model.safetensors.index.json").exists()
    assert not (output / "model.safetensors.index.json").exists()
    assert hidden.exists()
    assert cached.exists()
    assert (output / "linked-source").is_symlink()


def test_source_discovery_and_asset_copy_skip_hidden_entries(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import copy_model_assets
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    (source / ".cache").mkdir(parents=True)
    (source / "draft").mkdir()
    save_file({"root.weight": torch.ones(1, 1)}, str(source / "model.safetensors"))
    save_file({"draft.weight": torch.ones(1, 1)}, str(source / "draft" / "model-draft.safetensors"))
    save_file({"cached.weight": torch.ones(1, 1)}, str(source / ".cache" / "cached.safetensors"))
    save_file({"apple.weight": torch.ones(1, 1)}, str(source / "._model.safetensors"))
    (source / "config.json").write_text("{}")
    (source / "draft" / "config.json").write_text("{}")
    (source / "tokenizer.json").write_text("{}")
    (source / ".cache" / "ignored.txt").write_text("cache")
    (source / ".hidden.txt").write_text("hidden")

    layout = discover_source_layout(str(source))
    assert [name for name, _ in layout.source_files] == [
        "draft/model-draft.safetensors", "model.safetensors",
    ]

    output = tmp_path / "output"
    copy_model_assets(str(source), str(output))
    copied = sorted(
        path.relative_to(output).as_posix()
        for path in output.rglob("*") if path.is_file()
    )
    assert copied == ["draft/config.json", "tokenizer.json"]


def test_source_index_normalizes_dot_prefixed_shard_names(tmp_path):
    import json

    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    source.mkdir()
    save_file({"shared.weight": torch.ones(1, 1)}, str(source / "model.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"shared.weight": "./model.safetensors"},
    }))

    layout = discover_source_layout(str(source))

    assert layout.checkpoint_maps == {"": {"shared.weight": "model.safetensors"}}
    assert layout.shard_members == {"model.safetensors": [""]}
