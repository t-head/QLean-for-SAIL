# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint output failures and nested metadata contracts."""

from functools import partial
from pathlib import Path
from threading import current_thread, main_thread
import errno
import json
import logging

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.cpu]


def _mismatched_keys(src_meta, cfg, *, weight_map=None, expected_fn, mode):
    keys = sorted(expected_fn(src_meta, cfg, weight_map=weight_map))
    if mode == "missing":
        return keys + ["unexpected.predicted.weight"]
    return keys[1:]


def _assert_not_completed(case, conversion, caplog):
    for name in ("config.json", "model.safetensors.index.json", "qlean_config.json"):
        assert not (case.output / name).exists(), f"Must not publish {name} after failure"
    assert not any(m.ended_ for m in conversion.compressor.modifiers)
    assert not any(record.name == "qlean.modifiers_engine._runtime.engine"
                   and record.getMessage().startswith(("Completed:", "Index written to"))
                   for record in caplog.records)


@pytest.mark.parametrize("source_format", ["BF16", "FP8"])
def test_checkpoint_factory_writes_two_complete_shards(checkpoint_factory,
                                                       assert_tensor_equal, source_format):
    import torch
    from safetensors import safe_open

    case = checkpoint_factory(source_format=source_format, text_quant=True)
    assert {p.name for p in case.path.iterdir()} == {
        "config.json", "model.safetensors.index.json", "tokenizer_config.json", *case.shard_names,
    }
    assert json.loads((case.path / "config.json").read_text()) == case.config
    observed = {}
    for filename in case.shard_names:
        with safe_open(str(case.path / filename), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                assert name not in observed
                observed[name] = filename
                actual, expected = handle.get_tensor(name), case.tensors[name]
                assert actual.dtype == expected.dtype
                assert actual.shape == expected.shape
                if actual.dtype == torch.float8_e4m3fn:
                    actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
                assert_tensor_equal(actual, expected, scheme="checkpoint/source", seed=0)
    assert observed == case.weight_map
    assert json.loads((case.path / "model.safetensors.index.json").read_text())["weight_map"] == observed
    assert not case.output.exists()
    if source_format == "FP8":
        for name in ("model.proj.weight", "model.other.weight"):
            assert observed[name] != observed[name + "_scale_inv"]


@pytest.mark.parametrize("mode", ["missing", "extra"])
def test_predicted_key_mismatch_aborts_before_write(checkpoint_factory, build_conversion,
                                                    checkpoint_runtime, monkeypatch,
                                                    caplog, mode):
    from qlean.args import OtherArguments
    from qlean.modifiers_engine._runtime import engine

    caplog.set_level(logging.INFO, logger=engine.__name__)
    case = checkpoint_factory()
    conversion = build_conversion(case)
    original_hooks = checkpoint_runtime.new.make_hooks

    def mismatched_hooks(*args, **kwargs):
        process, predict = original_hooks(*args, **kwargs)
        return process, partial(_mismatched_keys, expected_fn=predict, mode=mode)

    writes = []

    def reject_write(tensors, path, metadata=None):
        writes.append(path)
        raise AssertionError("Mismatched keys must prevent saving")

    monkeypatch.setattr(checkpoint_runtime.new, "make_hooks", mismatched_hooks)
    monkeypatch.setattr(engine, "safe_save_file", reject_write)
    with pytest.raises(RuntimeError, match="Output keys do not match expected_output_keys") as caught:
        conversion.compressor.post_train(OtherArguments())
    assert any(filename in str(caught.value) for filename in case.shard_names)
    assert ("Missing (1)" if mode == "missing" else "Extra (1)") in str(caught.value)
    if mode == "missing":
        assert "unexpected.predicted.weight" in str(caught.value)
    assert writes == []
    assert not list(case.output.glob("*.safetensors"))
    _assert_not_completed(case, conversion, caplog)


@pytest.mark.parametrize("fail_on", [1, 2], ids=["join-before-next-write", "join-last-write"])
def test_writer_thread_error_reaches_pipeline_caller(checkpoint_factory, build_conversion,
                                                      monkeypatch, caplog, fail_on):
    from qlean.args import OtherArguments
    from qlean.modifiers_engine._runtime import engine

    caplog.set_level(logging.INFO, logger=engine.__name__)
    case = checkpoint_factory()
    conversion = build_conversion(case)
    original_save = engine.safe_save_file
    failure = OSError(errno.ENOSPC, "Injected checkpoint writer failure")
    calls = []

    def failing_save(tensors, path, metadata=None):
        calls.append((Path(path), current_thread()))
        if len(calls) == fail_on:
            raise failure
        return original_save(tensors, path, metadata=metadata)

    monkeypatch.setattr(engine, "safe_save_file", failing_save)
    with pytest.raises(OSError, match="Injected checkpoint writer failure") as caught:
        conversion.compressor.post_train(OtherArguments())
    assert caught.value is failure
    assert len(calls) == fail_on
    assert all(path.parent == case.output for path, _ in calls)
    assert all(thread is not main_thread() and not thread.is_alive() for _, thread in calls)
    assert len(list(case.output.glob("*.safetensors"))) == fail_on - 1
    _assert_not_completed(case, conversion, caplog)


@pytest.mark.parametrize("source_format,defect", [("BF16", "truncated"), ("FP8", "missing-scale")])
def test_incomplete_source_copy_cannot_report_success(checkpoint_factory, build_conversion,
                                                       caplog, source_format, defect):
    from safetensors import SafetensorError
    from qlean.args import OtherArguments

    caplog.set_level(logging.INFO, logger="qlean.modifiers_engine._runtime.engine")
    case = checkpoint_factory(source_format=source_format, defect=defect)
    assert case.path != case.pristine
    if defect == "truncated":
        assert (case.path / case.shard_names[1]).stat().st_size == (
            case.pristine / case.shard_names[1]).stat().st_size - 1
        exception, message = SafetensorError, r"(?i)(incomplete|buffer|offset)"
    else:
        assert "model.proj.weight_scale_inv" not in case.weight_map
        exception, message = ValueError, r"model\.proj\.weight:.*scale name cannot be resolved"
    conversion = build_conversion(case)
    with pytest.raises(exception, match=message):
        conversion.compressor.post_train(OtherArguments())
    _assert_not_completed(case, conversion, caplog)


def test_unindexed_dspark_shard_is_quantized_and_written_recursively(
    checkpoint_factory, build_conversion, recipe_factory,
):
    import shutil
    from types import SimpleNamespace
    from qlean.args import OtherArguments

    case = checkpoint_factory(source_format="BF16")
    source = case.path.parent / "nested-source"
    shutil.copytree(case.path, source)
    moved = case.shard_names[0]
    (source / "dspark").mkdir()
    (source / moved).rename(source / "dspark" / moved)
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"] = {
        key: value for key, value in index["weight_map"].items() if value != moved
    }
    index_path.write_text(json.dumps(index))
    nested = SimpleNamespace(**vars(case))
    nested.path = source
    nested.output = case.path.parent / "nested-output"

    recipe = recipe_factory(
        regions=[
            {"name": "kept", "match": ["lm_head.weight", "model.norm.weight"]},
            {"name": "weights", "match": "*.weight", "src": "bf16", "dst": "W8A8"},
            {"name": "fallback", "match": "*"},
        ],
        num_gpus=1, resume=False, sglang_wa=False, verify="bound",
    )
    conversion = build_conversion(nested, custom_recipe=recipe)
    conversion.compressor.post_train(OtherArguments())

    output_shard = nested.output / "dspark" / moved
    assert output_shard.is_file()
    output_index = json.loads((nested.output / "model.safetensors.index.json").read_text())
    assert f"dspark/{moved}" in output_index["weight_map"].values()
    assert (nested.output / "qlean_verify" / "dspark" / f"{Path(moved).stem}.csv").is_file()


def test_nested_checkpoint_metadata_follows_final_output(tmp_path):
    from qlean.modifiers_engine._runtime.run_engine import sync_nested_checkpoint_metadata

    source = tmp_path / "source"
    output = tmp_path / "output"
    draft = source / "draft"
    assets = source / "assets"
    draft.mkdir(parents=True)
    assets.mkdir()
    output.mkdir()
    final_quant = {
        "quant_method": "compressed-tensors",
        "ignore": ["draft", "model.keep"],
        "ignored_layers": ["draft", "model.keep"],
    }
    source_config = {
        "architectures": ["DraftModel"],
        "quantization_config": {"quant_method": "mxfp8"},
        "text_config": {
            "hidden_size": 8,
            "quantization_config": {"quant_method": "mxfp8"},
        },
    }
    (draft / "config.json").write_text(json.dumps(source_config))
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 123},
        "weight_map": {"draft.weight": "old.safetensors"},
    }))
    plain_config = {"model_type": "unquantized"}
    (assets / "config.json").write_text(json.dumps(plain_config))
    (output / "config.json").write_text(json.dumps({
        "quantization_config": final_quant,
        "text_config": {"quantization_config": final_quant},
    }))
    (output / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 999, "custom": "kept"},
        "weight_map": {
            "draft.weight": "draft/model.safetensors",
            "draft.weight_scale": "draft/model.safetensors",
            "model.keep.weight": "model.safetensors",
        },
    }))
    (output / "draft").mkdir()
    (output / "assets").mkdir()
    (output / "assets" / "config.json").write_text(json.dumps(plain_config))

    sync_nested_checkpoint_metadata(str(source), str(output))

    nested = json.loads((output / "draft" / "config.json").read_text())
    assert nested["architectures"] == ["DraftModel"]
    assert nested["text_config"]["hidden_size"] == 8
    scoped_quant = {**final_quant, "ignore": ["draft"], "ignored_layers": ["draft"]}
    assert nested["quantization_config"] == scoped_quant
    assert nested["text_config"]["quantization_config"] == scoped_quant
    root = json.loads((output / "config.json").read_text())
    root_quant = {
        **final_quant,
        "ignore": ["model.keep"],
        "ignored_layers": ["model.keep"],
    }
    assert root["quantization_config"] == root_quant
    assert root["text_config"]["quantization_config"] == root_quant
    assert json.loads((output / "model.safetensors.index.json").read_text()) == {
        "metadata": {"custom": "kept"},
        "weight_map": {"model.keep.weight": "model.safetensors"},
    }
    assert json.loads((output / "assets" / "config.json").read_text()) == plain_config
    assert json.loads((output / "draft" / "model.safetensors.index.json").read_text()) == {
        "metadata": {},
        "weight_map": {
            "draft.weight": "model.safetensors",
            "draft.weight_scale": "model.safetensors",
        },
    }


def test_nested_checkpoint_index_requires_output_shards(tmp_path):
    from qlean.modifiers_engine._runtime.run_engine import sync_nested_checkpoint_metadata

    source = tmp_path / "source"
    output = tmp_path / "output"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output.mkdir()
    (output / "draft").mkdir()
    (draft / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "mxfp8"},
    }))
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"draft.weight": "model.safetensors"},
    }))
    (output / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "compressed-tensors"},
    }))
    (output / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.weight": "model.safetensors"},
    }))

    with pytest.raises(ValueError, match="Nested checkpoint 'draft' has no output shards"):
        sync_nested_checkpoint_metadata(str(source), str(output))
