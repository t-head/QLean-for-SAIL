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


def _copy_tensor(ctx, file_name, weight_name, weight):
    return [(weight_name, weight)]


def _copy_expected_keys(src_meta, cfg, *, weight_map=None):
    return list(src_meta)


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
    nested.shard_names = [name for name in case.shard_names if name != moved]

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


def test_minimax_expert_ignore_uses_sglang_names():
    from qlean.modifiers.save_utils import (
        normalize_sglang_expert_ignore, sglang_expert_ignore_aliases,
    )

    prefix = "language_model.model.layers.58.block_sparse_moe.experts.0"
    names = [
        f"{prefix}.w1", f"{prefix}.w2", f"{prefix}.w3",
        "language_model.model.dspark.markov_head.markov_w1",
        "language_model.model.layers.58.block_sparse_moe.shared_experts.w1",
    ]
    minimax = {
        "model_type": "minimax_m3_vl",
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
    }
    assert normalize_sglang_expert_ignore(
        names, sglang_expert_ignore_aliases(minimax)
    ) == [
        f"{prefix}.gate_proj", f"{prefix}.down_proj", f"{prefix}.up_proj",
        names[3], names[4],
    ]
    for other in (
        {"model_type": "mixtral", "architectures": ["MixtralForCausalLM"]},
        {"model_type": "kimi_k3"},
        {},
        None,
    ):
        assert normalize_sglang_expert_ignore(
            names, sglang_expert_ignore_aliases(other)
        ) == names


def test_nested_scope_matches_sglang_expert_aliases():
    from qlean.modifiers.save_utils import sglang_expert_ignore_aliases
    from qlean.modifiers_engine._runtime.run_engine import _scope_quant_config_to_tensors

    prefix = "language_model.model.layers.58.block_sparse_moe.experts.0"
    quant = {"ignore": [f"{prefix}.gate_proj", "unrelated"]}
    aliases = sglang_expert_ignore_aliases({"model_type": "minimax_m3_vl"})
    scoped = _scope_quant_config_to_tensors(quant, [f"{prefix}.w1"], aliases)
    assert scoped["ignore"] == [f"{prefix}.gate_proj"]
    assert quant["ignore"] == [f"{prefix}.gate_proj", "unrelated"]
    unscoped = _scope_quant_config_to_tensors(
        {"ignore": [f"{prefix}.w1", "unrelated"]}, [f"{prefix}.w1"], {})
    assert unscoped["ignore"] == [f"{prefix}.w1"]


def test_update_config_scopes_expert_ignore_to_confirmed_models(tmp_path):
    from qlean.modifiers.save_utils import update_config
    from qlean.modifiers.utils import validate_scheme

    prefix = "language_model.model.layers.58.block_sparse_moe.experts.0"
    scheme_name, scheme = validate_scheme("W8A8", engine=True)
    cases = {
        "minimax": ({"model_type": "minimax_m3_vl"}, f"{prefix}.gate_proj"),
        "mixtral": ({"model_type": "mixtral"}, f"{prefix}.w1"),
    }
    for name, (config, expected) in cases.items():
        source = tmp_path / name / "source"
        save = tmp_path / name / "output"
        source.mkdir(parents=True)
        save.mkdir()
        (source / "config.json").write_text(json.dumps(config))
        update_config(source, save, scheme_name, scheme, [f"{prefix}.w1"])
        written = json.loads((save / "config.json").read_text())
        assert written["quantization_config"]["ignore"] == [expected]


def test_nested_scope_exact_ignores_do_not_scan_every_tensor(monkeypatch):
    import importlib
    run_engine_module = importlib.import_module(
        "qlean.modifiers_engine._runtime.run_engine"
    )

    def unexpected_match(*args):
        pytest.fail("Exact ignore names must use set membership")

    monkeypatch.setattr(run_engine_module, "match_name", unexpected_match)
    scoped = run_engine_module._scope_quant_config_to_tensors(
        {"ignore": ["model.proj", "model.other"]},
        ["model.proj.weight", "model.proj.bias"],
    )
    assert scoped["ignore"] == ["model.proj"]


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
        "fp8_channelwise_layers": ["draft", "model.keep"],
        "fp8_blockwise_layers": ["draft", "model.keep"],
    }
    import torch
    from safetensors.torch import save_file

    source_config = {
        "architectures": ["DraftModel"],
        "expert_dtype": "fp8",
        "text_config": {
            "hidden_size": 8,
            "quantization_config": {"quant_method": "mxfp8"},
        },
    }
    (draft / "config.json").write_text(json.dumps(source_config))
    save_file(
        {"draft.weight": torch.ones(1, 1)}, str(draft / "model.safetensors"),
    )
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 123},
        "weight_map": {"draft.weight": "model.safetensors"},
    }))
    plain_config = {"model_type": "unquantized"}
    (assets / "config.json").write_text(json.dumps(plain_config))
    (output / "config.json").write_text(json.dumps({
        "quantization_config": final_quant,
        "expert_dtype": "int4",
        "text_config": {"quantization_config": final_quant, "expert_dtype": "int4"},
    }))
    (output / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 999, "custom": "kept"},
        "weight_map": {"model.keep.weight": "model.safetensors"},
    }))
    (output / "draft").mkdir()
    (output / "draft" / "config.json").write_text(json.dumps(source_config))
    (output / "draft" / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "draft.weight": "model.safetensors",
            "draft.weight_scale": "model.safetensors",
        },
    }))
    (output / "assets").mkdir()
    (output / "assets" / "config.json").write_text(json.dumps(plain_config))

    sync_nested_checkpoint_metadata(str(source), str(output))

    nested = json.loads((output / "draft" / "config.json").read_text())
    assert nested["architectures"] == ["DraftModel"]
    assert nested["expert_dtype"] == "int4"
    assert nested["text_config"]["hidden_size"] == 8
    assert nested["text_config"]["expert_dtype"] == "int4"
    scoped_quant = {
        **final_quant,
        "ignore": ["draft"],
        "ignored_layers": ["draft"],
        "fp8_channelwise_layers": ["draft"],
        "fp8_blockwise_layers": ["draft"],
    }
    assert nested["quantization_config"] == scoped_quant
    assert nested["text_config"]["quantization_config"] == scoped_quant
    root = json.loads((output / "config.json").read_text())
    root_quant = {
        **final_quant,
        "ignore": ["model.keep"],
        "ignored_layers": ["model.keep"],
        "fp8_channelwise_layers": ["model.keep"],
        "fp8_blockwise_layers": ["model.keep"],
    }
    assert root["quantization_config"] == root_quant
    assert root["text_config"]["quantization_config"] == root_quant
    assert json.loads((output / "model.safetensors.index.json").read_text()) == {
        "metadata": {"total_size": 999, "custom": "kept"},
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
    import torch
    from safetensors.torch import save_file

    (draft / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "mxfp8"},
    }))
    save_file(
        {"draft.weight": torch.ones(1, 1)}, str(draft / "model.safetensors"),
    )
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


def test_nested_config_writer_none_preserves_source_config(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import sync_nested_checkpoint_metadata

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    (output / "draft").mkdir(parents=True)
    save_file({"draft.weight": torch.ones(1, 1)}, str(draft / "model.safetensors"))
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"draft.weight": "model.safetensors"},
    }))
    nested_config = {
        "quantization_config": {"quant_method": "mxfp8", "ignore": ["keep.this"]},
        "expert_dtype": "fp8",
    }
    root_config = {"quantization_config": {"quant_method": "compressed-tensors"}}
    (output / "config.json").write_text(json.dumps(root_config))
    (output / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    (output / "draft" / "config.json").write_text(json.dumps(nested_config))
    (output / "draft" / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"draft.weight": "model.safetensors"},
    }))

    sync_nested_checkpoint_metadata(
        str(source), str(output), preserve_source_config=True,
    )

    assert json.loads((output / "draft" / "config.json").read_text()) == nested_config
    assert json.loads((output / "config.json").read_text()) == root_config


def test_engine_keeps_root_and_nested_tensor_namespaces_separate(tmp_path):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({"shared.weight": torch.ones(1, 1)}, str(source / "root.safetensors"))
    save_file({"shared.weight": torch.full((1, 1), 2.0)}, str(draft / "nested.safetensors"))
    save_file({"root_only.weight": torch.ones(1, 1)}, str(draft / "root_owned.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "shared.weight": "root.safetensors",
            "root_only.weight": "draft/root_owned.safetensors",
        },
    }))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"shared.weight": "nested.safetensors"},
    }))
    layout = discover_source_layout(str(source))

    run_engine(
        str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
        process_tensor=_copy_tensor, expected_output_keys=_copy_expected_keys,
        transform_cfg={}, num_gpus=1, resume=False, force_rerun=True,
        checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
    )

    root_index = json.loads((output / "model.safetensors.index.json").read_text())
    nested_index = json.loads((output / "draft" / "model.safetensors.index.json").read_text())
    assert root_index["weight_map"] == {
        "shared.weight": "root.safetensors",
        "root_only.weight": "draft/root_owned.safetensors",
    }
    assert nested_index["weight_map"] == {"shared.weight": "nested.safetensors"}
    assert layout.shard_owners["draft/root_owned.safetensors"] == ""
    with safe_open(str(output / "root.safetensors"), framework="pt") as handle:
        assert handle.get_tensor("shared.weight").item() == 1
    with safe_open(str(output / "draft" / "nested.safetensors"), framework="pt") as handle:
        assert handle.get_tensor("shared.weight").item() == 2
