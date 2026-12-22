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


def _record_scope_stats(ctx, file_name, weight_name, weight):
    label = "nested_shared" if file_name.startswith("draft/") else "root_shared"
    ctx.append("bf16_unquantized", label)
    return [(weight_name, weight)]


def _record_shared_stats(ctx, file_name, weight_name, weight):
    ctx.append("seen_tensors", weight_name)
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
    from qlean.modifiers_engine._runtime.run_engine import finalize_checkpoint_configs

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
    root_config = {
        "expert_dtype": "int4",
        "text_config": {"expert_dtype": "int4"},
    }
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

    def write_quant_config(config_file, stats):
        config_path = Path(config_file)
        config = json.loads(config_path.read_text())
        config["quantization_config"] = final_quant
        config_path.write_text(json.dumps(config))

    finalize_checkpoint_configs(
        str(source), str(output), root_config,
        stats_by_scope={"": {}, "draft": {}},
        weight_maps_by_scope={
            "": {"model.keep.weight": "model.safetensors"},
            "draft": {
                "draft.weight": "model.safetensors",
                "draft.weight_scale": "model.safetensors",
            },
        },
        write_quant_config=write_quant_config,
        update_root_text_quant_config=True,
    )

    nested = json.loads((output / "draft" / "config.json").read_text())
    assert nested["architectures"] == ["DraftModel"]
    assert nested["expert_dtype"] == "fp8"
    assert nested["text_config"]["hidden_size"] == 8
    assert "expert_dtype" not in nested["text_config"]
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


def test_finalizer_uses_per_scope_stats_for_nested_configs(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import finalize_checkpoint_configs

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    (draft / "config.json").write_text("{}")
    save_file({"shared.weight": torch.ones(1, 1)}, str(source / "root.safetensors"))
    save_file({"shared.weight": torch.ones(1, 1)}, str(draft / "nested.safetensors"))
    output = tmp_path / "output"
    (output / "draft").mkdir(parents=True)
    (output / "draft" / "config.json").write_text(json.dumps({
        "architectures": ["DraftModel"],
        "text_config": {
            "hidden_size": 8,
            "quantization_config": {"quant_method": "source"},
        },
    }))
    root_config = {"text_config": {"hidden_size": 16}}
    calls = []

    def write_quant_config(config_file, stats):
        calls.append((Path(config_file).relative_to(output).as_posix(), stats))
        path = Path(config_file)
        config = json.loads(path.read_text())
        config["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "ignore": list(stats.get("bf16_unquantized", [])),
        }
        path.write_text(json.dumps(config))

    finalize_checkpoint_configs(
        str(source), str(output), root_config,
        stats_by_scope={
            "": {"bf16_unquantized": ["shared"]},
            "draft": {"bf16_unquantized": []},
        },
        weight_maps_by_scope={
            "": {"shared.weight": "root.safetensors"},
            "draft": {"shared.weight": "nested.safetensors"},
        },
        write_quant_config=write_quant_config,
        update_root_text_quant_config=True,
    )

    assert calls == [
        ("config.json", {"bf16_unquantized": ["shared"]}),
        ("draft/config.json", {"bf16_unquantized": []}),
    ]
    root = json.loads((output / "config.json").read_text())
    assert root["quantization_config"]["ignore"] == ["shared"]
    assert root["text_config"]["quantization_config"] == root["quantization_config"]
    nested = json.loads((output / "draft" / "config.json").read_text())
    assert nested["quantization_config"]["ignore"] == []
    assert nested["text_config"]["quantization_config"]["ignore"] == []


def test_finalizer_restores_nested_text_quant_from_root_top_config(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import finalize_checkpoint_configs

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    (draft / "config.json").write_text("{}")
    save_file({"shared.weight": torch.ones(1, 1)}, str(source / "root.safetensors"))
    save_file({"draft.weight": torch.ones(1, 1)}, str(draft / "nested.safetensors"))
    output = tmp_path / "output"
    (output / "draft").mkdir(parents=True)
    (output / "draft" / "config.json").write_text(json.dumps({
        "text_config": {
            "hidden_size": 8,
            "quantization_config": {"quant_method": "source"},
        },
    }))
    root_config = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "ignore": ["shared", "model.keep"],
        },
        "text_config": {"hidden_size": 16},
    }

    def write_quant_config(config_file, stats):
        path = Path(config_file)
        if path.parent == output:
            config = json.loads(path.read_text())
            config["quantization_config"] = dict(root_config["quantization_config"])
            path.write_text(json.dumps(config))

    finalize_checkpoint_configs(
        str(source), str(output), root_config,
        stats_by_scope={"": {}, "draft": {}},
        weight_maps_by_scope={
            "": {"shared.weight": "root.safetensors"},
            "draft": {"draft.weight": "nested.safetensors"},
        },
        write_quant_config=write_quant_config,
    )

    nested = json.loads((output / "draft" / "config.json").read_text())
    assert "quantization_config" not in nested
    assert nested["text_config"]["quantization_config"] == {
        "quant_method": "compressed-tensors",
        "ignore": [],
    }


def test_nested_checkpoint_index_requires_output_shards(tmp_path):
    from qlean.modifiers_engine._runtime.run_engine import finalize_checkpoint_configs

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

    root_config = json.loads((output / "config.json").read_text())
    with pytest.raises(ValueError, match="Nested checkpoint 'draft' has no output shards"):
        finalize_checkpoint_configs(
            str(source), str(output), root_config,
            stats_by_scope={"": {}, "draft": {}},
            weight_maps_by_scope={
                "": {"model.weight": "model.safetensors"}, "draft": {},
            },
            write_quant_config=lambda config_file, stats: None,
        )


def test_nested_config_writer_none_preserves_source_config(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import finalize_checkpoint_configs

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

    def unexpected_write(*args, **kwargs):
        pytest.fail("preserve_source_config must not rewrite quantization configs")

    finalize_checkpoint_configs(
        str(source), str(output), root_config,
        stats_by_scope={"": {}, "draft": {}},
        weight_maps_by_scope={
            "": {}, "draft": {"draft.weight": "model.safetensors"},
        },
        write_quant_config=unexpected_write,
        preserve_source_config=True,
    )

    assert json.loads((output / "draft" / "config.json").read_text()) == nested_config
    assert json.loads((output / "config.json").read_text()) == root_config


def test_engine_records_stats_per_checkpoint_scope(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({"shared.weight": torch.ones(1, 1)}, str(source / "root.safetensors"))
    save_file({"shared.weight": torch.full((1, 1), 2.0)}, str(draft / "nested.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"shared.weight": "root.safetensors"},
    }))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"shared.weight": "nested.safetensors"},
    }))
    layout = discover_source_layout(str(source))

    result = run_engine(
        str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
        process_tensor=_record_scope_stats, expected_output_keys=_copy_expected_keys,
        transform_cfg={}, num_gpus=1, resume=False, force_rerun=True,
        checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
    )

    assert isinstance(result, dict)
    assert len(result["bf16_unquantized"]) == 2
    assert set(result["bf16_unquantized"]) == {"root_shared", "nested_shared"}
    assert result.stats_by_scope[""]["bf16_unquantized"] == ["root_shared"]
    assert result.stats_by_scope["draft"]["bf16_unquantized"] == ["nested_shared"]
    assert result.weight_maps_by_scope == {
        "": {"shared.weight": "root.safetensors"},
        "draft": {"shared.weight": "nested.safetensors"},
    }

    resumed = run_engine(
        str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
        process_tensor=_record_scope_stats, expected_output_keys=_copy_expected_keys,
        transform_cfg={}, num_gpus=1, resume=True, force_rerun=False,
        checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
    )
    assert resumed.get("resumed_shards") == 2
    assert resumed.stats_by_scope == result.stats_by_scope
    assert resumed.weight_maps_by_scope == result.weight_maps_by_scope


@pytest.mark.parametrize("scaled_scope", ["draft", ""])
def test_nested_same_name_weights_use_checkpoint_local_stats(
    checkpoint_factory, build_conversion, recipe_factory, tmp_path, scaled_scope,
):
    import shutil
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file
    from qlean.args import OtherArguments

    case = checkpoint_factory(source_format="BF16")
    source = case.path.parent / f"mixed-{scaled_scope or 'root'}-source"
    shutil.copytree(case.path, source)
    draft = source / "draft"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({
        "model_type": "qlean_test", "architectures": ["DraftModel"],
    }))
    fp8_weight = torch.ones((128, 128), dtype=torch.float32).to(torch.float8_e4m3fn)
    fp8_scale = torch.ones((1, 1), dtype=torch.float32)
    bf16_weight = torch.ones((3, 8), dtype=torch.bfloat16)
    if scaled_scope == "draft":
        save_file({
            "model.proj.weight": fp8_weight,
            "model.proj.weight_scale_inv": fp8_scale,
        }, str(draft / "model.safetensors"))
        nested_map = {
            "model.proj.weight": "model.safetensors",
            "model.proj.weight_scale_inv": "model.safetensors",
        }
    else:
        save_file({"model.proj.weight": bf16_weight},
                  str(draft / "model.safetensors"))
        nested_map = {"model.proj.weight": "model.safetensors"}
        first_shard = source / case.shard_names[0]
        root_tensors = {
            "model.proj.bias": case.tensors["model.proj.bias"],
            "model.norm.weight": case.tensors["model.norm.weight"],
            "model.proj.weight": fp8_weight,
            "model.proj.weight_scale_inv": fp8_scale,
        }
        save_file(root_tensors, str(first_shard))
        index_path = source / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index["weight_map"]["model.proj.weight_scale_inv"] = case.shard_names[0]
        index_path.write_text(json.dumps(index))
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": nested_map,
    }))
    nested = SimpleNamespace(**vars(case))
    nested.path = source
    nested.output = case.path.parent / f"mixed-{scaled_scope or 'root'}-output"
    recipe = recipe_factory(
        regions=[
            {
                "name": "scaled", "match": "model.proj.weight",
                "src": "fp8_block", "dst": "passthrough",
                "when": "has_source_scale",
            },
            {"name": "kept", "match": ["lm_head.weight", "model.norm.weight"]},
            {"name": "fallback", "match": "*"},
        ],
        num_gpus=1, resume=False, sglang_wa=False, verify="off",
    )
    conversion = build_conversion(nested, custom_recipe=recipe)
    conversion.compressor.post_train(OtherArguments())

    root = json.loads((nested.output / "config.json").read_text())
    nested_config = json.loads(
        (nested.output / "draft" / "config.json").read_text()
    )
    root_ignore = root["quantization_config"].get("ignore", [])
    nested_ignore = nested_config["quantization_config"].get("ignore", [])
    assert ("model.proj" in root_ignore) == (scaled_scope == "draft")
    assert ("model.proj" in nested_ignore) == (scaled_scope == "")


@pytest.mark.parametrize("override, expected_shapes", [
    (None, {"": (2, 8), "draft": (2, 16)}),
    (4, {"": (1, 4), "draft": (1, 4)}),
], ids=["per-scope-config", "explicit-override"])
def test_nested_experts_transpose_uses_per_scope_hidden_size(
    tmp_path, build_conversion, recipe_factory, override, expected_shapes,
):
    import torch
    from types import SimpleNamespace
    from safetensors import safe_open
    from safetensors.torch import save_file
    from qlean.args import OtherArguments

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    root_config = {
        "model_type": "qlean_test", "architectures": ["QleanTestModel"],
        "text_config": {"hidden_size": 8},
    }
    draft_config = {
        "model_type": "qlean_test", "architectures": ["QleanTestModel"],
        "hidden_size": 16,
    }
    if override is None:
        root_shape, draft_shape = (1, 8, 4), (1, 16, 4)
    else:
        root_shape, draft_shape = (1, 4, 2), (1, 4, 2)
    root_expert = torch.arange(
        torch.tensor(root_shape).prod().item(), dtype=torch.float32,
    ).reshape(root_shape).to(torch.bfloat16)
    draft_expert = torch.arange(
        torch.tensor(draft_shape).prod().item(), dtype=torch.float32,
    ).reshape(draft_shape).to(torch.bfloat16)
    (source / "config.json").write_text(json.dumps(root_config))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.mlp.experts.gate_up_proj": "model.safetensors"},
    }))
    save_file({"model.mlp.experts.gate_up_proj": root_expert},
              str(source / "model.safetensors"))
    (draft / "config.json").write_text(json.dumps(draft_config))
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.mlp.experts.gate_up_proj": "model.safetensors"},
    }))
    save_file({"model.mlp.experts.gate_up_proj": draft_expert},
              str(draft / "model.safetensors"))

    params = {
        "regions": [
            {
                "name": "experts", "match": "model.mlp.experts.gate_up_proj",
                "dst": "W8A8", "expert_mode": "unpack",
                "split_gate_up": True, "transpose": "auto",
            },
            {"name": "fallback", "match": "*"},
        ],
        "num_gpus": 1, "resume": False, "sglang_wa": False, "verify": "off",
    }
    if override is not None:
        params["hidden_size"] = override
    recipe = recipe_factory(**params)
    case = SimpleNamespace(
        path=source, output=output, shard_names=["model.safetensors"],
        source_format="BF16",
    )
    conversion = build_conversion(case, custom_recipe=recipe)
    conversion.compressor.post_train(OtherArguments())

    for scope, expected in expected_shapes.items():
        shard = output / (f"{scope}/model.safetensors" if scope else "model.safetensors")
        with safe_open(str(shard), framework="pt") as handle:
            for role in ("gate_proj", "up_proj"):
                key = f"model.mlp.experts.0.{role}.weight"
                assert handle.get_tensor(key).shape == expected


def test_engine_writes_root_index_for_all_nested_layout(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({"draft.weight": torch.ones(1, 1)}, str(draft / "nested.safetensors"))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"draft.weight": "nested.safetensors"},
    }))
    layout = discover_source_layout(str(source))
    assert layout.checkpoint_maps == {
        "": {}, "draft": {"draft.weight": "nested.safetensors"},
    }

    result = run_engine(
        str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
        process_tensor=_copy_tensor, expected_output_keys=_copy_expected_keys,
        transform_cfg={}, num_gpus=1, resume=False, force_rerun=True,
        checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
    )

    root_index = json.loads((output / "model.safetensors.index.json").read_text())
    assert root_index["weight_map"] == {}
    assert result.weight_maps_by_scope == {
        "": {}, "draft": {"draft.weight": "nested.safetensors"},
    }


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


def test_scope_quant_config_keeps_all_dotted_ancestors():
    from qlean.modifiers_engine._runtime.run_engine import _scope_quant_config_to_tensors

    quant = {
        "fp8_channelwise_layers": [
            "model.experts.0.gate_proj", "model.experts", "model.experts.0",
            "model", "model.other",
        ],
        "ignore": ["model.experts.0.gate_proj", "model.other"],
    }

    scoped = _scope_quant_config_to_tensors(
        quant, ["model.experts.0.gate_proj.weight"],
    )

    assert scoped["fp8_channelwise_layers"] == [
        "model.experts.0.gate_proj", "model.experts", "model.experts.0", "model",
    ]
    assert scoped["ignore"] == ["model.experts.0.gate_proj"]
    assert quant["ignore"] == ["model.experts.0.gate_proj", "model.other"]

    generator_scoped = _scope_quant_config_to_tensors(
        quant, (name for name in ["model.experts.0.gate_proj.weight"]),
    )
    assert generator_scoped == scoped


def test_finalizer_preserves_each_scope_expert_dtype_markers(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import finalize_checkpoint_configs

    for root_markers, nested_markers, expected_paths in [
        (False, True, [("expert_dtype",), ("text_config", "expert_dtype")]),
        (True, False, []),
    ]:
        case = tmp_path / f"root{int(root_markers)}-nested{int(nested_markers)}"
        source = case / "source"
        draft = source / "draft"
        draft.mkdir(parents=True)
        output = case / "output"
        (output / "draft").mkdir(parents=True)
        save_file({"draft.weight": torch.ones(1, 1)}, str(draft / "model.safetensors"))
        (draft / "config.json").write_text("{}")
        (draft / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"draft.weight": "model.safetensors"},
        }))
        root_config = {"model_type": "mixtral"}
        if root_markers:
            root_config.update({
                "expert_dtype": "int4",
                "text_config": {"expert_dtype": "int4"},
            })
        nested_config = {
            "model_type": "minimax_m3_vl",
            "quantization_config": {"quant_method": "source"},
            "text_config": {
                "hidden_size": 8,
                "quantization_config": {"quant_method": "source"},
            },
        }
        if nested_markers:
            nested_config["expert_dtype"] = "fp8"
            nested_config["text_config"]["expert_dtype"] = "bf16"
        (output / "draft" / "config.json").write_text(json.dumps(nested_config))
        scope_calls = []

        def write_quant_config(config_file, stats):
            path = Path(config_file)
            config = json.loads(path.read_text())
            config["quantization_config"] = {
                "quant_method": "compressed-tensors", "ignore": ["draft"],
            }
            path.write_text(json.dumps(config))

        finalize_checkpoint_configs(
            str(source), str(output), root_config,
            stats_by_scope={"": {}, "draft": {}},
            weight_maps_by_scope={
                "": {}, "draft": {"draft.weight": "model.safetensors"},
            },
            write_quant_config=write_quant_config,
            finalize_scope_config=lambda config_file, paths: scope_calls.append(
                (config_file, list(paths))),
        )

        assert scope_calls == [(str(output / "draft" / "config.json"), expected_paths)]
        nested = json.loads((output / "draft" / "config.json").read_text())
        if nested_markers:
            assert nested["expert_dtype"] == "fp8"
            assert nested["text_config"]["expert_dtype"] == "bf16"
        else:
            assert "expert_dtype" not in nested
            assert "expert_dtype" not in nested["text_config"]
        root = json.loads((output / "config.json").read_text())
        if root_markers:
            assert root["expert_dtype"] == "int4"
            assert root["text_config"]["expert_dtype"] == "int4"
        else:
            assert "expert_dtype" not in root
            assert "expert_dtype" not in root.get("text_config", {})


def test_nested_quant_config_uses_nested_expert_aliases(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import finalize_checkpoint_configs

    prefix = "language_model.model.layers.58.block_sparse_moe.experts.0"
    tensor = f"{prefix}.w1.weight"
    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    (output / "draft").mkdir(parents=True)
    (source / "config.json").write_text(json.dumps({"model_type": "mixtral"}))
    save_file({tensor: torch.ones((2, 2))}, str(draft / "model.safetensors"))
    (draft / "config.json").write_text(json.dumps({"model_type": "minimax_m3_vl"}))
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {tensor: "model.safetensors"},
    }))
    (output / "draft" / "config.json").write_text(json.dumps({
        "model_type": "minimax_m3_vl",
        "text_config": {
            "hidden_size": 8,
            "quantization_config": {"quant_method": "source"},
        },
    }))

    def write_quant_config(config_file, stats):
        path = Path(config_file)
        config = json.loads(path.read_text())
        config["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "ignore": [f"{prefix}.gate_proj", "model.keep"],
        }
        path.write_text(json.dumps(config))

    finalize_checkpoint_configs(
        str(source), str(output), {"model_type": "mixtral"},
        stats_by_scope={"": {}, "draft": {}},
        weight_maps_by_scope={"": {}, "draft": {tensor: "model.safetensors"}},
        write_quant_config=write_quant_config,
        update_root_text_quant_config=True,
    )

    nested = json.loads((output / "draft" / "config.json").read_text())
    assert nested["model_type"] == "minimax_m3_vl"
    assert nested["quantization_config"]["ignore"] == [f"{prefix}.gate_proj"]
    assert nested["text_config"]["quantization_config"]["ignore"] == [
        f"{prefix}.gate_proj",
    ]
    root = json.loads((output / "config.json").read_text())
    assert root["quantization_config"]["ignore"] == []


def test_shared_physical_shard_updates_all_members_once(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({"root.weight": torch.ones(1, 1)}, str(source / "root.safetensors"))
    save_file({"shared.weight": torch.ones(1, 1)}, str(draft / "shared.safetensors"))
    save_file({"extra.weight": torch.ones(1, 1)}, str(draft / "extra.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "shared.weight": "draft/shared.safetensors",
            "root.weight": "root.safetensors",
        },
    }))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "shared.weight": "shared.safetensors",
            "extra.weight": "extra.safetensors",
        },
    }))
    layout = discover_source_layout(str(source))

    assert layout.shard_owners["draft/shared.safetensors"] == ""
    assert layout.shard_members["draft/shared.safetensors"] == ["", "draft"]
    result = run_engine(
        str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
        process_tensor=_record_shared_stats, expected_output_keys=_copy_expected_keys,
        transform_cfg={}, num_gpus=1, resume=False, force_rerun=True,
        checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
        shard_members=layout.shard_members,
    )

    assert sorted(result["seen_tensors"]) == [
        "extra.weight", "root.weight", "shared.weight",
    ]
    assert result.weight_maps_by_scope == {
        "": {
            "shared.weight": "draft/shared.safetensors",
            "root.weight": "root.safetensors",
        },
        "draft": {
            "shared.weight": "shared.safetensors",
            "extra.weight": "extra.safetensors",
        },
    }
    assert sorted(result.stats_by_scope[""]["seen_tensors"]) == [
        "root.weight", "shared.weight",
    ]
    assert sorted(result.stats_by_scope["draft"]["seen_tensors"]) == [
        "extra.weight", "shared.weight",
    ]
    assert json.loads((output / "model.safetensors.index.json").read_text())[
        "weight_map"
    ] == result.weight_maps_by_scope[""]
    assert json.loads((output / "draft" / "model.safetensors.index.json").read_text())[
        "weight_map"
    ] == result.weight_maps_by_scope["draft"]

    resumed = run_engine(
        str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
        process_tensor=_record_shared_stats, expected_output_keys=_copy_expected_keys,
        transform_cfg={}, num_gpus=1, resume=True, force_rerun=False,
        checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
        shard_members=layout.shard_members,
    )
    assert resumed.get("resumed_shards") == 3
    assert sorted(resumed["seen_tensors"]) == sorted(result["seen_tensors"])
    assert resumed.stats_by_scope == result.stats_by_scope
    assert resumed.weight_maps_by_scope == result.weight_maps_by_scope


def test_discover_source_layout_fills_member_scale_keys_without_unrelated_tensors(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.source_inspect import (
        discover_source_layout,
        inspect_source_regions,
    )

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    save_file({
        "x.weight": torch.ones((2, 4)).to(torch.float8_e4m3fn),
        "x.weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
        "y.weight_packed": torch.zeros((2, 4), dtype=torch.uint8),
        "y.weight_scale": torch.ones((2, 2), dtype=torch.float32),
        "y.weight_scale_2": torch.ones((1,), dtype=torch.float32),
        "unrelated.weight": torch.ones((2, 2), dtype=torch.bfloat16),
    }, str(draft / "shared.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "x.weight": "draft/shared.safetensors",
            "x.weight_scale_inv": "draft/shared.safetensors",
            "y.weight_packed": "draft/shared.safetensors",
            "y.weight_scale": "draft/shared.safetensors",
            "y.weight_scale_2": "draft/shared.safetensors",
            "unrelated.weight": "draft/shared.safetensors",
        },
    }))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "x.weight": "shared.safetensors",
            "y.weight_packed": "shared.safetensors",
        },
    }))

    layout = discover_source_layout(str(source))

    assert layout.shard_members["draft/shared.safetensors"] == ["", "draft"]
    assert layout.checkpoint_maps["draft"] == {
        "x.weight": "shared.safetensors",
        "x.weight_scale_inv": "shared.safetensors",
        "y.weight_packed": "shared.safetensors",
        "y.weight_scale": "shared.safetensors",
        "y.weight_scale_2": "shared.safetensors",
    }
    assert "unrelated.weight" not in layout.checkpoint_maps["draft"]

    stats = inspect_source_regions(
        str(source), {}, [
            {"name": "fp8", "match": "x.weight", "src": "fp8_block", "dst": "bf16"},
            {"name": "nvfp4", "match": "y.weight_packed", "src": "nvfp4", "dst": "bf16"},
            {"name": "fallback", "match": "*"},
        ],
        checkpoint_maps=layout.checkpoint_maps, headers=layout.headers,
    )
    assert stats["fp8"]["scale_ok"] == stats["fp8"]["quant"] == 2
    assert stats["nvfp4"]["scale_ok"] == stats["nvfp4"]["quant"] == 2


def test_engine_rejects_shared_shard_with_incompatible_member_scales(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    weight = torch.ones((2, 4)).to(torch.float8_e4m3fn)
    save_file({"x.weight": weight}, str(draft / "shared.safetensors"))
    save_file({"x.weight_scale_inv": torch.ones((1, 1))},
              str(source / "root_scale.safetensors"))
    save_file({"x.weight_scale_inv": torch.full((1, 1), 2.0)},
              str(draft / "draft_scale.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "x.weight": "draft/shared.safetensors",
            "x.weight_scale_inv": "root_scale.safetensors",
        },
    }))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "x.weight": "shared.safetensors",
            "x.weight_scale_inv": "draft_scale.safetensors",
        },
    }))
    layout = discover_source_layout(str(source))

    with pytest.raises(ValueError, match="resolves to different scale tensors") as caught:
        run_engine(
            str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
            process_tensor=_copy_tensor, expected_output_keys=_copy_expected_keys,
            transform_cfg={}, num_gpus=1, resume=False, force_rerun=True,
            checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
            shard_members=layout.shard_members,
        )
    assert "draft/shared.safetensors" in str(caught.value)
    assert "root_scale.safetensors" in str(caught.value)
    assert "draft/draft_scale.safetensors" in str(caught.value)
    assert not output.exists()


def test_shared_shard_attributes_stats_to_member_source_keys_and_resumes(tmp_path):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({"root.weight": torch.ones(1, 1)},
              str(source / "root.safetensors"))
    save_file({
        "shared.weight": torch.ones(1, 1),
        "root_only.weight": torch.full((1, 1), 2.0),
    }, str(draft / "shared.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "shared.weight": "draft/shared.safetensors",
            "root_only.weight": "draft/shared.safetensors",
            "root.weight": "root.safetensors",
        },
    }))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "shared.weight": "shared.safetensors",
        },
    }))
    layout = discover_source_layout(str(source))
    assert layout.shard_members["draft/shared.safetensors"] == ["", "draft"]

    def run(resume):
        return run_engine(
            str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
            process_tensor=_record_shared_stats, expected_output_keys=_copy_expected_keys,
            transform_cfg={}, num_gpus=1, resume=resume, force_rerun=not resume,
            checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
            shard_members=layout.shard_members,
        )

    result = run(resume=False)

    assert sorted(result["seen_tensors"]) == [
        "root.weight", "root_only.weight", "shared.weight",
    ]
    assert result["processed_tensors"] == 3
    assert sorted(result.stats_by_scope[""]["seen_tensors"]) == [
        "root.weight", "root_only.weight", "shared.weight",
    ]
    assert result.stats_by_scope[""]["processed_tensors"] == 3
    assert result.stats_by_scope["draft"]["seen_tensors"] == ["shared.weight"]
    assert result.stats_by_scope["draft"]["processed_tensors"] == 1
    assert result.weight_maps_by_scope["draft"] == {
        "shared.weight": "shared.safetensors",
    }

    with safe_open(str(output / "draft" / "shared.safetensors"), framework="pt") as handle:
        metadata = handle.metadata() or {}
    shard_stats = json.loads(metadata["qlean_shard_stats"])
    scope_stats = json.loads(metadata["qlean_shard_stats_by_scope"])
    assert sorted(shard_stats["seen_tensors"]) == ["root_only.weight", "shared.weight"]
    assert sorted(scope_stats[""]["seen_tensors"]) == [
        "root_only.weight", "shared.weight",
    ]
    assert scope_stats["draft"]["seen_tensors"] == ["shared.weight"]

    resumed = run(resume=True)
    assert resumed.get("resumed_shards") == 2
    assert sorted(resumed["seen_tensors"]) == sorted(result["seen_tensors"])
    assert resumed.stats_by_scope == result.stats_by_scope
    assert resumed.weight_maps_by_scope == result.weight_maps_by_scope


def test_indexed_subset_shared_shard_discovers_declared_keys_and_runs(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({
        "x.weight": torch.ones((2, 4)).to(torch.float8_e4m3fn),
        "x.weight_scale_inv": torch.ones((1, 1)),
        "y.weight": torch.full((2, 4), 2.0).to(torch.float8_e4m3fn),
        "y.weight_scale_inv": torch.full((1, 1), 2.0),
        "undeclared.weight": torch.ones((1, 1)),
    }, str(draft / "shared.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"x.weight": "draft/shared.safetensors"},
    }))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"y.weight": "shared.safetensors"},
    }))

    layout = discover_source_layout(str(source))

    assert layout.shard_owners["draft/shared.safetensors"] == ""
    assert layout.shard_members["draft/shared.safetensors"] == ["", "draft"]
    assert layout.checkpoint_maps[""] == {
        "x.weight": "draft/shared.safetensors",
        "x.weight_scale_inv": "draft/shared.safetensors",
    }
    assert layout.checkpoint_maps["draft"] == {
        "y.weight": "shared.safetensors",
        "y.weight_scale_inv": "shared.safetensors",
    }

    def run(resume):
        return run_engine(
            str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
            process_tensor=_record_shared_stats, expected_output_keys=_copy_expected_keys,
            transform_cfg={}, num_gpus=1, resume=resume, force_rerun=not resume,
            checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
            shard_members=layout.shard_members,
        )

    result = run(resume=False)

    assert sorted(result["seen_tensors"]) == ["x.weight", "y.weight"]
    assert result["processed_tensors"] == 2
    assert result.stats_by_scope[""]["seen_tensors"] == ["x.weight"]
    assert result.stats_by_scope[""]["processed_tensors"] == 1
    assert result.stats_by_scope["draft"]["seen_tensors"] == ["y.weight"]
    assert result.stats_by_scope["draft"]["processed_tensors"] == 1
    assert result.weight_maps_by_scope == {
        "": {"x.weight": "draft/shared.safetensors"},
        "draft": {"y.weight": "shared.safetensors"},
    }
    assert json.loads((output / "model.safetensors.index.json").read_text())[
        "weight_map"
    ] == result.weight_maps_by_scope[""]
    assert json.loads((output / "draft" / "model.safetensors.index.json").read_text())[
        "weight_map"
    ] == result.weight_maps_by_scope["draft"]

    resumed = run(resume=True)
    assert resumed.get("resumed_shards") == 1
    assert sorted(resumed["seen_tensors"]) == sorted(result["seen_tensors"])
    assert resumed.stats_by_scope == result.stats_by_scope
    assert resumed.weight_maps_by_scope == result.weight_maps_by_scope


def test_engine_rejects_shared_shard_output_key_collision_before_output(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.plan import make_hooks
    from qlean.modifiers_engine._runtime.region_router import (
        normalize_regions,
        spec_plan_fn,
    )
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({
        "x.weight": torch.ones((2, 4)).to(torch.float8_e4m3fn),
        "x.weight_scale_inv": torch.ones((1, 1)),
        "x.weight_packed": torch.zeros((2, 2), dtype=torch.uint8),
        "x.weight_scale": torch.ones((2, 1)),
        "x.weight_scale_2": torch.ones((1,)),
    }, str(draft / "shared.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"x.weight": "draft/shared.safetensors"},
    }))
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"x.weight_packed": "shared.safetensors"},
    }))
    layout = discover_source_layout(str(source))
    regions = normalize_regions([
        {"name": "fp8", "match": "x.weight", "src": "fp8_block", "dst": "bf16"},
        {
            "name": "nvfp4", "match": "x.weight_packed",
            "src": "nvfp4", "dst": "bf16",
        },
        {"name": "fallback", "match": "*"},
    ])
    process_tensor, expected_output_keys = make_hooks(spec_plan_fn)

    with pytest.raises(ValueError, match="colliding output key") as caught:
        run_engine(
            str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
            process_tensor=process_tensor, expected_output_keys=expected_output_keys,
            transform_cfg={"_regions": regions}, num_gpus=1,
            resume=False, force_rerun=True,
            checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
            shard_members=layout.shard_members,
        )

    message = str(caught.value)
    assert "x.weight" in message and "x.weight_packed" in message
    assert "draft/shared.safetensors" in message
    assert not output.exists()


def test_engine_rejects_shared_shard_with_incompatible_member_layouts(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.region_router import normalize_regions
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    key = "model.mlp.experts.gate_up_proj"
    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({
        key: torch.ones((1, 8, 4), dtype=torch.bfloat16),
    }, str(draft / "shared.safetensors"))
    (source / "config.json").write_text(json.dumps({"hidden_size": 8}))
    (draft / "config.json").write_text(json.dumps({"hidden_size": 16}))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {key: "draft/shared.safetensors"},
    }))
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {key: "shared.safetensors"},
    }))
    layout = discover_source_layout(str(source))
    regions = normalize_regions([
        {
            "name": "experts", "match": key, "dst": "W8A8",
            "expert_mode": "unpack", "split_gate_up": True, "transpose": "auto",
        },
        {"name": "fallback", "match": "*"},
    ])

    with pytest.raises(ValueError, match="plans different output layouts") as caught:
        run_engine(
            str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
            process_tensor=_copy_tensor, expected_output_keys=_copy_expected_keys,
            transform_cfg={"_regions": regions, "hidden_size": 8},
            num_gpus=1, resume=False, force_rerun=True,
            checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
            shard_members=layout.shard_members,
        )

    assert key in str(caught.value)
    assert "draft/shared.safetensors" in str(caught.value)
    assert not output.exists()


def test_nested_config_hidden_change_invalidates_engine_fingerprint(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.fingerprint import load_fingerprint
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    draft = source / "draft"
    draft.mkdir(parents=True)
    output = tmp_path / "output"
    save_file({"root.weight": torch.ones((1, 1))}, str(source / "root.safetensors"))
    save_file({"shared.weight": torch.ones((1, 1))}, str(draft / "shared.safetensors"))
    (source / "config.json").write_text(json.dumps({"hidden_size": 8}))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "shared.weight": "draft/shared.safetensors",
            "root.weight": "root.safetensors",
        },
    }))
    (draft / "config.json").write_text(json.dumps({"hidden_size": 16}))
    (draft / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"shared.weight": "shared.safetensors"},
    }))
    layout = discover_source_layout(str(source))

    def run():
        return run_engine(
            str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
            process_tensor=_copy_tensor, expected_output_keys=_copy_expected_keys,
            transform_cfg={"hidden_size": 8}, num_gpus=1, resume=False, force_rerun=True,
            checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
            shard_members=layout.shard_members,
        )

    run()
    first = load_fingerprint(str(output))
    (draft / "config.json").write_text(json.dumps({"hidden_size": 32}))
    run()
    second = load_fingerprint(str(output))

    assert first["hash"] != second["hash"]


def test_run_engine_restores_torch_default_dtype(tmp_path):
    import torch
    from safetensors.torch import save_file
    from qlean.modifiers_engine._runtime.run_engine import run_engine
    from qlean.modifiers_engine._runtime.source_inspect import discover_source_layout

    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "output"
    save_file({"x.weight": torch.ones((2, 2), dtype=torch.bfloat16)},
              str(source / "model.safetensors"))
    layout = discover_source_layout(str(source))

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        run_engine(
            str(source), str(output), layout.source_files, layout.checkpoint_maps[""],
            process_tensor=_copy_tensor, expected_output_keys=_copy_expected_keys,
            transform_cfg={}, num_gpus=1, resume=False, force_rerun=True,
            checkpoint_maps=layout.checkpoint_maps, shard_owners=layout.shard_owners,
            shard_members=layout.shard_members,
        )
        assert torch.get_default_dtype() == torch.float32
    finally:
        torch.set_default_dtype(previous)
