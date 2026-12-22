# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Input format detection with small configs and shards, without conversion."""

import json

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


@pytest.mark.parametrize("config, expected", [
    ({"quantization_config": {"quant_method": "FP8"}}, "FP8"),
    ({"quant_algo": "NVFP4", "quant_method": "fp8"}, "NVFP4"),
    ({"quantization": {"quant_algo": "nvfp4"}}, "NVFP4"),
    ({"quantization": "fp8"}, "FP8"),
    ({"gguf": {"quantization_type": "fp8"}}, "FP8"),
    ({"text_config": {"quantization_config": {"quant_method": "fp8"}}}, "FP8"),
    ({"quant_method": "compressed-tensors"}, "COMPRESSED-TENSORS"),
    ({"quant_method": "gptq"}, "GPTQ"),
    ({"quant_method": "awq"}, "AWQ"),
    ({"quant_method": "bitsandbytes"}, "BITSANDBYTES"),
])
def test_config_format_precedes_index_and_shards(tmp_path, config, expected):
    from qlean.core.utils import detect_input_format

    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text("not-json", encoding="utf-8")
    (tmp_path / "a.safetensors").write_bytes(b"must-not-be-opened")
    assert detect_input_format(str(tmp_path)) == expected


@pytest.mark.parametrize("main_config, expected", [
    ({}, "NVFP4"),
    ({"quant_method": "fp8"}, "FP8"),
])
def test_main_config_precedes_alternative_config(tmp_path, main_config, expected):
    from qlean.core.utils import detect_input_format

    (tmp_path / "config.json").write_text(json.dumps(main_config), encoding="utf-8")
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "NVFP4"}}), encoding="utf-8",
    )
    assert detect_input_format(str(tmp_path)) == expected


@pytest.mark.parametrize("keys, expected", [
    (["x.weight.scale_inv"], "FP8"),
    (["x.weight_scale", "x.weight_scale_2", "x.input_scale"], "NVFP4"),
    (["x.weight.scale_inv", "x.weight_scale", "x.weight_scale_2", "x.input_scale"], "NVFP4"),
    (["x.weight_scale", "x.weight_global_scale", "x.input_scale"], "NVFP4"),
    (["x.weight.scale_inv", "x.weight_scale", "x.weight_global_scale", "x.input_scale"], "NVFP4"),
])
def test_index_format_precedes_shard_scan(tmp_path, keys, expected):
    from qlean.core.utils import detect_input_format

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(keys, "a.safetensors")}), encoding="utf-8",
    )
    (tmp_path / "a.safetensors").write_bytes(b"must-not-be-opened")
    assert detect_input_format(str(tmp_path)) == expected


@pytest.mark.parametrize("keys, expected", [
    (["x.weight.scale_inv"], "FP8"),
    (["x.weight_scale", "x.weight_scale_2", "x.input_scale"], "NVFP4"),
    (["x.weight_scale", "x.weight_scale_2"], "BF16"),
    (["x.weight_scale", "x.weight_global_scale", "x.input_scale"], "NVFP4"),
    (["x.weight_scale", "x.weight_global_scale"], "BF16"),
    (["x.weight_global_scale", "x.input_scale"], "BF16"),
    (["x.weight_global_scale"], "BF16"),
    (["x.weight_scale", "x.input_global_scale", "x.input_scale"], "BF16"),
    (["x.weight.scale_inv", "x.weight_global_scale"], "FP8"),
    (["x.weight"], "BF16"),
])
def test_scan_later_shard_and_bf16_fallback(tmp_path, tensor_factory, keys, expected):
    from safetensors.torch import save_file
    from qlean.core.utils import detect_input_format

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a.weight": "a.safetensors"}}), encoding="utf-8",
    )
    save_file({"a.weight": tensor_factory((1, 1))}, str(tmp_path / "a.safetensors"))
    save_file({key: tensor_factory((1, 1)) for key in keys}, str(tmp_path / "b.safetensors"))
    assert detect_input_format(str(tmp_path)) == expected


@pytest.mark.parametrize("global_key, existing_scale", [
    ("x.weight_scale_2", None),
    ("x.weight_global_scale", None),
    ("x.weight_packed_global_scale", None),
    ("x.weight_scale_2", "x.weight_scale"),
    ("x.weight_scale_2", "x.weight_global_scale"),
])
def test_scale_scan_fills_weight_map_only_when_scales_missing(
    tmp_path, tensor_factory, monkeypatch, global_key, existing_scale,
):
    from safetensors.torch import save_file
    from qlean.modifiers import utils

    save_file({"x.weight_packed": tensor_factory((1, 1))}, str(tmp_path / "a.safetensors"))
    scale_keys = ["x.weight_scale", global_key, "x.input_scale", "x.input_global_scale"]
    tensors = {key: tensor_factory((1, 1)) for key in [*scale_keys, "x.bias"]}
    save_file(tensors, str(tmp_path / "b.safetensors"))

    weight_map = {"x.weight_packed": "a.safetensors"}
    if existing_scale is None:
        expected = {**weight_map, **dict.fromkeys(scale_keys, "b.safetensors")}
    else:
        weight_map[existing_scale] = "b.safetensors"
        expected = dict(weight_map)

        def unexpected_scan(*args, **kwargs):
            pytest.fail("must not rescan an index that already has scales")

        monkeypatch.setattr(utils, "glob", unexpected_scan)

    utils.ensure_scales_in_weight_map(weight_map, str(tmp_path))
    assert weight_map == expected


def test_empty_directory_defaults_to_bf16(tmp_path):
    from qlean.core.utils import detect_input_format

    assert detect_input_format(str(tmp_path)) == "BF16"


def test_detect_input_format_checks_nested_scopes(tmp_path, tensor_factory):
    from safetensors.torch import save_file
    from qlean.core.utils import detect_input_format

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    save_file({"root.weight": tensor_factory((1, 1))},
              str(tmp_path / "model.safetensors"))
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text("{}", encoding="utf-8")
    save_file({
        "draft.weight": tensor_factory((1, 1)),
        "draft.weight_scale_inv": tensor_factory((1, 1)),
    }, str(draft / "nested.safetensors"))
    (tmp_path / ".cache").mkdir()
    save_file(
        {"cached.weight.scale_inv": tensor_factory((1, 1))},
        str(tmp_path / ".cache" / "cached.safetensors"),
    )

    assert detect_input_format(str(tmp_path)) == "FP8"


def test_detect_input_format_rejects_conflicting_shards_within_scope(
    tmp_path, tensor_factory,
):
    from safetensors.torch import save_file
    from qlean.core.utils import detect_input_format

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x.weight": "fp8.safetensors"}}), encoding="utf-8",
    )
    save_file({
        "x.weight": tensor_factory((1, 1)),
        "x.weight_scale_inv": tensor_factory((1, 1)),
    }, str(tmp_path / "fp8.safetensors"))
    save_file({
        "y.weight": tensor_factory((1, 1)),
        "y.weight_scale": tensor_factory((1, 1)),
        "y.weight_scale_2": tensor_factory((1, 1)),
        "y.input_scale": tensor_factory((1, 1)),
    }, str(tmp_path / "nvfp4.safetensors"))

    with pytest.raises(ValueError, match="Conflicting source formats within checkpoint scope") as caught:
        detect_input_format(str(tmp_path))
    assert "fp8.safetensors" in str(caught.value)
    assert "nvfp4.safetensors" in str(caught.value)


def test_detect_input_format_rejects_formats_mixed_across_scopes(tmp_path, tensor_factory):
    from safetensors.torch import save_file
    from qlean.core.utils import detect_input_format

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    save_file({
        "root.weight": tensor_factory((1, 1)),
        "root.weight_scale_inv": tensor_factory((1, 1)),
    }, str(tmp_path / "model.safetensors"))
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text("{}", encoding="utf-8")
    save_file({
        "draft.weight": tensor_factory((1, 1)),
        "draft.weight_scale": tensor_factory((1, 1)),
        "draft.weight_scale_2": tensor_factory((1, 1)),
        "draft.input_scale": tensor_factory((1, 1)),
    }, str(draft / "nested.safetensors"))

    with pytest.raises(ValueError, match="Mixed source formats across checkpoint scopes") as caught:
        detect_input_format(str(tmp_path))
    assert "<root>: FP8" in str(caught.value)
    assert "draft: NVFP4" in str(caught.value)


def test_checkpoint_discovery_recurses_into_dspark(tmp_path, tensor_factory):
    from safetensors.torch import save_file
    from qlean.utils import get_checkpoint_files

    save_file({"root.weight": tensor_factory((1, 1))}, str(tmp_path / "model.safetensors"))
    (tmp_path / "dspark").mkdir()
    save_file(
        {"dspark.weight": tensor_factory((1, 1))},
        str(tmp_path / "dspark" / "model-dspark.safetensors"),
    )
    (tmp_path / ".cache").mkdir()
    save_file({"cached.weight": tensor_factory((1, 1))}, str(tmp_path / ".cache" / "cached.safetensors"))
    (tmp_path / "dspark" / ".hidden").mkdir()
    save_file(
        {"hidden.weight": tensor_factory((1, 1))},
        str(tmp_path / "dspark" / ".hidden" / "hidden.safetensors"),
    )
    (tmp_path / "dspark" / ".hidden.txt").write_text("hidden")

    files = get_checkpoint_files(tmp_path)
    weights = [(name, resolved) for name, resolved in files if name.endswith(".safetensors")]
    assert [name for name, _ in weights] == ["dspark/model-dspark.safetensors", "model.safetensors"]
    assert [resolved for _, resolved in weights] == [
        str(tmp_path / "dspark" / "model-dspark.safetensors"),
        str(tmp_path / "model.safetensors"),
    ]


def test_copy_necessary_files_skips_hidden_entries(tmp_path, tensor_factory):
    from safetensors.torch import save_file
    from qlean.modifiers.utils import copy_necessary_files

    source = tmp_path / "source"
    source.mkdir()
    save_file({"w": tensor_factory((1, 1))}, str(source / "model.safetensors"))
    (source / "config.json").write_text("{}")
    (source / "model.safetensors.index.json").write_text("{}")
    (source / "tokenizer.json").write_text("{}")
    (source / "nested").mkdir()
    (source / "nested" / "tokenizer.json").write_text("{}")
    (source / ".cache").mkdir()
    (source / ".cache" / "ignored.json").write_text("{}")
    (source / ".hidden.txt").write_text("hidden")

    output = tmp_path / "output"
    copy_necessary_files(str(source), str(output))
    copied = sorted(
        path.relative_to(output).as_posix()
        for path in output.rglob("*") if path.is_file()
    )
    assert copied == [
        "config.json", "model.safetensors.index.json",
        "nested/tokenizer.json", "tokenizer.json",
    ]


def test_hub_checkpoint_discovery_filters_recursive_and_hidden(monkeypatch):
    from qlean.utils import weight_file

    repo_files = [
        "config.json", "model.safetensors",
        "dspark/model-dspark.safetensors",
        ".cache/cached.safetensors",
        "dspark/.hidden/hidden.safetensors",
    ]
    monkeypatch.setattr(weight_file, "list_repo_files", lambda stub: repo_files)
    monkeypatch.setattr(
        weight_file, "cached_file", lambda stub, path: f"/cache/{path}")

    recursive = weight_file.get_checkpoint_files("missing/repo-id-qlean-test")
    assert [name for name, _ in recursive] == [
        "config.json", "model.safetensors", "dspark/model-dspark.safetensors",
    ]
    assert [path for _, path in recursive] == [
        "/cache/config.json", "/cache/model.safetensors",
        "/cache/dspark/model-dspark.safetensors",
    ]
    top_only = weight_file.get_checkpoint_files(
        "missing/repo-id-qlean-test", recursive=False)
    assert [name for name, _ in top_only] == ["config.json", "model.safetensors"]


def test_scale_scan_ignores_nested_shard_path(tmp_path, tensor_factory):
    from safetensors.torch import save_file
    from qlean.modifiers.utils import ensure_scales_in_weight_map

    save_file(
        {"root.weight": tensor_factory((1, 1))},
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "dspark").mkdir()
    save_file(
        {"x.weight_scale_inv": tensor_factory((1, 1))},
        str(tmp_path / "dspark" / "model-dspark.safetensors"),
    )
    weight_map = {"root.weight": "model.safetensors"}
    ensure_scales_in_weight_map(weight_map, str(tmp_path))
    assert weight_map == {"root.weight": "model.safetensors"}


def test_legacy_day0_loads_only_top_level_shards(tmp_path, tensor_factory):
    from types import SimpleNamespace
    from safetensors.torch import save_file
    from qlean.models.day0.day0 import day0Model

    save_file({"root.weight": tensor_factory((1, 1))}, str(tmp_path / "model.safetensors"))
    (tmp_path / "draft").mkdir()
    save_file(
        {"root.weight": tensor_factory((1, 1))},
        str(tmp_path / "draft" / "model.safetensors"),
    )
    wrapper = SimpleNamespace(path=str(tmp_path))

    day0Model.load_model(wrapper, None)

    assert wrapper.model_ == [("model.safetensors", str(tmp_path / "model.safetensors"))]
