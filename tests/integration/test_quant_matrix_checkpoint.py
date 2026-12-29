# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Every supported dequant source against every supported quant target, end to end."""

import json
import math

import pytest

pytestmark = pytest.mark.integration

SRC_KINDS = ("bf16", "fp8_block", "nvfp4", "int4", "mxfp4", "mxfp8")
DST_KINDS = ("bf16", "W8A8", "FP8_DYNAMIC", "FP8_BLOCK", "MXFP4", "MXFP8",
             "NVFP4", "acext_int4", "passthrough")

# Block/MX source dequantizers and the MXFP4 encoder are Triton kernels.
# MXFP8/NVFP4 destination encoding is pure torch and stays CPU-testable.
_DEVICE_SRCS = frozenset({"fp8_block", "mxfp4", "mxfp8"})
_DEVICE_DSTS = frozenset({"MXFP4"})
# Passthrough copies weight bytes plus every companion tensor the source format stores.
_PASSTHROUGH_SRCS = frozenset({"bf16", "fp8_block", "int4", "mxfp4", "mxfp8", "nvfp4"})

_COMPRESSED = {
    "W8A8": ("int-quantized", 8, "int", "channel"),
    "FP8_DYNAMIC": ("float-quantized", 8, "float", "channel"),
    "FP8_BLOCK": ("float-quantized", 8, "float", "block"),
    "MXFP4": ("mxfp4-pack-quantized", 4, "float", "group"),
    "MXFP8": ("mxfp8-quantized", 8, "float", "group"),
    "NVFP4": ("nvfp4-pack-quantized", 4, "float", "tensor_group"),
}


def _matrix():
    cases = []
    for src in SRC_KINDS:
        for dst in DST_KINDS:
            if dst == "passthrough" and src not in _PASSTHROUGH_SRCS:
                continue
            if src == dst == "bf16":
                # The engine rejects bf16->bf16 as a no-op; passthrough already covers it.
                continue
            mark = (pytest.mark.gpu if src in _DEVICE_SRCS or dst in _DEVICE_DSTS
                    else pytest.mark.cpu)
            cases.append(pytest.param(src, dst, marks=mark, id=f"{src}--{dst}"))
    return cases


def _layout(dst, rows, cols):
    """Weight and scale layout a target scheme writes for a logical [rows, cols] tensor."""
    import torch

    if dst == "bf16":
        return torch.bfloat16, (rows, cols), None, None
    if dst == "W8A8":
        return torch.int8, (rows, cols), torch.float32, (rows, 1)
    if dst == "FP8_DYNAMIC":
        return torch.float8_e4m3fn, (rows, cols), torch.float32, (rows, 1)
    if dst == "FP8_BLOCK":
        return (torch.float8_e4m3fn, (rows, cols), torch.float32,
                (math.ceil(rows / 128), math.ceil(cols / 128)))
    if dst == "MXFP4":
        return (torch.uint8, (rows, math.ceil(cols / 2)),
                torch.uint8, (rows, math.ceil(cols / 32)))
    if dst == "MXFP8":
        return (torch.float8_e4m3fn, (rows, cols),
                torch.uint8, (rows, math.ceil(cols / 32)))
    if dst == "acext_int4":
        return torch.int8, (rows, cols // 2), torch.float32, (rows, 1)
    raise ValueError(dst)


def _writer(dst):
    """Export configuration that can describe the requested target."""
    if dst in _COMPRESSED:
        return {"config_writer": "compressed_tensors", "primary_scheme": dst, "verify": "bound"}
    if dst == "acext_int4":
        # No compressed-tensors preset claims 4-bit channelwise; the caller owns the config.
        return {"config_writer": "none", "primary_scheme": None, "verify": "bound"}
    if dst == "passthrough":
        # Config is the untouched source; verification still applies byte equality.
        return {"config_writer": "none", "primary_scheme": None, "verify": "bound"}
    if dst == "bf16":
        # Cast ops are checked for exact bytes, so enable verification too.
        return {"config_writer": "none", "primary_scheme": None, "verify": "bound"}
    return {"config_writer": "none", "primary_scheme": None, "verify": "off"}


def _read_outputs(case):
    from safetensors import safe_open

    tensors, shards = {}, {}
    for path in sorted(case.output.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                assert name not in tensors, f"Duplicate output key: {name}"
                tensors[name] = handle.get_tensor(name)
                shards[name] = path.name
    assert json.loads((case.output / "model.safetensors.index.json").read_text())["weight_map"] == shards
    return tensors


def _bytes(tensor):
    import torch

    return tensor.reshape(-1).view(torch.uint8)


def _assert_compressed(config, dst):
    expected_format, num_bits, quant_type, strategy = _COMPRESSED[dst]
    qconfig = config["quantization_config"]
    assert qconfig["quant_method"] == "compressed-tensors"
    assert qconfig["format"] == expected_format
    weights = qconfig["config_groups"][dst]["weights"]
    assert (weights["num_bits"], weights["type"], weights["strategy"]) == (num_bits, quant_type, strategy)
    assert config["text_config"]["quantization_config"] == qconfig


def _assert_bound_check(case, scheme, status):
    report = json.loads((case.output / "qlean_verify" / "verify_run_info.json").read_text())
    assert report["violation_shards"] == 0
    assert report["error_rows"] == 0
    assert report["cross_check"]["rows_match"] is True
    expected = {f"{scheme}|{status}": 1}
    if scheme == "passthrough_bf16":
        expected[f"{scheme}|{status}"] = 3  # weight + 2 fallback copies
    else:
        expected["passthrough_bf16|ok"] = 2  # fallback copies are byte-verified too
    assert report["by_scheme_status"] == expected


@pytest.mark.parametrize("src,dst", _matrix())
def test_supported_dequant_quant_matrix(checkpoint_factory, build_conversion, recipe_factory, src, dst):
    """Convert one checkpoint per src x dst pair and check keys, layout, config, and bounds."""
    import torch
    from qlean.args import OtherArguments

    case = checkpoint_factory(src=src, src_shape=(128, 128), text_quant=True)
    source = case.source
    assert source is not None and case.weight_map[source.name] != case.weight_map["lm_head.weight"]
    rows, cols = source.reference.shape
    recipe = recipe_factory(
        regions=[{"name": "weights", "match": source.name, "src": src, "dst": dst},
                 {"name": "fallback", "match": "*"}],
        num_gpus=1, resume=False, sglang_wa=False, scale_naming="underscore",
        dequant_dtype="fp32", dequant_block_size=128, int4_group_size=32, nvfp4_group_size=16,
        **_writer(dst))
    conversion = build_conversion(case, custom_recipe=recipe)
    conversion.compressor.post_train(OtherArguments())
    tensors = _read_outputs(case)
    config = json.loads((case.output / "config.json").read_text())
    copies = {"x.bias", "lm_head.weight"}

    if dst == "passthrough":
        assert config == case.config
        if src == "bf16":
            assert set(tensors) == copies | {"x.weight"}
            assert torch.equal(_bytes(tensors["x.weight"]), _bytes(source.raw))
            _assert_bound_check(case, "passthrough_bf16", "ok")
        elif src in ("nvfp4", "int4"):
            # Multi-tensor metadata is copied verbatim, names included.
            assert set(tensors) == copies | {source.name, *source.scales}
            assert torch.equal(_bytes(tensors[source.name]), _bytes(source.raw))
            for key, stored in source.scales.items():
                assert tensors[key].dtype == stored.dtype
                assert torch.equal(_bytes(tensors[key]), _bytes(stored))
            _assert_bound_check(case, f"passthrough_{src}", "ok")
        else:
            # Single-scale sources are verbatim too: weight and scale keep source keys.
            assert set(tensors) == copies | {source.name, *source.scales}
            weight = source.raw
            assert torch.equal(_bytes(tensors[source.name]), _bytes(weight))
            for key, scale in source.scales.items():
                stored = scale
                assert tensors[key].dtype == stored.dtype
                assert torch.equal(_bytes(tensors[key]), _bytes(stored))
            _assert_bound_check(case, f"passthrough_{src}", "ok")
        return

    if dst == "bf16":
        assert set(tensors) == copies | {"x.weight"}
        for section in (config, config["text_config"]):
            assert "quantization_config" not in section
        assert torch.equal(_bytes(tensors["x.weight"]),
                           _bytes(source.reference.to(torch.bfloat16)))
        return

    if dst == "NVFP4":
        assert set(tensors) == copies | {
            "x.weight_packed", "x.weight_scale", "x.weight_global_scale",
            "x.input_global_scale"}
        packed, local, global_scale = (
            tensors["x.weight_packed"], tensors["x.weight_scale"],
            tensors["x.weight_global_scale"])
        assert (packed.dtype, tuple(packed.shape)) == (torch.uint8, (rows, cols // 2))
        assert (local.dtype, tuple(local.shape)) == (
            torch.float8_e4m3fn, (rows, cols // 16))
        assert global_scale.dtype == torch.float32 and global_scale.numel() == 1
        input_global = tensors["x.input_global_scale"]
        assert input_global.dtype == torch.float32 and input_global.tolist() == [1.0]
        _assert_compressed(config, dst)
        _assert_bound_check(case, dst, "ok")
        return

    dtype, shape, scale_dtype, scale_shape = _layout(dst, rows, cols)
    assert set(tensors) == copies | {"x.weight", "x.weight_scale"}
    assert (tensors["x.weight"].dtype, tuple(tensors["x.weight"].shape)) == (dtype, shape)
    assert (tensors["x.weight_scale"].dtype, tuple(tensors["x.weight_scale"].shape)) == (
        scale_dtype, scale_shape)
    if dst in _COMPRESSED:
        _assert_compressed(config, dst)
    else:
        assert "quantization_config" not in config
        assert "quantization_config" not in config["text_config"]
    # Block schemes and unsupported layouts report a skip instead of a bound violation.
    _assert_bound_check(case, dst, "skipped_scheme" if dst == "FP8_BLOCK" else "ok")


@pytest.mark.cpu
def test_fp8_block_mse_direct_end_to_end(checkpoint_factory, build_conversion, recipe_factory):
    """FP8_BLOCK region with scale_search=mse stores searched scales."""
    import torch
    from qlean.args import OtherArguments
    from qlean.modifiers.utils import weight_quant

    case = checkpoint_factory(src="bf16", src_shape=(128, 256), text_quant=True)
    source = case.source
    grid = dict(mse_divisor_min=224.0, mse_divisor_max=448.0, mse_divisor_step=8.0)
    recipe = recipe_factory(
        regions=[{"name": "weights", "match": source.name, "src": "bf16", "dst": "FP8_BLOCK",
                  "scale_search": "mse", **grid},
                 {"name": "fallback", "match": "*"}],
        num_gpus=1, resume=False, sglang_wa=False, scale_naming="underscore",
        dequant_dtype="fp32", dequant_block_size=128, int4_group_size=32, nvfp4_group_size=16,
        config_writer="compressed_tensors", primary_scheme="FP8_BLOCK", verify="bound")
    conversion = build_conversion(case, custom_recipe=recipe)
    conversion.compressor.post_train(OtherArguments())
    tensors = _read_outputs(case)

    reference = source.reference.float()
    cfg = dict(scale_search="mse", **grid)
    qw, qs = weight_quant(reference, "FP8_BLOCK", cfg)
    assert torch.equal(_bytes(tensors["x.weight"]), _bytes(qw))
    assert torch.equal(_bytes(tensors["x.weight_scale"]), _bytes(qs))
    # The search must actually run: at least one block keeps a non-absmax scale.
    _, abs_qs = weight_quant(reference, "FP8_BLOCK")
    assert not torch.equal(qs, abs_qs)
    _assert_compressed(json.loads((case.output / "config.json").read_text()), "FP8_BLOCK")
    _assert_bound_check(case, "FP8_BLOCK", "skipped_scheme")


@pytest.mark.cpu
def test_fp8_channel_mse_two_stage_end_to_end(checkpoint_factory, build_conversion, recipe_factory,
                                              monkeypatch):
    """NVFP4 -> FP8_DYNAMIC region mse_refine_step reaches weight_quant via meta search."""
    import torch
    from qlean.args import OtherArguments
    from qlean.modifiers import utils as quant_utils
    from qlean.modifiers.utils import weight_quant

    # Coarse and refined results coincide for this aligned NVFP4 fixture, so spy on the quantizer.
    seen = {}
    original = quant_utils.fp8_channel_weight_quant_mse

    def spy(tensor, *args, **kwargs):
        seen.update(kwargs)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(quant_utils, "fp8_channel_weight_quant_mse", spy)
    case = checkpoint_factory(src="nvfp4", src_shape=(128, 128), text_quant=True)
    source = case.source
    grid = dict(mse_divisor_min=224.0, mse_divisor_max=448.0, mse_divisor_step=8.0)
    recipe = recipe_factory(
        regions=[{"name": "weights", "match": source.name, "src": "nvfp4", "dst": "FP8_DYNAMIC",
                  "scale_search": "mse", "mse_refine_step": 0.25, **grid},
                 {"name": "fallback", "match": "*"}],
        num_gpus=1, resume=False, sglang_wa=False, scale_naming="underscore",
        dequant_dtype="fp32", dequant_block_size=128, int4_group_size=32, nvfp4_group_size=16,
        config_writer="compressed_tensors", primary_scheme="FP8_DYNAMIC", verify="bound")
    conversion = build_conversion(case, custom_recipe=recipe)
    conversion.compressor.post_train(OtherArguments())
    tensors = _read_outputs(case)
    assert seen.get("refine_step") == 0.25

    reference = source.reference.float()
    cfg = dict(scale_search="mse", mse_refine_step=0.25, **grid)
    qw, qs = weight_quant(reference, "FP8_DYNAMIC", cfg)
    assert torch.equal(_bytes(tensors["x.weight"]), _bytes(qw))
    assert torch.equal(_bytes(tensors["x.weight_scale"]), _bytes(qs))
    _assert_compressed(json.loads((case.output / "config.json").read_text()), "FP8_DYNAMIC")
    _assert_bound_check(case, "FP8_DYNAMIC", "skipped_fp8_nonabsmax")


@pytest.mark.cpu
def test_matrix_covers_every_engine_kind():
    """Fail loudly when the engine learns a format the matrix above does not exercise."""
    from qlean.modifiers_engine._runtime.region_router import DST_KINDS as ENGINE_DSTS
    from qlean.modifiers_engine._runtime.region_router import SRC_KINDS as ENGINE_SRCS

    assert set(SRC_KINDS) == set(ENGINE_SRCS)
    assert set(DST_KINDS) == set(ENGINE_DSTS)
    # Passthrough accepts every source kind, so the matrix covers all of them.
    assert _PASSTHROUGH_SRCS == set(ENGINE_SRCS)
