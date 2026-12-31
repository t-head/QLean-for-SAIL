# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An independent process runs the legacy chain and the compatible new chain on the same checkpoint through the real CLI."""

import json
import os
from pathlib import Path
import runpy
import stat
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.gpu]
ROOT = Path(__file__).resolve().parents[2]


def _run(source, recipe, output, backend=None, *, verify=None, success=True,
         model_name="QLeanTestModel", output_format=None, mix_path=None):
    if recipe is None and output_format is None:
        raise ValueError("the automatic CLI must specify output_format")
    if recipe is not None and output_format is not None:
        raise ValueError("an explicit recipe and the automatic CLI test parameters must be separate")
    argv = [sys.executable, "-B", "-m", "qlean.cli", "--model_name", model_name,
            "--model_path", str(source), "--save_path", str(output)]
    if backend is not None:
        argv.extend(["--legacy-backend", backend])
    if recipe is not None:
        argv.extend(["--recipe", str(recipe)])
    else:
        # No input-format is passed; this covers both the real input detection and the builtin recipe selection.
        argv.extend(["--output-format", output_format])
    if mix_path is not None:
        argv.extend(["--mix_path", str(mix_path)])
    if verify is not None:
        argv.extend(["--verify", verify])
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run(argv, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=180)
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


def _compare(reference, candidate, *, config_equal=True):
    argv = [sys.executable, str(ROOT / "tests/compat/compare_checkpoints.py"), str(reference), str(candidate),
            "--chunk-bytes", "17", "--require-index"]
    if not config_equal:
        argv.append("--ignore-config")
    result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    # The atomic config export of the independent CLI must not narrow the access permissions of the legacy artifact.
    assert stat.S_IMODE((candidate / "config.json").stat().st_mode) == stat.S_IMODE(
        (reference / "config.json").stat().st_mode)
    report = json.loads(result.stdout)
    assert report.get("indices_valid") is True, report
    return report


def _verify(source, candidate, expected, *, scheme="W8A8", source_format=None):
    tools = runpy.run_path(str(ROOT / "tests/compat/compare_checkpoints.py"))
    entries, _ = tools["checkpoint_inventory"](source)
    config = json.loads((source / "config.json").read_text())
    report = tools["check_verify_report"](
        candidate, expected, entries, hidden_size=config.get("text_config", config).get("hidden_size"),
        scheme=scheme, source_format=source_format,
    )
    assert report["ok"], report
    return report


def test_legacy_cli_bit_exact_verify_resume_and_repair(checkpoint_factory, tmp_path):
    import torch

    generator = torch.Generator().manual_seed(2026)
    weight = torch.randn((8, 64), generator=generator).to(torch.bfloat16)
    weight[0] = 0
    case = checkpoint_factory(custom_shards=[{
        "lm_head.weight": torch.ones((8, 64), dtype=torch.bfloat16),
        "model.proj.weight": weight,
        "model.proj.bias": torch.tensor([1.25, -2.5]),
    }, {
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.other.weight": -weight,
        "step": torch.tensor(7),
    }])
    recipe = tmp_path / "legacy.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8", "ignore": ["lm_head", "model.norm", "re:absent"]},
    }}}))
    before = recipe.read_bytes()
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    _run(case.path, recipe, reference, "legacy")
    _run(case.path, recipe, candidate, verify="bound")
    report = _compare(reference, candidate)
    assert report["coverage"] == 1 and report["compared_tensors"] == 8
    assert report["tensors_equal"] and report["config_equal"]
    old_meta = json.loads((reference / "qlean_config.json").read_text())
    new_meta = json.loads((candidate / "qlean_config.json").read_text())
    assert old_meta["modifier_chain"] == ["generalDay0Modifier"]
    assert "legacy_compat" not in old_meta
    assert new_meta["modifier_chain"] == ["GeneralQuantEngineModifier"]
    assert "--legacy-backend" not in new_meta["cli_args"]
    assert new_meta["legacy_compat"]["entry"] == "explicit"
    assert new_meta["legacy_compat"]["effective_recipe"] == new_meta["recipe_content"]
    assert new_meta["legacy_compat"]["original_recipe"] == json.loads(recipe.read_text())
    assert (candidate / "tokenizer_config.json").read_bytes() == (reference / "tokenizer_config.json").read_bytes()
    expected = ["model.proj.weight", "model.other.weight"]
    _verify(case.path, candidate, expected)
    mtimes = {p.name: p.stat().st_mtime_ns for p in candidate.glob("*.safetensors")}
    resumed = _run(case.path, recipe, candidate, "engine", verify="bound")
    assert "Fingerprint matches; resuming" in resumed.stdout + resumed.stderr
    assert mtimes == {p.name: p.stat().st_mtime_ns for p in candidate.glob("*.safetensors")}
    _compare(reference, candidate)
    _verify(case.path, candidate, expected)
    broken = candidate / case.shard_names[0]
    broken.write_bytes(broken.read_bytes()[:-1])
    _run(case.path, recipe, candidate, "engine", verify="bound")
    _compare(reference, candidate)
    _verify(case.path, candidate, expected)
    assert recipe.read_bytes() == before


def test_engine_quantization_preserves_legacy_mixed_postprocess(checkpoint_factory, tmp_path):
    import torch

    case = checkpoint_factory(custom_shards=[{
        "model.layers.0.proj.weight": torch.arange(24, dtype=torch.bfloat16).reshape(3, 8),
    }, {
        "model.layers.1.proj.weight": -torch.arange(24, dtype=torch.bfloat16).reshape(3, 8),
    }])
    recipe = tmp_path / "mixed.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8", "ignore": []},
        "mixedPrecisionModifier": {"layers": ["0"], "num_layers": 2},
    }}}))
    reference, reference_mix = tmp_path / "reference", tmp_path / "reference-mix"
    candidate, candidate_mix = tmp_path / "candidate", tmp_path / "candidate-mix"
    _run(case.path, recipe, reference, "legacy", mix_path=reference_mix)
    # --verify bound writes save_path/qlean_verify; the mixed output must not pick it up.
    _run(case.path, recipe, candidate, "engine", mix_path=candidate_mix, verify="bound")
    assert (candidate / "qlean_verify").is_dir() and not (candidate_mix / "qlean_verify").exists()

    report = _compare(reference_mix, candidate_mix, config_equal=False)
    assert report["tensors_equal"]
    for output in (reference_mix, candidate_mix):
        config = json.loads((output / "config.json").read_text())
        assert config["quantization_config"]["mix_layer"] == [0]
    metadata = json.loads((candidate / "qlean_config.json").read_text())
    # Each directory lists only the steps that produced the weights in it.
    assert metadata["modifier_chain"] == ["GeneralQuantEngineModifier"]
    assert metadata["recipe_content"]["quant_stage"]["quant_modifiers"]["mixedPrecisionModifier"]
    assert metadata["legacy_compat"]["retained_modifiers"] == ["mixedPrecisionModifier"]
    assert metadata["legacy_compat"]["output_contract"] == {
        "kind": "mixed_precision_legacy_postprocess"}
    mix_metadata = json.loads((candidate_mix / "qlean_config.json").read_text())
    # Both records hold the full recipe; only modifier_chain differs.
    assert mix_metadata["modifier_chain"] == ["mixedPrecisionModifier"]
    assert mix_metadata["recipe_content"] == metadata["recipe_content"]
    assert mix_metadata["scheme"] is None and "legacy_compat" not in mix_metadata


def test_engine_mixed_only_recipe_describes_mix_directory(checkpoint_factory, tmp_path):
    import torch
    from safetensors import safe_open

    layer0 = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8)
    case = checkpoint_factory(custom_shards=[{
        "model.layers.0.proj.weight": layer0,
    }, {
        "model.layers.1.proj.weight": -torch.arange(24, dtype=torch.bfloat16).reshape(3, 8),
    }])
    quant = tmp_path / "quant.yaml"
    quant.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8", "ignore": []},
    }}}))
    mixed = tmp_path / "mixed-only.yaml"
    mixed.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "mixedPrecisionModifier": {"layers": ["0"], "num_layers": 2},
    }}}))
    # A mixed-only run assembles --mix_path from an already-quantized --save_path, which
    # already holds the engine bookkeeping and the --verify bound reports.
    save, mix = tmp_path / "save", tmp_path / "mix"
    _run(case.path, quant, save, "engine", verify="bound")
    quant_metadata = (save / "qlean_config.json").read_bytes()
    _run(case.path, mixed, save, "engine", mix_path=mix)

    # The mixed-only run leaves the quantized directory untouched and describes the mixed one.
    assert (save / "qlean_config.json").read_bytes() == quant_metadata
    for name in ("qlean_verify", ".qlean_engine_fingerprint.json"):
        assert (save / name).exists() and not (mix / name).exists(), name
    mix_metadata = json.loads((mix / "qlean_config.json").read_text())
    assert mix_metadata["modifier_chain"] == ["mixedPrecisionModifier"]
    # A mixed-only recipe has nothing else, so its full recipe is the mixed step alone.
    assert mix_metadata["recipe_content"] == {"quant_stage": {"quant_modifiers": {
        "mixedPrecisionModifier": {"layers": ["0"], "num_layers": 2}}}}
    assert json.loads((mix / "config.json").read_text())["quantization_config"]["mix_layer"] == [0]
    key = "model.layers.0.proj.weight"
    shard = mix / json.loads((mix / "model.safetensors.index.json").read_text())["weight_map"][key]
    assert torch.equal(safe_open(shard, "pt").get_tensor(key), layer0)


def test_general_engine_config_normalizes_ignore_and_syncs_text_config(checkpoint_factory, tmp_path):
    import torch

    case = checkpoint_factory(custom_shards=[{
        "z.weight": torch.ones((3, 8), dtype=torch.bfloat16),
        "z.bias": torch.ones(3, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(3, dtype=torch.bfloat16),
        "model.proj.weight": torch.arange(24, dtype=torch.bfloat16).reshape(3, 8),
    }, {
        "a.weight": torch.ones((3, 8), dtype=torch.bfloat16),
        "model.embed_tokens.weight": torch.ones((8, 8), dtype=torch.bfloat16),
    }], config_patch={"text_config": {"hidden_size": 8, "quantization_config": {"old": True}}})
    recipe = tmp_path / "legacy.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8", "ignore": ["z", "a", "model.embed_tokens"]},
    }}}))
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    _run(case.path, recipe, reference, "legacy")
    _run(case.path, recipe, candidate, "engine")
    report = _compare(reference, candidate, config_equal=False)
    assert report["tensors_equal"] and "quantization_config.ignore" in report["config_differences"]
    config = json.loads((candidate / "config.json").read_text())
    assert config["quantization_config"]["ignore"] == ["a", "model.norm", "z"]
    assert config["text_config"]["quantization_config"] == config["quantization_config"]


def test_unsupported_recipe_fails_before_writing_checkpoint(checkpoint_factory, tmp_path):
    case = checkpoint_factory()
    recipe = tmp_path / "unsupported.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8", "rotation": "hadamard"},
    }}}))
    output = tmp_path / "candidate"
    result = _run(case.path, recipe, output, "engine", success=False)
    assert "rotation" in result.stderr + result.stdout
    assert not list(output.rglob("*.safetensors"))


def test_default_rejects_migrated_legacy_chain_without_fallback(checkpoint_factory, tmp_path):
    case = checkpoint_factory()
    recipe = tmp_path / "migrated.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "dpskV4mixDequantModifier": {}, "dpskV4mixGeneralDay0Modifier": {},
    }}}))
    output = tmp_path / "candidate"
    result = _run(case.path, recipe, output, success=False)
    message = result.stderr + result.stdout
    assert "has been migrated to the new engine recipe" in message
    assert "configs/day0/DeepSeek-V4-Flash-0731.yaml" in message
    assert not list(output.rglob("*.safetensors"))


@pytest.mark.parametrize("transposed", [False, True])
def test_fused_experts_cli_bit_exact_ignore_verify_and_resume(checkpoint_factory, tmp_path, transposed):
    import torch
    from safetensors.torch import load_file

    generator = torch.Generator().manual_seed(606)
    gate = torch.randn((2, 8, 6) if transposed else (2, 6, 8), generator=generator).bfloat16()
    down = torch.randn((2, 3, 8) if transposed else (2, 8, 3), generator=generator).bfloat16()
    gate_name, down_name = "model.mlp.experts.gate_up_proj", "model.mlp.experts.down_proj"
    case = checkpoint_factory(custom_shards=[{
        gate_name: gate, "model.proj.weight": torch.ones((3, 8), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }, {down_name: down, "model.proj.bias": torch.ones(3)}],
        config_patch={"text_config": {"hidden_size": 8, "quantization_config": {"stale": True}}})
    recipe = tmp_path / "experts.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": "W8A8", "ignore": ["re:.*experts$"]},
    }}}))
    reference, candidate = tmp_path / "expert-reference", tmp_path / "expert-candidate"
    _run(case.path, recipe, reference, "legacy")
    _run(case.path, recipe, candidate, "engine", verify="bound")
    report = _compare(reference, candidate, config_equal=False)
    assert report["coverage"] == 1 and report["compared_tensors"] == 16
    verify = _verify(case.path, candidate, [gate_name, down_name, "model.proj.weight"])
    assert verify["checked_tensors"] == 3 and verify["checked_outputs"] == 7
    weights = {k: v for p in candidate.glob("*.safetensors") for k, v in load_file(p).items()}
    assert gate_name not in weights and down_name not in weights
    for i in range(2):
        for role, shape in (("gate", (3, 8)), ("up", (3, 8)), ("down", (8, 3))):
            key = f"model.mlp.experts.{i}.{role}_proj.weight"
            assert weights[key].shape == shape and weights[key].dtype == torch.int8
            assert weights[key + "_scale"].shape == (shape[0], 1)
    config = json.loads((candidate / "config.json").read_text())
    assert config["quantization_config"]["ignore"] == ["model.norm"]
    assert config["text_config"]["quantization_config"] == config["quantization_config"]
    fingerprints = {p.name: p.stat().st_mtime_ns for p in candidate.glob("*.safetensors")}
    _run(case.path, recipe, candidate, "engine", verify="bound")
    assert fingerprints == {p.name: p.stat().st_mtime_ns for p in candidate.glob("*.safetensors")}
    _compare(reference, candidate, config_equal=False)
    _verify(case.path, candidate, [gate_name, down_name, "model.proj.weight"])


@pytest.mark.parametrize("scale_naming", ["underscore", "dot"])
@pytest.mark.parametrize("scale_dtype", ["float32", "bfloat16", "float16"])
def test_fp8_chain_bit_exact_ignore_and_resume(checkpoint_factory, tmp_path, scale_naming, scale_dtype):
    import torch
    from safetensors.torch import load_file

    def scale_key(module):
        return module + (".weight_scale_inv" if scale_naming == "underscore" else ".scale")

    generator = torch.Generator().manual_seed(2027)
    values = torch.randn((129, 130), generator=generator) * 8
    values[0] = 0
    weight = values.to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.13, 0.27], [1.19, 0.071]], dtype=getattr(torch, scale_dtype))
    case = checkpoint_factory(custom_shards=[{
        "model.proj.weight": weight,
        "lm_head.weight": weight,
        scale_key("model.other"): scale * 3,
        "z.weight": torch.ones((3, 8), dtype=torch.bfloat16),
        "model.proj.bias": torch.tensor([1.25, -2.5], dtype=torch.float32),
    }, {
        "model.other.weight": (-values).to(torch.float8_e4m3fn),
        scale_key("model.proj"): scale,
        scale_key("lm_head"): scale,
        "a.weight": torch.ones((3, 8), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "step": torch.tensor(7),
    }], config_patch={"text_config": {"hidden_size": 8, "quantization_config": {"old": True}}})
    recipe = tmp_path / "fp8.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "dequantModifier": {"ignore": []},
        "fp8BasedDay0Modifier": {"scheme": "W8A8", "ignore": ["lm_head", "re:absent"]},
    }}}))
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    _run(case.path, recipe, reference, "legacy")
    _run(case.path, recipe, candidate, "engine", verify="bound")
    report = _compare(reference, candidate, config_equal=False)
    assert report["compared_tensors"] == 10 and report["coverage"] == 1
    expected = ["model.proj.weight", "model.other.weight"]
    _verify(case.path, candidate, expected)
    config = json.loads((candidate / "config.json").read_text())
    assert config["quantization_config"]["ignore"] == ["a", "lm_head", "model.norm", "z"]
    assert config["text_config"]["quantization_config"] == config["quantization_config"]
    tensors = {k: v for path in candidate.glob("*.safetensors") for k, v in load_file(path).items()}
    dequant = (weight.float() * scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)[:129, :130]).to(torch.bfloat16)
    assert torch.equal(tensors["lm_head.weight"].view(torch.uint8), dequant.view(torch.uint8))
    assert tensors["a.weight"].dtype == tensors["z.weight"].dtype == torch.bfloat16
    assert not any(k.startswith(("a.", "z.", "lm_head.")) and k.endswith(("_scale", ".scale")) for k in tensors)
    if (scale_naming, scale_dtype) == ("underscore", "bfloat16"):
        stamps = {p.name: p.stat().st_mtime_ns for p in candidate.glob("*.safetensors")}
        _run(case.path, recipe, candidate, "engine", verify="bound")
        assert stamps == {p.name: p.stat().st_mtime_ns for p in candidate.glob("*.safetensors")}
        _compare(reference, candidate, config_equal=False)
        broken = candidate / case.shard_names[0]
        broken.write_bytes(broken.read_bytes()[:-1])
        _run(case.path, recipe, candidate, "engine", verify="bound")
        _compare(reference, candidate, config_equal=False)
        _verify(case.path, candidate, expected)


@pytest.mark.parametrize("defect", ["dequant-ignore", "missing-scale"])
def test_fp8_invalid_chain_does_not_write(checkpoint_factory, tmp_path, defect):
    case = checkpoint_factory(source_format="FP8", defect="missing-scale" if defect == "missing-scale" else None)
    recipe = tmp_path / "invalid-fp8.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "dequantModifier": {"ignore": ["lm_head"] if defect == "dequant-ignore" else []},
        "fp8BasedDay0Modifier": {"scheme": "W8A8"},
    }}}))
    output = tmp_path / "candidate"
    result = _run(case.path, recipe, output, "engine", success=False)
    assert ("ignore" if defect == "dequant-ignore" else "scale") in result.stderr + result.stdout
    assert not list(output.rglob("*.safetensors"))


@pytest.mark.parametrize("scheme", ["W8A8", "FP8_BLOCK", "FP8_DYNAMIC", "MXFP4"])
@pytest.mark.parametrize("transposed", [False, True])
def test_general_target_matrix_2d_per_expert_and_fused_bit_exact(checkpoint_factory, tmp_path, scheme, transposed):
    import torch
    from safetensors.torch import load_file

    generator = torch.Generator().manual_seed(808)
    gate_shape = (2, 128, 256) if transposed else (2, 256, 128)
    down_shape = (2, 256, 128) if transposed else (2, 128, 256)
    gate_name, down_name = "model.mlp.experts.gate_up_proj", "model.mlp.experts.down_proj"
    per_expert = "model.other_mlp.experts.0.down_proj.weight"
    case = checkpoint_factory(custom_shards=[{
        gate_name: torch.randn(gate_shape, generator=generator).bfloat16(),
        "model.proj.weight": torch.randn((128, 128), generator=generator).bfloat16(),
        per_expert: torch.randn((128, 128), generator=generator).bfloat16(),
        "model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
    }, {
        down_name: torch.randn(down_shape, generator=generator).bfloat16(),
        "lm_head.weight": torch.ones((128, 128), dtype=torch.bfloat16),
        "model.proj.bias": torch.tensor([1.25, -2.5]), "step": torch.tensor(7),
    }], config_patch={"hidden_size": 128, "text_config": {"hidden_size": 128, "quantization_config": {"old": True}}})
    recipe = tmp_path / "target.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "generalDay0Modifier": {"scheme": scheme, "ignore": ["lm_head", "re:.*experts$"]},
    }}}))
    before = recipe.read_bytes()
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    # FP8_BLOCK only does a CLI byte/config comparison here; a missing bound is still a full acceptance blocker and must not count as a bound pass.
    bound = None if scheme == "FP8_BLOCK" else "bound"
    _run(case.path, recipe, reference, "legacy")
    _run(case.path, recipe, candidate, "engine", verify=bound)
    assert _compare(reference, candidate, config_equal=False)["coverage"] == 1
    if bound:
        report = _verify(case.path, candidate, [gate_name, down_name, "model.proj.weight", per_expert], scheme=scheme)
        assert report["checked_tensors"] == 4 and report["checked_outputs"] == 8
    weights = {k: v for path in candidate.glob("*.safetensors") for k, v in load_file(path).items()}
    expected_dtype = torch.uint8 if scheme == "MXFP4" else (torch.int8 if scheme == "W8A8" else torch.float8_e4m3fn)
    for i in range(2):
        for role, logical_shape in (("gate", (128, 128)), ("up", (128, 128)), ("down", (128, 256))):
            key = f"model.mlp.experts.{i}.{role}_proj.weight"
            shape = (logical_shape[0], logical_shape[1] // 2) if scheme == "MXFP4" else logical_shape
            self_scale = ((logical_shape[0], logical_shape[1] // 32) if scheme == "MXFP4" else
                          ((1, (logical_shape[1] + 127) // 128) if scheme == "FP8_BLOCK" else (logical_shape[0], 1)))
            assert weights[key].dtype == expected_dtype and tuple(weights[key].shape) == shape
            assert tuple(weights[key + "_scale"].shape) == self_scale
    assert weights[per_expert].dtype == expected_dtype
    assert weights["lm_head.weight"].dtype == torch.bfloat16 and "lm_head.weight_scale" not in weights
    config = json.loads((candidate / "config.json").read_text())
    if scheme == "MXFP4":
        assert "fp8_channelwise_layers" not in config["quantization_config"]
        assert "fp8_blockwise_layers" not in config["quantization_config"]
    assert config["text_config"]["quantization_config"] == config["quantization_config"]
    assert recipe.read_bytes() == before


@pytest.mark.parametrize("scheme", ["FP8_BLOCK", "FP8_DYNAMIC"])
@pytest.mark.parametrize("naming", ["underscore", "dot"])
def test_fp8_new_targets_keep_bf16_roundtrip_and_ignore(checkpoint_factory, tmp_path, scheme, naming):
    import torch
    from safetensors.torch import load_file

    values = torch.arange(128 * 256, dtype=torch.float32).reshape(128, 256).remainder(13).sub(6)
    weight = values.to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.13, 0.071]], dtype=torch.bfloat16)
    def scale_key(module):
        return module + (".weight_scale_inv" if naming == "underscore" else ".scale")
    case = checkpoint_factory(custom_shards=[{
        "model.proj.weight": weight, "lm_head.weight": weight,
        "z.weight": torch.ones((128, 256), dtype=torch.bfloat16),
    }, {scale_key("model.proj"): scale, scale_key("lm_head"): scale,
        "model.norm.weight": torch.ones(128, dtype=torch.bfloat16)}])
    recipe = tmp_path / "fp8-target.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {
        "dequantModifier": {"ignore": []},
        "fp8BasedDay0Modifier": {"scheme": scheme, "ignore": ["lm_head"]},
    }}}))
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    bound = "bound" if scheme == "FP8_DYNAMIC" else None
    _run(case.path, recipe, reference, "legacy")
    _run(case.path, recipe, candidate, "engine", verify=bound)
    assert _compare(reference, candidate, config_equal=False)["coverage"] == 1
    if bound:
        _verify(case.path, candidate, ["model.proj.weight"], scheme=scheme)
    weights = {k: v for path in candidate.glob("*.safetensors") for k, v in load_file(path).items()}
    expected = (weight.float() * scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)).bfloat16()
    assert torch.equal(weights["lm_head.weight"].view(torch.uint8), expected.view(torch.uint8))
    assert weights["model.proj.weight"].dtype == torch.float8_e4m3fn
    assert weights["z.weight"].dtype == torch.bfloat16
    assert not any(k.startswith(("lm_head.", "z.")) and k.endswith(("_scale", ".scale")) for k in weights)


@pytest.mark.parametrize("naming", ["underscore", "dot"])
def test_fp8_pure_dequant_cli_full_bytes_config_and_independent_coverage(checkpoint_factory, tmp_path, naming):
    import torch
    from safetensors.torch import load_file

    values = torch.arange(129 * 130, dtype=torch.float32).reshape(129, 130).remainder(17).sub(8)
    weight = values.to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.13, 0.27], [1.19, 0.071]], dtype=torch.bfloat16)
    scale_name = "model.proj.weight_scale_inv" if naming == "underscore" else "model.proj.scale"
    case = checkpoint_factory(custom_shards=[{
        "model.proj.weight": weight, "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }, {scale_name: scale, "model.proj.bias": torch.tensor([1.25, -2.5]), "step": torch.tensor(7)}],
        config_patch={"quantization_config": {"quant_method": "fp8"}, "expert_dtype": "fp8",
                      "text_config": {"hidden_size": 8, "quantization_config": {"old": True}}})
    recipe = tmp_path / "pure-dequant.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": {"dequantModifier": {"ignore": []}}}}))
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    _run(case.path, recipe, reference, "legacy")
    _run(case.path, recipe, candidate, "engine", verify="off")
    assert _compare(reference, candidate)["coverage"] == 1
    tools = runpy.run_path(str(ROOT / "tests/compat/compare_checkpoints.py"))
    entries, _ = tools["checkpoint_inventory"](case.path)
    report = tools["check_fp8_dequant_outputs"](candidate, entries)
    assert report["ok"] and report["checked_outputs"] == 4
    assert report["dequantized_tensors"] == ["model.proj.weight"]
    assert report["consumed_scales"] == [scale_name]
    weights = {k: v for path in candidate.glob("*.safetensors") for k, v in load_file(path).items()}
    expected = (weight.float() * scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)[:129, :130]).bfloat16()
    assert torch.equal(weights["model.proj.weight"].view(torch.uint8), expected.view(torch.uint8))
    config = json.loads((candidate / "config.json").read_text())
    assert "quantization_config" not in config
    assert config["expert_dtype"] == "fp8" and config["text_config"]["quantization_config"] == {"old": True}


@pytest.mark.parametrize("target", ["BF16", "MXFP4"])
@pytest.mark.parametrize("local_dtype", ["fp8", "fp32"])
def test_nvfp4_both_chains_all_nibbles_scales_ignore_and_full_protocol(checkpoint_factory, tmp_path, target, local_dtype):
    import torch
    from safetensors.torch import load_file

    packed = torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(16, 16)
    local = torch.tensor([0.13, 1.19], dtype=torch.float32).repeat(16, 1)
    if local_dtype == "fp8":
        local = local.to(torch.float8_e4m3fn)
    scalar = torch.tensor(0.071, dtype=torch.float32)
    case = checkpoint_factory(custom_shards=[{
        "model.proj.weight": packed, "lm_head.weight": packed,
        "plain.weight": torch.ones((16, 32), dtype=torch.bfloat16),
        "lm_head.bias": torch.ones(16, dtype=torch.bfloat16),
    }, {"model.proj.weight_scale": local, "model.proj.weight_scale_2": scalar,
        "lm_head.weight_scale": local, "lm_head.weight_scale_2": scalar,
        "model.proj.input_scale": torch.tensor(1.0, dtype=torch.float32)}],
        config_patch={"hidden_size": 32, "quantization_config": {"quant_method": "nvfp4"},
                      "text_config": {"hidden_size": 32, "quantization_config": {"old": True}}})
    modifiers = {"nvfp4DequantModifier": {"ignore": ["model.proj"]}}
    if target == "MXFP4":
        modifiers["nvfp4BasedMxfp4Day0Modifier"] = {"scheme": "MXFP4", "ignore": ["lm_head"]}
    recipe = tmp_path / "nvfp4.yaml"
    recipe.write_text(json.dumps({"quant_stage": {"quant_modifiers": modifiers}}))
    before = {p.name: p.read_bytes() for p in case.path.iterdir()}
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    _run(case.path, recipe, reference, "legacy")
    _run(case.path, recipe, candidate, "engine", verify="bound" if target == "MXFP4" else "off")
    assert _compare(reference, candidate, config_equal=target == "BF16")["coverage"] == 1
    weights = {k: v for path in candidate.glob("*.safetensors") for k, v in load_file(path).items()}
    # Independent explicit FP32 reference: low/high nibbles interleaved, local first then scalar, BF16 at the end.
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
    expected = torch.empty((16, 32), dtype=torch.float32)
    scales = local.float().repeat_interleave(8, 1)
    expected[:, 0::2] = lut[(packed & 15).long()] * scales
    expected[:, 1::2] = lut[(packed >> 4).long()] * scales
    expected = (expected * scalar.item()).bfloat16()
    assert torch.equal(weights["lm_head.weight"].view(torch.uint8), expected.view(torch.uint8))
    assert weights["plain.weight"].dtype == torch.bfloat16
    config = json.loads((candidate / "config.json").read_text())
    if target == "BF16":
        assert config["text_config"]["quantization_config"] == {"old": True}
    else:
        assert config["text_config"]["quantization_config"] == config["quantization_config"]
    if target == "BF16":
        tools = runpy.run_path(str(ROOT / "tests/compat/compare_checkpoints.py"))
        entries, _ = tools["checkpoint_inventory"](case.path)
        audit = tools["check_nvfp4_dequant_outputs"](candidate, entries)
        assert audit["ok"] and audit["checked_outputs"] == 4 and len(audit["consumed_scales"]) == 5
        assert torch.equal(weights["model.proj.weight"].view(torch.uint8), expected.view(torch.uint8))
        assert "quantization_config" not in config and len(weights) == 4
    else:
        _verify(case.path, candidate, ["model.proj.weight"], scheme="MXFP4", source_format="nvfp4")
        assert weights["model.proj.weight"].dtype == torch.uint8 and tuple(weights["model.proj.weight"].shape) == (16, 16)
        assert tuple(weights["model.proj.weight_scale"].shape) == (16, 1)
        assert config["quantization_config"]["ignore"] == ["lm_head", "plain"]
        assert "fp8_channelwise_layers" not in config["quantization_config"] and len(weights) == 5
    assert before == {p.name: p.read_bytes() for p in case.path.iterdir()}


@pytest.mark.parametrize("source_format,output_format", [
    ("BF16", "INT8_W8A8"), ("BF16", "FP8_BLOCK"),
    ("BF16", "FP8_DYNAMIC"), ("BF16", "MXFP4"),
    ("FP8", "BF16"), ("FP8", "INT8_W8A8"),
    ("FP8", "FP8_BLOCK"), ("FP8", "FP8_DYNAMIC"),
    ("NVFP4", "BF16"), ("NVFP4", "MXFP4"),
])
def test_auto_cli_builtin_legacy_recipe_detection_and_full_pair(
        checkpoint_factory, tmp_path, source_format, output_format):
    """No resolver/detector is replaced and no recipe is passed; the new native automatic recipe must not leak into the legacy chain evidence."""
    import torch
    import yaml
    from qlean.core.routes import MODIFIER_REPLACEMENT, SCHEME_MAP

    values = torch.arange(128 * 128, dtype=torch.float32).reshape(128, 128).remainder(17).sub(8)
    scales = {}
    if source_format == "BF16":
        weight = values.bfloat16()
    elif source_format == "FP8":
        weight = values.to(torch.float8_e4m3fn)
        scales = {"model.proj.weight_scale_inv": torch.tensor([[0.13]], dtype=torch.float32)}
    else:
        weight = torch.arange(128 * 64, dtype=torch.int32).to(torch.uint8).reshape(128, 64)
        scales = {"model.proj.weight_scale": torch.full((128, 8), 0.13),
                  "model.proj.weight_scale_2": torch.tensor(0.071),
                  "model.proj.input_scale": torch.tensor(1.0)}
    if output_format == "MXFP4":
        # An existing architecture legacy recipe; do not create a same-named model recipe and do not depend on _arch/default.yaml.
        model_name = "QLeanAutoLegacyArchitectureProbe"
        architecture = "Qwen3VLForConditionalGeneration"
        recipe = ROOT / "src/qlean/configs/mxfp4/_arch/Qwen3VLForConditionalGeneration.yaml"
    else:
        # The FP8 joint precondition requires an empty ignore; this existing exact legacy recipe omits ignore, and the legacy default is already empty.
        model_name = "DeepSeek-V3.2" if source_format == "FP8" else "Qwen3.8-27B"
        architecture = "QLeanTestModel"
        recipe = ROOT / "src/qlean/configs/day0" / (model_name + ".yaml")
    recipe_before = recipe.read_bytes()
    original = yaml.safe_load(recipe_before)
    assert list(original["quant_stage"]["quant_modifiers"]) == ["generalDay0Modifier"]
    case = checkpoint_factory(custom_shards=[{
        "model.proj.weight": weight, "model.proj.bias": torch.tensor([1.25, -2.5]),
        "model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
    }, {**scales, "lm_head.weight": torch.ones((128, 128), dtype=torch.bfloat16)}],
        config_patch={"architectures": [architecture], "hidden_size": 128,
                      "quantization_config": {"quant_method": source_format.lower()},
                      "text_config": {"hidden_size": 128, "quantization_config": {"old": True}}})
    source_before = {p.name: p.read_bytes() for p in case.path.iterdir()}
    reference, candidate = tmp_path / "auto-reference", tmp_path / "auto-candidate"
    pure = output_format == "BF16"
    # A full-byte FP8_BLOCK comparison still cannot replace the missing bound, so this case is not counted as full format acceptance.
    bound = not pure and output_format != "FP8_BLOCK"
    _run(case.path, None, reference, "legacy", model_name=model_name, output_format=output_format)
    _run(case.path, None, candidate, "engine", model_name=model_name, output_format=output_format,
         verify="bound" if bound else "off")
    report = _compare(reference, candidate, config_equal=pure)
    assert report["coverage"] == 1 and report["tensors_equal"]
    if pure:
        assert report["config_equal"]
    old_meta = json.loads((reference / "qlean_config.json").read_text())
    new_meta = json.loads((candidate / "qlean_config.json").read_text())
    for meta in (old_meta, new_meta):
        assert (meta["input_format"], meta["output_format"]) == (source_format, output_format)
        assert Path(meta["recipe_path"]) == recipe
        assert "--recipe" not in meta["cli_args"] and "--input-format" not in meta["cli_args"]
        assert meta["model_name"] == model_name
    assert old_meta["modifier_chain"] == MODIFIER_REPLACEMENT[(source_format, output_format)]
    assert "legacy_compat" not in old_meta
    assert new_meta["modifier_chain"] == ["GeneralQuantEngineModifier"]
    compat = new_meta["legacy_compat"]
    assert compat["entry"] == "automatic" and compat["original_recipe"] == original
    assert compat["effective_recipe"] == new_meta["recipe_content"]
    if SCHEME_MAP[output_format] is not None:
        sources = compat["parameter_sources"]
        quantizer = ("fp8BasedDay0Modifier" if source_format == "FP8" else
                     "nvfp4BasedMxfp4Day0Modifier" if source_format == "NVFP4" else None)
        if quantizer is not None:
            sources = sources[quantizer]
        assert sources["scheme"] == "cli_output_format"
        assert compat["cli_overrides"]["output_format"] == output_format
    if pure:
        tools = runpy.run_path(str(ROOT / "tests/compat/compare_checkpoints.py"))
        entries, _ = tools["checkpoint_inventory"](case.path)
        name = "check_fp8_dequant_outputs" if source_format == "FP8" else "check_nvfp4_dequant_outputs"
        audit = tools[name](candidate, entries)
        assert audit["ok"] and audit["checked_outputs"] == 4
        assert audit["dequantized_tensors"] == ["model.proj.weight"]
        assert set(audit["consumed_scales"]) == set(scales)
    elif bound:
        _verify(case.path, candidate, ["model.proj.weight"],
                scheme="W8A8" if output_format == "INT8_W8A8" else output_format,
                source_format="nvfp4" if source_format == "NVFP4" else None)
    assert recipe.read_bytes() == recipe_before
    assert source_before == {p.name: p.read_bytes() for p in case.path.iterdir()}
