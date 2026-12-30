# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export protocol adaptation for the legacy interface; it runs no legacy modifier and does not change quantized tensors."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile

_LEGACY_KINDS = (
    "general", "fp8_chain", "fp8_dequant", "nvfp4_chain", "nvfp4_dequant",
    "mixed_precision_legacy_postprocess",
)


def _atomic_json(path, data, *, mode=None):
    """Replace the target only after serialization and writing succeed, so a failure never publishes half a config."""
    path = Path(path)
    if mode is None:
        mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    fd, temporary = tempfile.mkstemp(prefix=".legacy-config-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            # The atomic replace must not narrow an existing readable config to the 0600 default of mkstemp.
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_source_config(compat):
    """A legacy single dequantization uses only the source config as its base and does not depend on the tensor list from translation."""
    source_model = compat.get("source_model")
    if not isinstance(source_model, str) or not source_model:
        raise ValueError("the legacy pure-dequantization config protocol has no source model path, so the source config cannot be restored")
    path = Path(source_model) / "config.json"
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"source config must be a dict: {path}")
    return config


def finalize_legacy_config(save_path, compat):
    """A legacy pure dequantization only removes the top-level quantization_config of the source config; quantization chains keep the engine export."""
    contract = compat.get("output_contract")
    kind = contract.get("kind") if isinstance(contract, dict) else None
    if kind not in _LEGACY_KINDS:
        raise ValueError(f"unregistered legacy output contract: {kind!r}")
    if kind not in ("fp8_dequant", "nvfp4_dequant"):
        # The engine already wrote the ignore and sglang FP8 layer fields from the actual execution result.
        return
    config = deepcopy(_read_source_config(compat))
    config.pop("quantization_config", None)
    _atomic_json(Path(save_path) / "config.json", config)
