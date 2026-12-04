# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Preset validation shared by the legacy Day0 modifiers and the engine."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def test_nvfp4_is_rejected_for_legacy_modifiers():
    from qlean.modifiers.utils import validate_scheme

    # generalDay0 and friends unpack two tensors from weight_quant.
    with pytest.raises(ValueError, match="GeneralQuantEngineModifier"):
        validate_scheme("NVFP4")


def test_nvfp4_is_accepted_for_the_engine():
    from qlean.modifiers.utils import validate_scheme

    name, scheme = validate_scheme("NVFP4", engine=True)
    assert name == "NVFP4"
    assert scheme.format == "nvfp4-pack-quantized"
