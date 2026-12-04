# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Rank partitioning of the calibration split."""

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def test_partition_rejects_budget_below_world_size(monkeypatch):
    from qlean.utils import dev

    monkeypatch.setattr(dev.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dev.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dev.dist, "get_rank", lambda: 0)
    with pytest.raises(ValueError, match="at least world size"):
        dev.get_rank_partition("train_sft", 2)


def test_partition_rejects_zero_samples_non_distributed():
    from qlean.utils import dev

    with pytest.raises(ValueError, match="at least world size"):
        dev.get_rank_partition("train_sft", 0)


def test_partition_non_distributed_keeps_full_slice():
    from qlean.utils import dev

    assert dev.get_rank_partition("train_sft", 5) == "train_sft[0:5]"


def test_partition_rejects_pre_partitioned_split():
    from qlean.utils import dev

    with pytest.raises(ValueError, match="partitioning brackets"):
        dev.get_rank_partition("train_sft[0:4]", 8)