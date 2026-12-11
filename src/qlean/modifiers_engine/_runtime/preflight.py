# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
import logging

logger = logging.getLogger(__name__)


def preflight(source_files, max_shard_bytes_warn: int) -> None:
    output_paths = set()
    for file_name, resolved_path in source_files:
        if file_name in output_paths:
            raise ValueError(f"Duplicate source shard path: {file_name}")
        output_paths.add(file_name)

        size = os.path.getsize(resolved_path)
        if size > max_shard_bytes_warn:
            logger.warning(
                f"Source shard {file_name} is large ({size / 1024 ** 3:.1f} GB > "
                f"warning threshold {max_shard_bytes_warn / 1024 ** 3:.0f} GB); "
                f"the output shard will be comparable in size; check memory and disk capacity."
            )
