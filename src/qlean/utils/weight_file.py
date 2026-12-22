# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
from typing import List
from huggingface_hub import list_repo_files
from transformers.utils.hub import cached_file

import logging

logger = logging.getLogger(__name__)

__all__ = [
    "get_checkpoint_files",
    "is_weights_file",
    "iter_checkpoint_scopes",
    "iter_source_shards",
]

weights_files = [
    ".bin",
    ".safetensors",
    ".pth",
    ".msgpack",
    ".pt",
]


def is_weights_file(file_name: str) -> bool:
    """Return whether the name ends with a supported weight-file suffix."""
    return any(file_name.endswith(suffix) for suffix in weights_files)


def get_checkpoint_files(model_stub: str | os.PathLike,
                         recursive: bool = True) -> List[str]:
    """Return (relative name, resolved path) pairs for local or Hub files.

    Existing paths are treated as local directories; others are treated as Hub IDs.
    The returned list is not filtered to weight files.
    """
    if os.path.exists(model_stub):
        file_paths = walk_file_paths(model_stub, ignore=".", recursive=recursive)
    else:
        file_paths = []
        for file_path in list_repo_files(model_stub):
            normalized = file_path.replace("\\", "/")
            if not recursive and "/" in normalized:
                continue
            if any(part.startswith(".") for part in normalized.split("/")):
                continue
            file_paths.append(file_path)

    return [(file_path, cached_file(model_stub, file_path)) for file_path in file_paths]


def iter_source_shards(model_path: str) -> List[tuple]:
    """Return sorted (relative POSIX name, resolved path) pairs for visible shards."""
    source = Path(model_path)
    shards = []
    for root, dirs, filenames in os.walk(source, followlinks=False):
        root_path = Path(root)
        dirs[:] = sorted(
            name for name in dirs
            if not name.startswith(".") and not (root_path / name).is_symlink()
        )
        relative_dir = root_path.relative_to(source)
        for filename in filenames:
            if not filename.startswith(".") and filename.endswith(".safetensors"):
                relative = (relative_dir / filename).as_posix()
                shards.append((relative, str(root_path / filename)))
    return sorted(shards)


def iter_checkpoint_scopes(model_path: str) -> List[str]:
    """Return sorted relative checkpoint scopes, always including the root scope."""
    source = Path(model_path)
    scopes = {""}
    for root, dirs, filenames in os.walk(source, followlinks=False):
        root_path = Path(root)
        dirs[:] = sorted(
            name for name in dirs
            if not name.startswith(".") and not (root_path / name).is_symlink()
        )
        if "config.json" in filenames:
            relative_dir = root_path.relative_to(source)
            if relative_dir != Path("."):
                scopes.add(relative_dir.as_posix())
    return sorted(scopes)


def walk_file_paths(root_dir: str, ignore: str | None = None,
                    recursive: bool = True) -> List[str]:
    """List local files, optionally recursing without following directory symlinks."""
    if not recursive:
        return sorted(
            filename for filename in os.listdir(root_dir)
            if os.path.isfile(os.path.join(root_dir, filename))
            and not (ignore and filename.startswith(ignore))
        )
    all_files = []
    for root, dirs, filenames in os.walk(root_dir, followlinks=False):
        dirs[:] = [name for name in dirs if not (ignore and name.startswith(ignore))]
        for filename in filenames:
            if ignore and filename.startswith(ignore):
                continue
            all_files.append(os.path.relpath(os.path.join(root, filename), root_dir))
    return sorted(all_files)
