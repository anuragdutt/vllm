# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharding geometry of the gated axis and role-aware weight loading."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.model_executor.model_loader.weight_utils import (
    LoaderFunction,
    default_weight_loader,
)


@dataclass(frozen=True)
class ShardMap:
    """How the gated axis (the channels multiplied by ``silu(z)``) may be cut.

    ``total`` is the width of the axis, ``unit`` the smallest movable block in
    channels (a head), ``bundle`` the number of units that must stay on one
    rank (heads sharing a group or a key head).
    """

    total: int
    unit: int = 1
    bundle: int = 1

    def admits(self, role: int) -> bool:
        if role < 1 or self.total % role:
            return False
        return (self.total // role) % (self.unit * self.bundle) == 0

    def width(self, role: int) -> int:
        return self.total // role

    def slice(self, role: int, rank: int) -> slice:
        width = self.width(role)
        return slice(rank * width, (rank + 1) * width)


@dataclass(frozen=True)
class RowWindow:
    """Row range of a packed checkpoint tensor that one role loads.

    Applied before the stock loader runs. 2-D weights and 1-D biases with
    ``packed_total`` rows are narrowed to ``[offset, offset + length)``;
    block-quantised scales (``packed_total / block`` rows) are narrowed by the
    same window in blocks; everything else (scalar scales, tensors that were
    already narrowed) passes through unchanged.
    """

    offset: int
    length: int
    packed_total: int

    def narrow(self, loaded_weight: torch.Tensor) -> torch.Tensor:
        if loaded_weight.dim() == 0:
            return loaded_weight
        rows = loaded_weight.shape[0]
        if rows == self.packed_total:
            return loaded_weight.narrow(0, self.offset, self.length)
        if 2 <= rows < self.length and self.packed_total % rows == 0:
            block = self.packed_total // rows
            if self.offset % block or self.length % block:
                raise ValueError(
                    f"Row window ({self.offset}, {self.length}) is not aligned "
                    f"to the block size {block} of a {rows}-row scale tensor."
                )
            return loaded_weight.narrow(0, self.offset // block, self.length // block)
        return loaded_weight


def role_sharded_weight_loader(shard_axis: int, tp_rank: int) -> LoaderFunction:
    """``sharded_weight_loader`` with an explicit rank instead of the global
    tensor-parallel rank (head-indexed parameters on a role shard)."""

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        shard_size = param.data.shape[shard_axis]
        loaded_weight = loaded_weight.narrow(shard_axis, tp_rank * shard_size, shard_size)
        return default_weight_loader(param, loaded_weight)

    return loader
