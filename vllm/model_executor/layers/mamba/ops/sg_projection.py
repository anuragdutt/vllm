# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _sg_projection(
    x,
    weight,
    out,
    tokens: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, block)
    w = tl.load(weight + row * cols + k, k < cols, other=0.0).to(tl.float32)
    for t in tl.static_range(tokens):
        v = tl.load(x + t * cols + k, k < cols, other=0.0).to(tl.float32)
        tl.store(out + t * rows + row, tl.sum(w * v, axis=0))


def sg_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Read each weight row once across a small decode batch."""
    rows, cols = weight.shape
    y = x.new_empty((x.shape[0], rows))
    _sg_projection[(rows,)](
        x, weight, y, x.shape[0], rows, cols, triton.next_power_of_2(cols), num_warps=8
    )
    return y
