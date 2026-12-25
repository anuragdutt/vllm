# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SSM/gate split adapters for ``MambaMixer2`` (Nemotron-H and friends).

Stock dataflow: ``in_proj`` packs ``[z | x | B | C | dt]``; the recurrence op
``mamba_mixer2`` consumes everything but ``z`` and writes the ungated scan
output ``y``; then ``norm(y, z)`` forms ``y * silu(z)`` and the grouped RMS
statistic, and ``out_proj`` reduces over TP.

Split: the SSM role owns the op input minus ``z`` (role-sharded by heads),
the gate role owns ``z``; the pair PRODUCT join yields ``y * silu(z)`` on
both roles, each applies the gate-less grouped norm on its shard and an
``out_proj`` shard, and the role group SUMs the block output.
"""

from __future__ import annotations

import torch
from torch import nn

from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.sg.core import SGExchange, SGGateMixerBase
from vllm.model_executor.layers.mamba.sg.shards import (
    RowWindow,
    role_sharded_weight_loader,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import _encode_layer_name


class SGGroupedRMSNorm(nn.Module):
    """``Mixer2RMSNormGated`` without the gate, on a role shard of the channels.

    The input is already ``y * silu(z)``. Every role shard holds whole groups
    (``n_groups % role_size == 0``), so the statistic needs no collective.
    Mirrors the stock native path: fp32 statistic, ``weight * x`` in the
    input dtype.
    """

    def __init__(
        self,
        full_hidden_size: int,
        full_n_groups: int,
        use_rms_norm: bool,
        eps: float,
        *,
        tp_size: int,
        tp_rank: int,
    ):
        super().__init__()
        if full_n_groups <= 1 or full_n_groups % tp_size:
            raise ValueError(
                "SG parallelism on Mamba-2 requires n_groups > 1 and "
                f"n_groups ({full_n_groups}) % role_size ({tp_size}) == 0"
            )
        self.group_size = full_hidden_size // full_n_groups
        self.per_rank_hidden_size = full_hidden_size // tp_size
        self.variance_epsilon = eps
        self.use_rms_norm = use_rms_norm
        if use_rms_norm:
            self.weight = nn.Parameter(torch.ones(self.per_rank_hidden_size))
            set_weight_attrs(
                self.weight, {"weight_loader": role_sharded_weight_loader(0, tp_rank)}
            )
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_rms_norm:
            return x
        input_dtype = x.dtype
        x32 = x.to(torch.float32)
        *prefix_dims, hidden_dim = x32.shape
        grouped = x32.view(*prefix_dims, hidden_dim // self.group_size, self.group_size)
        variance = grouped.pow(2).mean(-1, keepdim=True)
        grouped = grouped * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * grouped.view(*prefix_dims, hidden_dim).to(input_dtype)


@PluggableLayer.register("mamba_mixer2_sg")
class MambaMixer2SG(MambaMixer2):
    """SSM role: the stock mixer with role TP and no ``z`` chunk."""

    def __init__(self, *args, sg_exchange: SGExchange, **kwargs):
        # nn.Module.__setattr__ needs Module.__init__ first; the exchange is a
        # plain object that the factory methods below read during super().__init__.
        object.__setattr__(self, "sg_exchange", sg_exchange)
        super().__init__(
            *args, tp_size=sg_exchange.tp_size, tp_rank=sg_exchange.tp_rank, **kwargs
        )
        self.z_offset = 0  # the role projection carries no z chunk

    def _make_in_proj(self, hidden_size, intermediate_size, use_bias, quant_config, prefix):
        gn = self.groups_ssm_state_size
        return self.sg_exchange.make_column_proj(
            hidden_size,
            [intermediate_size, gn, gn, self.num_heads],
            bias=use_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
            row_window=RowWindow(
                offset=intermediate_size,
                length=intermediate_size + 2 * gn + self.num_heads,
                packed_total=2 * intermediate_size + 2 * gn + self.num_heads,
            ),
        )

    def _make_out_proj(self, hidden_size, intermediate_size, use_bias, quant_config, prefix):
        return self.sg_exchange.make_row_proj(
            intermediate_size,
            hidden_size,
            bias=use_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

    def _make_norm(self, intermediate_size, n_groups, use_rms_norm, eps):
        return SGGroupedRMSNorm(
            intermediate_size,
            n_groups,
            use_rms_norm,
            eps,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
        )

    def forward(self, hidden_states: torch.Tensor, mup_vector: torch.Tensor | None = None):
        assert mup_vector is None, "mup_vector is not supported with SG parallelism"
        projected_states, _ = self.in_proj(hidden_states)
        # Zero tail: rows beyond the actual tokens enter the PRODUCT all-reduce.
        ssm_output = torch.zeros(
            (hidden_states.shape[0], self.tped_intermediate_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.mamba_mixer2(
            projected_states, ssm_output, _encode_layer_name(self.prefix)
        )
        output = torch.empty_like(hidden_states)
        torch.ops.vllm.sg_join_project(ssm_output, output, _encode_layer_name(self.prefix))
        return output

    def sg_tail(self, local: torch.Tensor, output: torch.Tensor) -> None:
        self.sg_exchange.tail(local, output, self.out_proj, post_join=self.norm)


@PluggableLayer.register("mamba_mixer2_gate")
class MambaMixer2Gate(SGGateMixerBase):
    """Gate role: ``z`` shard of ``in_proj``, the grouped norm, an ``out_proj`` shard."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        ssm_state_size: int,
        n_groups: int,
        num_heads: int,
        use_bias: bool,
        use_rms_norm: bool,
        rms_norm_eps: float,
        quant_config,
        prefix: str,
        sg_exchange: SGExchange,
    ):
        super().__init__(prefix=prefix, sg_exchange=sg_exchange)
        gn = n_groups * ssm_state_size
        self.in_proj = sg_exchange.make_column_proj(
            hidden_size,
            [intermediate_size],
            bias=use_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
            row_window=RowWindow(
                offset=0,
                length=intermediate_size,
                packed_total=2 * intermediate_size + 2 * gn + num_heads,
            ),
        )
        self.norm = SGGroupedRMSNorm(
            intermediate_size,
            n_groups,
            use_rms_norm,
            rms_norm_eps,
            tp_size=sg_exchange.tp_size,
            tp_rank=sg_exchange.tp_rank,
        )
        self.out_proj = sg_exchange.make_row_proj(
            intermediate_size,
            hidden_size,
            bias=use_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

    def forward(self, hidden_states: torch.Tensor, mup_vector: torch.Tensor | None = None):
        assert mup_vector is None, "mup_vector is not supported with SG parallelism"
        z, _ = self.in_proj(hidden_states)
        # Stock applies silu to the gate in fp32 (Mixer2RMSNormGated.forward_native).
        z = torch.nn.functional.silu(z.to(torch.float32)).to(hidden_states.dtype)
        output = torch.empty_like(hidden_states)
        self.join_project(z, output)
        return output

    def sg_tail(self, local: torch.Tensor, output: torch.Tensor) -> None:
        self.sg_exchange.tail(local, output, self.out_proj, post_join=self.norm)


def make_mamba2_mixer(*, sg_exchange: SGExchange | None = None, **kwargs):
    """Stock ``MambaMixer2`` when SG is off, else the mixer for this rank's role."""
    if sg_exchange is None:
        return MambaMixer2(**kwargs)
    if sg_exchange.is_gate:
        return MambaMixer2Gate(
            hidden_size=kwargs["hidden_size"],
            intermediate_size=kwargs["intermediate_size"],
            ssm_state_size=kwargs["ssm_state_size"],
            n_groups=kwargs.get("n_groups", 1),
            num_heads=kwargs.get("num_heads", 128),
            use_bias=kwargs["use_bias"],
            use_rms_norm=kwargs.get("use_rms_norm", True),
            rms_norm_eps=kwargs.get("rms_norm_eps", 1e-5),
            quant_config=kwargs.get("quant_config"),
            prefix=kwargs["prefix"],
            sg_exchange=sg_exchange,
        )
    return MambaMixer2SG(sg_exchange=sg_exchange, **kwargs)
