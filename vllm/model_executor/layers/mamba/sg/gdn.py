# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SSM/gate split adapters for Qwen's gated delta net (Qwen3.5).

Stock dataflow (non-interleaved layout): ``in_proj_qkvz`` packs
``[q | k | v | z]``; the op ``qwen_gdn_attention_core`` consumes ``q, k, v``
(plus ``b, a`` from ``in_proj_ba``) and writes the ungated output ``y``; then
``norm(y) * silu(z)`` per value head (norm before gate) and ``out_proj``.

Split: the SSM role owns ``q, k, v, b, a``, conv, recurrence, states and the
per-head norm; the gate role owns ``z``. The SSM rank normalises ``y``
first (exactly the stock order), the pair PRODUCT join multiplies in
``silu(z)`` from the gate rank, each role applies an ``out_proj`` shard and
the role group SUMs the block output.
"""

from __future__ import annotations

import torch

from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.sg.core import SGExchange, SGGateMixerBase
from vllm.utils.torch_utils import _encode_layer_name


@PluggableLayer.register("qwen_gdn_attention_sg")
class QwenGDNAttentionSG(QwenGatedDeltaNetAttention):
    """SSM role: the stock layer with role TP and no ``z`` chunk."""

    def __init__(
        self,
        config,
        vllm_config,
        prefix: str = "",
        gqa_interleaved_layout: bool = False,
        reduce_results: bool = True,
        *,
        sg_exchange: SGExchange,
    ) -> None:
        if gqa_interleaved_layout:
            raise ValueError("SG parallelism supports the Qwen3.5 (non-interleaved) GDN layout only.")
        object.__setattr__(self, "sg_exchange", sg_exchange)
        super().__init__(
            config,
            vllm_config,
            prefix,
            gqa_interleaved_layout=False,
            reduce_results=False,
            tp_size=sg_exchange.tp_size,
            tp_rank=sg_exchange.tp_rank,
        )
        if self._forward_method != self.forward_cuda:
            raise NotImplementedError("SG parallelism for GDN mixers is CUDA-only.")

    def create_qkvz_proj(self, hidden_size, key_dim, value_dim, quant_config, prefix):
        # [q | k | v] only; the gate rank holds z. The checkpoint's in_proj_qkv
        # arrives with the stacked shard ids (0, 1, 2) and in_proj_z (3) is
        # filtered out by the model loader.
        return self.sg_exchange.make_column_proj(
            hidden_size,
            [key_dim, key_dim, value_dim],
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def _make_out_proj(self, reduce_results: bool, prefix: str):
        return self.sg_exchange.make_row_proj(
            self.value_dim,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.out_proj",
        )

    def forward_cuda(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        mixed_qkv, _ = self.in_proj_qkvz(hidden_states)  # [T_pad, (2K + V) / R]
        ba, _ = self.in_proj_ba(hidden_states)
        b, a = self.split_ba(ba)
        b = b.contiguous()
        a = a.contiguous()
        # Zero-initialised like stock; rows beyond the actual tokens enter the join.
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv, b, a, core_attn_out, layer_name=_encode_layer_name(self.prefix)
        )
        # norm before gate: the statistic never sees z, so it is local to this role
        normed = self.norm(core_attn_out.reshape(-1, self.head_v_dim), None)
        normed = normed.reshape(num_tokens, -1)
        output = torch.empty_like(hidden_states)
        torch.ops.vllm.sg_join_project(normed, output, _encode_layer_name(self.prefix))
        return output

    def sg_tail(self, local: torch.Tensor, output: torch.Tensor) -> None:
        self.sg_exchange.tail(local, output, self.out_proj)


@PluggableLayer.register("qwen_gdn_gate")
class QwenGDNGate(SGGateMixerBase):
    """Gate role: the ``z`` shard of ``in_proj_qkvz`` and an ``out_proj`` shard."""

    def __init__(self, config, vllm_config, prefix: str, *, sg_exchange: SGExchange):
        super().__init__(prefix=prefix, sg_exchange=sg_exchange)
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        quant_config = vllm_config.quant_config
        # Keeps the stock parameter name so the mapper, packed_modules_mapping
        # and quantisation exclusions resolve as under TP; in_proj_z arrives as
        # stacked shard 3 and is remapped to this projection's only shard.
        self.in_proj_qkvz = sg_exchange.make_column_proj(
            config.hidden_size,
            [value_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj_qkvz",
            shard_remap={3: 0},
        )
        self.out_proj = sg_exchange.make_row_proj(
            value_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        gate = getattr(config, "output_gate_type", "silu")
        self.gate_activation = "silu" if gate in ("silu", "swish") else gate
        if self.gate_activation not in ("silu", "sigmoid"):
            raise ValueError(f"unsupported GDN output gate {gate!r}")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        z, _ = self.in_proj_qkvz(hidden_states)
        z32 = z.to(torch.float32)
        gate = (
            torch.nn.functional.silu(z32)
            if self.gate_activation == "silu"
            else torch.sigmoid(z32)
        ).to(hidden_states.dtype)
        output = torch.empty_like(hidden_states)
        self.join_project(gate, output)
        return output

    def sg_tail(self, local: torch.Tensor, output: torch.Tensor) -> None:
        self.sg_exchange.tail(local, output, self.out_proj)


def make_gdn_mixer(
    *,
    config,
    vllm_config,
    prefix: str,
    gqa_interleaved_layout: bool = False,
    reduce_results: bool = True,
    sg_exchange: SGExchange | None = None,
):
    """Stock ``QwenGatedDeltaNetAttention`` when SG is off, else the role's mixer."""
    if sg_exchange is None:
        return QwenGatedDeltaNetAttention(
            config=config,
            vllm_config=vllm_config,
            prefix=prefix,
            gqa_interleaved_layout=gqa_interleaved_layout,
            reduce_results=reduce_results,
        )
    if sg_exchange.is_gate:
        return QwenGDNGate(config, vllm_config, prefix, sg_exchange=sg_exchange)
    return QwenGDNAttentionSG(
        config,
        vllm_config,
        prefix,
        gqa_interleaved_layout=gqa_interleaved_layout,
        reduce_results=reduce_results,
        sg_exchange=sg_exchange,
    )
