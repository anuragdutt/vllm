# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixer-agnostic SG exchange for gate-after-recurrence mixers (Mamba-2, GDN).

``SGExchange`` keeps the role geometry of the Mamba-1 ``MambaSGExchange``
(equal gate/SSM groups, per-mixer rotation, pair groups) and adds the three
operations the new families need: ``join`` (pair PRODUCT of ``y`` and
``silu(z)``), ``role_reduce`` (SUM of the ``out_proj`` partials inside the
role group) and ``tail`` (join -> optional post-join -> out_proj -> reduce).
The join runs inside the custom op ``vllm::sg_join_project`` so that, like
the recurrence ops, it splits the compiled graph and its collectives stay
eager in piecewise mode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.distributed import ReduceOp

from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.mamba_sg import MambaSGExchange
from vllm.model_executor.layers.mamba.sg.shards import RowWindow, ShardMap
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

if TYPE_CHECKING:
    from vllm.config import ParallelConfig
    from vllm.model_executor.layers.quantization import QuantizationConfig


class SGMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged column projection whose checkpoint tensors are first narrowed to a
    row window (packed ``in_proj`` tensors) and/or whose stacked shard ids are
    remapped (``in_proj_z`` arrives as shard 3 of ``in_proj_qkvz``).

    All three loader entry points are covered: the per-parameter
    ``weight_loader`` / ``weight_loader_v2`` (model-level ``load_weights`` that
    index ``params_dict``) and the layer's own ``load_weights`` (used by
    ``AutoWeightsLoader``), which validates the shard id before it reaches the
    parameter loaders.
    """

    def __init__(
        self,
        *args,
        row_window: RowWindow | None = None,
        shard_remap: dict[int, int] | None = None,
        **kwargs,
    ):
        object.__setattr__(self, "_sg_row_window", row_window)
        object.__setattr__(self, "_sg_shard_remap", dict(shard_remap or {}))
        object.__setattr__(self, "_sg_loading", False)
        super().__init__(*args, **kwargs)

    def _sg_adjust(self, loaded_weight: torch.Tensor, loaded_shard_id):
        if self._sg_loading:  # nested call from the merged loader's own chunking
            return loaded_weight, loaded_shard_id
        if self._sg_row_window is not None:
            loaded_weight = self._sg_row_window.narrow(loaded_weight)
        if isinstance(loaded_shard_id, int) and loaded_shard_id in self._sg_shard_remap:
            loaded_shard_id = self._sg_shard_remap[loaded_shard_id]
        return loaded_weight, loaded_shard_id

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None):
        loaded_weight, loaded_shard_id = self._sg_adjust(loaded_weight, loaded_shard_id)
        nested = self._sg_loading
        self._sg_loading = True
        try:
            return super().weight_loader(param, loaded_weight, loaded_shard_id)
        finally:
            self._sg_loading = nested

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None):
        loaded_weight, loaded_shard_id = self._sg_adjust(loaded_weight, loaded_shard_id)
        nested = self._sg_loading
        self._sg_loading = True
        try:
            return super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        finally:
            self._sg_loading = nested

    def load_weights(self, weights):
        def adjusted():
            for name, loaded_weight in weights:
                shard_id = getattr(loaded_weight, "shard_id", None)
                new_weight, new_shard_id = self._sg_adjust(loaded_weight, shard_id)
                if new_shard_id is not None and (
                    new_weight is not loaded_weight or new_shard_id != shard_id
                ):
                    new_weight = new_weight.view_as(new_weight)  # own object for the attribute
                    new_weight.shard_id = new_shard_id
                yield name, new_weight

        return super().load_weights(adjusted())


class SGExchange(MambaSGExchange):
    """Role geometry plus join / role reduce for equal SSM and gate groups."""

    @classmethod
    def for_mixer(  # type: ignore[override]
        cls,
        parallel_config: "ParallelConfig",
        shard_map: ShardMap,
        mixer_index: int,
    ) -> "SGExchange | None":
        if not parallel_config.enable_sg_parallel:
            return None
        gate_size = parallel_config.tensor_parallel_gate_size
        assert gate_size is not None
        # Same schedule as the Mamba-1 exchange: consecutive mixers take
        # consecutive sets of gate slots; for equal roles this alternates.
        rotation = mixer_index * gate_size if parallel_config.sg_rotate_roles else 0
        return cls(shard_map, rotation=rotation)

    def __init__(self, shard_map: ShardMap, *, rotation: int = 0):
        super().__init__(shard_map.total, rotation=rotation, use_custom_projections=False)
        if self.uneven:
            raise ValueError(
                "SG parallelism for Mamba-2 and GDN mixers requires equal role "
                "sizes (1+1, 2+2, 4+4)."
            )
        if not shard_map.admits(self.tp_size):
            raise ValueError(
                f"The gated axis ({shard_map.total} channels, unit {shard_map.unit}, "
                f"bundle {shard_map.bundle}) cannot be cut into {self.tp_size} role shards."
            )
        self.shard_map = shard_map

    # -- geometry aliases -------------------------------------------------
    @property
    def role_size(self) -> int:
        return self.tp_size

    @property
    def role_rank(self) -> int:
        return self.tp_rank

    # -- collectives --------------------------------------------------------
    def join(self, local: torch.Tensor) -> torch.Tensor:
        """Pair PRODUCT all-reduce of ``[T_pad, U/R]``: both ranks of the pair
        return ``y * silu(z)`` for their shard of the gated axis."""
        return self._reduce(self.exchange_group, local.contiguous(), ReduceOp.PRODUCT)

    def role_reduce(
        self, partial: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """SUM of the ``out_proj`` partials inside the role group (no-op at R == 1)."""
        if self.branch_group is None:
            if out is not None and out is not partial:
                out.copy_(partial)
                return out
            return partial
        return self._reduce(self.branch_group, partial, out=out)

    def tail(
        self,
        local: torch.Tensor,
        output: torch.Tensor,
        out_proj: RowParallelLinear,
        *,
        post_join=None,
    ) -> None:
        """join -> post_join -> out_proj -> role reduce (into ``output``) -> + bias."""
        num_tokens = local.shape[0]
        if num_tokens < output.shape[0]:
            local = F.pad(local, (0, 0, 0, output.shape[0] - num_tokens))
        gated = self.join(local)
        if post_join is not None:
            gated = post_join(gated)
        projected, bias = out_proj(gated)
        if self.branch_group is not None:
            dst = output if projected.dtype == output.dtype else None
            projected = self._reduce(self.branch_group, projected, out=dst)
        if bias is not None:
            projected = projected.add_(bias) if projected is output else projected + bias
        if projected is not output:
            output.copy_(projected)

    # -- projection factories ----------------------------------------------
    def make_column_proj(
        self,
        input_size: int,
        output_sizes: list[int],
        *,
        bias: bool,
        quant_config: "QuantizationConfig | None",
        prefix: str,
        row_window: RowWindow | None = None,
        shard_remap: dict[int, int] | None = None,
    ) -> MergedColumnParallelLinear:
        return SGMergedColumnParallelLinear(
            input_size,
            output_sizes,
            bias=bias,
            quant_config=quant_config,
            prefix=prefix,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            row_window=row_window,
            shard_remap=shard_remap,
        )

    def make_row_proj(
        self,
        input_size: int,
        output_size: int,
        *,
        bias: bool,
        quant_config: "QuantizationConfig | None",
        prefix: str,
    ) -> RowParallelLinear:
        return RowParallelLinear(
            input_size,
            output_size,
            bias=bias,
            skip_bias_add=True,
            input_is_parallel=True,
            reduce_results=False,
            quant_config=quant_config,
            prefix=prefix,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
        )


class SGGateMixerBase(PluggableLayer):
    """Gate-role mixer: holds the ``z`` projection shard, the post-join norm
    (if any) and an ``out_proj`` shard; no recurrence, no cache spec."""

    def __init__(self, *, prefix: str, sg_exchange: SGExchange):
        super().__init__()
        self.prefix = prefix
        self.sg_exchange = sg_exchange
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def sg_tail(self, local: torch.Tensor, output: torch.Tensor) -> None:
        raise NotImplementedError

    def join_project(self, local: torch.Tensor, output: torch.Tensor) -> None:
        torch.ops.vllm.sg_join_project(local, output, _encode_layer_name(self.prefix))


def sg_join_project(
    local: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    layer.sg_tail(local, output)


def sg_join_project_fake(
    local: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    return


direct_register_custom_op(
    op_name="sg_join_project",
    op_func=sg_join_project,
    mutates_args=["output"],
    fake_impl=sg_join_project_fake,
)
