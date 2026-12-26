# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    get_mamba_branch_group,
    get_mamba_pair_group,
    get_tensor_model_parallel_gate_size,
    get_tensor_model_parallel_ssm_size,
    get_tp_group,
    mamba_branch_ranks,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.ops.sg_projection import sg_projection
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import ParallelConfig


class SGProjectionMethod(UnquantizedLinearMethod):
    """Keep both copies of a split projection cheap to read during decode.

    A checkpoint may contain half-precision weights upcast to FP32. Pack
    only matrices that round-trip exactly. Activations and accumulation
    stay in FP32 for an FP32 model.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        weight = layer.weight
        if (
            current_platform.is_cuda()
            and weight.is_cuda
            and weight.dtype == torch.float32
            and not getattr(weight, "_vllm_is_uva_offloaded", False)
            and not envs.VLLM_BATCH_INVARIANT
        ):
            for dtype in (torch.float16, torch.bfloat16):
                packed = weight.to(dtype)
                if torch.equal(weight, packed.float()):
                    weight.data = packed
                    break

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        weight = layer.weight
        if (
            x.is_cuda
            and current_platform.is_cuda()
            and x.ndim == 2
            and 0 < x.shape[0] <= 4
            and bias is None
            and 512 <= weight.shape[1] <= 8192
            and x.is_contiguous()
            and weight.is_contiguous()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return sg_projection(x, weight)
        if x.dtype != weight.dtype:
            return torch.nn.functional.linear(x, weight.to(x.dtype), bias)
        return super().apply(layer, x, bias)


class MambaSGExchange:
    """Exchange matching gate and scan channels between Mamba branches."""

    @classmethod
    def for_mixer(
        cls, parallel_config: "ParallelConfig", intermediate_size: int, mixer_index: int
    ) -> "MambaSGExchange | None":
        if not parallel_config.enable_sg_parallel:
            return None
        gate_size = parallel_config.tensor_parallel_gate_size
        assert gate_size is not None
        # Consecutive mixers take consecutive *sets* of gate slots. Any
        # prefix of this schedule assigns at most one extra mixer per rank.
        rotation = mixer_index * gate_size if parallel_config.sg_rotate_roles else 0
        return cls(
            intermediate_size,
            rotation=rotation,
            use_custom_projections=parallel_config.sg_custom_projections,
        )

    def __init__(
        self,
        intermediate_size: int,
        *,
        rotation: int = 0,
        use_custom_projections: bool = False,
    ):
        self.use_custom_projections = use_custom_projections
        gate_size = get_tensor_model_parallel_gate_size()
        ssm_size = get_tensor_model_parallel_ssm_size()
        tp_group = get_tp_group()
        tp_size = tp_group.world_size
        rotation %= tp_size
        gate, ssm = mamba_branch_ranks(list(range(tp_size)), gate_size, rotation)
        self.is_gate = tp_group.rank_in_group in gate
        branch, peers = (gate, ssm) if self.is_gate else (ssm, gate)
        self.intermediate_size = intermediate_size
        self.tp_size = len(branch)
        self.tp_rank = branch.index(tp_group.rank_in_group)
        self.branch_group = (
            get_mamba_branch_group(rotation) if self.tp_size > 1 else None
        )
        self.uneven = gate_size != ssm_size
        self.exchange_group = tp_group if self.uneven else get_mamba_pair_group()

        width = intermediate_size // self.tp_size
        start = self.tp_rank * width
        end = start + width
        peer_width = intermediate_size // len(peers)
        self.split_sizes = [0] * tp_size
        for peer_rank, peer in enumerate(peers):
            lo = max(start, peer_rank * peer_width)
            hi = min(end, (peer_rank + 1) * peer_width)
            self.split_sizes[peer] = max(0, hi - lo)

    @staticmethod
    def _reduce(
        group: GroupCoordinator,
        value: torch.Tensor,
        op: torch.distributed.ReduceOp = torch.distributed.ReduceOp.SUM,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # CUDA: the communicator uses the IPC custom all-reduce (SUM and
        # PRODUCT, graph-capturable) when it is enabled for this group and
        # PyNCCL otherwise; both write straight into vLLM's output buffer.
        reduce_with_op = getattr(group.device_communicator, "all_reduce_with_op", None)
        if reduce_with_op is not None:
            return reduce_with_op(value, op, out)
        comm = getattr(group.device_communicator, "pynccl_comm", None)
        if comm is not None and not comm.disabled:
            return comm.all_reduce(value, out_tensor=out, op=op)
        torch.distributed.all_reduce(value, op=op, group=group.device_group)
        if out is not None:
            out.copy_(value)
            return out
        return value

    def reduce(self, value: torch.Tensor) -> torch.Tensor:
        if self.branch_group is None:
            return value
        return self._reduce(self.branch_group, value)

    def make_in_proj(
        self, hidden_size: int, *, bias: bool, prefix: str
    ) -> "MambaSGInputProjection":
        proj = MambaSGInputProjection(
            hidden_size,
            self.intermediate_size,
            is_gate=self.is_gate,
            bias=bias,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            prefix=prefix,
        )
        if self.use_custom_projections:
            proj.quant_method = SGProjectionMethod()
        return proj

    def make_out_proj(
        self, hidden_size: int, *, bias: bool, prefix: str
    ) -> RowParallelLinear:
        proj = RowParallelLinear(
            self.intermediate_size,
            hidden_size,
            bias=bias,
            skip_bias_add=True,
            input_is_parallel=True,
            reduce_results=False,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            prefix=prefix,
        )

        if self.use_custom_projections:
            proj.quant_method = SGProjectionMethod()
        return proj

    def project(
        self,
        local: torch.Tensor,
        output: torch.Tensor,
        out_proj: RowParallelLinear,
        num_tokens: int,
    ) -> None:
        if num_tokens < output.shape[0]:
            local = torch.nn.functional.pad(
                local, (0, 0, 0, output.shape[0] - num_tokens)
            )
        if not self.uneven:
            # The matching SSM and gate shards form a two-rank product.
            # Keep token-major layout all the way through the projection.
            gated = self._reduce(
                self.exchange_group,
                local.contiguous(),
                torch.distributed.ReduceOp.PRODUCT,
            )
        else:
            send = local.T.contiguous()
            recv = torch.empty_like(send)
            torch.distributed.all_to_all_single(
                recv,
                send,
                output_split_sizes=self.split_sizes,
                input_split_sizes=self.split_sizes,
                group=self.exchange_group.device_group,
            )
            gated = recv.mul_(send).T.contiguous()

        # Different shard boundaries introduce different rounding in the
        # branch-local sums. Accumulate those projections in FP32.
        if self.uneven and gated.dtype in (torch.float16, torch.bfloat16):
            if current_platform.is_cuda():
                projected = torch.mm(gated, out_proj.weight.T, out_dtype=torch.float32)
            else:
                projected = torch.nn.functional.linear(
                    gated.float(), out_proj.weight.float()
                )
            bias = out_proj.bias
        else:
            projected, bias = out_proj(gated)
        if self.branch_group is not None:
            dst = output if projected.dtype == output.dtype else None
            projected = self._reduce(self.branch_group, projected, out=dst)
        if bias is not None:
            projected.add_(bias)
        if projected is not output:
            output.copy_(projected)


class MambaSGInputProjection(ColumnParallelLinear):
    """Load one half of the checkpoint's packed [SSM, gate] input projection."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, *, is_gate: bool, **kwargs
    ):
        self.is_gate = is_gate
        super().__init__(hidden_size, intermediate_size, **kwargs)

    def _branch_weight(self, loaded_weight: torch.Tensor) -> torch.Tensor:
        if loaded_weight.shape[0] == 2 * self.output_size:
            offset = self.output_size if self.is_gate else 0
            return loaded_weight.narrow(0, offset, self.output_size)
        return loaded_weight

    def weight_loader(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        super().weight_loader(param, self._branch_weight(loaded_weight))

    def weight_loader_v2(
        self, param: BasevLLMParameter, loaded_weight: torch.Tensor
    ) -> None:
        super().weight_loader_v2(param, self._branch_weight(loaded_weight))
