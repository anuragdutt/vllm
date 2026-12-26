# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom (IPC) all-reduce for the SSM/gate split: PRODUCT reduction and use by the
split's pair and role process groups, eagerly and inside CUDA graphs.

Two layers of coverage:

* ``test_custom_allreduce_product`` (2 GPUs): the kernel itself on a 2-rank group,
  SUM and PRODUCT, fp16/fp32, eager and graph-captured, against torch.distributed.
* ``test_sg_groups_use_custom_allreduce`` (4 GPUs): a 2+2 split initialised through
  ``initialize_model_parallel``; the pair group's PRODUCT join and the role group's
  SUM go through ``MambaSGExchange._reduce`` and must (a) use the custom kernel when
  the GPUs are peer-accessible, (b) match torch.distributed, (c) replay correctly
  from a CUDA graph (graph buffers registered through ``graph_capture``).

Workers are spawned with torch.multiprocessing (no ray needed). Run with
``pytest tests/distributed/test_sg_custom_all_reduce.py -x -s``.
"""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed import ReduceOp

from vllm import _custom_ops as ops
from vllm.utils.network_utils import get_open_port

ATOL = 2e-3
RTOL = 2e-3


def _reference(value: torch.Tensor, op: ReduceOp, group) -> torch.Tensor:
    ref = value.float().clone()
    dist.all_reduce(ref, op=op, group=group)
    return ref


def _check(result: torch.Tensor, reference: torch.Tensor, what: str) -> None:
    torch.testing.assert_close(result.float(), reference, atol=ATOL, rtol=RTOL, msg=what)


# ---------------------------------------------------------------------------
# 1. the kernel: PRODUCT on a 2-rank group (CustomAllreduce used directly)
# ---------------------------------------------------------------------------
def _primitive_worker(rank: int, world: int, port: int, out_dir: str) -> None:
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank
    )
    gloo = dist.new_group(list(range(world)), backend="gloo")
    fa = CustomAllreduce(group=gloo, device=rank)
    info = {"enabled": not fa.disabled}
    if fa.disabled:
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(info))
        dist.destroy_process_group()
        return

    torch.manual_seed(100 + rank)
    for dtype in (torch.float16, torch.float32):
        for numel in (1024, 8 * 2560, 3 * 4096 + 8):
            x = torch.rand(numel, device="cuda", dtype=dtype) + 0.5
            # eager, PRODUCT and SUM
            prod = fa.all_reduce(x, registered=False, reduce_op=ops.REDUCE_OP_PRODUCT)
            _check(prod, _reference(x, ReduceOp.PRODUCT, dist.group.WORLD), "eager product")
            summ = fa.all_reduce(x, registered=False, reduce_op=ops.REDUCE_OP_SUM)
            _check(summ, _reference(x, ReduceOp.SUM, dist.group.WORLD), "eager sum")
            # out= path
            out = torch.empty_like(x)
            got = fa.all_reduce(x, out=out, registered=False, reduce_op=ops.REDUCE_OP_PRODUCT)
            assert got is out
            _check(out, _reference(x, ReduceOp.PRODUCT, dist.group.WORLD), "eager product into out")
        # graph-captured PRODUCT: the input address is registered at capture exit
        x = torch.rand(8 * 2560, device="cuda", dtype=dtype) + 0.5
        with fa.capture():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = fa.custom_all_reduce(x, reduce_op=ops.REDUCE_OP_PRODUCT)
        assert y is not None
        x.copy_(torch.rand_like(x) + 0.5)
        graph.replay()
        torch.cuda.synchronize()
        _check(y, _reference(x, ReduceOp.PRODUCT, dist.group.WORLD), "graph product")
    info["ok"] = True
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps(info))
    fa.close()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.skipif(
    not ops.custom_ar_supports_reduce_op(),
    reason="compiled custom all-reduce has no reduce_op argument (rebuild the kernels)",
)
def test_custom_allreduce_product(tmp_path):
    mp.spawn(_primitive_worker, args=(2, get_open_port(), str(tmp_path)), nprocs=2, join=True)
    infos = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(2)]
    if not all(i["enabled"] for i in infos):
        pytest.skip("custom all-reduce disabled on this machine (no P2P)")
    assert all(i.get("ok") for i in infos)


# ---------------------------------------------------------------------------
# 2. the split's groups: pair PRODUCT join + role SUM through the exchange
# ---------------------------------------------------------------------------
def _sg_worker(rank: int, world: int, port: int, rotate: bool, out_dir: str) -> None:
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_mamba_branch_group,
        get_mamba_pair_group,
        get_sg_parallel_groups,
        graph_capture,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.mamba.mamba_sg import MambaSGExchange

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    parallel_config = ParallelConfig(
        tensor_parallel_size=world,
        enable_sg_parallel=True,
        tensor_parallel_ssm_size=world // 2,
        tensor_parallel_gate_size=world // 2,
        sg_rotate_roles=rotate,
    )
    with set_current_vllm_config(VllmConfig(parallel_config=parallel_config)):
        init_distributed_environment(world, rank, f"tcp://127.0.0.1:{port}", rank, "nccl")
        initialize_model_parallel(tensor_model_parallel_size=world)
        pair = get_mamba_pair_group()
        branch = get_mamba_branch_group(0)
        assert len(get_sg_parallel_groups()) == 2, get_sg_parallel_groups()

        def custom_enabled(group) -> bool:
            ca = getattr(group.device_communicator, "ca_comm", None)
            return ca is not None and not ca.disabled

        info = {
            "pair_ranks": pair.ranks,
            "branch_ranks": branch.ranks,
            "pair_custom": custom_enabled(pair),
            "branch_custom": custom_enabled(branch),
            "p2p_pair": torch.cuda.can_device_access_peer(pair.ranks[0], pair.ranks[1]),
            "p2p_branch": torch.cuda.can_device_access_peer(branch.ranks[0], branch.ranks[1]),
        }

        # Forbid PyNCCL while the custom kernel is expected, so a silent fallback fails.
        patched = []
        for group in (pair, branch):
            if custom_enabled(group):
                comm = group.device_communicator.pynccl_comm

                def _forbidden(*args, _name=group.unique_name, **kwargs):
                    raise AssertionError(f"PyNCCL used although custom all-reduce is enabled for {_name}")

                patched.append((comm, comm.all_reduce))
                comm.all_reduce = _forbidden
        try:
            torch.manual_seed(200 + rank)
            # eager: [T, C] fp16 as the exchange produces
            x = torch.rand(8, 2560, device=device, dtype=torch.float16) + 0.5
            joined = MambaSGExchange._reduce(pair, x.clone(), ReduceOp.PRODUCT)
            _check(joined, _reference(x, ReduceOp.PRODUCT, pair.device_group), "eager pair product")
            out = torch.empty_like(x)
            summed = MambaSGExchange._reduce(branch, x.clone(), ReduceOp.SUM, out=out)
            assert summed is out
            _check(out, _reference(x, ReduceOp.SUM, branch.device_group), "eager role sum into out")

            # graph: join then role sum, replayed with fresh inputs
            xg = torch.rand(64, 2560, device=device, dtype=torch.float16) + 0.5
            outg = torch.empty_like(xg)
            with graph_capture(device=device) as ctx:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=ctx.stream):
                    yg = MambaSGExchange._reduce(pair, xg, ReduceOp.PRODUCT)
                    zg = MambaSGExchange._reduce(branch, yg, ReduceOp.SUM, out=outg)
            assert zg is outg
            xg.copy_(torch.rand_like(xg) + 0.5)
            graph.replay()
            torch.cuda.synchronize()
            ref_join = _reference(xg, ReduceOp.PRODUCT, pair.device_group)
            _check(yg, ref_join, "graph pair product")
            ref_sum = ref_join.to(torch.float16).float().clone()
            dist.all_reduce(ref_sum, op=ReduceOp.SUM, group=branch.device_group)
            _check(outg, ref_sum, "graph role sum")
            info["ok"] = True
        finally:
            for comm, original in patched:
                comm.all_reduce = original
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(info))
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
@pytest.mark.skipif(
    not ops.custom_ar_supports_reduce_op(),
    reason="compiled custom all-reduce has no reduce_op argument (rebuild the kernels)",
)
@pytest.mark.parametrize("rotate", [False, True])
def test_sg_groups_use_custom_allreduce(tmp_path, rotate):
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    mp.spawn(_sg_worker, args=(4, get_open_port(), rotate, str(tmp_path)), nprocs=4, join=True)
    infos = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(4)]
    assert all(i.get("ok") for i in infos), infos
    for info in infos:
        # peer-accessible pairs must run on the custom kernel (NVLink/P2P boxes)
        assert info["pair_custom"] == info["p2p_pair"], info
        assert info["branch_custom"] == info["p2p_branch"], info
