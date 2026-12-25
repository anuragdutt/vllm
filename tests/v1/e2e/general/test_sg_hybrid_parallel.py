# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SSM/gate split for Mamba-2 hybrids (Nemotron-H): geometry and logit parity."""

import json
from types import SimpleNamespace

import pytest
import torch

from vllm import SamplingParams
from vllm.config import ParallelConfig
from vllm.distributed import parallel_state
from vllm.model_executor.layers.mamba.sg.registry import sg_family_for
from vllm.model_executor.layers.mamba.sg.shards import RowWindow, ShardMap
from vllm.platforms import current_platform

from ....utils import multi_gpu_test
from .test_mamba_sg_parallel import MambaCacheLayout, assert_matching_logits

NEMOTRON_DIMS = dict(mamba_num_heads=64, mamba_head_dim=64, n_groups=8)  # Nemotron 3 Nano


def _nemotron_shard_map(num_heads=64, head_dim=64, n_groups=8) -> ShardMap:
    return ShardMap(total=num_heads * head_dim, unit=head_dim, bundle=num_heads // n_groups)


# --------------------------------------------------------------------------- CPU


def test_shard_map_admission_tables():
    nano = _nemotron_shard_map()  # I = 4096, 64 heads, 8 groups
    assert [r for r in range(1, 17) if nano.admits(r)] == [1, 2, 4, 8]
    four_groups = _nemotron_shard_map(n_groups=4)
    assert [r for r in range(1, 17) if four_groups.admits(r)] == [1, 2, 4]
    gdn = ShardMap(total=32 * 128, unit=128, bundle=2)  # Qwen3.5: 32 v-heads, 16 k-heads
    assert [r for r in range(1, 17) if gdn.admits(r)] == [1, 2, 4, 8, 16]
    assert nano.width(2) == 2048 and nano.slice(2, 1) == slice(2048, 4096)


def test_row_window_narrowing_rules():
    i, gn, nh, h = 128, 64, 8, 32
    packed = 2 * i + 2 * gn + nh
    weight = torch.arange(packed * h, dtype=torch.float32).view(packed, h)
    gate = RowWindow(offset=0, length=i, packed_total=packed)
    ssm = RowWindow(offset=i, length=i + 2 * gn + nh, packed_total=packed)
    assert torch.equal(gate.narrow(weight), weight[:i])
    assert torch.equal(ssm.narrow(weight), weight[i:])
    bias = torch.arange(packed, dtype=torch.float32)
    assert torch.equal(ssm.narrow(bias), bias[i:])
    # block-quantised scales: packed / block rows, windowed in blocks
    block = 8
    scales = torch.arange(packed // block, dtype=torch.float32).view(-1, 1)
    assert torch.equal(gate.narrow(scales), scales[: i // block])
    assert torch.equal(ssm.narrow(scales), scales[i // block :])
    # pass-through: scalar scale, already-narrowed tensor
    assert gate.narrow(torch.tensor(0.5)).item() == 0.5
    assert torch.equal(gate.narrow(weight[:i]), weight[:i])
    with pytest.raises(ValueError):
        RowWindow(offset=3, length=i, packed_total=packed).narrow(scales)


def _fake_parallel_state(monkeypatch, tp_size, gate_size, rotate=True):
    from vllm import config

    parallel_config = ParallelConfig(
        tensor_parallel_size=tp_size,
        enable_sg_parallel=True,
        sg_rotate_roles=rotate,
        tensor_parallel_gate_size=gate_size,
        tensor_parallel_ssm_size=tp_size - gate_size,
        distributed_executor_backend="mp",
    )
    monkeypatch.setattr(
        config,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=parallel_config),
    )
    tp_group = SimpleNamespace(world_size=tp_size, rank_in_group=0, device_group=None)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(
        parallel_state, "_MAMBA_BRANCH_GROUPS", dict.fromkeys(range(tp_size), tp_group)
    )
    monkeypatch.setattr(parallel_state, "_MAMBA_PAIR", tp_group)
    return parallel_config, tp_group


@pytest.mark.parametrize(("tp_size", "gate_size"), [(2, 1), (4, 2), (8, 4)])
def test_sg_exchange_geometry_equal_roles(monkeypatch, tp_size, gate_size):
    from vllm.model_executor.layers.mamba.sg.core import SGExchange

    parallel_config, tp_group = _fake_parallel_state(monkeypatch, tp_size, gate_size)
    shard_map = _nemotron_shard_map()
    role = gate_size
    ssm_layers = [[] for _ in range(tp_size)]
    for mixer in range(6):
        exchanges = []
        for rank in range(tp_size):
            tp_group.rank_in_group = rank
            exchanges.append(SGExchange.for_mixer(parallel_config, shard_map, mixer))
        for rank, exchange in enumerate(exchanges):
            assert exchange.tp_size == role
            assert exchange.tp_rank == rank % role  # logical role rank
            partner = exchanges[(rank + role) % tp_size]
            assert partner.is_gate != exchange.is_gate
            assert partner.tp_rank == exchange.tp_rank  # same gated-axis shard
            assert exchange.shard_map.slice(role, exchange.tp_rank) == slice(
                exchange.tp_rank * 4096 // role, (exchange.tp_rank + 1) * 4096 // role
            )
            if not exchange.is_gate:
                ssm_layers[rank].append(mixer)
        # even mixers: ranks [role, 2*role) run the SSM; odd mixers: ranks [0, role)
        ssm_ranks = [r for r, e in enumerate(exchanges) if not e.is_gate]
        assert ssm_ranks == (
            list(range(role, tp_size)) if mixer % 2 == 0 else list(range(role))
        )
    assert all(len(layers) == 3 for layers in ssm_layers)


def test_sg_exchange_rejects_uneven_roles_and_bad_shards(monkeypatch):
    from vllm.model_executor.layers.mamba.sg.core import SGExchange

    parallel_config, _ = _fake_parallel_state(monkeypatch, 4, 1, rotate=False)
    with pytest.raises(ValueError, match="equal role sizes"):
        SGExchange.for_mixer(parallel_config, _nemotron_shard_map(), 0)
    parallel_config, _ = _fake_parallel_state(monkeypatch, 8, 4, rotate=False)
    with pytest.raises(ValueError, match="cannot be cut"):
        SGExchange.for_mixer(parallel_config, _nemotron_shard_map(n_groups=2), 0)


def test_registry_families():
    nemotron = sg_family_for(SimpleNamespace(architectures=["NemotronHForCausalLM"]))
    assert nemotron is not None and nemotron.name == "mamba2" and nemotron.equal_roles
    cfg = SimpleNamespace(hybrid_override_pattern="ME*M-M", **NEMOTRON_DIMS)
    assert nemotron.mixer_layers(cfg) == [0, 3, 5]
    assert nemotron.shard_map(cfg) == _nemotron_shard_map()
    assert "role size (3)" in nemotron.admit_message(cfg, 3)
    with pytest.raises(ValueError, match="n_groups > 1"):
        nemotron.extra_checks(SimpleNamespace(hybrid_override_pattern="M", n_groups=1,
                                              mamba_num_heads=8, mamba_head_dim=16), None)
    jamba = sg_family_for(SimpleNamespace(architectures=["JambaForCausalLM"]))
    assert jamba is not None and jamba.name == "mamba1" and not jamba.equal_roles
    assert jamba.shard_map(SimpleNamespace(model_type="jamba", mamba_expand=2,
                                           hidden_size=128)).total == 256
    assert sg_family_for(SimpleNamespace(architectures=["Qwen3NextForCausalLM"])) is None
    assert sg_family_for(SimpleNamespace(architectures=[])) is None


# --------------------------------------------------------------------------- GPU


def _write_nemotron_fixture(tmp_path):
    from transformers import NemotronHConfig, NemotronHForCausalLM

    config = NemotronHConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        hybrid_override_pattern="ME*M-M",  # Mamba-2 mixers at layers 0, 3, 5
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        mamba_num_heads=8,
        mamba_head_dim=16,
        n_groups=4,  # TP 4 baseline and roles 1, 2 all divide the groups
        ssm_state_size=16,
        conv_kernel=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=64,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        NemotronHForCausalLM(config).save_pretrained(tmp_path)
    # transformers writes `backbone.embedding.weight`; the public checkpoints
    # (and vLLM's name mapper) use `backbone.embeddings.weight`.
    from safetensors.torch import load_file, save_file

    for shard in tmp_path.glob("*.safetensors"):
        tensors = load_file(shard)
        renamed = {
            k.replace("backbone.embedding.", "backbone.embeddings."): v
            for k, v in tensors.items()
        }
        save_file(renamed, shard, metadata={"format": "pt"})
    return config


def _write_fp32_moe_configs(tmp_path, config, monkeypatch):
    """The default fused-MoE tile can exceed shared memory in FP32 on older GPUs."""
    from vllm.model_executor.layers.fused_moe.fused_moe import get_config_file_name

    tile = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 1,
        "SPLIT_K": 1,
        "num_warps": 4,
        "num_stages": 2,
    }
    for tp in (1, 2, 4):
        name = get_config_file_name(
            config.n_routed_experts, config.moe_intermediate_size // tp, "float32"
        )
        (tmp_path / name).write_text(json.dumps({"1": tile, "2": tile, "4": tile}))
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))


def _run_nemotron_parity(vllm_runner, tmp_path, monkeypatch, tp_size):
    """fp32 logits of stock TP vs the split (fixed and rotated roles), 1e-4 RMSE."""
    config = _write_nemotron_fixture(tmp_path)
    _write_fp32_moe_configs(tmp_path, config, monkeypatch)
    role = tp_size // 2

    prompts = [
        {"prompt_token_ids": [1, 23, 41]},
        {"prompt_token_ids": [1, 37] * 24},
    ]
    params = SamplingParams(
        temperature=0.0, logprobs=-1, max_tokens=4, ignore_eos=True, detokenize=False
    )

    def generate(expected_ssm_layers=None, **kwargs):
        with vllm_runner(
            str(tmp_path),
            skip_tokenizer_init=True,
            logprobs_mode="raw_logits",
            max_logprobs=-1,
            dtype="float32",
            tensor_parallel_size=tp_size,
            distributed_executor_backend="mp",
            enforce_eager=True,
            async_scheduling=False,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            max_model_len=64,
            max_num_batched_tokens=32,
            max_num_seqs=2,
            gpu_memory_utilization=0.2,
            worker_extension_cls=(
                "tests.v1.e2e.general.test_mamba_sg_parallel.MambaCacheLayout"
            ),
            **kwargs,
        ) as runner:
            if expected_ssm_layers is not None:
                assert runner.llm.collective_rpc("ssm_layer_indices") == expected_ssm_layers
            return runner.llm.generate(prompts, params, use_tqdm=False)

    baseline = generate()
    split = dict(
        enable_sg_parallel=True,
        tensor_parallel_gate_size=role,
        tensor_parallel_ssm_size=role,
    )
    # fixed roles: ranks [0, role) are gates for every mixer
    fixed = generate(
        expected_ssm_layers=[[] for _ in range(role)] + [[0, 3, 5] for _ in range(role)],
        **split,
    )
    # rotated: mixer 0 and 2 (layers 0, 5) on the upper ranks, mixer 1 (layer 3) on the lower
    rotated = generate(
        expected_ssm_layers=[[3] for _ in range(role)] + [[0, 5] for _ in range(role)],
        sg_rotate_roles=True,
        **split,
    )
    assert_matching_logits(baseline, fixed, config.vocab_size)
    assert_matching_logits(baseline, rotated, config.vocab_size)
    assert_matching_logits(fixed, rotated, config.vocab_size)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@multi_gpu_test(num_gpus=2)
def test_nemotron_h_ssm_gate_logits_match_tp2(vllm_runner, tmp_path, monkeypatch):
    _run_nemotron_parity(vllm_runner, tmp_path, monkeypatch, tp_size=2)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@multi_gpu_test(num_gpus=4)
def test_nemotron_h_ssm_gate_logits_match_tp4(vllm_runner, tmp_path, monkeypatch):
    _run_nemotron_parity(vllm_runner, tmp_path, monkeypatch, tp_size=4)
