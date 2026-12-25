# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which architectures support the SSM/gate split, and with which geometry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vllm.model_executor.layers.mamba.sg.shards import ShardMap


@dataclass(frozen=True)
class SGFamily:
    name: str
    architectures: tuple[str, ...]
    backend: str
    """``MambaAttentionBackendEnum`` member name of the mixer's cache backend."""
    equal_roles: bool
    """True for families that only support equal SSM/gate groups."""
    shard_map: Callable[[Any], ShardMap]
    mixer_layers: Callable[[Any], list[int]]
    """Decoder-layer indices carrying the mixer, in model order."""
    extra_checks: Callable[[Any, Any], None]
    admit_message: Callable[[Any, int], str]


def _mamba1_shard_map(cfg: Any) -> ShardMap:
    if getattr(cfg, "model_type", "") == "jamba":
        return ShardMap(total=cfg.mamba_expand * cfg.hidden_size)
    return ShardMap(total=cfg.intermediate_size)


def _all_layers(cfg: Any) -> list[int]:
    return list(range(cfg.num_hidden_layers))


def _no_checks(cfg: Any, parallel_config: Any) -> None:
    return None


def _mamba1_admit_message(cfg: Any, role: int) -> str:
    return (
        "Mamba's intermediate size must be divisible by both the SSM and gate "
        "tensor-parallel sizes."
    )


def _nemotron_shard_map(cfg: Any) -> ShardMap:
    return ShardMap(
        total=cfg.mamba_num_heads * cfg.mamba_head_dim,
        unit=cfg.mamba_head_dim,
        bundle=cfg.mamba_num_heads // cfg.n_groups,
    )


def _nemotron_mixer_layers(cfg: Any) -> list[int]:
    return [i for i, t in enumerate(cfg.hybrid_override_pattern) if t == "M"]


def _nemotron_checks(cfg: Any, parallel_config: Any) -> None:
    if "M" not in cfg.hybrid_override_pattern:
        raise ValueError("SG parallelism needs at least one Mamba-2 ('M') layer.")
    if cfg.n_groups <= 1:
        raise ValueError(
            "SG parallelism on Mamba-2 requires n_groups > 1 and "
            "n_groups % role_size == 0 (single-group models are not supported)."
        )
    if cfg.mamba_num_heads % cfg.n_groups:
        raise ValueError("mamba_num_heads must be a multiple of n_groups.")


def _nemotron_admit_message(cfg: Any, role: int) -> str:
    return (
        f"Nemotron-H SG parallelism requires mamba_num_heads ({cfg.mamba_num_heads}) "
        f"and n_groups ({cfg.n_groups}) divisible by the role size ({role})."
    )


FAMILIES: tuple[SGFamily, ...] = (
    SGFamily(
        name="mamba1",
        architectures=("MambaForCausalLM", "FalconMambaForCausalLM", "JambaForCausalLM"),
        backend="MAMBA1",
        equal_roles=False,
        shard_map=_mamba1_shard_map,
        mixer_layers=_all_layers,
        extra_checks=_no_checks,
        admit_message=_mamba1_admit_message,
    ),
    SGFamily(
        name="mamba2",
        architectures=("NemotronHForCausalLM",),
        backend="MAMBA2",
        equal_roles=True,
        shard_map=_nemotron_shard_map,
        mixer_layers=_nemotron_mixer_layers,
        extra_checks=_nemotron_checks,
        admit_message=_nemotron_admit_message,
    ),
)


def sg_family_for(model_config: Any) -> SGFamily | None:
    """Family of ``model_config.architectures[0]``, or None if not SG-capable."""
    architectures = getattr(model_config, "architectures", None) or ()
    if not architectures:
        return None
    for family in FAMILIES:
        if architectures[0] in family.architectures:
            return family
    return None
