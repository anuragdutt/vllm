# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SSM/gate split (SG) parallelism for Mamba-2 and GDN mixers.

The package extends the Mamba-1 exchange in ``mamba_sg.py`` (role groups,
pair PRODUCT join, role SUM) to mixers whose gate is applied after a
recurrence op: Mamba-2 (``mamba2.py``) and, later, gated delta nets.
Design record: multi_modal_parallelism/docs/sg_hybrid_design.md.

Only the dependency-light pieces are imported eagerly; ``core`` and the
adapters pull in the linear layers and are imported by the model files.
"""

from vllm.model_executor.layers.mamba.sg.shards import RowWindow, ShardMap

__all__ = ["RowWindow", "ShardMap"]
