# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from megatron.core.distributed.fsdp import mcore_fsdp_adapter
from megatron.core.parallel_state import RankGenerator

WORLD_SIZE = 16


def _meshes(monkeypatch, rank_groups_per_dim):
    """Build every rank's mesh from its own groups, one list of rank groups per mesh dimension.

    The process groups are stood in for by their rank lists, so no process group is created.
    """
    monkeypatch.setattr(mcore_fsdp_adapter.dist, "get_process_group_ranks", lambda group: group)
    meshes = {}
    for rank in range(WORLD_SIZE):
        monkeypatch.setattr(mcore_fsdp_adapter.dist, "get_rank", lambda rank=rank: rank)
        groups = [next(g for g in groups if rank in g) for groups in rank_groups_per_dim]
        meshes[rank] = (mcore_fsdp_adapter._get_mesh_from_groups(groups), groups)
    return meshes


@pytest.mark.parametrize(
    "tp, cp, ep, etp, pp",
    [
        pytest.param(1, 1, 4, 1, 1, id="EP4"),
        pytest.param(1, 1, 4, 1, 2, id="EP4_PP2"),
        pytest.param(2, 1, 2, 1, 2, id="TP2_EP2_PP2"),
        pytest.param(2, 2, 2, 2, 2, id="TP2_CP2_EP2_ETP2_PP2"),
        pytest.param(1, 1, 2, 1, 4, id="EP2_PP4"),
    ],
)
def test_mesh_from_groups_excludes_pipeline_and_expert_ranks(monkeypatch, tp, cp, ep, etp, pp):
    """Each rank's DP x TP mesh is its own groups' grid, whatever the pipeline and expert sizes."""
    order = "tp-cp-ep-dp-pp"
    dense = RankGenerator(tp=tp, ep=1, dp=WORLD_SIZE // (tp * cp * pp), pp=pp, cp=cp, order=order)
    expert = RankGenerator(
        tp=etp, ep=ep, dp=WORLD_SIZE // (etp * ep * pp), pp=pp, cp=1, order=order
    )
    # The meshes FullyShardedDataParallelV1 builds: (dp_cp, tp) and (expert dp, expert tp).
    for generator, dims in ((dense, ("dp-cp", "tp")), (expert, ("dp", "tp"))):
        meshes = _meshes(monkeypatch, [generator.get_ranks(dim) for dim in dims])
        for rank, (mesh, (dp_ranks, tp_ranks)) in meshes.items():
            assert mesh.shape == (len(dp_ranks), len(tp_ranks))
            # This rank's column is its DP group and its row is its TP group.
            dp_index, tp_index = dp_ranks.index(rank), tp_ranks.index(rank)
            assert mesh[:, tp_index].tolist() == dp_ranks
            assert mesh[dp_index, :].tolist() == tp_ranks
            # Every rank of the mesh builds the same mesh.
            for peer in mesh.flatten().tolist():
                assert torch.equal(meshes[peer][0], mesh)


def test_mesh_from_groups_rejects_inner_dimension_with_larger_stride(monkeypatch):
    """A mesh whose ranks do not increase outermost-slowest is rejected."""
    monkeypatch.setattr(mcore_fsdp_adapter.dist, "get_process_group_ranks", lambda group: group)
    monkeypatch.setattr(mcore_fsdp_adapter.dist, "get_rank", lambda: 0)
    # The outer group strides by 1 and the inner one by 2: [[0, 2], [1, 3]].
    with pytest.raises(ValueError, match="do not increase along every dimension"):
        mcore_fsdp_adapter._get_mesh_from_groups([[0, 1], [0, 2]])
