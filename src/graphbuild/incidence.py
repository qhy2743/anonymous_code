"""Incidence matrix utilities for hypergraph construction."""

from typing import Iterable, List, Optional, Sequence

import numpy as np


def infer_num_nodes_from_hyperedges(hyperedges: Sequence[Sequence[int]]) -> int:
    """Infer number of nodes from hyperedges."""
    if not hyperedges:
        return 0
    max_idx = max(max(edge) for edge in hyperedges if edge)
    return int(max_idx) + 1

#输入超边和节点，构建超图关联矩阵
def build_incidence_matrix(
    hyperedges: Sequence[Sequence[int]],
    num_nodes: Optional[int] = None,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Build a dense incidence matrix H (shape: num_nodes x num_hyperedges).

    Args:
        hyperedges: Hyperedge list where each hyperedge is an iterable of node indices.
        num_nodes: Number of nodes. If None, infer from ``hyperedges``.
        dtype: Numpy dtype of output matrix.
    """
    if num_nodes is None:
        num_nodes = infer_num_nodes_from_hyperedges(hyperedges)
    num_edges = len(hyperedges)
    H = np.zeros((num_nodes, num_edges), dtype=dtype)

    for e_idx, edge in enumerate(hyperedges):
        for v_idx in edge:
            if v_idx < 0 or v_idx >= num_nodes:
                raise ValueError(
                    f"Node index {v_idx} out of range [0, {num_nodes - 1}] in hyperedge {e_idx}."
                )
            H[v_idx, e_idx] = 1.0
    return H

#排序去重得到超边列表
def hyperedges_from_groups(groups: Iterable[Iterable[int]]) -> List[List[int]]:
    """Convert grouped indices to sorted hyperedge list."""
    out = []
    for group in groups:
        group = sorted(set(int(i) for i in group))
        if group:
            out.append(group)
    return out
