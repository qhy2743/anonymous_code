"""Build patient-level brain-region hypergraph from FC matrices with kNN."""

import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from dhg import Hypergraph
try:
    from .incidence import build_incidence_matrix
except ImportError:
    from incidence import build_incidence_matrix


def _normalize_subject_id(file_stem: str, strip_leading_r: bool = True) -> str:
    sid = str(file_stem).strip()
    if strip_leading_r and sid.startswith("r") and len(sid) > 1:#文件名以r开头，且长度大于1，则将r去掉
        sid = sid[1:]
    return sid

#从txt文件中读取fc矩阵
def _load_fc_matrix(file_path: str) -> np.ndarray:
    """Load FC matrix from txt file."""
    mat = pd.read_csv(file_path, header=None, sep=r"\s+").values.astype(float)
    if mat.ndim != 2:
        raise ValueError(f"FC matrix must be 2-D: {file_path}")
    if mat.shape[0] != mat.shape[1]:
        raise ValueError(f"FC matrix must be square: {file_path}, got shape={mat.shape}")
    return mat


def construct_hypergraph_from_fc_knn(
    fc_matrix: np.ndarray,
    k: int,
    use_row_as_feature: bool = True,
):
    """Construct hypergraph from one subject's FC matrix with kNN.

    Args:
        fc_matrix: Symmetric FC matrix, shape (num_regions, num_regions).
        k: kNN size used by DHG (each hyperedge size is k).
        use_row_as_feature: True uses row vectors as node features; False uses columns.

    Returns:
        hyperedges: list[list[int]]
        H: incidence matrix (dense numpy array), shape (num_regions, num_hyperedges)
    """
    features = fc_matrix if use_row_as_feature else fc_matrix.T#使用行作为节点特征
    features = np.ascontiguousarray(features, dtype=np.float32)

    num_regions = features.shape[0]#脑区数量
    if num_regions < 2:
        raise ValueError(f"At least 2 regions are required, got {num_regions}")
    if not (2 <= k <= num_regions):
        raise ValueError(f"k must be in [2, {num_regions}] to ensure hyperedge size >= 2, got {k}")

    hg = Hypergraph.from_feature_kNN(torch.from_numpy(features), k)#调用dhg中通过特征，KNN构建超图的方法
    hyperedges_raw = [list(map(int, e)) for e in hg.e[0]]
    hyperedges = [sorted(set(e)) for e in hyperedges_raw if len(set(e)) >= 2]
    if not hyperedges:
        raise ValueError("No valid hyperedges with >=2 vertices were generated.")
    H = build_incidence_matrix(hyperedges, num_nodes=num_regions).astype(np.float32)
    return hyperedges, H


def construct_hyperedges_ADNI_knn(
    k: int = 8,
    data_root: str = "data/fc",
    label_folders: Optional[List[str]] = None,
    is_save: bool = True,
    save_root: Optional[str] = "data/cache/knn",
    use_row_as_feature: bool = True,
    normalize_subject_id: bool = True,
) -> Dict[str, dict]:
    """Traverse AD/MCI/NC folders and build kNN hypergraph for each patient FC matrix.

    Returns:
        dict keyed by subject_id. Value contains label/hyperedges/H.
    """
    if label_folders is None:
        label_folders = ["AD", "MCI", "NC"]
    if save_root is None:
        save_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "cache", "view2_knn")
        )

    results: Dict[str, dict] = {}

    for label in label_folders:
        label_dir = os.path.join(data_root, label)
        if not os.path.isdir(label_dir):
            print(f"Warning: folder not found: {label_dir}")
            continue

        txt_files = sorted(f for f in os.listdir(label_dir) if f.endswith(".txt"))
        print(f"Processing [{label}] with {len(txt_files)} files")

        if is_save:
            os.makedirs(os.path.join(save_root, label), exist_ok=True)

        for fname in tqdm(txt_files):
            raw_subject_id = os.path.splitext(fname)[0]
            subject_id = _normalize_subject_id(raw_subject_id, strip_leading_r=normalize_subject_id)
            fc_path = os.path.join(label_dir, fname)

            fc_matrix = _load_fc_matrix(fc_path)
            hyperedges, H = construct_hypergraph_from_fc_knn(
                fc_matrix=fc_matrix,
                k=k,
                use_row_as_feature=use_row_as_feature,
            )
            num_nodes = int(fc_matrix.shape[0])
            meta = {
                "subject_id": subject_id,
                "raw_subject_id": raw_subject_id,
                "label": label,
                "num_nodes": num_nodes,
                "feature_type": "fc_matrix",
                "k": int(k),
                "use_row_as_feature": bool(use_row_as_feature),
            }

            results[subject_id] = {
                "label": label,
                "hyperedges": hyperedges,
                "H": H,
                "meta": meta,
            }

            if is_save:
                out_dir = os.path.join(save_root, label)
                with open(os.path.join(out_dir, f"{subject_id}_edges.json"), "w", encoding="utf-8") as f:
                    json.dump({"subject_id": subject_id, "hyperedges": hyperedges}, f, ensure_ascii=False, indent=2)
                # Backward-compatible filename.
                with open(os.path.join(out_dir, f"{subject_id}.json"), "w", encoding="utf-8") as f:
                    json.dump(hyperedges, f, ensure_ascii=False, indent=2)
                np.save(os.path.join(out_dir, f"{subject_id}_H.npy"), H)
                with open(os.path.join(out_dir, f"{subject_id}_meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)

    return results


if __name__ == "__main__":
    construct_hyperedges_ADNI_knn(k=8, is_save=True)
