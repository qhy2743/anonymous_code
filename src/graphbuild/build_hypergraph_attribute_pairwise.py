
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd

try:
    from .incidence import build_incidence_matrix
    from .node_features import build_attribute_node_features_from_train_subjects
except ImportError:
    from incidence import build_incidence_matrix
    from node_features import build_attribute_node_features_from_train_subjects

@dataclass
class BuildView3FoldCacheConfig:
    splits_dir: str = "data/splits/pairwise"
    save_root: str = "data/cache/clinical_pairwise"
    csv_path: str = "data/clinical.csv"
    id_col: str = "subject_id"
    feature_start_col: int = 7


def _infer_subject_to_diagnosis(df: pd.DataFrame, id_col: str) -> Dict[str, str]:
    subject_to_diagnosis: Dict[str, str] = {}
    diag_code_to_name = {1: "NC", 2: "MCI", 3: "AD"}

    if "diagnosis" in df.columns:
        for _, row in df.iterrows():
            sid = str(row[id_col]).strip()
            raw = row["diagnosis"]
            if pd.isna(raw):
                continue
            diag_str = str(raw).strip()
            diag_label = None

            try:
                code = int(float(diag_str))
                diag_label = diag_code_to_name.get(code)
            except ValueError:
                pass

            if diag_label is None:
                up = diag_str.upper()
                if up in ("NC", "MCI", "AD"):
                    diag_label = up

            if diag_label is not None:
                subject_to_diagnosis[sid] = diag_label

    if subject_to_diagnosis:
        return subject_to_diagnosis

    has_onehot = all(col in df.columns for col in ("NC", "MCI", "AD"))
    if has_onehot:
        for _, row in df.iterrows():
            sid = str(row[id_col]).strip()
            if int(row.get("NC", 0)) == 1:
                subject_to_diagnosis[sid] = "NC"
            elif int(row.get("MCI", 0)) == 1:
                subject_to_diagnosis[sid] = "MCI"
            elif int(row.get("AD", 0)) == 1:
                subject_to_diagnosis[sid] = "AD"
    return subject_to_diagnosis 


def _load_attribute_binary_matrix(
    csv_path: str,
    id_col: str,
    feature_start_col: int,
) -> Tuple[List[str], List[str], Dict[str, str], np.ndarray]:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if id_col not in df.columns:
        raise KeyError(f"Missing column '{id_col}' in CSV")
    if feature_start_col >= len(df.columns):
        raise ValueError(
            f"feature_start_col={feature_start_col} out of range, "
            f"CSV only has {len(df.columns)} columns."
        )

    subject_ids = df[id_col].astype(str).str.strip().tolist()
    feature_cols = [str(c) for c in df.columns[feature_start_col:].tolist()]#列表，存储的csv中表示节点的列名
    subject_to_diagnosis = _infer_subject_to_diagnosis(df, id_col=id_col)

    x_df = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    x_bin = (x_df == 1).astype(np.uint8).to_numpy(copy=True)#将表格中的二分类数据，进行数据清洗和标准化
    return subject_ids, feature_cols, subject_to_diagnosis, x_bin


def _build_attribute_hypergraph_patient_as_edge(
    csv_path: str,
    id_col: str,#存储患者ID的列名
    feature_start_col: int,
    train_subject_ids: Sequence[str],
) -> Dict[str, object]:
    '''返回的是一个字典'''
    subject_ids, feature_cols, subject_to_diagnosis, x_bin = _load_attribute_binary_matrix(
        csv_path=csv_path,
        id_col=id_col,
        feature_start_col=feature_start_col,
    )
    #x_bin是980*121数组（csv表格数据处理后的）
    node_names = [str(c) for c in feature_cols]
    subject_ids = [str(s) for s in subject_ids]
    num_subjects = len(subject_ids)#超边数量
    num_nodes = len(node_names)

    subject_to_edge = {sid: idx for idx, sid in enumerate(subject_ids)}#将 subject_ids 列表（例如 ['A', 'B', 'C']）转换成一系列带索引的组合：(0, 'A'), (1, 'B'), (2, 'C')
    hyperedge_names = list(subject_ids)
    hyperedges: List[List[int]] = []
    invalid_hyperedge_subjects: List[str] = []
    for subj_idx in range(num_subjects):
        node_idx = np.where(x_bin[subj_idx, :] == 1)[0].astype(int).tolist()
        if len(node_idx) >= 2:
            hyperedges.append(node_idx)
        else:
            # 如果受试者只有 1 个或 0 个特征，这条边无法连接多个节点，失去“图”的意义
            hyperedges.append([])#对这个患者加入空列表
            invalid_hyperedge_subjects.append(subject_ids[subj_idx])#记录下哪些受试者因为特征太少而没能生成有效的超边。

    H = build_incidence_matrix(hyperedges, num_nodes=num_nodes).astype(np.float32)
    X_node = build_attribute_node_features_from_train_subjects(
        x_bin=x_bin,
        subject_ids=subject_ids,
        train_subject_ids=train_subject_ids,
    )#根据当前训练集得到所有节点的特征，shape[121,279]
    edge_sizes = np.asarray([len(e) for e in hyperedges], dtype=np.int64)
    hyperedge_size_stats = {
        "num_hyperedges": int(len(hyperedges)),
        "num_size_0": int(np.sum(edge_sizes == 0)),
        "num_size_1": int(np.sum(edge_sizes == 1)),
        "num_size_ge_2": int(np.sum(edge_sizes >= 2)),
        "min_size": int(edge_sizes.min()) if edge_sizes.size > 0 else 0,
        "max_size": int(edge_sizes.max()) if edge_sizes.size > 0 else 0,
    }
    if hyperedge_size_stats["num_size_0"] > 0 or hyperedge_size_stats["num_size_1"] > 0:
        warnings.warn(
            "Attribute hypergraph contains small hyperedges. "
            f"size0={hyperedge_size_stats['num_size_0']}, size1={hyperedge_size_stats['num_size_1']}.",
            RuntimeWarning,
        )

    return {
        "node_names": node_names,
        "subject_ids": subject_ids,
        "subject_to_edge": subject_to_edge,
        "subject_to_diagnosis": subject_to_diagnosis,
        "hyperedge_names": hyperedge_names,
        "hyperedges": hyperedges,
        "hyperedge_size_stats": hyperedge_size_stats,
        "invalid_hyperedge_subjects": invalid_hyperedge_subjects,
        "H": H,
        "X_node": X_node,
    }


def _build_svd_node_features(
    x_node_train_pattern: np.ndarray,
    n_components: int = 32,
    ) -> np.ndarray:
    """Build additional node features via SVD from train-pattern node features.

    Input shape: [num_nodes, num_train_subjects]
    Output shape: [num_nodes, k], where k <= n_components
    """
    x = np.asarray(x_node_train_pattern, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"x_node_train_pattern must be 2D, got shape={x.shape}")

    col_norm = np.linalg.norm(x, axis=0, keepdims=True) + 1e-8  #每列的长度
    x = x / col_norm#列归一化

    max_rank = int(min(x.shape))
    if max_rank <= 0:
        return np.zeros((x.shape[0], 0), dtype=np.float32)
    k = int(min(n_components, max_rank))#确保SVD降维维度是合法的

    # x ~= U S V^T; use U*S as node embeddings.
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    x_node_svd = (u[:, :k] * s[:k]).astype(np.float32)#降维后的节点特征U*S
    col_std = x_node_svd.std(axis=0, keepdims=True) + 1e-8  #再标准化
    x_node_svd = x_node_svd / col_std
    return x_node_svd


def _build_global_node_features(x_bin: np.ndarray) -> np.ndarray:
    freq = x_bin.mean(axis=0, keepdims=True).T #得到每一列的平均值，然后转置，freq：121*1
    std = x_bin.std(axis=0, keepdims=True).T#每一列的标准差，std:121*1
    return np.concatenate([freq, std], axis=1).astype(np.float32)#拼接，out：121*2

#给每一折数据生成对应的节点特征，关联矩阵……
def prepare_view3_fold_cache(
    train_subject_ids: Sequence[str],
    val_subject_ids: Optional[Sequence[str]] = None,
    test_subject_ids: Optional[Sequence[str]] = None,
    *,
    csv_path: str,
    id_col: str = "subject_id",
    feature_start_col: int = 7,
    fold_name: Optional[str] = None,
    save_root: Optional[str] = None,
    strict_disjoint: bool = True,
) -> Dict[str, object]:
    if train_subject_ids is None or len(train_subject_ids) == 0:
        raise ValueError("train_subject_ids must be a non-empty sequence.")

    val_subject_ids = [] if val_subject_ids is None else list(val_subject_ids)
    test_subject_ids = [] if test_subject_ids is None else list(test_subject_ids)

    def _norm_unique(ids: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for s in ids:
            sid = str(s).strip()
            if sid and sid not in seen:
                out.append(sid)
                seen.add(sid)
        return out
    #列表，列表中每个元素都是患者ID
    train_ids = _norm_unique(train_subject_ids)#去重后唯一的训练集患者ID
    val_ids = _norm_unique(val_subject_ids)
    test_ids = _norm_unique(test_subject_ids)

    if strict_disjoint:
        '''
        确保不同类型的数据集之间完全不相交，是set
        '''
        overlap_tv = sorted(set(train_ids).intersection(val_ids))
        overlap_tt = sorted(set(train_ids).intersection(test_ids))
        overlap_vt = sorted(set(val_ids).intersection(test_ids))
        if overlap_tv or overlap_tt or overlap_vt:
            raise ValueError(
                "train/val/test subject ids must be disjoint when strict_disjoint=True. "
                f"overlap(train,val)={overlap_tv[:5]}, overlap(train,test)={overlap_tt[:5]}, overlap(val,test)={overlap_vt[:5]}"
            )

    base = _build_attribute_hypergraph_patient_as_edge(
        csv_path=csv_path,
        id_col=id_col,
        feature_start_col=feature_start_col,
        train_subject_ids=train_ids,
    )

    subject_ids_all = [str(s) for s in base["subject_ids"]]
    sid_to_edge = {str(k): int(v) for k, v in base["subject_to_edge"].items()}
    missing_train = [sid for sid in train_ids if sid not in sid_to_edge]
    missing_val = [sid for sid in val_ids if sid not in sid_to_edge]
    missing_test = [sid for sid in test_ids if sid not in sid_to_edge]
    if missing_train:
        raise ValueError(
            f"Found {len(missing_train)} train subjects not present in CSV/id_col. "
            f"Examples: {missing_train[:5]}"
        )

    H_full = np.asarray(base["H"], dtype=np.float32)#121*980
    X_node = np.asarray(base["X_node"], dtype=np.float32)#121*279
    X_node_svd_32 = _build_svd_node_features(X_node, n_components=32)#121*32
    num_nodes, _ = H_full.shape

    train_edge_idx_global = np.asarray([sid_to_edge[sid] for sid in train_ids], dtype=np.int64)
    H_train_edges = H_full[:, train_edge_idx_global].astype(np.float32)#保留所有行，挑选训练集的那些列，121*279
    X_node_global_stats = _build_global_node_features((H_train_edges.T > 0).astype(np.float32))#训练集节点频率特征，121*2
    train_subject_to_local_edge = {sid: i for i, sid in enumerate(train_ids)}#为训练集重新生成一个索引

    def _membership_matrix(target_ids: Sequence[str]) -> np.ndarray:
        if len(target_ids) == 0:
            return np.zeros((0, num_nodes), dtype=np.float32)
        cols = [H_full[:, sid_to_edge[sid]] for sid in target_ids]
        return np.stack(cols, axis=0).astype(np.float32)

    val_membership = _membership_matrix([sid for sid in val_ids if sid in sid_to_edge])#70*121,当前这一折中验证集只有70个患者
    test_membership = _membership_matrix([sid for sid in test_ids if sid in sid_to_edge])#88*121，当前这一折中测试集只有88个患者

    out = {
        "fold_name": fold_name,
        "node_names": base["node_names"],
        "subject_ids_all": subject_ids_all,
        "subject_to_edge": sid_to_edge,
        "subject_to_diagnosis": base["subject_to_diagnosis"],
        "H_full": H_full,
        "X_node_train_pattern": X_node,
        "X_node_train_svd_32": X_node_svd_32,
        "X_node_global_stats": X_node_global_stats,
        "H_train_edges": H_train_edges,
        "H_for_propagation": H_train_edges,
        "train_subject_ids": train_ids,
        "val_subject_ids": [sid for sid in val_ids if sid in sid_to_edge],
        "test_subject_ids": [sid for sid in test_ids if sid in sid_to_edge],
        "train_edge_idx_global": train_edge_idx_global,
        "train_subject_to_local_edge": train_subject_to_local_edge,
        "val_membership": val_membership,
        "test_membership": test_membership,
        "missing_subjects": {
            "train": missing_train,
            "val": missing_val,
            "test": missing_test,
        },
        "hyperedge_size_stats": base.get("hyperedge_size_stats", {}),
        "invalid_hyperedge_subjects": base.get("invalid_hyperedge_subjects", []),
    }

    if save_root is not None:
        fold_dir = save_root if fold_name is None else os.path.join(save_root, str(fold_name))
        os.makedirs(fold_dir, exist_ok=True)

        with open(os.path.join(fold_dir, "view3_fold_meta.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "fold_name": fold_name,
                    "node_names": out["node_names"],
                    "subject_ids_all": subject_ids_all,
                    "subject_to_edge": sid_to_edge,
                    "subject_to_diagnosis": out["subject_to_diagnosis"],
                    "train_subject_ids": out["train_subject_ids"],
                    "val_subject_ids": out["val_subject_ids"],
                    "test_subject_ids": out["test_subject_ids"],
                    "train_edge_idx_global": train_edge_idx_global.tolist(),#初始所有患者和超边对应的索引
                    "train_subject_to_local_edge": train_subject_to_local_edge,#训练集中患者和超边的新索引
                    "missing_subjects": out["missing_subjects"],
                    "hyperedge_size_stats": out["hyperedge_size_stats"],
                    "invalid_hyperedge_subjects": out["invalid_hyperedge_subjects"],
                    "node_feature_mode": "train_pattern  + global_stats",
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        np.save(os.path.join(fold_dir, "view3_fold_H_full.npy"), H_full)#121*980
        np.save(os.path.join(fold_dir, "view3_fold_H_train_edges.npy"), H_train_edges)#121*279
        np.save(os.path.join(fold_dir, "view3_fold_X_node_train_pattern.npy"), X_node)#121*279
        np.save(os.path.join(fold_dir, "view3_fold_X_node_train_svd_32.npy"), X_node_svd_32)#121*32
        np.save(os.path.join(fold_dir, "view3_fold_X_node_global_stats.npy"), X_node_global_stats)#121*2，均值和方差
        np.save(os.path.join(fold_dir, "view3_fold_val_membership.npy"), val_membership)#70*121
        np.save(os.path.join(fold_dir, "view3_fold_test_membership.npy"), test_membership)#88*121

    return out


def _list_task_dirs(splits_dir: str) -> List[str]:
    if not os.path.isdir(splits_dir):#检查splits_dir这个是不是文件夹
        raise FileNotFoundError(f"splits_dir not found: {splits_dir}")
    task_dirs = sorted(
        os.path.join(splits_dir, x)#拼接splits_dir和x
        for x in os.listdir(splits_dir)#os.listdir(splits_dir): 列出该目录下所有文件和文件夹的名字
        if os.path.isdir(os.path.join(splits_dir, x))
    )
    if not task_dirs:
        raise RuntimeError(f"No task directories found in {splits_dir}")
    # print(task_dirs)
    
    return task_dirs#列表，每个元素是这个任务文件夹的路径


def _list_fold_json(task_dir: str) -> List[str]:
    files = sorted(
        os.path.join(task_dir, x)
        for x in os.listdir(task_dir)
        if x.startswith("fold_") and x.endswith(".json")
    )
    if not files:
        raise RuntimeError(f"No fold_*.json found in task dir: {task_dir}")
    
    return files#列表，每个元素是一个指定任务下数据划分json文件的完整路径


def build_all_fold_caches(cfg: BuildView3FoldCacheConfig | None = None) -> Dict[str, object]:
    if cfg is None:
        cfg = BuildView3FoldCacheConfig()
    os.makedirs(cfg.save_root, exist_ok=True)

    task_dirs = _list_task_dirs(cfg.splits_dir)#列表，每个元素是不同任务数据划分的存储路径
    all_task_results: List[Dict[str, object]] = []
    total_folds = 0

    for task_dir in task_dirs:
        task_name = os.path.basename(task_dir)
        task_save_root = os.path.join(cfg.save_root, task_name)
        os.makedirs(task_save_root, exist_ok=True)#创建存储不同任务的构图结果的路径

        fold_files = _list_fold_json(task_dir)#列表，每个元素是当前任务的一个数据划分json文件完整路径
        fold_results = []
        for fp in fold_files:
            with open(fp, "r", encoding="utf-8") as f:
                split_obj = json.load(f)
            fold_name = str(split_obj.get("fold_name", os.path.splitext(os.path.basename(fp))[0]))
            #fold_name为当前折的名称，例如“fold_0”
            out = prepare_view3_fold_cache(
                train_subject_ids=split_obj["train_subject_ids"],
                val_subject_ids=split_obj.get("val_subject_ids", []),
                test_subject_ids=split_obj.get("test_subject_ids", []),
                csv_path=cfg.csv_path,
                id_col=cfg.id_col,
                feature_start_col=cfg.feature_start_col,
                fold_name=fold_name,
                save_root=task_save_root,
                strict_disjoint=True,
            )
            fold_results.append(
                {
                    "task": task_name,
                    "fold_name": fold_name,
                    "num_train": len(out["train_subject_ids"]),
                    "num_val": len(out["val_subject_ids"]),
                    "num_test": len(out["test_subject_ids"]),
                    "hyperedge_size_stats": out.get("hyperedge_size_stats", {}),
                }
            )
        total_folds += len(fold_results)
        all_task_results.append(
            {
                "task": task_name,
                "task_splits_dir": task_dir,
                "task_save_root": task_save_root,
                "num_folds": len(fold_results),
                "folds": fold_results,
            }
        )

    summary = {
        "splits_dir": cfg.splits_dir,
        "save_root": cfg.save_root,
        "csv_path": cfg.csv_path,
        "num_tasks": len(all_task_results),
        "num_folds_total": total_folds,
        "tasks": [x["task"] for x in all_task_results],
        "task_results": all_task_results,
    }
    with open(os.path.join(cfg.save_root, "fold_cache_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    summary = build_all_fold_caches()
    print(
        f"Built {summary['num_folds_total']} fold caches from "
        f"{summary['num_tasks']} tasks under: {summary['save_root']}"
    )
