# -*- coding: utf-8 -*-
"""
Build subject-level hypergraph0 from SimplicialTS scaffold / triangles hd5 files.
从julia处理好的hd5文件中，构建每个患者的超图数据（主要是关联矩阵），保存为.npz文件，供后续训练使用。

Input: class-organized scaffold and triangle HDF5 files produced by julia/.
Output: weighted hyperedges and sparse incidence matrices.

Each .npz contains:
    num_v: number of ROI nodes, default 116
    num_e: number of hyperedges
    edge_nodes_flat: concatenated hyperedge node indices
    edge_ptr: offsets for each hyperedge
    e_weight: hyperedge weights
    H_data, H_indices, H_indptr, H_shape: sparse incidence matrix H in CSR format
    meta_json: metadata
"""
import argparse
import json
from pathlib import Path
from itertools import combinations

import h5py
import numpy as np
from scipy.sparse import csr_matrix


CLASSES = ["AD", "MCI", "NC"]


def numeric_keys(h5_file):
    """Sort h5 keys numerically: '1', '2', ..., '192'."""
    keys = list(h5_file.keys())#时间点数，不是具体的时间
    try:
        return sorted(keys, key=lambda x: int(x))
    except ValueError:
        return sorted(keys)


def read_h5_temporal_mean(h5_path):
    """
    对于scaffold文件，我们把一个患者的所有时间点的scaffold矩阵取平均，得到一个平均scaffold矩阵，116*116。
    对于triangles文件，我们把一个患者的所有时间点的triangle权重向量取平均，得到一个平均triangle权重向量，253460。
    """
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        keys = numeric_keys(f)
        if len(keys) == 0:
            raise ValueError(f"No datasets found in {h5_path}")

        acc = None
        used = 0

        for k in keys:
            arr = np.asarray(f[k][()], dtype=np.float64)#k时间点对于的scaffold矩阵或者triangle向量
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)#NaN、正无穷和负无穷都替换为 0

            if acc is None:
                acc = np.zeros_like(arr, dtype=np.float64)#和arr形状一样的全零数组
            else:
                if arr.shape != acc.shape:
                    raise ValueError(
                        f"Shape mismatch in {h5_path}: key={k}, "
                        f"shape={arr.shape}, expected={acc.shape}"
                    )

            acc += arr
            used += 1#已经处理的时间点数

    return acc / max(used, 1), used


def symmetrize_scaffold(W):
    """
    将scaffold矩阵对称化，并将对角线置零。因为我们只关心无向连接，并且不考虑自连接。
    """
    W = np.asarray(W, dtype=np.float64)
    W = np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"Scaffold matrix must be square, got shape={W.shape}")

    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    return W


def scaffold_to_hyperedges(
    W,
    topk=8,
    min_edge_size=3,
    keep_positive=True,#取值为正才认为在同一条超边上
):
    """
    根据scaffold权重邻接矩阵，我们给每个ROI选择连接其k个邻居，形成一个超边e。每个超边的权重w_e是该ROI与这k个邻居的平均权重。
    """
    W = symmetrize_scaffold(W)#非对称矩阵对称化处理，对角线置为0
    num_v = W.shape[0]

    edge_dict = {}

    for i in range(num_v):
        row = W[i].copy()
        row[i] = 0.0

        if keep_positive:
            candidate = np.where(row > 0)[0]#大于0的索引序号
        else:
            candidate = np.where(row != 0)[0]

        if candidate.size == 0:#这个脑区没有正向连接，就会跳过这个脑区，则当前这个ROI没有超边
            continue

        candidate = candidate[np.argsort(row[candidate])[::-1]]#根据这一列取值从大到小获取对应的索引
        selected = candidate[:topk]#长度为8

        edge = sorted(set([int(i)] + [int(x) for x in selected]))#，edge长度为9，组成第i条超边的节点序号列表,这里edge列表中加入当前节点序号i

        if len(edge) < min_edge_size:
            continue

        weight_values = row[selected]
        weight_values = weight_values[weight_values > 0] if keep_positive else weight_values

        if weight_values.size == 0:
            edge_weight = 1.0
        else:
            edge_weight = float(np.mean(weight_values))#第i条超边的权重使用标量表示，为该ROI与这k个邻居的平均权重

        edge_key = tuple(edge)#固定超边列表
        # 如果两个 ROI 生成了完全相同的超边，保留更大的权重
        if edge_key not in edge_dict:
            edge_dict[edge_key] = edge_weight
        else:
            edge_dict[edge_key] = max(edge_dict[edge_key], edge_weight)
    '''
    示例
    edge_dict
    {(0, 27, 36, 41, 42, 48, 84, 87, 106): 5.599609375, (1, 6, 9, 30, 42, 53, 91, 92, 99): 5.749348958333333,...}
    '''
    e_list = [list(k) for k in edge_dict.keys()]#长度为116的list,每个元素也是一个list
    e_weight = np.asarray(list(edge_dict.values()), dtype=np.float32)#(116,)

    return e_list, e_weight


def build_triangle_index(num_v=116):
    """
    Build mapping from vector index to ROI triple.
    The triangles vector length should be C(116, 3) = 253460.
    输出：tri:[[0,1,2], [0,1,3], ..., [113,114,115]]，shape=[253460, 3]
    """
    tri = np.asarray(list(combinations(range(num_v), 3)), dtype=np.int16)
    return tri


def triangles_to_hyperedges(
    triangle_weight_vec,
    triangle_index,
    topk=1000,
    min_weight=0.0,
    use_abs=True,#取True的时候表示，我们这个权重取绝对值，只考虑连接强度，不考虑协同还是拮抗
):
    """
    每个患者有一个平均时间后的triangle向量，长度是253460，对应116个ROI的所有三元组合。
    对于每个患者，我们选择权重较大的1000个三元组，形成1000条超边，每条超边连接3个ROI，权重就是这个三元组的权重（triangle对应位置的值）。
    """
    weights = np.asarray(triangle_weight_vec, dtype=np.float64)
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    if weights.ndim != 1:
        raise ValueError(f"Triangle weight vector must be 1D, got shape={weights.shape}")

    if len(weights) != len(triangle_index):
        raise ValueError(
            f"Triangle length mismatch: got {len(weights)}, "
            f"expected {len(triangle_index)}"
        )

    score = np.abs(weights) if use_abs else weights
    valid = np.where(score > min_weight)[0]

    if valid.size == 0:
        return [], np.asarray([], dtype=np.float32)

    valid = valid[np.argsort(score[valid])[::-1]]

    if topk is not None and topk > 0:
        valid = valid[:topk]

    e_list = triangle_index[valid].astype(int).tolist()
    e_weight = weights[valid].astype(np.float32)

    return e_list, e_weight


def hyperedges_to_incidence(num_v, e_list, e_weight=None):
    """

    """
    rows = []
    cols = []

    for e_idx, nodes in enumerate(e_list):
        for v in nodes:
            rows.append(int(v))
            cols.append(int(e_idx))

    data = np.ones(len(rows), dtype=np.float32)
    H = csr_matrix((data, (rows, cols)), shape=(num_v, len(e_list)), dtype=np.float32)#将data中的元素按照“rows，cols”位置放入矩阵，其余位置为0

    if e_weight is None:
        e_weight = np.ones(len(e_list), dtype=np.float32)

    return H, np.asarray(e_weight, dtype=np.float32)


def flatten_hyperedges(e_list):
    """
    将超边列表展平存储在一个一维数组中
    """
    edge_ptr = [0]
    flat = []
    for edge in e_list:
        flat.extend([int(x) for x in edge])
        edge_ptr.append(len(flat))#记录每条超边的开始位置和结束位置

    return (
        np.asarray(flat, dtype=np.int16),#一维数组
        np.asarray(edge_ptr, dtype=np.int64),
    )


def save_hypergraph_npz(
    out_path,
    num_v,
    e_list,
    e_weight,
    H,
    meta,
    save_json=True,
):
    """
    Save hyperedge list + sparse incidence matrix into one compressed npz.
    Also optionally save a readable json file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    edge_nodes_flat, edge_ptr = flatten_hyperedges(e_list)

    np.savez_compressed(
        out_path,
        num_v=np.asarray(num_v, dtype=np.int64),
        num_e=np.asarray(len(e_list), dtype=np.int64),
        edge_nodes_flat=edge_nodes_flat,
        edge_ptr=edge_ptr,
        e_weight=np.asarray(e_weight, dtype=np.float32),
        H_data=H.data.astype(np.float32),#稀疏矩阵
        H_indices=H.indices.astype(np.int64),#每个非零元素所在的列号
        H_indptr=H.indptr.astype(np.int64),#每一行非零元素在 data 中的起止位置
        H_shape=np.asarray(H.shape, dtype=np.int64),
        meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )

    if save_json:
        json_path = out_path.with_suffix(".json")
        json_obj = {
            "meta": meta,
            "num_v": int(num_v),
            "num_e": int(len(e_list)),
            "e_list": [[int(x) for x in edge] for edge in e_list],
            "e_weight": [float(x) for x in e_weight],
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_obj, f, ensure_ascii=False, indent=2)


def load_hypergraph_npz(path):
    """
    Helper function for later Dataset loading.

    Returns:
        e_list, e_weight, H, meta
    """
    obj = np.load(path, allow_pickle=False)

    num_v = int(obj["num_v"])
    num_e = int(obj["num_e"])

    edge_nodes_flat = obj["edge_nodes_flat"]
    edge_ptr = obj["edge_ptr"]

    e_list = []
    for e in range(num_e):
        s = edge_ptr[e]
        t = edge_ptr[e + 1]
        e_list.append(edge_nodes_flat[s:t].astype(int).tolist())

    e_weight = obj["e_weight"].astype(np.float32)

    H_shape = tuple(obj["H_shape"].astype(int).tolist())
    H = csr_matrix(
        (obj["H_data"], obj["H_indices"], obj["H_indptr"]),
        shape=H_shape,
        dtype=np.float32,
    )

    meta = json.loads(str(obj["meta_json"]))

    assert H.shape == (num_v, num_e)

    return e_list, e_weight, H, meta


def edge_size_stats(e_list):
    if len(e_list) == 0:
        return {
            "num_edges": 0,
            "edge_size_min": 0,
            "edge_size_max": 0,
            "edge_size_mean": 0.0,
            "num_size2": 0,
            "ratio_size2": 0.0,
            "num_ge3": 0,
            "ratio_ge3": 0.0,
        }

    sizes = np.asarray([len(e) for e in e_list], dtype=np.int64)

    return {
        "num_edges": int(len(e_list)),
        "edge_size_min": int(sizes.min()),
        "edge_size_max": int(sizes.max()),
        "edge_size_mean": float(sizes.mean()),
        "num_size2": int(np.sum(sizes == 2)),
        "ratio_size2": float(np.mean(sizes == 2)),
        "num_ge3": int(np.sum(sizes >= 3)),
        "ratio_ge3": float(np.mean(sizes >= 3)),
    }


def process_scaffold_file(
    in_path,
    out_path,
    label_name,
    scaffold_flag,
    num_v,
    topk,
    min_edge_size,
    save_json,
):
    W_mean, num_time_keys = read_h5_temporal_mean(in_path)
    #w_mean表示该患者平均时间得到的116*116scaffold矩阵，num_time_key表示平均的时间点数

    if W_mean.shape != (num_v, num_v):
        raise ValueError(f"{in_path} scaffold shape={W_mean.shape}, expected=({num_v}, {num_v})")

    e_list, e_weight = scaffold_to_hyperedges(
        W_mean,
        topk=topk,
        min_edge_size=min_edge_size,
        keep_positive=True,
    )

    H, e_weight = hyperedges_to_incidence(num_v, e_list, e_weight)

    subject_id = Path(in_path).stem

    meta = {
        "subject_id": subject_id,
        "label": label_name,
        "source_type": "scaffold",
        "scaffold_flag": int(scaffold_flag),
        "input_path": str(in_path),
        "num_time_keys": int(num_time_keys),
        "num_v": int(num_v),
        "topk": int(topk),
        "min_edge_size": int(min_edge_size),
        "index_base": "zero_based",
        "H_shape": list(H.shape),
    }

    meta.update(edge_size_stats(e_list))

    save_hypergraph_npz(
        out_path=out_path,
        num_v=num_v,
        e_list=e_list,
        e_weight=e_weight,
        H=H,
        meta=meta,
        save_json=save_json,
    )

    return meta


def process_triangle_file(
    in_path,
    out_path,
    label_name,
    scaffold_flag,
    num_v,
    triangle_index,
    topk,
    min_weight,
    save_json,
):
    tri_mean, num_time_keys = read_h5_temporal_mean(in_path)

    expected_len = len(triangle_index)
    if tri_mean.shape != (expected_len,):
        raise ValueError(f"{in_path} triangles shape={tri_mean.shape}, expected=({expected_len},)")

    e_list, e_weight = triangles_to_hyperedges(
        tri_mean,
        triangle_index=triangle_index,
        topk=topk,
        min_weight=min_weight,
        use_abs=False,
    )

    H, e_weight = hyperedges_to_incidence(num_v, e_list, e_weight)#得到对应的关联矩阵

    subject_id = Path(in_path).stem.replace("_triangles", "")

    meta = {
        "subject_id": subject_id,
        "label": label_name,
        "source_type": "triangles",
        "scaffold_flag": int(scaffold_flag),
        "input_path": str(in_path),
        "num_time_keys": int(num_time_keys),
        "num_v": int(num_v),
        "triangle_vector_len": int(expected_len),
        "triangle_topk": int(topk),
        "triangle_min_weight": float(min_weight),
        "index_base": "zero_based",
        "H_shape": list(H.shape),
    }

    meta.update(edge_size_stats(e_list))

    save_hypergraph_npz(
        out_path=out_path,
        num_v=num_v,
        e_list=e_list,
        e_weight=e_weight,
        H=H,
        meta=meta,
        save_json=save_json,
    )

    return meta


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_root",
        type=str,
        default="data/topology/scaffold_1",
        help="Input root containing AD/MCI/NC folders.",
    )
    parser.add_argument(
        "--out_scaffold_root",
        type=str,
        default="data/cache/scaffold_1",
        help="Output root for scaffold hypergraphs.",
    )
    parser.add_argument(
        "--out_triangles_root",
        type=str,
        default="data/cache/triangles",
        help="Output root for triangle hypergraphs.",
    )
    parser.add_argument(
        "--scaffold_flag",
        type=int,
        default=1,
        choices=[1, 2],
        help="Only used in output file names and metadata.",
    )
    parser.add_argument("--triangle_flag", type=int, default=2,
                        help="Triangle filename tag; independent of scaffold type.")
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["scaffold", "triangles", "both"],
    )
    parser.add_argument("--num_v", type=int, default=116)
    parser.add_argument("--scaffold_topk", type=int, default=8)
    parser.add_argument(
        "--scaffold_min_edge_size",
        type=int,
        default=3,
        help="Use 3 if you may later use HyperGCN mediator; use 2 if not.",
    )
    parser.add_argument(
        "--triangle_topk",
        type=int,
        default=1000,
        help="Keep top-k strongest triangle hyperedges per subject.",
    )
    parser.add_argument(
        "--triangle_min_weight",
        type=float,
        default=0.0,
        help="Only keep triangle weights larger than this value before top-k.",
    )
    parser.add_argument(
        "--save_json",
        action=argparse.BooleanOptionalAction, default=True,
        help="Also save readable .json hyperedge list. The .npz is enough for training.",
    )

    args = parser.parse_args()

    if args.num_v < 3 or args.scaffold_topk < 1 or args.triangle_topk < 1:
        parser.error("num_v >= 3 and positive top-k values are required")
    input_root = Path(args.input_root)
    out_scaffold_root = Path(args.out_scaffold_root)
    out_triangles_root = Path(args.out_triangles_root)

    if not input_root.exists():
        raise FileNotFoundError(f"Input root not found: {input_root}")

    triangle_index = build_triangle_index(args.num_v)#(253460, 3) 的数组
    expected_tri_len = args.num_v * (args.num_v - 1) * (args.num_v - 2) // 6    #理论的组合数
    assert len(triangle_index) == expected_tri_len  #检查实际的组合数和理论组合数是否相等

    scaffold_stats = []
    triangle_stats = []

    for label_name in CLASSES:
        class_dir = input_root / label_name

        if not class_dir.exists():
            print(f"[WARN] Missing class dir: {class_dir}")
            continue

        print(f"\n========== Processing class: {label_name} ==========")

        if args.mode in ["scaffold", "both"]:
            scaffold_files = sorted([
                p for p in class_dir.glob("*.hd5")
                if not p.name.endswith("_triangles.hd5")
            ])#找到所有以.hd5结尾但不以_triangles.hd5结尾的文件，即scaffold文件，并筛选出来的文件路径列表按字母顺序进行排序
                #scaffold_files中每个元素都是一个完整位置（路径对象），指向一个scaffold的.hd5文件
            print(f"[scaffold] found {len(scaffold_files)} files in {class_dir}")

            for in_path in scaffold_files:
                subject_id = in_path.stem
                out_path = (
                    out_scaffold_root
                    / label_name
                    / f"{subject_id}_scaffold_flag{args.scaffold_flag}_topk{args.scaffold_topk}.npz"
                )

                try:
                    meta = process_scaffold_file(
                        in_path=in_path,
                        out_path=out_path,
                        label_name=label_name,
                        scaffold_flag=args.scaffold_flag,
                        num_v=args.num_v,
                        topk=args.scaffold_topk,
                        min_edge_size=args.scaffold_min_edge_size,
                        save_json=args.save_json,
                    )
                    scaffold_stats.append(meta)
                    print(
                        f"[OK][scaffold] {subject_id}: "
                        f"num_e={meta['num_edges']}, "
                        f"edge_size_mean={meta['edge_size_mean']:.2f}"
                    )
                except Exception as e:
                    err = {
                        "subject_id": subject_id,
                        "label": label_name,
                        "input_path": str(in_path),
                        "error": repr(e),
                    }
                    scaffold_stats.append(err)
                    print(f"[ERR][scaffold] {subject_id}: {repr(e)}")

        if args.mode in ["triangles", "both"]:
            triangle_files = sorted(class_dir.glob("*_triangles.hd5"))

            print(f"[triangles] found {len(triangle_files)} files in {class_dir}")

            for in_path in triangle_files:
                subject_id = in_path.stem.replace("_triangles", "")
                out_path = (
                    out_triangles_root
                    / label_name
                    / f"{subject_id}_triangles_flag{args.triangle_flag}_top{args.triangle_topk}.npz"
                )

                try:
                    meta = process_triangle_file(
                        in_path=in_path,
                        out_path=out_path,
                        label_name=label_name,
                        scaffold_flag=args.triangle_flag,
                        num_v=args.num_v,
                        triangle_index=triangle_index,
                        topk=args.triangle_topk,
                        min_weight=args.triangle_min_weight,
                        save_json=args.save_json,
                    )
                    triangle_stats.append(meta)
                    print(
                        f"[OK][triangles] {subject_id}: "
                        f"num_e={meta['num_edges']}, "
                        f"edge_size_mean={meta['edge_size_mean']:.2f}"
                    )
                except Exception as e:
                    err = {
                        "subject_id": subject_id,
                        "label": label_name,
                        "input_path": str(in_path),
                        "error": repr(e),
                    }
                    triangle_stats.append(err)
                    print(f"[ERR][triangles] {subject_id}: {repr(e)}")

    out_scaffold_root.mkdir(parents=True, exist_ok=True)
    out_triangles_root.mkdir(parents=True, exist_ok=True)

    if args.mode in ["scaffold", "both"]:
        stats_path = (
            out_scaffold_root
            / f"summary_scaffold_flag{args.scaffold_flag}_topk{args.scaffold_topk}.json"
        )
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(scaffold_stats, f, ensure_ascii=False, indent=2)
        print(f"\nSaved scaffold summary to: {stats_path}")

    if args.mode in ["triangles", "both"]:
        stats_path = (
            out_triangles_root
            / f"summary_triangles_flag{args.triangle_flag}_top{args.triangle_topk}.json"
        )
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(triangle_stats, f, ensure_ascii=False, indent=2)
        print(f"Saved triangles summary to: {stats_path}")

    records = scaffold_stats + triangle_stats
    if not records:
        raise RuntimeError("No matching HDF5 inputs were found.")
    failures = [record for record in records if "error" in record]
    if failures:
        raise RuntimeError(f"Failed to convert {len(failures)} files; see generated summaries.")


if __name__ == "__main__":
    main()