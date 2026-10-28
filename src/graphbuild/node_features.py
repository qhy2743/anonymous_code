"""Node feature builders for hypergraph construction on ADNI.

Implemented feature builders:
1) Single subject, node=brain region, feature=row of FC matrix.
2) Single subject, node=brain region, feature=one timecourse column.
   Includes per-subject timepoint checking/printing.
3) Population level, node=patient, feature=flattened upper triangle of FC.
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
'''
从原始txt文件中提取节点特征
'''
#标准化患者ID
def _normalize_subject_id(file_stem: str, strip_leading_r: bool = False) -> str:
    """Normalize subject id from filename stem.

    ADNI FC files under ``R`` may be named like ``subject_001.txt``.
    Timecourse files are usually ``subject_001.txt``.
    """
    sid = str(file_stem).strip()
    if strip_leading_r and sid.startswith("r") and len(sid) > 1:
        sid = sid[1:]
    return sid


def _iter_subject_files(
    data_root: str,
    labels: Sequence[str],
    strip_leading_r: bool = False,
) -> List[Tuple[str, str, str]]:
    """返回所有患者文件(label, subject_id, file_path)."""
    records: List[Tuple[str, str, str]] = []
    for label in labels:
        label_dir = os.path.join(data_root, label)
        if not os.path.isdir(label_dir):
            print(f"Warning: folder not found: {label_dir}")
            continue
        for fname in sorted(os.listdir(label_dir)):
            if fname.endswith(".txt"):
                subject_id = _normalize_subject_id(
                    os.path.splitext(fname)[0], strip_leading_r=strip_leading_r
                )
                records.append((label, subject_id, os.path.join(label_dir, fname)))
    return records

#从txt文件中读取矩阵
def _load_txt_matrix(file_path: str) -> np.ndarray:
    """Load txt matrix with whitespace separator."""
    mat = pd.read_csv(file_path, header=None, sep=r"\s+").values
    return mat.astype(np.float32)


def get_single_subject_node_features_from_fc(fc_file: str) -> np.ndarray:
    """Single subject: node=brain region, feature=row of FC matrix.

    Returns:
        X with shape (num_regions, num_regions)
    """
    fc = _load_txt_matrix(fc_file)
    if fc.ndim != 2 or fc.shape[0] != fc.shape[1]:
        raise ValueError(f"FC matrix must be square 2-D, got {fc.shape} from {fc_file}")
    return fc


def build_single_subject_fc_node_features_adni(
    fc_root: str = "data/fc",
    labels: Optional[Sequence[str]] = None,
    normalize_subject_id: bool = True,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Batch load FC node features for AD/MCI/NC.

    Returns:
        {label: {subject_id: X}}, where X shape is (num_regions, num_regions).
    """
    if labels is None:
        labels = ["AD", "MCI", "NC"]

    out: Dict[str, Dict[str, np.ndarray]] = {label: {} for label in labels}
    for label, subject_id, file_path in _iter_subject_files(
        fc_root, labels, strip_leading_r=normalize_subject_id
    ):
        out[label][subject_id] = get_single_subject_node_features_from_fc(file_path)
    return out


def get_single_subject_node_features_from_timecourse(timecourse_file: str) -> Tuple[np.ndarray, int]:
    """Single subject: node=brain region, feature=one timecourse column.

    Input txt format: rows=timepoints, cols=brain regions.

    Returns:
        X: node feature matrix of shape (num_regions, num_timepoints)
        num_timepoints: number of time points for this patient
    """
    ts = _load_txt_matrix(timecourse_file)
    if ts.ndim != 2:
        raise ValueError(f"Timecourse must be 2-D, got {ts.shape} from {timecourse_file}")
    num_timepoints = int(ts.shape[0])
    X = ts.T  # columns become node features
    return X, num_timepoints


def _get_global_min_timepoints(timepoint_dict: Dict[str, Dict[str, int]]) -> int:
    """Get global minimum timepoints across all labels/subjects."""
    vals: List[int] = []
    for per_label in timepoint_dict.values():
        vals.extend(int(v) for v in per_label.values())
    if len(vals) == 0:
        raise ValueError("No valid timecourse files found to compute t_min.")
    return int(min(vals))


def build_single_subject_timecourse_node_features_adni(
    timecourse_root: str = "data/timecourse",
    labels: Optional[Sequence[str]] = None,
    print_timepoints: bool = False,
    align_to_t_min: bool = True,
    t_min: Optional[int] = None,
    save_timepoint_csv: bool = True,
    timepoint_csv_path: str = "outputs/timepoints_summary.csv",
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    批量构造所有患者的timecourse节点特征，对齐到最小时间长度
    """
    if labels is None:
        labels = ["AD", "MCI", "NC"]

    if align_to_t_min:
        ##自定义全局最小时间序列为67，避免每次运行都要检查时间序列长度
        # if t_min is None:
        #     tp_info = check_timepoints_for_all_subjects(
        #         timecourse_root=timecourse_root,
        #         labels=labels,
        #         print_each_subject=print_timepoints,
        #         save_csv=save_timepoint_csv,
        #         csv_path=timepoint_csv_path,
        #     )
        #     t_min = _get_global_min_timepoints(tp_info)
        t_min=67
        if int(t_min) <= 0:
            raise ValueError(f"t_min must be positive, got {t_min}")
        t_min = int(t_min)
        if print_timepoints:
            print(f"Global minimum timepoints t_min={t_min}")

    out: Dict[str, Dict[str, np.ndarray]] = {label: {} for label in labels}

    for label, subject_id, file_path in _iter_subject_files(timecourse_root, labels):
        X, n_t = get_single_subject_node_features_from_timecourse(file_path)
        if align_to_t_min:
            if n_t < t_min:
                raise ValueError(
                    f"Subject [{label}] {subject_id} has only {n_t} timepoints < t_min={t_min}."
                )
            X = X[:, :t_min]
        out[label][subject_id] = X
        if print_timepoints:
            if align_to_t_min:
                print(f"[{label}] {subject_id}: timepoints={n_t}, used={t_min}")
            else:
                print(f"[{label}] {subject_id}: timepoints={n_t}")

    return out


def check_timepoints_for_all_subjects(
    timecourse_root: str = "data/timecourse",
    labels: Optional[Sequence[str]] = None,
    print_each_subject: bool = False,
    save_csv: bool = True,
    csv_path: str = "outputs/timepoints_summary.csv",
) -> Dict[str, Dict[str, int]]:
    """Check and output each subject's number of time points.

    The CSV columns are: ``label``, ``subject_id``, ``timepoints``, ``file_path``.

    Returns:
        {label: {subject_id: num_timepoints}}
    """
    if labels is None:
        labels = ["AD", "MCI", "NC"]

    out: Dict[str, Dict[str, int]] = {label: {} for label in labels}
    rows: List[Dict[str, object]] = []
    for label, subject_id, file_path in _iter_subject_files(timecourse_root, labels):
        ts = _load_txt_matrix(file_path)
        if ts.ndim != 2:
            raise ValueError(f"Timecourse must be 2-D, got {ts.shape} from {file_path}")
        n_t = int(ts.shape[0])
        out[label][subject_id] = n_t
        rows.append(
            {
                "label": label,
                "subject_id": subject_id,
                "timepoints": n_t,
                "file_path": file_path,
            }
        )
        if print_each_subject:
            print(f"[{label}] {subject_id}: timepoints={n_t}")

    if save_csv:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df = pd.DataFrame(rows)
        # Stable ordering for downstream matching
        if len(df) > 0:
            df = df.sort_values(["label", "subject_id"]).reset_index(drop=True)
            t_min = int(df["timepoints"].min())
            if print_each_subject:
                print(f"Global minimum timepoints t_min={t_min}")
        df.to_csv(csv_path, index=False, encoding="utf-8")
        if print_each_subject:
            print(f"Saved timepoint check CSV to: {csv_path}")

    return out


def _flatten_upper_triangle(fc: np.ndarray, include_diagonal: bool = False) -> np.ndarray:
    """Flatten upper triangle of a square FC matrix to 1-D vector."""
    if fc.ndim != 2 or fc.shape[0] != fc.shape[1]:
        raise ValueError(f"FC matrix must be square 2-D, got {fc.shape}")
    k = 0 if include_diagonal else 1
    idx = np.triu_indices(fc.shape[0], k=k)
    return fc[idx].astype(np.float32)


def build_population_node_features_from_fc_upper_triangle(
    fc_root: str = "data/fc",
    labels: Optional[Sequence[str]] = None,
    include_diagonal: bool = False,
    normalize_subject_id: bool = True,
) -> Tuple[np.ndarray, List[str], List[str], Dict[str, int]]:
    """Population-level features: node=patient, feature=flattened FC upper triangle.

    Returns:
        X: shape (num_patients, feature_dim)
        subject_ids: patient id list aligned with X rows
        subject_labels: diagnosis label list aligned with X rows
        subject_to_node: mapping from subject_id to row index
    """
    if labels is None:
        labels = ["AD", "MCI", "NC"]

    subject_ids: List[str] = []
    subject_labels: List[str] = []
    feat_list: List[np.ndarray] = []

    for label, subject_id, file_path in _iter_subject_files(
        fc_root, labels, strip_leading_r=normalize_subject_id
    ):
        fc = _load_txt_matrix(file_path)
        vec = _flatten_upper_triangle(fc, include_diagonal=include_diagonal)
        subject_ids.append(subject_id)
        subject_labels.append(label)
        feat_list.append(vec)

    if len(feat_list) == 0:
        X = np.empty((0, 0), dtype=np.float32)
    else:
        X = np.stack(feat_list, axis=0).astype(np.float32)

    subject_to_node = {sid: i for i, sid in enumerate(subject_ids)}
    return X, subject_ids, subject_labels, subject_to_node

def build_attribute_node_features_from_train_subjects(
    x_bin: np.ndarray,
    subject_ids: Sequence[str],
    train_subject_ids: Sequence[str],
) -> np.ndarray:
    """Build attribute-hypergraph node features from train subjects only."""
    sid_to_row = {str(s).strip(): i for i, s in enumerate(subject_ids)}#根据患者ID列表，从0开始编号索引

    train_idx: List[int] = []
    missing: List[str] = []
    for sid in train_subject_ids:
        sid_str = str(sid).strip()
        if sid_str in sid_to_row:
            train_idx.append(sid_to_row[sid_str])
        else:
            missing.append(sid_str)

    if len(missing) > 0:
        raise ValueError(f"Some train subjects are missing in CSV: {missing[:5]}")
    if len(train_idx) == 0:
        raise ValueError("No valid train subjects found in CSV.")

    X_node = x_bin[np.asarray(train_idx, dtype=np.int64), :].T.astype(np.float32)
    return X_node
