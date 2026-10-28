"""Dataset/DataLoader for multi-view training (view1/view2 only, cache-loading mode)."""

from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset
from dhg import Hypergraph

import os
import sys

from ..graphbuild.node_features import (
    build_single_subject_fc_node_features_adni,
    build_single_subject_timecourse_node_features_adni,
)
from .models import TypedHypergraph 


LABEL_TO_INT = {"NC": 0, "MCI": 1, "AD": 2}


@dataclass
class DataBuildConfig:
    fc_root: str = "data/fc"
    timecourse_root: str = "data/timecourse"
    csv_path: str = "data/clinical.csv"
    labels: Sequence[str] = ("AD", "MCI", "NC")
    normalize_subject_id: bool = True    
    view1_cache_dir: Optional[str] = "data/cache/view1"
    view2_cache_dir: Optional[str] = "data/cache/knn"
    cache_hypergraph_objects: bool = True#关联矩阵H需要转换成dhg.Hypergraph对象缓存


def _flatten_nested_subject_dict_with_label(
    nested: Dict[str, Dict[str, np.ndarray]]
) -> Dict[str, Tuple[str, np.ndarray]]:
    out: Dict[str, Tuple[str, np.ndarray]] = {}
    for label, per_label in nested.items():
        for sid, arr in per_label.items():
            out[sid] = (str(label), arr)
    return out

#从缓存目录中加载某个患者的关联矩阵H.npy文件，返回numpy数组
def _load_h_from_cache(cache_dir: str, label: str, subject_id: str) -> np.ndarray:
    sid = str(subject_id).strip()
    candidates = [sid]
    if sid.startswith("r") and len(sid) > 1:
        candidates.append(sid[1:])
    else:
        candidates.append(f"r{sid}")

    tried = []
    for cand in candidates:
        path = os.path.join(cache_dir, label, f"{cand}_H.npy")
        tried.append(path)
        if os.path.isfile(path):
            return np.load(path).astype(np.float32)
    raise FileNotFoundError(" ; ".join(tried))

#将关联矩阵H转换成dhg.Hypergraph对象
def _incidence_to_hypergraph(H: np.ndarray) -> Hypergraph:
    H = np.asarray(H)
    if H.ndim != 2:
        raise ValueError(f"H must be 2-D, got shape={H.shape}")
    num_nodes, num_edges = H.shape
    hyperedges = []
    for e_idx in range(num_edges):
        nodes = np.where(H[:, e_idx] > 0)[0].tolist()
        if len(nodes) >= 2:
            hyperedges.append(nodes)
    if len(hyperedges) == 0:
        if num_nodes < 2:
            raise ValueError("Cannot build a valid hypergraph: need at least 2 nodes.")
        hyperedges = [[0, 1]]
    return Hypergraph(num_nodes, hyperedges)

def _batch_disconnected_hypergraphs(hg_list: Sequence[Hypergraph]) -> Hypergraph:
    """Merge subject hypergraphs with node offsets, without padding."""

    all_edges: List[List[int]] = []
    all_weights: List[float] = []
    node_offset = 0
    for hg_i in hg_list:
        if not isinstance(hg_i, Hypergraph):
            raise TypeError("H2 must contain dhg.Hypergraph objects.")
        e_list, e_weight = hg_i.e
        all_edges.extend(
            [[int(v) + node_offset for v in edge] for edge in e_list]
        )
        all_weights.extend(float(weight) for weight in e_weight)
        node_offset += int(hg_i.num_v)

    return Hypergraph(num_v=node_offset, e_list=all_edges, e_weight=all_weights)



class MultiViewSubjectDataset(Dataset):
    '''
    dataset=MultiViewSubjectDataset(cfg)
    则dataset结构如下：
        self.subject_ids: List[str]
        self.labels: torch.Tensor，shape [N]
        self.X1_list: List[Tensor]
        self.H1_list: List[Tensor or Hypergraph]
        self.X2_list: List[Tensor]
        self.H2_list: List[Tensor or Hypergraph]
        其中第 i 个患者的数据分散存在这些容器的第 i 个位置，靠“同一索引 i”对齐。
        调用 dataset[i] 时，__getitem__ 才把这些第 i 位元素临时组装成你看到的那个字典。
    '''

    def __init__(self, cfg: Optional[DataBuildConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = DataBuildConfig()
        self.cfg = cfg
        
        fc_nested = build_single_subject_fc_node_features_adni(
            fc_root=cfg.fc_root,
            labels=cfg.labels,
            normalize_subject_id=cfg.normalize_subject_id,
        )
        t_min=67
        tc_nested = build_single_subject_timecourse_node_features_adni(
            timecourse_root=cfg.timecourse_root,
            labels=cfg.labels,
            print_timepoints=False,
            align_to_t_min=True,
            t_min=t_min,
            save_timepoint_csv=False,
        )
        fc_dict = _flatten_nested_subject_dict_with_label(fc_nested)
        tc_dict = _flatten_nested_subject_dict_with_label(tc_nested)

        self.subject_ids: List[str] = []
        self.missing_subjects = {
            "fc": [],
            "timecourse": [],
            "diagnosis": [],
            "view1_cache": [],
            "view2_cache": [],
        }

        self.labels: List[int] = []
        self.X1_list: List[torch.Tensor] = []
        self.H1_list: List[Union[torch.Tensor, Hypergraph]] = []
        self.X2_list: List[torch.Tensor] = []
        self.H2_list: List[Union[torch.Tensor, Hypergraph]] = []
        #对齐患者：subject_id，必须同时有FC和timecourse
        all_subject_ids = sorted(set(fc_dict.keys()).union(tc_dict.keys()))#合并fc_dict和tc_dict的患者ID集合，并排序,all_subject_ids是列表
        for sid in all_subject_ids:
            if sid not in fc_dict:
                self.missing_subjects["fc"].append(sid)#缺失fc矩阵
                continue
            if sid not in tc_dict:
                self.missing_subjects["timecourse"].append(sid)#缺失timecourse
                continue
            #必须有诊断类别        
            fc_label, fc_x = fc_dict[sid]
            tc_label, tc_x = tc_dict[sid]
            diag_label = None   #str
            if str(fc_label) in LABEL_TO_INT:
                diag_label = str(fc_label)#优先使用FC文件夹中的标签
            elif str(tc_label) in LABEL_TO_INT:
                diag_label = str(tc_label)
            if diag_label is None:
                self.missing_subjects["diagnosis"].append(sid)
                continue
            # #能从缓存中加载H1和H2    
            label_candidates = [diag_label, fc_label, tc_label]#加载所有标签
            tried_labels = []
            H1 = None
            H2 = None
            for lb in label_candidates:
                lb = str(lb)
                if lb in tried_labels:
                    continue
                tried_labels.append(lb)
                try:
                    H1 = _load_h_from_cache(cfg.view1_cache_dir, lb, sid)#根据标签和患者id确定缓存的H1和H2位置
                    H2 = _load_h_from_cache(cfg.view2_cache_dir, lb, sid)
                    break
                except FileNotFoundError:
                    continue

            if H1 is None:
                self.missing_subjects["view1_cache"].append(sid)
                continue
            if H2 is None:
                self.missing_subjects["view2_cache"].append(sid)
                continue

            fc_x = fc_x.astype(np.float32)
            tc_x = tc_x.astype(np.float32)
            if fc_x.ndim != 2 or fc_x.shape[0] != fc_x.shape[1]:#FC必须是方阵
                raise ValueError(f"{sid}: FC must be square, got {tuple(fc_x.shape)}")
            if tc_x.ndim != 2:#TC必须是2D
                raise ValueError(f"{sid}: timecourse must be 2-D, got {tuple(tc_x.shape)}")
            if fc_x.shape[0] != tc_x.shape[0]:#FC和TC的ROI数量需要保持一致
                raise ValueError(f"{sid}: ROI mismatch, FC={fc_x.shape[0]}, TC={tc_x.shape[0]}")

            self.subject_ids.append(sid)#sid经过上述检查后的患者ID列表
            self.labels.append(LABEL_TO_INT[diag_label])#将字符串标签转换成整数标签 
            # self.X1_list.append(torch.from_numpy(tc_x))#X1是时间序列特征，转换成torch.Tensor对象
            #！！！！由于时间序列作为输入的结果不好，所以我们选择使用FC矩阵作为输入
            self.X1_list.append(torch.from_numpy(fc_x))
            if cfg.cache_hypergraph_objects:
                self.H1_list.append(_incidence_to_hypergraph(H1))#缓存H1成dhg.Hypergraph对象
            else:
                self.H1_list.append(torch.from_numpy(H1))
            self.X2_list.append(torch.from_numpy(fc_x))#X2是FC特征，转换成torch.Tensor对象
            if cfg.cache_hypergraph_objects:
                self.H2_list.append(_incidence_to_hypergraph(H2))#缓存H2成dhg.Hypergraph对象
            else:
                self.H2_list.append(torch.from_numpy(H2))

        if len(self.subject_ids) == 0:
            missing_counts = {k: len(v) for k, v in self.missing_subjects.items()}
            raise RuntimeError(
                "No aligned subjects found across raw features and view1/view2 cache files. "
                f"missing_counts={missing_counts}."
            )
        self.labels = torch.tensor(self.labels, dtype=torch.long)#将标签列表转换成torch.Tensor对象

    def __len__(self) -> int:
        return len(self.subject_ids)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        '''
        从数据集中按照索引idx获取样本，idx是self.subject_ids列表的下标，一个位置编号，该患者sid在数据集中的索引位置。
        返回一个字典，包含以下键值对：
        '''
        return {
            "subject_id": self.subject_ids[idx],
            "label": self.labels[idx],
            "X1": self.X1_list[idx],
            "H1": self.H1_list[idx],
            "X2": self.X2_list[idx],
            "H2": self.H2_list[idx],
        }

def multiview_disjoint_collate_fn(
    batch: List[Dict[str, object]],
) -> Dict[str, object]:
    """Collate View1/View2 as disconnected subject hypergraphs."""
    #这里的batch:长度为batch_size的列表，列表中每个元素都是一个字典（存储subject_id,lable,X1,H1,X2,H2）
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    H1_list = [item["H1"] for item in batch]#batch个患者中的H1都拿出来放在一个list中
    if isinstance(H1_list[0],TypedHypergraph):
        edge_type_names = tuple(H1_list[0].edge_type_names)
        all_edges: List[List[int]] = []#batch_size个患者的超边放在一个列表里
        all_weights: List[float] = []
        all_types: List[int] = []
        node_offset = 0 
        edge_offset = 0 
        for item, H1_i in zip(batch, H1_list):
            #遍历batch中每个患者,zip是将两个列表中的元素配成一对        
            for local_edge_idx, (edge, weight, edge_type) in enumerate(zip(H1_i.e_list, H1_i.e_weight, H1_i.e_type)):
                #遍历当前这个患者中的每条边，local_edge_idx表示第几条边
                global_edge_idx = local_edge_idx + edge_offset
                if global_edge_idx != len(all_edges):
                    raise RuntimeError("Unexpected H1 edge offset while collating.")
                all_edges.append(
                    [
                        int(v) + node_offset#之前节点序号增加116
                        for v in edge
                        if 0 <= int(v) < int(H1_i.num_v)
                    ]
                )
                all_weights.append(float(weight))
                all_types.append(int(edge_type))
            node_offset += int(H1_i.num_v)#每处理完一个患者就增加一个当前患者节点数
            edge_offset += int(H1_i.num_e)#每处理完一个患者就增加一个当前患者的超边数
    
        H1 = TypedHypergraph(
            num_v=node_offset,
            e_list=all_edges,
            e_weight=all_weights,
            e_type=all_types,
            edge_type_names=edge_type_names,
        )#batch H1

    elif isinstance(H1_list[0], Hypergraph):
        H1 = _batch_disconnected_hypergraphs(H1_list)

    else:
        raise TypeError("H1 must contain TypedHypergraph or dhg.Hypergraph objects.")
    
    H2_list = [item["H2"] for item in batch]
    for item, H2_i in zip(batch, H2_list):
        if not isinstance(H2_i, Hypergraph):
            raise TypeError("H2 must contain dhg.Hypergraph objects.")
        if int(item["X2"].shape[0]) != int(H2_i.num_v):
            raise ValueError("X2 node count does not match H2.num_v.")
    H2 = _batch_disconnected_hypergraphs(H2_list)

    return {
        "subject_id": [item["subject_id"] for item in batch],#长度为batch_size的列表
        "label": torch.stack([item["label"] for item in batch], dim=0),#tensor，[B,1]
        "X1": torch.cat([item["X1"] for item in batch], dim=0),#tensor,[B*116,116]
        "H1": H1,
        "X2": torch.cat([item["X2"] for item in batch], dim=0),#tensor，[B*116,116]
        "H2": H2,
    }





