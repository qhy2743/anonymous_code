"""Shared training utilities for multimodel training entry scripts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import json
import os
import random
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset
import torch.optim as optim

from .models import MultiViewHypergraphModel
import os
import sys

from .data import MultiViewSubjectDataset, multiview_disjoint_collate_fn


@dataclass
class TrainCommonConfig:
    epochs: int = 100
    patience: int = 10
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-3
    optimizer_name: str = "adam"
    view1_hidden: int = 128       # 视图1隐藏层
    subject_out: int = 64           # 视图1和视图2和视图3的输出
    view2_hidden: int = 128       # 视图2隐藏层       
    population_hidden: int = 128 # 视图3隐藏层
    img_fuse_dim: int = 64
    classifier_hidden: int = 64
    view1_dropout: float = 0.3
    view2_dropout: float = 0.3
    population_dropout: float = 0.3
    classifier_dropout: float = 0.3
    alpha: float = 0.3
    beta: float = 0.05
    seed: int = 12345
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    summary_save_dir: str = "outputs"
    save_summary: bool = True
    save_train_log: bool = True
    view3_fold_cache_dir: str = "data/cache/clinical_pairwise"
    

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

#看下别的论文算的是用Logit还是标签
def compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    decision_threshold: float = 0.5,
) -> Dict[str, float]:
    gt = labels.detach().cpu().numpy()
    probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()#二分类中正类概率
    threshold = float(decision_threshold)
    pred = (probs >= threshold).astype(np.int64)
    acc = accuracy_score(gt, pred)
    precision = precision_score(gt, pred, average="macro", zero_division=0)
    recall = recall_score(gt, pred, average="macro", zero_division=0)
    f1_macro = f1_score(gt, pred, average="macro", zero_division=0)
    f1_weighted = f1_score(gt, pred, average="weighted", zero_division=0)
    f1_binary = f1_score(gt, pred, average="binary", zero_division=0)
    cm = confusion_matrix(gt, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / max(tn + fp, 1))
    try:
        auc = roc_auc_score(gt, probs)
        pr_auc = average_precision_score(gt, probs)
    except ValueError:
        # 极端情况：某一类不存在（例如全是0或全是1）
        auc = 0.0
        pr_auc = 0.0
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "f1_binary": float(f1_binary),
        "auc": float(auc),
        "pr_auc": float(pr_auc),
        "balanced_accuracy": float(balanced_accuracy_score(gt, pred)),
        "specificity": specificity,
        "mcc": float(matthews_corrcoef(gt, pred)),
        "decision_threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "pred_pos_rate": float((pred == 1).mean()),
        "true_pos_rate": float((gt == 1).mean()),
        "prob_pos_mean": float(probs.mean()),
    }


def build_fold_loaders(
    dataset: MultiViewSubjectDataset,
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    batch_size: int,
    num_workers: int,
):
    train_set = Subset(dataset, train_idx.tolist())#Subset在完整dataset数据集上找到train_idx索引对应的样本，得到train_set
    val_set = Subset(dataset, val_idx.tolist())
    test_set = Subset(dataset, test_idx.tolist())

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=multiview_disjoint_collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=multiview_disjoint_collate_fn)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=multiview_disjoint_collate_fn)
    
    return train_loader, val_loader, test_loader


def load_fold_files(task_splits_dir: str) -> List[str]:
    '''
        从数据划分目录中找到五折划分文件,输入五折划分文件目录，输出列表files,files=["第一折存储完整路径"，……"第五折存储完整路径"]
        每一折json的结构：
        {
        "train_subject_ids": [...],
        "val_subject_ids": [...],
        "test_subject_ids": [...]
        }
    '''
    if not os.path.isdir(task_splits_dir):
        raise FileNotFoundError(f"task_splits_dir not found: {task_splits_dir}")
    files = sorted(
        os.path.join(task_splits_dir, x)
        for x in os.listdir(task_splits_dir)#遍历当前目录的所有文件名
        if x.startswith("fold_") and x.endswith(".json")#x就是找到的符合筛选条件的文件名，eg:fold_0.json
        #将x与划分文件存储的根目录task_splits_dir拼接起来，得到划分文件的完整路径
    )
    if not files:
        raise RuntimeError(f"No fold_*.json found in {task_splits_dir}")
    return files


def subject_ids_to_indices(dataset: MultiViewSubjectDataset, subject_ids: List[str]) -> np.ndarray:
    '''
    输入：数据集对象以及要查找的患者ID列表
    输出：想要查找的患者ID列表对应的索引列表
    '''
    sid_to_idx = {sid: i for i, sid in enumerate(dataset.subject_ids)}#sid_to_idx={"患者ID1": 索引0, "患者ID2": 索引1, ...}，将数据集中要查找的患者ID和对应的索引建立映射关系
    missing = [sid for sid in subject_ids if sid not in sid_to_idx]
    if missing:
        raise ValueError(f"Subjects missing in dataset: {missing[:10]}")
    return np.asarray([sid_to_idx[sid] for sid in subject_ids], dtype=np.int64)


def load_fold_view3_inputs(
    task_name:str,
    fold_name: str,
    cache_root: str,
    device: torch.device,
) -> Dict[str, object]:
    '''
    输入：每折名字，存储每折的路径，设备
    输出：字典
    '''
    fold_dir = os.path.join(cache_root, task_name, fold_name)
    meta_fp = os.path.join(fold_dir, "view3_fold_meta.json")#subject_id 到超边编号的映射等元信息
    hfull_fp = os.path.join(fold_dir, "view3_fold_H_full.npy")#全体患者对应的超边 membership（节点）
    htrain_fp = os.path.join(fold_dir, "view3_fold_H_train_edges.npy")#训练阶段使用的第三视图超图关联矩阵
    xtrain_fp = os.path.join(fold_dir, "view3_fold_X_node_train_pattern.npy")#第三视图使用的训练集的节点特征
    # xtrain_fp = os.path.join(fold_dir, "view3_fold_X_node_train_svd_32.npy")
    xglobal_fp = os.path.join(fold_dir, "view3_fold_X_node_global_stats.npy")
    
    with open(meta_fp, "r", encoding="utf-8") as f:
        meta = json.load(f)
    x3_train = torch.from_numpy(np.load(xtrain_fp).astype(np.float32)).to(device)
    x3_global_stats = None
    if os.path.isfile(xglobal_fp):
        x3_global_stats = torch.from_numpy(np.load(xglobal_fp).astype(np.float32)).to(device)
        if x3_global_stats.ndim != 2:
            raise ValueError(f"X_node_global_stats must be 2D, got shape={tuple(x3_global_stats.shape)}")
        if x3_global_stats.shape[0] != x3_train.shape[0]:
            raise ValueError(
                "X_node_global_stats node-count mismatch with X3_train: "
                f"{x3_global_stats.shape[0]} vs {x3_train.shape[0]}"
            )
        x3_train = torch.cat([x3_train, x3_global_stats], dim=1)
    x3_train = torch.nn.functional.normalize(x3_train, p=2, dim=0)
    return {
        "X3_train": x3_train,
        "H3_train": torch.from_numpy(np.load(htrain_fp).astype(np.float32)).to(device),
        "H_full": torch.from_numpy(np.load(hfull_fp).astype(np.float32)).to(device),
        "X3_global_stats": x3_global_stats,
        "subject_to_edge": {str(k): int(v) for k, v in meta["subject_to_edge"].items()},
        "hyperedge_size_stats": meta.get("hyperedge_size_stats", {}),
    }


def build_batch_edge_membership(
    *,
    batch_subject_ids,
    h_full: torch.Tensor,
    subject_to_edge: Dict[str, int],
    device: torch.device,
) -> torch.Tensor:
   #从h_full([49,977])中提取当前患者的关联矩阵
    cols = []
    for sid in batch_subject_ids:
        if sid not in subject_to_edge:
            raise KeyError(f"subject_id={sid} is missing in fold view3 subject_to_edge.")
        cols.append(h_full[:, int(subject_to_edge[sid])].float())
       
    return torch.stack(cols, dim=0).to(device)


def build_optimizer(model: MultiViewHypergraphModel, name: str, lr: float, weight_decay: float):
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        raise ValueError("No trainable parameters found for optimizer.")
    name_l = str(name).lower()
    if name_l == "adam":
        return optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name_l == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name_l == "sgd":
        return optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {name}")




def run_one_epoch(
    model: MultiViewHypergraphModel,
    loader,
    *,
    X3_train: torch.Tensor,
    H3_train: torch.Tensor,
    H_full: torch.Tensor,
    subject_to_edge: Dict[str, int],
    device: torch.device,
    alpha: float,
    beta: float,
    label_transform: Callable[[torch.Tensor], torch.Tensor],
    optimizer=None,
    decision_threshold: float = 0.5,
    return_outputs: bool = True,
    collect_attention: bool = False,
) -> Dict[str, float]:
    '''
    输出：metrics字典
    {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "f1_binary": float(f1_binary),
        "auc": float(auc),
        "loss":list(loss_meter)
    }

    '''
    is_train = optimizer is not None#判断是训练阶段还是验证/测试
    if is_train:
        model.train()#将模型设置为训练运行模式，为后面的 batch forward 做准备，还没有开始训练
    else:
        model.eval()
    all_logits, all_labels = [], []

    # 每个 batch 保存一份统计结果。
    attention_batch_records = []

    # 累计整个 loader 的三个注意力平方和。
    # 顺序固定为：img、pop、shared。
    total_attention_energy = torch.zeros(
        3, dtype=torch.float64
    )

    attention_num_subjects = 0
    attention_feature_dim = None

    # 共享注意力平方和过小时，不计算比值。
    attention_eps = 1e-12

    def _summarize_attention_energy(energy):
        """
        energy: [3]，依次是 img、pop、shared 的注意力平方和。
        返回可直接保存到 JSON 的统计结果。
        """
        if not torch.isfinite(energy).all().item():
            raise ValueError("Attention energy contains NaN or Inf.")

        result = {
            "energy_sums": {
                "img": float(energy[0].item()),
                "pop": float(energy[1].item()),
                "shared": float(energy[2].item()),
            },
            "valid": False,
            "scores": None,
            "weights": None,
        }

        # 分母太小时，保留平方和，但不输出不稳定的权重。
        if energy[2].item() <= attention_eps:
            return result

        # 对应 f(A_img, A_shared) 和 f(A_pop, A_shared)。
        scores = energy[:2] / energy[2]  # [2]

        # 仅在影像、属性两种模态之间做 Softmax。
        weights = torch.softmax(scores, dim=0)  # [2]

        result["valid"] = True
        result["scores"] = {
            "img": float(scores[0].item()),
            "pop": float(scores[1].item()),
        }
        result["weights"] = {
            "img": float(weights[0].item()),
            "pop": float(weights[1].item()),
        }

        return result


    
    loss_sums = {key: 0.0 for key in ("loss", "loss_cross", "loss_con", "loss_o")}#字典初始化：{'loss': 0.0, 'loss_cross': 0.0, 'loss_con': 0.0, 'loss_o': 0.0}
    num_samples = 0
    
    for batch in loader:        
        X1 = batch["X1"].to(device)#[B*116,116]
        X2 = batch["X2"].to(device)#[B*116,116]
        
        H1 = batch["H1"] #num_v:B*116
        if callable(getattr(H1, "tensors", None)):
            H1.tensors(device)
        elif not (hasattr(H1, "device") and H1.device == device):
            H1 = H1.to(device)
        H2 = batch["H2"] #num_v:B*116
        if not (hasattr(H2, "device") and H2.device == device):
            H2 = H2.to(device)

        y = label_transform(batch["label"].to(device))
        
        edge_membership = build_batch_edge_membership(
            batch_subject_ids=batch["subject_id"],
            h_full=H_full,
            subject_to_edge=subject_to_edge,
            device=device,
        )#[B,49],每个患者包含的属性节点有哪些
        if is_train:
            optimizer.zero_grad()#每个batch计算结束后清除
        with torch.set_grad_enabled(is_train):#训练的时候，set_grad_enabled(True)开始计算梯度；验证或测试，set_grad_enabled(False)不计算梯度
            #forward
            out = model(
                X1=X1, H1=H1, X2=X2, H2=H2,
                X3=X3_train, H3=H3_train, y=y,#训练阶段，传入标签y
                alpha=alpha, beta=beta,
                pop_edge_membership=edge_membership,
            )
            loss = out["loss"]
            if is_train:
                loss.backward()#损失回传
                optimizer.step()#更新参数
        batch_size = int(y.shape[0])
        num_samples += batch_size#记录一个epoch处理的实际患者数量
        for key in loss_sums:#将输出结果out中的总损失、交叉熵损失、对比损失、正交损失都拿出来，放在前面定义的loss_sums这个空字典的对应位置
            if key in out:
                loss_sums[key] += (float(out[key].detach().cpu().item()) * batch_size)
        all_logits.append(out["logits"].detach())#模型预测输出,list,长度=num_samples/batch_size,列表中每个元素是一个tensor[B,2]
        all_labels.append(y.detach())#真实标签,list,列表中每个元素是一个tensor[B,1]
        
        if collect_attention:
            if "fusion_attention" not in out:
                raise ValueError("collect_attention=True requires out['fusion_attention'].")

            # [B, 3, d]，三个分支依次为 img、pop、shared。
            # 这里只做统计，不参与反向传播。
            attention = out["fusion_attention"].detach().to(device="cpu",dtype=torch.float64,)

            if (attention.ndim != 3 or attention.shape[0] != batch_size or attention.shape[1] != 3):
                raise ValueError("fusion_attention must have shape [B, 3, d].")

            attention_feature_dim = int(attention.shape[2])

            # 对患者维度 B 和特征维度 d 求平方和。
            # 得到 [3]：E_img、E_pop、E_shared。
            batch_energy = attention.square().sum(dim=(0, 2))

            # 计算当前 batch 的两个分数和两个模态权重。
            batch_record = _summarize_attention_energy(batch_energy)
            batch_record["batch_index"] = len(attention_batch_records)
            batch_record["num_subjects"] = batch_size
            batch_record["subject_ids"] = [str(sid) for sid in batch["subject_id"]]

            attention_batch_records.append(batch_record)

            # 累计原始平方和，供整个测试集的总体统计使用。
            total_attention_energy += batch_energy
            attention_num_subjects += batch_size
        
    logits_cat = torch.cat(all_logits, dim=0)#拼接所有batch得到整个数据集的，[num_samples,2]
    labels_cat = torch.cat(all_labels, dim=0)#[num_samples,1]
    metrics = compute_metrics(logits_cat, labels_cat, decision_threshold)
    for key, value in loss_sums.items():
        metrics[key] = float(value / max(num_samples, 1))
    if return_outputs:
        metrics["_logits"] = logits_cat.detach().cpu()
        metrics["_labels"] = labels_cat.detach().cpu()
    if attention_batch_records:
        # 先汇总整个 loader 的平方和，再计算比值和 Softmax。
        overall_result = _summarize_attention_energy(
            total_attention_energy
        )

        metrics["fusion_attention"] = {
            "method": "shared_normalized_attention_energy",
            "scope": "entire_loader",
            "feature_dim": attention_feature_dim,
            "num_subjects": attention_num_subjects,
            "num_batches": len(attention_batch_records),
            "denominator_eps": attention_eps,

            # 整个 loader 的统计结果。
            "overall": overall_result,

            # 每个 batch 的统计结果。
            "batch_records": attention_batch_records,
        }
    
    return metrics



@dataclass
class ValAccuracyBestState:
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch: int = -1
    best_val_accuracy: float = -1.0
    best_val_f1_at_best_accuracy: float = -1.0


def update_best_by_val_accuracy(
    state: ValAccuracyBestState,
    *,
    model,
    epoch: int,
    val_accuracy: float,
    val_f1: float,
    min_delta: float = 1e-4,
) -> bool:
    val_accuracy = float(val_accuracy)
    val_f1 = float(val_f1)

    accuracy_improved = (
        val_accuracy > state.best_val_accuracy + min_delta
    )
    accuracy_tied = (
        abs(val_accuracy - state.best_val_accuracy) <= min_delta
    )
    f1_improved = (
        val_f1 > state.best_val_f1_at_best_accuracy + min_delta
    )

    # Accuracy 更高时保存；
    # Accuracy 相同时，使用验证集 F1 作为次级判据。
    if accuracy_improved or (accuracy_tied and f1_improved):
        state.best_val_accuracy = val_accuracy
        state.best_val_f1_at_best_accuracy = val_f1
        state.best_epoch = int(epoch)
        state.best_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        return True

    return False



def label_stats(labels: np.ndarray, num_classes: int) -> Dict[str, object]:
    '''
        统计各类样本数量以及比例
    '''
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes)
    total = int(counts.sum())
    ratios = (counts / max(total, 1)).tolist()
    return {"counts": [int(c) for c in counts.tolist()], "ratios": [float(r) for r in ratios], "total": total}


def _to_json_friendly(obj: Any) -> Any:
    '''
        将各种类型的数据都转换成可写入json的格式
    '''
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_friendly(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_friendly(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def save_training_artifacts(
    summary: Dict[str, object],
    cfg: TrainCommonConfig,
    filename_prefix: str,
    *,
    data_cfg: Optional[object] = None,
    model_hparams: Optional[Dict[str, object]] = None,
    extra_hparams: Optional[Dict[str, object]] = None,
):
    # Persist hyperparameters in one shared place for all train entry scripts.
    hyper = dict(summary.get("hyperparameters", {}))
    hyper["train_config"] = _to_json_friendly(cfg)
    if data_cfg is not None:
        hyper["data_config"] = _to_json_friendly(data_cfg)
    if model_hparams is not None:
        hyper["model_hparams"] = _to_json_friendly(model_hparams)
    if extra_hparams is not None:
        hyper["extra_hparams"] = _to_json_friendly(extra_hparams)
    summary["hyperparameters"] = hyper

    if not (cfg.save_summary or cfg.save_train_log):
        return None
    os.makedirs(cfg.summary_save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_paths = {}

    if cfg.save_summary:
        summary_path = os.path.join(cfg.summary_save_dir, f"{filename_prefix}_{timestamp}.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        save_paths["summary_path"] = summary_path

    if cfg.save_train_log:
        log_path = os.path.join(cfg.summary_save_dir, f"{filename_prefix.replace('summary', 'log')}_{timestamp}.jsonl")
        with open(log_path, "w", encoding="utf-8") as f:
            for fold_obj in summary.get("fold_results", []):
                for log_obj in fold_obj.get("epoch_logs", []):
                    f.write(json.dumps(log_obj, ensure_ascii=False) + "\n")
            for task_obj in summary.get("task_results", []):
                for fold_obj in task_obj.get("fold_results", []):
                    for log_obj in fold_obj.get("epoch_logs", []):
                        f.write(json.dumps(log_obj, ensure_ascii=False) + "\n")
        save_paths["log_path"] = log_path

    return save_paths
