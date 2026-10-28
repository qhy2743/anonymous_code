from __future__ import annotations

import argparse
from .cli import add_data_arguments, data_kwargs
import sys
from dataclasses import dataclass, replace, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple,Union

import numpy as np
from dhg import Hypergraph

from .data import DataBuildConfig, MultiViewSubjectDataset 
from .models import TypedHypergraph 

import json
import os
from datetime import datetime
import torch
from .models import MultiViewHypergraphModel
from .loss import compute_class_weight_tensor
from .train import (
    TrainCommonConfig, ValAccuracyBestState, update_best_by_val_accuracy,
    set_seed, build_fold_loaders, load_fold_files, subject_ids_to_indices,
    load_fold_view3_inputs, build_optimizer, run_one_epoch, label_stats,
    save_training_artifacts,
)



CLASS_ID_TO_NAME = {0: "NC", 1: "MCI", 2: "AD"}
HIGHER_ORDER_EDGE_TYPES = ("scaffold_1", "scaffold_2", "triangles")
PAIRWISE_TASKS = [ ("MCI_vs_NC", "MCI", "NC"), ("AD_vs_MCI", "AD", "MCI"), ("AD_vs_NC", "AD", "NC")]

CLASS_NAME_TO_ID = {v: k for k, v in CLASS_ID_TO_NAME.items()}
TASK_SEED_OFFSETS = {name: index * 1000 for index, (name, _, _) in enumerate(PAIRWISE_TASKS)}

@dataclass
class TrainConfig(TrainCommonConfig):
    use_class_weight: bool = True
    manual_class_weight_by_task: Dict[str, Tuple[float, float]] =field(default_factory=dict)
    pairwise_splits_root: str = "data/splits/pairwise"
    use_pairwise_splits: bool = True
    use_bn:bool=False#用在subject_encoder和population_encoder
    view1_backbone: str = "hetero"
    view1_edge_type_names: Tuple[str, ...] = (
        "scaffold_1",
        "triangles",
    )
    view1_norm_type: str = "layernorm"#只用在异质超图编码器中

    subject_readout_mode:str="attention_pooling"    #{"mean_pooling","attention_pooling" }
    img_fuse_mode: str = "concat_linear"#{"mean",concat_linear}
    final_fuse_mode: str = "img_pop"#{"img_pop","f1_f2_pop","attention"}
    
    artifact_prefix: str = "pairwise"
    task:str="all"


def _to_pair_binary_labels(y_multiclass: torch.Tensor, class_a_id: int, class_b_id: int) -> torch.Tensor:
    # class_a -> 1, class_b -> 0，将全局诊断编号映射为当前任务的二分类标签
    y = torch.full_like(y_multiclass.long(), fill_value=-1)
    y[y_multiclass.long() == int(class_a_id)] = 1
    y[y_multiclass.long() == int(class_b_id)] = 0
    if torch.any(y < 0):
        raise ValueError("Found labels outside the selected pair in current batch.")
    return y



def _ensure_binary_presence(indices: np.ndarray, labels_all: np.ndarray, class_a_id: int, class_b_id: int, split_name: str):
    '''
        确保某个数据集切分中包含当前二分类任务所需的两类样本
        输入：indices数据集患者索引
            labels_all所有标签
            class_a_id，class_b_id
            split_name

    '''
    labs = labels_all[indices]#当前索引位置对应患者的标签
    has_a = np.any(labs == class_a_id)
    has_b = np.any(labs == class_b_id)
    if not (has_a and has_b):
        raise ValueError(
            f"{split_name} split does not contain both classes for pair task: "
            f"class_a={class_a_id} present={has_a}, class_b={class_b_id} present={has_b}"
        )


def _train_one_pair_task(
    dataset: MultiViewSubjectDataset,
    cfg: TrainConfig,
    *,
    task_name: str,
    class_a_name: str,
    class_b_name: str,
    in_view1: int,
    in_view2: int,
    device: torch.device,
) -> Dict[str, object]:
    class_a_id = CLASS_NAME_TO_ID[class_a_name] #2
    class_b_id = CLASS_NAME_TO_ID[class_b_name] #1
    y_all = dataset.labels.cpu().numpy().astype(np.int64)#整个数据集的整型标签
    
    task_splits_dir = os.path.join(cfg.pairwise_splits_root, task_name)
    
    fold_files = load_fold_files(task_splits_dir)

    fold_results = []
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    checkpoint_dir = (
        Path(cfg.summary_save_dir)
        / "checkpoints"
        / f"{cfg.artifact_prefix}_{run_id}"
        / task_name
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for fold_fp in fold_files:
        with open(fold_fp, "r", encoding="utf-8") as f:
            fold_obj = json.load(f)#每折json文件的内容
        fold = int(fold_obj["fold"])
        fold_name = str(fold_obj.get("fold_name", f"fold_{fold}"))#dict.get(key,default)方法，有key对应的值就直接赋值，没有就自动生成fold_name=f"fold_{fold}"
        
        fold_seed = int(cfg.seed + TASK_SEED_OFFSETS[task_name] + fold)
        set_seed(fold_seed)
        #患者ID对应的索引列表
        train_idx = subject_ids_to_indices(dataset, fold_obj["train_subject_ids"])
        val_idx = subject_ids_to_indices(dataset, fold_obj["val_subject_ids"])
        test_idx = subject_ids_to_indices(dataset, fold_obj["test_subject_ids"])
        
        #确保训练验证和测试中都只有当前二分类任务的两类样本
        _ensure_binary_presence(train_idx, y_all, class_a_id, class_b_id, "train")
        _ensure_binary_presence(val_idx, y_all, class_a_id, class_b_id, "val")
        _ensure_binary_presence(test_idx, y_all, class_a_id, class_b_id, "test")
        
        train_loader, val_loader, test_loader = build_fold_loaders(
            dataset, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
            batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        )
        '''
            加载第三视图缓存数据(训练集节点特征X3_train、超图结构H3_train、超边列表H_full和患者ID与超边映射subject_to_edge等)
        '''               
        task_view3_cache_dir = cfg.view3_fold_cache_dir
        fold_view3 = load_fold_view3_inputs(task_name,fold_name, task_view3_cache_dir, device)#dict:X3_train,H3_train,H_full,X3_global_stats,subject_to_edge,hyperedge_size_stats
        X3_train, H3_train = fold_view3["X3_train"], fold_view3["H3_train"]#tensor[49,280],tensor[49,278]
        H_full, subject_to_edge = fold_view3["H_full"], fold_view3["subject_to_edge"]#tensor[49,977],dict,977
        in_view3 = int(X3_train.shape[1])#.shape[1]返回列数，第三个视图的输入特征维度
        #模型构建与初始化
        model = MultiViewHypergraphModel(
                in_view1=in_view1,
                in_view2=in_view2,
                in_view3=in_view3,

                view1_hidden=cfg.view1_hidden,
                view2_hidden=cfg.view2_hidden,
                population_hidden=cfg.population_hidden,

                subject_out=cfg.subject_out,
                img_fuse_dim=cfg.img_fuse_dim,

                num_classes=2,
                classifier_hidden=cfg.classifier_hidden,

                view1_dropout=cfg.view1_dropout,
                view2_dropout=cfg.view2_dropout,
                population_dropout=cfg.population_dropout,
                classifier_dropout=cfg.classifier_dropout,

                subject_readout_mode=cfg.subject_readout_mode,
                img_fuse_mode=cfg.img_fuse_mode,
                final_fuse_mode=cfg.final_fuse_mode,

                use_bn=cfg.use_bn,
                view1_backbone=cfg.view1_backbone,
                view1_edge_type_names=cfg.view1_edge_type_names,
                view1_norm_type=cfg.view1_norm_type,
            ).to(device)#调用MultiViewHypergraphModel的init，创建模型和各层参数，并将数据传到设备上
        
        class_weights = None
        manual_pair_weight = cfg.manual_class_weight_by_task.get(task_name)
        if manual_pair_weight is not None:#手动设置权重
            w_a, w_b = float(manual_pair_weight[0]), float(manual_pair_weight[1])
            class_weights = torch.tensor([w_b, w_a], dtype=torch.float32, device=device)  # [label0=class_b, label1=class_a]
            model.set_class_weight(class_weights)
        elif cfg.use_class_weight:#根据训练集自动计算类别权重
            y_train_bin = (y_all[train_idx] == class_a_id).astype(np.int64)
            #y_train_bin是一个numpy数组，长度为当前二分类任务训练集的样本数，元素为0或1，1表示属于class_a_id类，0表示属于class_b_id类
            class_weights = compute_class_weight_tensor(y_train_bin, num_classes=2, device=device)
            model.set_class_weight(class_weights)

        optimizer = build_optimizer(model, cfg.optimizer_name, cfg.lr, cfg.weight_decay)
        #将转换后的标签重映射为0(b类)，1(a类)标签，new_labels=label_transform(old_labels)
        label_transform = lambda y, a=class_a_id, b=class_b_id: _to_pair_binary_labels(y, a, b)
        
        best_model = ValAccuracyBestState()
        #best_model中有best_state、best_epoch、best_val_accuracy、best_val_f1_at_best_accuracy四个参数

        epoch_logs = []
        for epoch in range(cfg.epochs):
            train_metrics = run_one_epoch(
                model, train_loader,
                X3_train=X3_train, H3_train=H3_train,  H_full=H_full, subject_to_edge=subject_to_edge,
                device=device, alpha=cfg.alpha, beta=cfg.beta, label_transform=label_transform, optimizer=optimizer,
            )
            val_metrics = run_one_epoch(
                model, val_loader,
                X3_train=X3_train, H3_train=H3_train, H_full=H_full, subject_to_edge=subject_to_edge,
                device=device, alpha=cfg.alpha, beta=cfg.beta, label_transform=label_transform, optimizer=None,
            )

            improved = update_best_by_val_accuracy(
                best_model,
                model=model,
                epoch=epoch,
                val_accuracy=float(val_metrics["accuracy"]),
                val_f1=float(val_metrics["f1_macro"]),
            )

            if improved:
                checkpoint_path = checkpoint_dir / f"fold_{fold}_best.pt"
                checkpoint = {
                    # 当前最优 epoch 的权重及对应优化器状态
                    "model_state_dict": best_model.best_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": int(best_model.best_epoch),
                    "best_val_accuracy": float(best_model.best_val_accuracy),
                    "best_val_f1_at_best_accuracy": float(
                        best_model.best_val_f1_at_best_accuracy
                    ),

                    # 重建模型、识别任务和数据划分所需的信息
                    "task": task_name,
                    "fold": int(fold),
                    "fold_name": fold_name,
                    "fold_seed": fold_seed,
                    "label_mapping": {class_b_name: 0, class_a_name: 1},
                    "train_config": asdict(cfg),
                    "data_config": asdict(dataset.cfg),
                    "input_dims": {
                        "in_view1": int(in_view1),
                        "in_view2": int(in_view2),
                        "in_view3": int(in_view3),
                    },
                    "split": fold_obj,
                    "class_weight": (
                        None if class_weights is None
                        else class_weights.detach().cpu()
                    ),
                    "decision_threshold": 0.5,
                }

                # 先写临时文件，再替换，避免写入中断破坏已有 checkpoint
                temp_path = checkpoint_path.with_suffix(".tmp")
                torch.save(checkpoint, temp_path)
                os.replace(temp_path, checkpoint_path)

                print(
                    f"[Checkpoint Saved] {checkpoint_path} "
                    f"(epoch={epoch}, "
                    f"val_acc={best_model.best_val_accuracy:.4f})"
                )

            log_line = (
                f"[{task_name}][Fold {fold}][Epoch {epoch:03d}] "
                f"train_loss={train_metrics['loss']:.4f} "
                f"(ce={train_metrics['loss_cross']:.4f}, con={train_metrics['loss_con']:.4f}, ortho={train_metrics['loss_o']:.4f}) "
                f"train_acc={train_metrics['accuracy']:.4f} train_f1={train_metrics['f1_macro']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"(ce={val_metrics['loss_cross']:.4f}, con={val_metrics['loss_con']:.4f}, ortho={val_metrics['loss_o']:.4f}) "
                f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1_macro']:.4f} "
                f"val_tp={val_metrics['tp']} val_fp={val_metrics['fp']} "
                f"val_fn={val_metrics['fn']} val_tn={val_metrics['tn']} "
                f"val_pred_pos={val_metrics['pred_pos_rate']:.3f} "
                f"val_auc={val_metrics['auc']:.4f}"
            )
            print(log_line)
            epoch_logs.append(
                {
                    "task": task_name,
                    "fold": int(fold),
                    "fold_name": fold_name,
                    "epoch": int(epoch),
                    "train_loss": float(train_metrics["loss"]),
                    "train_loss_cross": float(train_metrics["loss_cross"]),
                    "train_loss_con": float(train_metrics["loss_con"]),
                    "train_loss_o": float(train_metrics["loss_o"]),
                    "train_acc":float(train_metrics["accuracy"]),
                    "train_f1": float(train_metrics["f1_macro"]),
                    "val_loss": float(val_metrics["loss"]),
                    "val_loss_cross": float(val_metrics["loss_cross"]),
                    "val_loss_con": float(val_metrics["loss_con"]),
                    "val_loss_o": float(val_metrics["loss_o"]),
                    "val_acc":float(val_metrics["accuracy"]),
                    "val_f1": float(val_metrics["f1_macro"]),
                    "val_tp": int(val_metrics["tp"]),
                    "val_fp": int(val_metrics["fp"]),
                    "val_fn": int(val_metrics["fn"]),
                    "val_tn": int(val_metrics["tn"]),
                    "val_pred_pos_rate": round(float(val_metrics["pred_pos_rate"]), 3),
                    "val_auc": round(float(val_metrics["auc"]), 4),
                    "best_val_accuracy": float(best_model.best_val_accuracy),
                    "best_val_f1_at_best_accuracy": float(best_model.best_val_f1_at_best_accuracy),
                    
                    "log_line": log_line,
                }
            )
            
                
        #加载最佳模型参数，评估测试集性能            
        
        if best_model.best_state is not None:
            model.load_state_dict(best_model.best_state)

        
        decision_threshold = 0.5

        # 加载最佳模型后，重新计算验证集结果。
        val_final_metrics = run_one_epoch(
            model,
            val_loader,
            X3_train=X3_train,
            H3_train=H3_train,
            H_full=H_full,
            subject_to_edge=subject_to_edge,
            device=device,
            alpha=cfg.alpha,
            beta=cfg.beta,
            label_transform=label_transform,
            optimizer=None,
            decision_threshold=decision_threshold,
        )
        test_metrics = run_one_epoch(
            model, test_loader,
            X3_train=X3_train, H3_train=H3_train, H_full=H_full, subject_to_edge=subject_to_edge,
            device=device, alpha=cfg.alpha, beta=cfg.beta,
            label_transform=label_transform, optimizer=None,
            decision_threshold=decision_threshold,
            collect_attention=(cfg.final_fuse_mode.lower() == "attention"),
        )
        print(
            f"[Threshold][{task_name}][Fold {fold}] "
            # f"objective={cfg.threshold_objective}, threshold={decision_threshold:.4f}, "
            f"val_f1={val_final_metrics['f1_macro']:.4f}, "
            f"test_bal_acc={test_metrics['balanced_accuracy']:.4f}"
        )

        y_train_bin = (y_all[train_idx] == class_a_id).astype(np.int64)#y_train_bin=[True,False……]
        y_val_bin = (y_all[val_idx] == class_a_id).astype(np.int64)
        y_test_bin = (y_all[test_idx] == class_a_id).astype(np.int64)
        fold_results.append(
            {
                "task": task_name,
                "fold": fold,
                "fold_name": fold_name,
                "fold_seed": fold_seed,
                "pair": f"{class_a_name}:{class_b_name}",
                "in_view3": int(in_view3),
                "class_weight": None if class_weights is None else [float(x) for x in class_weights.detach().cpu().tolist()],
                "train_label_stats": label_stats(y_train_bin, num_classes=2),
                "val_label_stats": label_stats(y_val_bin, num_classes=2),
                "test_label_stats": label_stats(y_test_bin, num_classes=2),
                "best_epoch": int(best_model.best_epoch),
                "best_val_accuracy": float(best_model.best_val_accuracy),
                "best_val_f1_at_best_accuracy": float(best_model.best_val_f1_at_best_accuracy),
                # "threshold_objective": cfg.threshold_objective,
                "decision_threshold": float(decision_threshold),
                # "val_f1_at_selected_threshold": float(val_final_metrics["f1_macro"]),
                "val_balanced_accuracy_at_selected_threshold": float(val_final_metrics["balanced_accuracy"]),
                "test_accuracy": float(test_metrics["accuracy"]),
                "test_auc":float(test_metrics["auc"]),
                "test_pr_auc": float(test_metrics["pr_auc"]),
                "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
                "test_specificity": float(test_metrics["specificity"]),
                "test_mcc": float(test_metrics["mcc"]),
                "test_recall":float(test_metrics["recall"]),
                "test_precision":float(test_metrics["precision"]),
                "test_f1_macro": float(test_metrics["f1_macro"]),
                "test_f1_weighted":float(test_metrics["f1_weighted"]),
                "test_f1_binary":float(test_metrics["f1_binary"]),
                "test_loss": float(test_metrics["loss"]),
                "test_loss_cross": float(test_metrics["loss_cross"]),
                "test_loss_con": float(test_metrics["loss_con"]),
                "test_loss_o": float(test_metrics["loss_o"]),
                "test_fusion_attention": test_metrics.get("fusion_attention"),
                "num_train": int(len(train_idx)),
                "num_val": int(len(val_idx)),
                "num_test": int(len(test_idx)),
                "epoch_logs": epoch_logs,
            }
        )

    acc_list = [r["test_accuracy"] for r in fold_results]
    auc_list=[r["test_auc"] for r in fold_results]
    pr_auc_list = [r["test_pr_auc"] for r in fold_results]
    balanced_acc_list = [r["test_balanced_accuracy"] for r in fold_results]
    mcc_list = [r["test_mcc"] for r in fold_results]
    recall_list=[r["test_recall"] for r in fold_results]
    precision_list=[r["test_precision"] for r in fold_results]
    f1_list = [r["test_f1_macro"] for r in fold_results]
    loss_list = [r["test_loss"] for r in fold_results]
    return {
        "task": task_name,
        "pair": f"{class_a_name}:{class_b_name}",
        "num_folds": len(fold_results),
        "fold_results": fold_results,
        "test_accuracy_mean": float(np.mean(acc_list)),
        "test_accuracy_std": float(np.std(acc_list)),
        "test_auc_mean": float(np.mean(auc_list)),
        "test_auc_std": float(np.std(auc_list)),
        "test_pr_auc_mean": float(np.mean(pr_auc_list)),
        "test_pr_auc_std": float(np.std(pr_auc_list)),
        "test_balanced_accuracy_mean": float(np.mean(balanced_acc_list)),
        "test_balanced_accuracy_std": float(np.std(balanced_acc_list)),
        "test_mcc_mean": float(np.mean(mcc_list)),
        "test_mcc_std": float(np.std(mcc_list)),
        "test_recall_mean":float(np.mean(recall_list)),
        "test_recall_std": float(np.std(recall_list)),
        "test_precision_mean":float(np.mean(precision_list)),
        "test_precision_std": float(np.std(precision_list)),
        "test_f1_macro_mean": float(np.mean(f1_list)),
        "test_f1_macro_std": float(np.std(f1_list)),
        "test_loss_mean": float(np.mean(loss_list)),
        "test_loss_std": float(np.std(loss_list)),
    }


def train_three_pairwise_tasks(dataset: MultiViewSubjectDataset, cfg: TrainConfig) -> Dict[str, object]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    sample = dataset[0]
    in_view1 = int(sample["X1"].shape[1])#时间点数
    in_view2 = int(sample["X2"].shape[1])#脑区数
    selected_tasks = [task for task in PAIRWISE_TASKS if cfg.task == "all" or task[0] == cfg.task]
    task_results: List[Dict[str, object]] = []
    for task_name, class_a_name, class_b_name in selected_tasks:#循环训练三个子任务
        task_results.append(
            _train_one_pair_task(
                dataset, cfg,
                task_name=task_name, class_a_name=class_a_name, class_b_name=class_b_name,
                in_view1=in_view1, in_view2=in_view2, device=device,
            )
        )

    summary = {
        "tasks": [x[0] for x in selected_tasks],
        "task_results": task_results,
        "macro_test_accuracy_mean": float(np.mean([t["test_accuracy_mean"] for t in task_results])),#macro三个子任务的平均值
        "macro_test_f1_mean": float(np.mean([t["test_f1_macro_mean"] for t in task_results])),
        "macro_test_loss_mean": float(np.mean([t["test_loss_mean"] for t in task_results])),
        "num_subjects": int(len(dataset)),
        "missing_subjects": dataset.missing_subjects,
    }
    save_paths = save_training_artifacts(
        summary,
        cfg,
        cfg.artifact_prefix,
        data_cfg=dataset.cfg,
        model_hparams={
            "view1_hidden": int(cfg.view1_hidden),
            "view2_hidden": int(cfg.view2_hidden),
            "population_hidden": int(cfg.population_hidden),
            "subject_out": int(cfg.subject_out),
            "img_fuse_dim": int(cfg.img_fuse_dim),
            "classifier_hidden": int(cfg.classifier_hidden),
            "view1_dropout": float(cfg.view1_dropout),
            "view2_dropout": float(cfg.view2_dropout),
            "population_dropout": float(cfg.population_dropout),
            "classifier_dropout": float(cfg.classifier_dropout),
            "img_fuse_mode": str(cfg.img_fuse_mode),
            "final_fuse_mode": str(cfg.final_fuse_mode),           
            "view1_edge_type_names": list(cfg.view1_edge_type_names),
            "view1_norm_type": str(cfg.view1_norm_type),
            "view1_backbone": str(cfg.view1_backbone),
            "view2_backbone": "HGNNP",
            "view3_backbone": "HGNNP",
        },
    )
    if save_paths is not None:
        summary["artifacts"] = save_paths
        if "summary_path" in save_paths:
            print(f"[Summary Saved] {save_paths['summary_path']}")
        if "log_path" in save_paths:
            print(f"[Train Log Saved] {save_paths['log_path']}")
    return summary



@dataclass
class HigherOrderDataConfig(DataBuildConfig):
    """Data configuration for the typed scaffold_1 + triangles view."""

    scaffold1_root: str = ("data/cache/scaffold_1")
    scaffold2_root: str = ("data/cache/scaffold_2")
    triangles_root: str = ("data/cache/triangles")
    edge_types: Tuple[str, ...] = ("scaffold_1", "triangles")
    scaffold_topk: int = 8
    triangle_flag: int = 2
    triangle_topk: int = 1000
    use_edge_weight: bool = True
    edge_weight_norm: str = "mean"  # none / mean / max / minmax,每种类型的超边内部进行权重标准化
    require_all_edge_types: bool = True
    



def _find_scaffold_npz(
    cfg: HigherOrderDataConfig,
    label: str,
    subject_id: str,
    flag: int,
) -> Optional[Path]:
    if int(flag) == 1:
        root = cfg.scaffold1_root
    elif int(flag) == 2:
        root = cfg.scaffold2_root
    else:
        raise ValueError(f"Unsupported scaffold flag: {flag}")
    label_dir = Path(root) / label
    sid = str(subject_id).strip()
    exact = label_dir / (f"{sid}_scaffold_flag{flag}_topk"f"{cfg.scaffold_topk}.npz")#找到存储超图结构的具体npz文件位置
    if exact.is_file():
        return exact
     # 只有精确文件不存在时才执行
    matches = sorted(
        label_dir.glob(
            f"{sid}_scaffold_flag{flag}_*.npz"
        )
    )
    if matches:
        return matches[0]

    return None


def _find_triangles_npz(
    cfg: HigherOrderDataConfig,
    label: str,
    subject_id: str,
) -> Optional[Path]:
    label_dir = Path(cfg.triangles_root) / label
    sid = str(subject_id).strip()
    exact = label_dir / (f"{sid}_triangles_flag{cfg.triangle_flag}_top"f"{cfg.triangle_topk}.npz")
    if exact.is_file():
        return exact
    matches = sorted(
        label_dir.glob(
            f"{sid}_triangles_flag"
            f"{cfg.triangle_flag}_*.npz"
        )
    )
    if matches:
        return matches[0]

    return None


def _find_edge_file(
    cfg: HigherOrderDataConfig,
    label: str,
    subject_id: str,
    edge_type: str,
) -> Optional[Path]:
    if edge_type == "scaffold_1":
        return _find_scaffold_npz(cfg, label, subject_id, flag=1)#获取当前患者存储npz文件具体位置
    if edge_type == "scaffold_2":
            return _find_scaffold_npz(cfg, label, subject_id, flag=2)
    if edge_type == "triangles":
        return _find_triangles_npz(cfg, label, subject_id)
    raise ValueError(
        f"Unsupported edge_type={edge_type!r}; expected {HIGHER_ORDER_EDGE_TYPES}."
    )


def _normalize_edge_weights(weights: Sequence[float], mode: str) -> List[float]:
    weights_np = np.asarray(weights, dtype=np.float32)
    weights_np = np.nan_to_num(weights_np, nan=0.0, posinf=0.0, neginf=0.0)
    mode = str(mode).lower()
    if mode == "none":
        normalized = weights_np
    elif mode == "mean":
        denominator = float(np.mean(np.abs(weights_np)))#平均权重绝对值
        normalized = (weights_np / denominator if denominator > 1e-8 else weights_np)
    elif mode == "max":
        denominator = float(np.max(np.abs(weights_np)))#权重最大绝对值
        normalized = (weights_np / denominator if denominator > 1e-8 else weights_np)
    elif mode == "minmax":
        low, high = float(np.min(weights_np)), float(np.max(weights_np))
        normalized = (
            (weights_np - low) / (high - low)
            if high - low > 1e-8
            else np.ones_like(weights_np)
        )
    else:
        raise ValueError("edge_weight_norm must be one of: none, mean, max, minmax.")
    return normalized.astype(np.float32).tolist()


def load_hyperedge_npz(
    path: Path,
    *,
    use_edge_weight: bool,
    edge_weight_norm: str,
) -> Tuple[int, List[List[int]], List[float]]:
    """Load, validate and within-type de-duplicate one hyperedge NPZ file."""

    with np.load(path, allow_pickle=False) as obj:
        required = {"num_v", "num_e", "edge_nodes_flat", "edge_ptr","e_weight"}#npz文件中必须包含的字段
        missing = sorted(required.difference(obj.files))
        if missing:
            raise KeyError(f"{path} is missing fields: {missing}")

        num_v = int(obj["num_v"])#节点数
        num_e = int(obj["num_e"])#超边数
        flat = np.asarray(obj["edge_nodes_flat"])#所有超边节点展平存储的一维数组
        ptr = np.asarray(obj["edge_ptr"])#每条超边在展平一维数组中的起始位置
        if ptr.ndim != 1 or len(ptr) != num_e + 1:
            raise ValueError(f"{path}: edge_ptr length must be num_e + 1, got {len(ptr)}.")

        raw_edges: List[List[int]] = []#存储成功获取的超边列表
        kept_indices: List[int] = []#给获取的超边设定一个序号
        for edge_idx in range(num_e):
            start, end = int(ptr[edge_idx]), int(ptr[edge_idx + 1])            
            edge = sorted(set(int(vertex) for vertex in flat[start:end].tolist()))#在flat中按照ptr获取超边列表
            
            if len(edge) >= 2:
                raw_edges.append(edge)
                kept_indices.append(edge_idx)

        all_weights = np.asarray(obj["e_weight"], dtype=np.float32).reshape(-1)
        
        if use_edge_weight:            
            raw_weights = _normalize_edge_weights(
                [float(all_weights[idx]) for idx in kept_indices], edge_weight_norm
            )#标准化后的超编权重
        else:
            raw_weights = all_weights

    edge_to_weight: Dict[Tuple[int, ...], float] = {}
    for edge, weight in zip(raw_edges, raw_weights):
        key = tuple(edge)
        edge_to_weight[key] = max(edge_to_weight.get(key, float("-inf")), float(weight))
    if not edge_to_weight:
        raise ValueError(f"{path}: no valid hyperedge contains at least two vertices.")
    return (
        num_v,
        [list(edge) for edge in edge_to_weight.keys()],#双层列表，每个元素是一个超边列表
        list(edge_to_weight.values()),#存储每条超边的权重
    )

HigherOrderH1 = Union[Hypergraph, TypedHypergraph]
def load_higher_order_hypergraph(
    cfg: HigherOrderDataConfig,
    label: str,
    subject_id: str,
    expected_num_v: int,
) -> Tuple[HigherOrderH1, Dict[str, object]]:
    """对某一个患者而言，加载不同类型的超边，构造一个TypedHypergraph对象"""

    if not cfg.edge_types:
        raise ValueError("edge_types must not be empty.")
    if len(set(cfg.edge_types)) != len(cfg.edge_types):#判断我们指定的edge_types中是否有重复元素
        raise ValueError(f"edge_types contains duplicates: {cfg.edge_types}")
    unsupported = sorted(set(cfg.edge_types).difference(HIGHER_ORDER_EDGE_TYPES))#判断我们指定的edge_types是否有不支持的超边类型
    if unsupported:
        raise ValueError(f"Unsupported edge types: {unsupported}")

    all_edges: List[List[int]] = []
    all_weights: List[float] = []
    all_types: List[int] = []
    files: Dict[str, Optional[str]] = {}#每类超边来自哪个文件
    edge_counts: Dict[str, int] = {}#每类边的数量，{"scaffold_1":200,"scaffold_2":200"triangles":500}
    missing_types: List[str] = []

    for local_type_id, edge_type in enumerate(cfg.edge_types):
        path = _find_edge_file(cfg, label, subject_id, edge_type)#查找对应超边类型的文件
        
        num_v, edges, weights = load_hyperedge_npz(
            path,
            use_edge_weight=cfg.use_edge_weight,
            edge_weight_norm=cfg.edge_weight_norm,
        )
        #int list list
        if num_v != expected_num_v:#检查ROI数量
            raise ValueError(
                f"[{label}] {subject_id}: {edge_type} num_v={num_v}, "
                f"but FC has {expected_num_v} ROIs."
            )
        files[edge_type] = str(path)
        edge_counts[edge_type] = len(edges)
        all_edges.extend(edges)#合并不同类型的超边
        all_weights.extend(weights)
        all_types.extend([local_type_id] * len(edges))
    # print(subject_id,label,edge_counts)
    if missing_types and cfg.require_all_edge_types:
        raise FileNotFoundError(
            f"[{label}] {subject_id} is missing edge types: {missing_types}"
        )
    if not all_edges:
        raise ValueError(f"[{label}] {subject_id} has no usable higher-order edges.")

    edge_type_set = set(cfg.edge_types)
    is_homogeneous_h1 = (len(cfg.edge_types) == 1 or edge_type_set == {"scaffold_1", "scaffold_2"})
    
    if is_homogeneous_h1:
        edge_to_weight: Dict[Tuple[int, ...], float] = {}
        for edge, weight in zip(all_edges, all_weights):
            #循环处理每条超边，看是否有重复超边，重复超边的权重保留最大的
            edge_key = tuple(sorted(set(int(v) for v in edge)))
            if len(edge_key) < 2:
                continue
            # scaffold_1 和 scaffold_2 合并时处理跨文件重复超边
            edge_to_weight[edge_key] = max(edge_to_weight.get(edge_key, float("-inf")),float(weight))
        homogeneous_edges = [
            list(edge_key)
            for edge_key in edge_to_weight.keys()
        ]
        homogeneous_weights = list(edge_to_weight.values())

        if cfg.use_edge_weight:
            h1 = Hypergraph(
                num_v=expected_num_v,
                e_list=homogeneous_edges,
                e_weight=homogeneous_weights,
            )
        else:
            h1 = Hypergraph(
                num_v=expected_num_v,
                e_list=homogeneous_edges,
            )

        hg_type = "homogeneous_dhg"
    else:
        h1 = TypedHypergraph(
            num_v=expected_num_v,
            e_list=all_edges,
            e_weight=all_weights,
            e_type=all_types,
            edge_type_names=cfg.edge_types,
        )
        hg_type="edge_type_heterogeneous"
    
    metadata: Dict[str, object] = {
        "hg_type": hg_type,
        "files": files,
        "num_edges_by_type": edge_counts,
        "num_edges_total": h1.num_e,
        "edge_type_names": list(cfg.edge_types),
        "missing_edge_types": missing_types,
        "use_edge_weight": cfg.use_edge_weight,
        "edge_weight_norm": cfg.edge_weight_norm,
    }
    return h1, metadata


class HigherOrderMultiViewSubjectDataset(MultiViewSubjectDataset):
    """
    独立的三视图异质超图数据集。
    View 1:
        X1 = FC 节点特征
        H1 = TypedHypergraph(
            scaffold_1 + scaffold_2 + triangles
        )
    View 2:
        X2 = FC 节点特征
        H2 = KNN Hypergraph
    """

    def __init__(self, cfg: Optional[HigherOrderDataConfig] = None) -> None:
        cfg = cfg or HigherOrderDataConfig()

        # MultiViewSubjectDataset loads H1 and H2 together.  Point temporary H1
        # at the KNN cache so no LASSO file is needed; H1 is replaced below.
        base_cfg = DataBuildConfig(
            fc_root=cfg.fc_root,
            timecourse_root=cfg.timecourse_root,
            csv_path=cfg.csv_path,
            labels=cfg.labels,
            normalize_subject_id=cfg.normalize_subject_id,
            view1_cache_dir=cfg.view2_cache_dir,#暂时让H1指向H2
            view2_cache_dir=cfg.view2_cache_dir,
            cache_hypergraph_objects=cfg.cache_hypergraph_objects,
        )
        super().__init__(base_cfg)

        keep_indices: List[int] = []#记录成功加载的高阶超图的患者
        higher_order_h1 = []
        self.view1_metadata: Dict[str, Dict[str, object]] = {}#高阶超图元信息
        self.higher_order_errors: List[Dict[str, str]] = []#加载失败的信息

        for idx, subject_id in enumerate(self.subject_ids):#遍历每个患者，加载异质超图
            label = CLASS_ID_TO_NAME[int(self.labels[idx].item())]
            expected_num_v = int(self.X1_list[idx].shape[0])#节点数
            try:
                hypergraph, metadata = load_higher_order_hypergraph(cfg, label, subject_id, expected_num_v)
            except Exception as exc:
                self.higher_order_errors.append({"subject_id": subject_id, "label": label, "reason": repr(exc)})
                continue
            keep_indices.append(idx)
            higher_order_h1.append(hypergraph)
            self.view1_metadata[subject_id] = metadata

        if not keep_indices:
            raise RuntimeError("No subject loaded a valid typed scaffold_1+ scaffold_2+ triangles view. "f"First errors: {self.higher_order_errors[:3]}")

        self.subject_ids = [self.subject_ids[idx] for idx in keep_indices]
        self.labels = self.labels[keep_indices]
        self.X1_list = [self.X1_list[idx] for idx in keep_indices]
        self.H1_list = higher_order_h1#异质超图的关联矩阵替换原始的H1
        self.X2_list = [self.X2_list[idx] for idx in keep_indices]
        self.H2_list = [self.H2_list[idx] for idx in keep_indices]
        self.cfg = cfg
        self.missing_subjects["view1_higher_order"] = [
            item["subject_id"] for item in self.higher_order_errors
        ]

        print(
            f"[higher-order view1] loaded={len(self.subject_ids)}, "
            f"skipped={len(self.higher_order_errors)}, "
            f"edge_types={cfg.edge_types}, weighted={cfg.use_edge_weight}"
        )
        if self.higher_order_errors:
            print(
                "[Typed higher-order view1] first errors="
                f"{self.higher_order_errors[:5]}"
            )


def run_complete_higher_order_pipeline(
    data_cfg: Optional[HigherOrderDataConfig] = None,
    train_cfg: Optional[TrainConfig] = None,
) -> Dict[str, object]:
    """Train the requested pairwise tasks with the typed higher-order view."""

    data_cfg = data_cfg or HigherOrderDataConfig()
    train_cfg = train_cfg or TrainConfig()
    train_cfg = replace(
        train_cfg,
        artifact_prefix="pairwise",
    )
    dataset = HigherOrderMultiViewSubjectDataset(data_cfg)
    return train_three_pairwise_tasks(dataset, train_cfg)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("Three-view pairwise classification: typed weighted scaffold_1 + ""triangles / KNN / tabular population hypergraph"))
    add_data_arguments(parser, HigherOrderDataConfig)
    parser.add_argument("--summary_save_dir", default="outputs/pairwise")    
    parser.add_argument(
        "--edge_types",
        nargs="+",
        choices=HIGHER_ORDER_EDGE_TYPES,
        default=["scaffold_1","triangles"],
    )
    parser.add_argument(
            "--task",
            choices=["all"] + [task[0] for task in PAIRWISE_TASKS],
            default="all",
            help="Binary task to train; all runs the three pairwise tasks.",
        )           
    #是否允许使用边权，所有类型超边边权都存在
    parser.add_argument("--use_edge_weight", action=argparse.BooleanOptionalAction, default=True)    
    parser.add_argument("--edge_weight_norm",choices=("none", "mean", "max", "minmax"),default="mean",)
    parser.add_argument("--view1_norm_type",choices=("none", "layernorm"),default="layernorm",)
        
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--view1_hidden", type=int, default=128)
    parser.add_argument("--view2_hidden", type=int, default=128)
    parser.add_argument("--population_hidden", type=int, default=128)
    parser.add_argument("--subject_out", type=int, default=64)
    parser.add_argument("--img_fuse_dim", type=int, default=64)

    parser.add_argument("--classifier_hidden", type=int, default=32)

    parser.add_argument("--view1_dropout", type=float, default=0.4)
    parser.add_argument("--view2_dropout", type=float, default=0.4)
    parser.add_argument("--population_dropout", type=float, default=0.4)
    parser.add_argument("--classifier_dropout", type=float, default=0.4)    

    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--beta", type=float, default=40)
    
    parser.add_argument("--device", default=TrainConfig.device)
    parser.add_argument("--pairwise_splits_root", default=TrainConfig.pairwise_splits_root)
    parser.add_argument("--view3_fold_cache_dir", default=TrainConfig.view3_fold_cache_dir)
    return parser.parse_args(argv)



def main() -> None:
    args = parse_args()
    data_cfg = HigherOrderDataConfig(
        **data_kwargs(args),
        edge_types=tuple(args.edge_types),        
        use_edge_weight=args.use_edge_weight,        
        edge_weight_norm=args.edge_weight_norm,
    )
    edge_type_set = set(data_cfg.edge_types)
    is_homogeneous_h1 = (len(data_cfg.edge_types) == 1 or edge_type_set == {"scaffold_1", "scaffold_2"})
    if is_homogeneous_h1:
        view1_backbone = "hgnnp"
    else:
        view1_backbone = "hetero"
    train_cfg = TrainConfig(        
        pairwise_splits_root=args.pairwise_splits_root,
        view3_fold_cache_dir=args.view3_fold_cache_dir,
        task=args.task, 
        summary_save_dir=args.summary_save_dir,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        lr=args.lr,
        weight_decay=args.weight_decay,

        view1_hidden=args.view1_hidden,
        view2_hidden=args.view2_hidden,
        population_hidden=args.population_hidden,

        subject_out=args.subject_out,
        img_fuse_dim=args.img_fuse_dim,

        classifier_hidden=args.classifier_hidden,

        view1_dropout=args.view1_dropout,
        view2_dropout=args.view2_dropout,
        population_dropout=args.population_dropout,
        classifier_dropout=args.classifier_dropout,
        
        alpha=args.alpha,
        beta=args.beta,
        view1_norm_type=args.view1_norm_type,
        view1_backbone=view1_backbone,
        view1_edge_type_names=tuple(args.edge_types),#!!!
        device=args.device,
    )#传入的参数重赋值，没有传入的参数使用TrainConfig中的默认值
    summary = run_complete_higher_order_pipeline(data_cfg, train_cfg)
    print(summary)


if __name__ == "__main__":
    main()
