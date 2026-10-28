import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class SCELoss(nn.Module):

    def __init__(self, alpha: float = 3):
        super().__init__()
        self.alpha = alpha

    def forward(self, x, y):
        x = F.normalize(x, p=2, dim=-1)
        y = F.normalize(y, p=2, dim=-1)
        loss = (1 - (x * y).sum(dim=-1)).pow_(self.alpha)
        loss = loss.mean()
        return loss


class IntraSubjectNodeContrastiveLoss(nn.Module):
    """患者内节点级对比损失（对称 InfoNCE）"""

    def __init__(self, temperature: float = 0.07, eps: float = 1e-8):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.ndim != 3 or x2.ndim != 3:
            raise ValueError("x1 and x2 must be 3D tensors with shape [B, N, D].")

        if x1.shape != x2.shape:
            raise ValueError(f"x1 and x2 must have the same shape, got {x1.shape} vs {x2.shape}.")

        B, N, _ = x1.shape
        z1 = F.normalize(x1, p=2, dim=-1, eps=self.eps)
        z2 = F.normalize(x2, p=2, dim=-1, eps=self.eps)

        sim = torch.matmul(z1, z2.transpose(1, 2)) / self.temperature
        labels = torch.arange(N, device=x1.device)

        loss_12 = F.cross_entropy(
            sim.reshape(B * N, N),
            labels.unsqueeze(0).expand(B, N).reshape(B * N),
        )
        loss_21 = F.cross_entropy(
            sim.transpose(1, 2).reshape(B * N, N),
            labels.unsqueeze(0).expand(B, N).reshape(B * N),
        )

        return 0.5 * (loss_12 + loss_21)


class OrthogonalityLoss(nn.Module):
    """患者级表示之间的正交损失"""

    def __init__(self, eps: float = 1e-8, normalize: bool = True):
        super().__init__()
        self.eps = eps
        self.normalize = normalize

    def forward(self, x_img: torch.Tensor, x_pop: torch.Tensor) -> torch.Tensor:
        if x_img.ndim != 2 or x_pop.ndim != 2:
            raise ValueError("x_img and x_pop must be 2D tensors with shape [B, D].")
        if x_img.shape != x_pop.shape:
            raise ValueError(
                f"x_img and x_pop must have the same shape, got {x_img.shape} vs {x_pop.shape}."
            )

        if self.normalize:
            f_img = F.normalize(x_img, p=2, dim=-1, eps=self.eps)
            f_pop = F.normalize(x_pop, p=2, dim=-1, eps=self.eps)
        else:
            f_img = x_img
            f_pop = x_pop

        dot = (f_img * f_pop).sum(dim=-1)
        return (dot.abs() + dot.pow(2)).mean()


def compose_total_loss(
    l_cross: torch.Tensor,
    l_con: torch.Tensor,
    l_ortho: torch.Tensor,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    """L = Lcross + alpha * Lcon + beta * Lo."""
    return l_cross + float(alpha) * l_con + float(beta) * l_ortho


def compute_class_weight_tensor(
    labels: np.ndarray,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
    #根据标签labels统计每类样本数量,counts=[n0,n1,n2]
    n_samples = float(counts.sum())
    weights = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        if counts[c] > 0:
            weights[c] = n_samples / (float(num_classes) * float(counts[c]))
            #Wc=N_total/C*N_c
        else:
            weights[c] = 0.0
    return torch.tensor(weights, dtype=torch.float32, device=device)


class MultiViewTotalLoss(nn.Module):
    """统一总损失: L = Lcross + alpha * Lcon + beta * Lo"""

    def __init__(
        self,
        class_weight: Optional[torch.Tensor] = None,
        *,
        temperature: float = 0.07,
        ortho_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.loss_cross = nn.CrossEntropyLoss(weight=class_weight)
        self.loss_con = IntraSubjectNodeContrastiveLoss(temperature=temperature)
        self.loss_o = OrthogonalityLoss(normalize=ortho_normalize)

    def set_class_weight(self, class_weight: Optional[torch.Tensor] = None) -> None:
        self.loss_cross = nn.CrossEntropyLoss(weight=class_weight)

    def forward(
        self,
        *,
        logits: torch.Tensor,
        y: torch.Tensor,
        Z1: torch.Tensor,
        Z2: torch.Tensor,
        f_img: torch.Tensor,
        f_pop: torch.Tensor,
        alpha: float,
        beta: float,
    ) -> Dict[str, torch.Tensor]:
        l_cross = self.loss_cross(logits, y.long())#y.long将y 转换成 torch.int64 类型
        l_con = self.loss_con(Z1, Z2)
        l_o = self.loss_o(f_img, f_pop)
        l_total = compose_total_loss(l_cross, l_con, l_o, alpha=alpha, beta=beta)
        return {
            "loss_cross": l_cross,
            "loss_con": l_con,
            "loss_o": l_o,
            "loss": l_total,
        }
