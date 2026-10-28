import torch
import torch.nn as nn
import torch.nn.functional as F
import dhg
import numpy as np
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

from dhg.nn import HGNNPConv
from dhg import Hypergraph
import math
import os
import sys
from .loss import MultiViewTotalLoss



class HGNNP(nn.Module):
    r"""The HGNN+ model proposed in
    `HGNN+: General Hypergraph Neural Networks <https://ieeexplore.ieee.org/document/9795251>`_.

    Args:
        ``in_channels`` (``int``): :math:`C_{in}` is the number of input channels.
        ``hid_channels`` (``int``): :math:`C_{hid}` is the number of hidden channels.
        ``num_classes`` (``int``): The number of classes or output embedding dimension.
        ``use_bn`` (``bool``): If set to ``True``, use batch normalization. Defaults to ``False``.
        ``drop_rate`` (``float``, optional): Dropout ratio. Defaults to ``0.5``.
    """

    def __init__(
        self,
        in_channels: int,
        hid_channels1: int,
        hid_channels2: int,
        use_bn: bool = False,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(HGNNPConv(in_channels, hid_channels1, use_bn=use_bn, drop_rate=dropout))
        self.layers.append(HGNNPConv(hid_channels1, hid_channels2, use_bn=use_bn, is_last=True))

    def forward(self, X: torch.Tensor, hg: "dhg.Hypergraph") -> torch.Tensor:
        r"""The forward function.

        Args:
            ``X`` (``torch.Tensor``): Input vertex feature matrix. Size :math:`(N, C_{in})`.
            ``hg`` (``dhg.Hypergraph``): The hypergraph structure that contains :math:`N` vertices.
        """
        for layer in self.layers:
            X = layer(X, hg)
        return X

class MLP_classifier(nn.Module):
    def __init__(self, num_dim, num_class, classifier_hidden,dropout):
        super().__init__()
        self.linear1 = nn.Linear(num_dim, classifier_hidden)
        self.relu = nn.LeakyReLU()
        self.dropout=nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(classifier_hidden, num_class)
        self.weights_init()

    def weights_init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, x, hg=None, *args):
        x = self.relu(self.linear1(x))
        x = self.dropout(x)
        logits = self.linear2(x)
        return logits
    '''
    在做二分类的时候，logits中存储的是每个患者的两类得分
    logits=tensor([
                [ 2.1, -1.5],  # 受试者 1 的得分：倾向于类别 0
                [-0.5,  1.8],  # 受试者 2 的得分：倾向于类别 1
                [ 0.2,  0.3]   # 受试者 3 的得分：两类比较模糊
            ])
    '''



#将缓存的关联矩阵H转成DHG的Hypergraph对象
def hypergraph_from_incidence(H: Union[np.ndarray, torch.Tensor]) -> Hypergraph:
    """Convert dense incidence matrix (N, E) to DHG Hypergraph."""
    if isinstance(H, torch.Tensor):
        H = H.detach().cpu().numpy()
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


class SubjectHypergraphEncoder(nn.Module):
    """Subject-level encoder.
    forward(X, hg) -> node_emb with shape [N, d]
    输入：初始节点特征，超图结构
    输出：[N, d]的张量，经过超图结构信息编码后的特征
    """
    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        emb_dim: int,
        # use_mediator: bool = False,
        use_bn: bool = False,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.encoder = HGNNP(
            in_channels=in_channels,
            hid_channels1=hid_channels,
            hid_channels2=emb_dim,
            use_bn=use_bn,
            dropout=dropout,
        )

    def forward(
        self,
        X: Union[np.ndarray, torch.Tensor],
        hg: Union[Hypergraph, np.ndarray, torch.Tensor],
    ) -> torch.Tensor:
        if isinstance(X, np.ndarray):#验证X是不是numpy数组
            X = torch.from_numpy(X.astype(np.float32))
        if not torch.is_tensor(X) or X.ndim != 2:
            raise ValueError("X must be a 2-D tensor/ndarray with shape [N, C].")

        if not isinstance(hg, Hypergraph):#验证hg得是Hypergraph对象
            hg = hypergraph_from_incidence(hg)
        hg = hg.to(X.device)
        return self.encoder(X.float(), hg)

class PopulationHypergraphEncoder(nn.Module):
    """Population-level encoder.

    forward(X, hg) -> patient_emb with shape [M, d]
    """

    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        emb_dim: int,
        # use_mediator: bool = False,
        use_bn: bool = False,
        dropout: float = 0.5,
        # fast: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.emb_dim = int(emb_dim)
        self.encoder = HGNNP(
            in_channels=in_channels,
            hid_channels1=hid_channels,
            hid_channels2=emb_dim,
            use_bn=use_bn,
            dropout=dropout,
        )
        self.res_proj = None
        if self.in_channels != self.emb_dim:
            self.res_proj = nn.Linear(self.in_channels, self.emb_dim, bias=False)

    def forward(
        self,
        X: Union[np.ndarray, torch.Tensor],
        hg: Union[Hypergraph, np.ndarray, torch.Tensor],
    ) -> torch.Tensor:
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X.astype(np.float32))
        if not torch.is_tensor(X) or X.ndim != 2:
            raise ValueError("X must be a 2-D tensor/ndarray with shape [M, C].")
        if not isinstance(hg, Hypergraph):
            hg = hypergraph_from_incidence(hg)
        hg = hg.to(X.device)
        x_in = X.float()
        x_res = x_in if self.res_proj is None else self.res_proj(x_in)
        x_out = self.encoder(x_in, hg)
        if x_out.shape == x_res.shape:
            x_out = x_out + x_res
        return x_out

HETERO_EDGE_TYPE_NAMES = ("scaffold_1", "scaffold_2", "triangles")

class TypedHypergraph:
    """
    边类型不同的异质超图
    Attributes:
        num_v: 节点数，这里指ROI数
        e_list: 超边列表，e_list=[[0,1,5,7],[2,3,8],[1,4,9,10],[0,5,6]]
        e_weight: 超边权重，e_weight=[0.8,0.5,1.2,0.7]
        e_type: 超边类型，e_type=[0,0,1,2]
        edge_type_names: 超边类型名称，edge_type_names=("scaffold_1", "scaffold_2", "triangles")
    """

    def __init__(
        self,
        num_v: int,
        e_list: List[List[int]],
        e_weight: List[float],
        e_type: List[int],
        edge_type_names: Tuple[str, ...] = HETERO_EDGE_TYPE_NAMES,
    ):
        if not (len(e_list) == len(e_weight) == len(e_type)):#超边数量一致
            raise ValueError("e_list, e_weight, e_type must have the same length.")
        self.num_v = int(num_v)
        self.e_list = [sorted(set(int(x) for x in e)) for e in e_list]#超边去重并排序
        self.e_weight = [float(w) for w in e_weight]
        self.e_type = [int(t) for t in e_type]
        self.edge_type_names = tuple(edge_type_names)
        incidence_nodes: List[int] = []
        incidence_edges: List[int] = []
        for edge_idx, nodes in enumerate(self.e_list):
            valid_nodes = [int(v) for v in nodes if 0 <= int(v) < self.num_v]
            incidence_nodes.extend(valid_nodes)
            incidence_edges.extend([edge_idx] * len(valid_nodes))
        self.hyperedge_index = torch.tensor(
            [incidence_nodes, incidence_edges], dtype=torch.long
        )
        self.edge_weight = torch.tensor(self.e_weight, dtype=torch.float32)
        self.edge_type = torch.tensor(self.e_type, dtype=torch.long)
        self._tensor_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @property
    def num_e(self) -> int:
        #返回超边总数，当使用hg.num_e时，返回超边总数
        return len(self.e_list)

    def tensors(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        '''
        将超边列表转化为关联矩阵,同时返回超边权重tensor，超边类型tensor
        输入：hg=TypedHypergraph(num_v=5,  e_list=[[0, 2], [0, 1], [1, 2]], e_weight=[0.8, 0.5, 1.0], e_type=[0, 0, 1]，edge_type_names=("scaffold_1", "scaffold_2", "triangles"))
        调用H,ew,et=hg.tensors(cuda)
        可以得到H，N*E：tensor([[1,0,1],[1,1,0],[0,1,0],[1,0,0],[0,0,1]])
                ew:tensor([0.8,0.5,1.0])
                et:tensor([0,0,1])
        '''
        key = str(device)
        if key in self._tensor_cache:
            return self._tensor_cache[key]

        H = torch.zeros((self.num_v, self.num_e), dtype=torch.float32, device=device)
        hyperedge_index = self.hyperedge_index.to(device)
        node_idx = hyperedge_index[0]#关联矩阵的行号
        edge_idx = hyperedge_index[1]
        H[node_idx, edge_idx] = 1.0

        edge_w = torch.tensor(self.e_weight,dtype=torch.float32,device=device,)
        edge_type = torch.tensor(self.e_type,dtype=torch.long,device=device,)

        self._tensor_cache[key] = (H,edge_w,edge_type,)
        return H, edge_w, edge_type

    def to(self, device: torch.device):
        self.tensors(device)
        return self

    def type_counts(self) -> Dict[str, int]:
        '''统计每种类型超边数量'''
        out = {name: 0 for name in self.edge_type_names}
        for t in self.e_type:
            out[self.edge_type_names[int(t)]] += 1
        return out

class RelationalHypergraphConv(nn.Module):
    """
    节点特征聚合到超边，得到超边特征。
    不同类型的超边使用不同的线性变换。
    超边消息再聚合回节点。
    将所有关系类型产生的节点特征直接相加/均值。
    加偏置并使用 Dropout。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_type_names: Tuple[str, ...] = HETERO_EDGE_TYPE_NAMES,
        dropout: float = 0.0,
        eps: float = 1e-8,
        aggregation: str = "mean",
    ):
        super().__init__()
        self.edge_type_names = tuple(edge_type_names)
        self.num_edge_types = len(self.edge_type_names)
        self.eps = float(eps)
        self.dropout = nn.Dropout(dropout)
        self.aggregation = aggregation

        # 不同类型的超边对应不同的超边权重矩阵relation_proj，可训练的
        self.relation_proj = nn.ModuleList(
            [
                nn.Linear(in_channels, out_channels, bias=False)
                for _ in range(self.num_edge_types)
            ]
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor, hg: TypedHypergraph) -> torch.Tensor:
        """
        输入：X节点特征矩阵，116*116
        H：不同超边类型的超边关联矩阵
        输出：更新后的节点特征矩阵
        """
        H ,edge_w,edge_type= hg.tensors(x.device)    #H [N, E];edge_w [E]，第e条超边的权重;edge_type [E]，第 e 条超边的类型编号

        num_v = x.shape[0]
        out_channels = self.relation_proj[0].out_features
        #relation_proj每种超边类型对应一个线性变换矩阵Wr，Wr[D_out, D_in]
        relation_outputs = []
        active_type_ids = []    
        # --------------------------------------------------------------
        # Stage 1: node -> hyperedge, 所有关系类型的超边特征.
        # --------------------------------------------------------------
        edge_degree = H.sum(dim=0).clamp_min(self.eps)            # 超边连接的节点数
        edge_feat = H.t().matmul(x) / edge_degree.unsqueeze(-1)  #he [E, D_in]，第e条超边的特征=这条超边中节点特征之和/连接节点数(度)

        # --------------------------------------------------------------
        # Stage 2: typed hyperedge -> node,不同类型的超边的信息传回当前节点.
        # --------------------------------------------------------------
        out = torch.zeros((num_v, out_channels), dtype=x.dtype, device=x.device)#初始化全0张量，out: [N, D_out]

        for type_id in range(self.num_edge_types):
            mask_e = edge_type == int(type_id)
            '''
            mask_e: [E]，布尔向量，表示第e条超边是否属于当前类型type_id
            例如：edge_type = [0, 0, 1, 2, 1, 2]，type_id = 1
            mask_e = [False, False, True, False, True, False]
            '''
            if not bool(mask_e.any()):#如果当前患者没有这种类型的超边，直接跳过进入下一类型超边
                continue

            H_r = H[:, mask_e]  # [N, E_r]，Er表示当前这种关系类型的超边数量
            w_e = edge_w[mask_e]#[E_r]，当前类型超边的权重
            w_e = torch.nan_to_num(
                w_e, nan=0.0, posinf=0.0, neginf=0.0
            ).clamp_min(0.0)#处理异常权重：将所有负数权重设为 0（只允许非负超边权重，负权重不会表示“负向消息”，而是直接被当成无效权重。）
            # --------------------------------------------------------------
            #stage1：节点信息传递到超边信息
            # --------------------------------------------------------------
            # 当前类型的超边特征he[Er, D_in]，用超边权重we对超边特征加权
            typed_edge_msg = edge_feat[mask_e]* w_e.unsqueeze(-1)

            # 节点连接超边权重和（加权节点度）
            node_degree_r = H_r.matmul(w_e)  # [N]，节点i在r类超边的权重总和，d(i,r)=sum_{e in E_i^r} H*w(e)
            valid_node = node_degree_r > self.eps#[N],bool向量，表示节点i是否有连接的r类超边
            #node_degree_r = [1.5, 0.0, 0.8]，valid_node   = [True, False, True]

            # --------------------------------------------------------------
            #stage2:超边信息传回节点
            # --------------------------------------------------------------
            node_feat_r = H_r.matmul(typed_edge_msg)#[N, D_out]，节点i从r类超边接收到的消息之和
            node_feat_r = node_feat_r / node_degree_r.clamp_min(
                self.eps
            ).unsqueeze(-1)#节点特征除以这个节点连接的超边数，进行归一化
            #r类型的超边经过线性变换矩阵Wr后，得到r类型超边聚合得到的节点特征relation_contribution[N, D_out]
            relation_contribution = self.relation_proj[type_id](node_feat_r)
            relation_contribution = (relation_contribution* valid_node.unsqueeze(-1).to(relation_contribution.dtype))#清除无效超边节点的输出

            relation_outputs.append(relation_contribution)
            active_type_ids.append(type_id)
            # # 当前类型超边聚合得到的节点特征relation_contribution[N, D_out]，累加到out[N, D_out]中
            # out = out + relation_contribution

        #stage3:不同类型超边信息融合到节点上
        R = torch.stack(relation_outputs, dim=0)  # [num_active_types, N, D]
        num_active = R.shape[0]
        if self.aggregation == "sum":
            out = R.sum(dim=0)
        elif self.aggregation == "mean":
            out = R.mean(dim=0)
        elif self.aggregation == "sqrt_sum":
            out = R.sum(dim=0) / math.sqrt(num_active)
        else:
            raise ValueError(f"Unknown aggregation={self.aggregation}")
        
        return self.dropout(out + self.bias)

class HeterogeneousSubjectHypergraphEncoder(nn.Module):
    """Two-layer subject encoder used by the scaffold/triangles view."""

    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        emb_dim: int,
        edge_type_names: Sequence[str] = HETERO_EDGE_TYPE_NAMES,
        dropout: float = 0.5,
        norm_type: str = "layernorm",
    ) -> None:
        super().__init__()
        edge_type_names = tuple(edge_type_names)
        self.conv1 = RelationalHypergraphConv(
            in_channels,
            hid_channels,
            edge_type_names=edge_type_names,
            dropout=dropout,
            aggregation="mean",
        )
        self.conv2 = RelationalHypergraphConv(
            hid_channels,
            emb_dim,
            edge_type_names=edge_type_names,
            dropout=0.0,
            aggregation="mean",
        )
        norm_type = str(norm_type).lower()
        if norm_type == "layernorm":
            self.norm1 = nn.LayerNorm(hid_channels)
            self.norm2 = nn.LayerNorm(emb_dim)
        elif norm_type == "none":
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
        else:
            raise ValueError("view1_norm_type must be 'layernorm' or 'none'.")
        self.residual1 = (
            nn.Identity()
            if in_channels == hid_channels
            else nn.Linear(in_channels, hid_channels, bias=False)
        )
        self.residual2 = (
            nn.Identity()
            if hid_channels == emb_dim
            else nn.Linear(hid_channels, emb_dim, bias=False)
        )

    def forward(self, x: torch.Tensor, hg) -> torch.Tensor:
        if not torch.is_tensor(x) or x.ndim != 2:
            raise ValueError("x must be a 2-D tensor with shape [N, C].")
        
        z1 = self.norm1(self.conv1(x.float(), hg) + self.residual1(x.float()))
        z1 = F.leaky_relu(z1)
        return self.norm2(self.conv2(z1, hg) + self.residual2(z1))

class AttentionPooling(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(emb_dim, 1))

    def forward(self, Z):
        score = self.attention(Z)           # [B, N, 1]
        weight = torch.softmax(score, dim=1)
        f = torch.sum(weight * Z, dim=1)    # [B, d]
        return f, weight

class MultiViewHypergraphModel(nn.Module):
    """
    MultiViewHypergraphModel是一个model对象，包含三个图编码器，融合模块，分类器和损失函数
    当定义model = MultiViewHypergraphModel(...)的时候，得到的是模型结构+可学习参数+前向传播逻辑
    当定义out=model(...)得到的是一次前向传播的输出结果字典
    Forward outputs:
        Z1: [B, N, d]
        Z2: [B, N, d]
        f1: [B, d]
        f2: [B, d]
        f_img: [B, d]
        f_pop: [B, d]
        f_final: [B, *]
        logits: [B, 2]
    """

    def __init__(
        self,
        in_view1: int,
        in_view2: int,
        in_view3: int,
        view1_hidden: int = 128,       # 视图1隐藏层
        subject_out: int = 64,           # 视图1和视图2和视图3的输出
        view2_hidden: int = 128,       # 视图2隐藏层       
        population_hidden: int = 128, # 视图3隐藏层
        img_fuse_dim: int = 64,
        num_classes: int = 2,
        classifier_hidden: int = 128,
        subject_readout_mode: str = "attention_pooling",#从视图1和视图2中读出图嵌入的方式
        img_fuse_mode: str = "concat_linear",  # {"mean", "concat_linear"}，视图1和视图2图嵌入的融合方式
        final_fuse_mode: str = "img_pop",  # {"img_pop", "f1_f2_pop"}，前两个视图融合的图嵌入与视图3的超边表示的融合方式
        use_bn: bool = False,
        view1_dropout: float = 0.3,
        view2_dropout: float = 0.3,
        population_dropout: float = 0.3,
        classifier_dropout: float = 0.3,
        view1_backbone: str = "hetero",
        view1_edge_type_names: Sequence[str] = HETERO_EDGE_TYPE_NAMES,
        view1_norm_type: str = "layernorm",
    ) -> None:
        super().__init__()
        view1_out = subject_out
        view2_out = subject_out
        population_out = img_fuse_dim
        self.img_fuse_mode = img_fuse_mode.lower()
        self.final_fuse_mode = final_fuse_mode.lower()
        self.gamma_proj = nn.Linear(population_out, img_fuse_dim)
        self.beta_proj = nn.Linear(population_out, img_fuse_dim)
        self.view1_backbone = str(view1_backbone).lower()

        if self.view1_backbone == "hgnnp":
            self.subject_encoder_1 = SubjectHypergraphEncoder(
                in_channels=in_view1,
                hid_channels=view1_hidden,
                emb_dim=view1_out,
                use_bn=use_bn,
                dropout=view1_dropout,
            )
        elif self.view1_backbone in {"hetero", "relational_hetero"}:
            self.subject_encoder_1 = HeterogeneousSubjectHypergraphEncoder(
                in_channels=in_view1,
                hid_channels=view1_hidden,
                emb_dim=view1_out,
                edge_type_names=view1_edge_type_names,
                dropout=view1_dropout,
                norm_type=view1_norm_type,
            )
        else:
            raise ValueError("view1_backbone must be one of {'hgnnp', 'hetero', "f"'relational_hetero'}}, got {view1_backbone!r}.")

        # self.subject_encoder_1和 self.subject_encoder_2是[116,d]的张量
        self.subject_encoder_2 = SubjectHypergraphEncoder(
            in_channels=in_view2,
            hid_channels=view2_hidden,
            emb_dim=view2_out,
            use_bn=use_bn,
            dropout=view2_dropout,
        )
        self.subject_readout_mode = str(subject_readout_mode).lower()
        if self.subject_readout_mode == "attention_pooling":
            self.pool1 = AttentionPooling(view1_out)
            self.pool2 = AttentionPooling(view2_out)
        self.population_encoder = PopulationHypergraphEncoder(
            in_channels=in_view3,#672
            hid_channels=population_hidden,
            emb_dim=population_out,
            use_bn=use_bn,
            dropout=population_dropout,
        )

        if self.img_fuse_mode == "concat_linear":
            self.img_fuse_proj = nn.Linear(view1_out + view2_out, img_fuse_dim)
        elif self.img_fuse_mode != "mean":
            raise ValueError("img_fuse_mode must be one of {'mean', 'concat_linear'}")

        if self.final_fuse_mode == "img_pop":
            final_dim = img_fuse_dim
        elif self.final_fuse_mode == "f1_f2_pop":
            final_dim = view1_out + view2_out + population_out
        elif self.final_fuse_mode == "attention":
            d = img_fuse_dim
            self.img_lin = nn.Linear(d, d)
            self.ph_lin = nn.Linear(d, d)
            self.shared_lin = nn.Linear(d, d)

            # 加权求和后仍为 [B, d]，不再是拼接后的 [B, 2d]。
            final_dim = d
        else:
            raise ValueError("final_fuse_mode must be one of {'img_pop', 'f1_f2_pop'}")


        self.classifier = MLP_classifier(final_dim, num_classes,classifier_hidden=classifier_hidden, dropout=classifier_dropout)

        self.loss_fn = MultiViewTotalLoss()

    def set_class_weight(self, class_weight: Optional[torch.Tensor] = None) -> None:
        self.loss_fn.set_class_weight(class_weight)

    #把关联矩阵/tensor 转成 dhg.Hypergraph
    @staticmethod
    def _to_hypergraph(h: Union["dhg.Hypergraph", torch.Tensor]) -> "dhg.Hypergraph":
       
        if callable(getattr(h, "tensors", None)):
            return h
        if isinstance(h, dhg.Hypergraph):
            return h
        if isinstance(h, np.ndarray):
            h = torch.from_numpy(h)
        if not torch.is_tensor(h) or h.ndim != 2:
            raise ValueError(
                "Each H must be a typed hypergraph exposing tensors(device), "
                "a dhg.Hypergraph, or a 2-D incidence tensor [N, E]. "
                f"Received type={type(h).__module__}.{type(h).__name__}."
            )
        H = h.detach().cpu()
        n_nodes, n_edges = H.shape
        edges = []
        for e_idx in range(n_edges):
            nodes = torch.where(H[:, e_idx] > 0)[0].tolist()
            if len(nodes) >= 2:
                edges.append(nodes)
        if len(edges) == 0:
            if n_nodes < 2:
                raise ValueError("Cannot build a valid hypergraph: need at least 2 nodes.")
            edges = [[0, 1]]#边数为0，就连接前两个节点
        return dhg.Hypergraph(n_nodes, edges).to(h.device)
    
        
    #视图3的读出函数，患者为超边的特征=超边中所有节点特征平均值
    def _readout_population_hyperedges(
        self,
        z_nodes: torch.Tensor,
        edge_membership: Union[torch.Tensor, Sequence[torch.Tensor]],
    ) -> torch.Tensor:
        
        masks = [edge_membership[i] for i in range(edge_membership.shape[0])]#list,长度为batch_size,列表中的每个元素为当前这个患者超边与属性节点之间的连接关系
    
        if len(masks) == 0:
            raise ValueError("Empty pop_edge_membership.")

        out = []
        empty_count = 0
        for m in masks:#逐患者
            m = m.to(z_nodes.device)#和z_nodes在同一个设备
            idx = torch.where(m > 0)[0]#获取第m个患者超边中包含的属性节点索引
            if idx.numel() == 0:
                empty_count += 1
                out.append(z_nodes.mean(dim=0))#用所有节点的平均值作为该患者超边（没有任何属性节点）表示
            else:
                out.append(z_nodes[idx].mean(dim=0))#非0位置的属性节点特征的均值位置患者超边表示
        if empty_count > 0:
            warnings.warn(
                f"{empty_count}/{len(masks)} population hyperedges have empty membership. "
                "Fallback to global node-mean embedding was used for these samples.",
                RuntimeWarning,
            )
        return torch.stack(out, dim=0)#out[B,d]

    def forward(
        self,
        X1: Union[torch.Tensor, Sequence[torch.Tensor]],
        H1: Union[torch.Tensor, Sequence[Union["dhg.Hypergraph", torch.Tensor]]],
        X2: Union[torch.Tensor, Sequence[torch.Tensor]],
        H2: Union[torch.Tensor, Sequence[Union["dhg.Hypergraph", torch.Tensor]]],
        X3: Optional[torch.Tensor] = None,
        H3: Optional[Union["dhg.Hypergraph", torch.Tensor]] = None,
        y: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        beta: float = 0.1,
        pop_edge_membership: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
        
    ) -> Dict[str, torch.Tensor]:
        model_device = next(self.parameters()).device
        disjoint_batch = (
            torch.is_tensor(X1)
            and X1.ndim == 2
            and torch.is_tensor(X2)
            and X2.ndim == 2
            and not isinstance(H1, (list, tuple))
            and not isinstance(H2, (list, tuple))
        )#bool
        B = int(y.shape[0])
        if B <= 0 or X1.shape[0] % B != 0 or X2.shape[0] % B != 0:
            raise ValueError("Flattened X1/X2 node counts must be divisible by B.")
        N = X1.shape[0] // B    #脑区节点数

        if X2.shape[0] // B != N:
            raise ValueError("View1 and View2 must have the same nodes per subject.")

        X1 = X1.to(model_device).float()#tensor[B*116,116]
        X2 = X2.to(model_device).float()#tensor[B*116,116]
        # View1
        if self.view1_backbone == "hgnnp":
            if not isinstance(H1, Hypergraph):
            #当编码器使用同质超图的时候，判断这个H1是不是存储的dhg.hypergraph类型
                raise TypeError("view1_backbone='hgnnp' requires batch H1 to be "f"dhg.Hypergraph")
        elif self.view1_backbone in {"hetero", "relational_hetero"}:
            # 当编码器为同质超图的时候，判断这个H1是不是存储的typedhypergraph类型
            if not isinstance(H1, TypedHypergraph):
                raise TypeError("view1_backbone='hetero' requires batch H1 to be "f"TypedHypergraph, but received {type(H1).__name__}.")
                    
        H1 = H1.to(model_device)
        H2 = H2.to(model_device)
        if int(H1.num_v) != int(X1.shape[0]) or int(H2.num_v) != int(X2.shape[0]):
            raise ValueError("X1/H1 or X2/H2 batch node counts do not match.")

        z1 = self.subject_encoder_1(X1, H1)#input:X1,tensor[B*116,116];tensor[B*116,64]
        z2 = self.subject_encoder_2(X2, H2)#tensor[B*116,64]
        Z1 = z1.reshape(B, N, -1)#tensor[B,116,64],脑区节点嵌入
        Z2 = z2.reshape(B, N, -1)#tensor[B,116,64]
        ROI_attn1 = ROI_attn2 = None
        if self.subject_readout_mode == "mean_pooling":
            f1 = Z1.mean(dim=1)#tensor[B,64],患者嵌入
            f2 = Z2.mean(dim=1)#tensor[B,64]
        elif self.subject_readout_mode == "attention_pooling":
            f1, ROI_attn1= self.pool1(Z1)#f1是[B,64],ROI_attn1是[B,116,1]，每个脑区的注意力权重
            f2, ROI_attn2 = self.pool2(Z2)


        if self.img_fuse_mode == "mean":
            f_img = 0.5 * (f1 + f2)
        else:
            f_img = self.img_fuse_proj(torch.cat([f1, f2], dim=-1))#tensor[B,64]
        
        if X3 is None or H3 is None:
            raise ValueError("X3/H3 are required.")
        X3 = X3.to(model_device).float()#tensor[49,trian_number+2]
        hg3 = self._to_hypergraph(H3)#H3是关联矩阵，需要转换成dhg.hypergraph的形式
        if hasattr(hg3, "to"):
            hg3 = hg3.to(model_device)
        
        z3_all = self.population_encoder(X3, hg3)  # [49,64],属性节点特征
        
        #view3读出    
        if pop_edge_membership is None:
            raise ValueError("pop_edge_membership is required in patient-as-hyperedge mode.")
        f_pop = self._readout_population_hyperedges(z3_all, pop_edge_membership)#[B,64]
        #影像和表格融合
        fusion_attention=None
        if self.final_fuse_mode == "img_pop":
            gamma = self.gamma_proj(f_pop)
            mob_beta = self.beta_proj(f_pop)
            f_final = gamma * f_img + mob_beta
        elif self.final_fuse_mode == "f1_f2_pop":
            f_final = torch.cat([f1, f2, f_pop], dim=-1)#f_final,[B,3*64]
        elif self.final_fuse_mode == "attention":
            shared_embed = 0.5 * (f_img + f_pop)
            img_attention = torch.tanh(self.img_lin(f_img))
            pop_attention = torch.tanh(self.ph_lin(f_pop))
            shared_attention = torch.tanh(self.shared_lin(shared_embed))
            f_final = (shared_attention * shared_embed + img_attention * f_img + pop_attention * f_pop)#[B,64]
            fusion_attention = torch.stack([img_attention, pop_attention, shared_attention],dim=1)#[B,3,64]

        logits = self.classifier(f_final)  # [B, num_classes]

        if disjoint_batch and not getattr(self, "_disjoint_batch_debug_printed", False):
            print(
                "[Disjoint subject batch] "
                f"B={B}, X1.shape={tuple(X1.shape)}, X2.shape={tuple(X2.shape)}\n"
                f"View1: num_v={H1.num_v}, num_e={H1.num_e}, "
                f"View2: num_v={H2.num_v}, num_e={H2.num_e}\n"
                f"Z1.shape={tuple(Z1.shape)}, Z2.shape={tuple(Z2.shape)}, "
                f"f1.shape={tuple(f1.shape)}, f2.shape={tuple(f2.shape)}, "
                f"f_img.shape={tuple(f_img.shape)}, f_pop.shape={tuple(f_pop.shape)}, "
                f"logits.shape={tuple(logits.shape)}"
            )
            self._disjoint_batch_debug_printed = True

        out = {
            "Z1": Z1,
            "Z2": Z2,
            "f1": f1,
            "f2": f2,
            "f_img": f_img,
            "f_pop": f_pop,
            # "fusion_attention": fusion_attention,
            "f_final": f_final,
            "logits": logits,
        }
        if fusion_attention is not None:
            out["fusion_attention"] = fusion_attention
        if y is not None:
            y = y.to(model_device)
            if ROI_attn1 is not None:
                out["ROI_attn1"] = ROI_attn1
                out["ROI_attn2"] = ROI_attn2
            out.update(
                self.loss_fn(
                    logits=logits,
                    y=y,
                    Z1=Z1,
                    Z2=Z2,
                    f_img=f_img,
                    f_pop=f_pop,
                    alpha=alpha,
                    beta=beta,
                )
            )
        return out
    

