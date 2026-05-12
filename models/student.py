"""
Student Network: FastKAN-based Cross-modal Encoder
基于FastKAN的跨模态学生网络
融合RANEH的语义保持机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from .fastkan import FastKAN, FastKANEncoder


class SemanticPreservingModule(nn.Module):
    """
    语义保持模块
    来自RANEH的核心创新
    用于保持身份语义信息
    """

    def __init__(
        self,
        embed_dim: int,
        num_samples: int = 100,
        epsilon: float = 1e-8
    ):
        """
        初始化语义保持模块

        Args:
            embed_dim: 嵌入维度
            num_samples: 样本数量
            epsilon: 数值稳定性参数
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_samples = num_samples
        self.epsilon = epsilon

        # 可学习的语义原型
        self.semantic_prototypes = nn.Parameter(
            torch.randn(num_samples, embed_dim)
        )

        # 语义相似度调整层
        self.similarity_adjust = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim)
        )

        # 辅助原型投影，用于保留论文中的原型语义建模能力
        self.prototype_projector = nn.Linear(embed_dim, num_samples)

    def compute_semantic_similarity(
        self,
        features: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算语义相似度矩阵

        Args:
            features: 特征张量 (batch_size, embed_dim)
            labels: 可选的标签信息

        Returns:
            语义相似度矩阵
        """
        # 返回 batch 内两两语义相似度，和 Jaccard 目标保持同一矩阵形状
        features_norm = F.normalize(features, p=2, dim=-1)
        return torch.mm(features_norm, features_norm.t())

    def identity_semantic_loss(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        image_labels: torch.Tensor,
        text_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算身份语义损失

        Args:
            image_features: 图像特征
            text_features: 文本特征
            image_labels: 图像标签
            text_labels: 文本标签

        Returns:
            身份语义损失
        """
        # batch 内语义相似度
        image_identity = self.compute_semantic_similarity(image_features)
        text_identity = self.compute_semantic_similarity(text_features)

        # 基于多标签的 Jaccard 目标
        image_labels = image_labels.float()
        text_labels = text_labels.float()
        intersection = torch.mm(image_labels, text_labels.t())
        union = image_labels.sum(dim=-1, keepdim=True) + text_labels.sum(dim=-1, keepdim=True).t() - intersection
        target_sim = intersection / (union + self.epsilon)

        return F.mse_loss(image_identity, target_sim) + F.mse_loss(text_identity, target_sim)

    def forward(
        self,
        features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            features: 输入特征

        Returns:
            包含语义信息的字典
        """
        semantic_sim = self.compute_semantic_similarity(features)
        adjusted = self.similarity_adjust(features)
        prototype_logits = self.prototype_projector(adjusted)

        return {
            'semantic_similarity': semantic_sim,
            'adjusted_features': adjusted,
            'prototype_logits': prototype_logits,
            'prototypes': self.semantic_prototypes
        }


class BroadcastNodeEmbedding(nn.Module):
    """
    广播节点嵌入单元
    来自RANEH的创新设计
    用于捕获深层模态关系
    """

    def __init__(
        self,
        embed_dim: int,
        num_nodes: int = 50,
        dropout: float = 0.1
    ):
        """
        初始化广播节点嵌入单元

        Args:
            embed_dim: 嵌入维度
            num_nodes: 节点数量
            dropout: dropout比率
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_nodes = num_nodes

        # 可学习的节点嵌入
        self.node_embeddings = nn.Parameter(
            torch.randn(num_nodes, embed_dim)
        )

        # 节点关系建模
        self.relation_network = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim)
        )

        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        # 输出变换
        self.output_transform = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        nn.init.xavier_uniform_(self.node_embeddings)

    def compute_node_relations(
        self,
        features: torch.Tensor
    ) -> torch.Tensor:
        """
        计算节点关系

        Args:
            features: 特征张量 (batch_size, embed_dim)

        Returns:
            节点关系矩阵
        """
        batch_size = features.shape[0]

        # 扩展特征和节点到相同维度用于关系建模
        # features_expanded: (batch, num_nodes, embed_dim)
        features_expanded = features.unsqueeze(1).expand(-1, self.num_nodes, -1)
        nodes_expanded = self.node_embeddings.unsqueeze(0).expand(batch_size, -1, -1)

        # 拼接并通过关系网络得到 relations: (batch, num_nodes, embed_dim)
        combined = torch.cat([features_expanded, nodes_expanded], dim=-1)
        relations = self.relation_network(combined)

        # 使用多头注意力：query 为 features (作为单一查询 token)，key/value 为 relations
        # shapes (batch, seq_len, embed_dim) with batch_first=True
        query = features.unsqueeze(1)  # (batch, 1, embed_dim)
        key = relations  # (batch, num_nodes, embed_dim)
        value = relations

        attn_output, _ = self.attention(query, key, value)
        attn_output = attn_output.squeeze(1)  # (batch, embed_dim)

        return attn_output

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            image_features: 图像特征
            text_features: 文本特征

        Returns:
            增强后的图像和文本特征
        """
        # 计算节点关系
        image_enhanced = self.compute_node_relations(image_features)
        text_enhanced = self.compute_node_relations(text_features)

        # 输出变换
        image_enhanced = self.output_transform(image_enhanced)
        text_enhanced = self.output_transform(text_enhanced)

        return image_enhanced, text_enhanced


class StudentNetwork(nn.Module):
    """
    学生网络
    基于FastKAN的轻量级跨模态编码器
    融合RANEH的语义保持机制
    """

    def __init__(
        self,
        image_input_dim: int = 2048,
        text_input_dim: int = 768,
        text_vocab_size: int = 49408,
        embed_dim: int = 512,
        hash_dim: int = 32,
        hidden_dims: list = None,
        num_semantic_nodes: int = 100,
        num_broadcast_nodes: int = 50,
        **fastkan_kwargs
    ):
        """
        初始化学生网络

        Args:
            image_input_dim: 图像输入维度
            text_input_dim: 文本输入维度
            text_vocab_size: 文本词表大小
            embed_dim: 嵌入维度
            hash_dim: 哈希维度
            hidden_dims: FastKAN隐藏层维度
            num_semantic_nodes: 语义原型数量
            num_broadcast_nodes: 广播节点数量
            **fastkan_kwargs: 传递给FastKAN的参数
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 512]

        self.embed_dim = embed_dim
        self.hash_dim = hash_dim
        self.text_vocab_size = text_vocab_size

        # 文本 token embedding，用于直接接收离散 token id
        self.text_token_embedding = nn.Embedding(text_vocab_size, text_input_dim)
        self.text_token_norm = nn.LayerNorm(text_input_dim)

        # 图像预处理 CNN：将原始图像 (3, 224, 224) 转换为 image_input_dim 维特征
        # 检测输入是否为原始图像
        self.image_input_dim = image_input_dim
        self.has_image_preprocessor = True  # 标记是否使用图像预处理
        
        # 简单的 CNN 预处理器：(batch, 3, 224, 224) -> (batch, image_input_dim)
        self.image_preprocessor = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        
        # 将 CNN 特征投影到 image_input_dim
        self.image_feature_proj = nn.Sequential(
            nn.Linear(256, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, image_input_dim)
        )

        # 图像编码器
        self.image_encoder = FastKAN(
            in_features=image_input_dim,
            hidden_features=hidden_dims,
            out_features=embed_dim,
            **fastkan_kwargs
        )

        # 文本编码器
        self.text_encoder = FastKAN(
            in_features=text_input_dim,
            hidden_features=hidden_dims,
            out_features=embed_dim,
            **fastkan_kwargs
        )

        # 语义保持模块
        self.semantic_module = SemanticPreservingModule(
            embed_dim=embed_dim,
            num_samples=num_semantic_nodes
        )

        # 广播节点嵌入
        self.broadcast_module = BroadcastNodeEmbedding(
            embed_dim=embed_dim,
            num_nodes=num_broadcast_nodes
        )

        # 跨模态对齐层
        self.crossmodal_align = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # 哈希码生成层
        self.image_hash_layer = nn.Linear(embed_dim, hash_dim)
        self.text_hash_layer = nn.Linear(embed_dim, hash_dim)

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode_image(self, image_features: torch.Tensor) -> torch.Tensor:
        """
        编码图像

        Args:
            image_features: 图像原始特征或张量 (batch_size, 3, H, W) 或 (batch_size, feature_dim)

        Returns:
            图像嵌入特征
        """
        # 检测输入是否为原始图像 (batch, 3, H, W)
        if image_features.dim() == 4 and image_features.shape[1] == 3:
            # 原始图像，通过 CNN 预处理器转换
            cnn_features = self.image_preprocessor(image_features)  # (batch, 256, 1, 1)
            cnn_features = cnn_features.view(cnn_features.shape[0], -1)  # (batch, 256)
            image_features = self.image_feature_proj(cnn_features)  # (batch, image_input_dim)
        
        return self.image_encoder(image_features)

    def encode_text(self, text_features: torch.Tensor) -> torch.Tensor:
        """
        编码文本

        Args:
            text_features: 文本原始特征

        Returns:
            文本嵌入特征
        """
        # 如果输入是离散 token id，则先转换成 dense 表示
        if text_features.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            token_ids = text_features.long()
            token_embeds = self.text_token_embedding(token_ids)
            token_mask = (token_ids != 0).float().unsqueeze(-1)
            pooled = (token_embeds * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1.0)
            text_features = self.text_token_norm(pooled)

        return self.text_encoder(text_features.float())

    def encode_crossmodal(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        image_labels: Optional[torch.Tensor] = None,
        text_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        跨模态编码

        Args:
            image_features: 图像特征
            text_features: 文本特征
            image_labels: 图像标签
            text_labels: 文本标签

        Returns:
            包含各类特征的字典
        """
        # 基础编码
        image_embed = self.encode_image(image_features)
        text_embed = self.encode_text(text_features)

        # 语义保持
        if image_labels is not None and text_labels is not None:
            semantic_loss = self.semantic_module.identity_semantic_loss(
                image_embed, text_embed, image_labels, text_labels
            )
        else:
            semantic_loss = None

        # 广播节点嵌入
        image_enhanced, text_enhanced = self.broadcast_module(
            image_embed, text_embed
        )

        # 跨模态对齐
        crossmodal_features = torch.cat([image_enhanced, text_enhanced], dim=-1)
        aligned_features = self.crossmodal_align(crossmodal_features)

        return {
            'image_embed': image_embed,
            'text_embed': text_embed,
            'image_enhanced': image_enhanced,
            'text_enhanced': text_enhanced,
            'aligned_features': aligned_features,
            'semantic_loss': semantic_loss
        }

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        image_labels: Optional[torch.Tensor] = None,
        text_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            image_features: 图像原始特征
            text_features: 文本原始特征
            image_labels: 图像标签
            text_labels: 文本标签

        Returns:
            包含各类特征的字典
        """
        # 跨模态编码
        crossmodal_output = self.encode_crossmodal(
            image_features, text_features,
            image_labels, text_labels
        )

        # 生成哈希码 logits
        image_hash_logits = self.image_hash_layer(crossmodal_output['image_enhanced'])
        text_hash_logits = self.text_hash_layer(crossmodal_output['text_enhanced'])

        return {
            'image_features': crossmodal_output['image_embed'],
            'text_features': crossmodal_output['text_embed'],
            'image_enhanced': crossmodal_output['image_enhanced'],
            'text_enhanced': crossmodal_output['text_enhanced'],
            'image_hash_logits': image_hash_logits,
            'text_hash_logits': text_hash_logits,
            'image_hash': torch.tanh(image_hash_logits),
            'text_hash': torch.tanh(text_hash_logits),
            'image_hash_bits': torch.sign(image_hash_logits),
            'text_hash_bits': torch.sign(text_hash_logits),
            'semantic_loss': crossmodal_output['semantic_loss']
        }

    def compute_similarity_matrix(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor
    ) -> torch.Tensor:
        """
        计算相似度矩阵

        Args:
            image_features: 图像特征
            text_features: 文本特征

        Returns:
            相似度矩阵
        """
        # 归一化
        image_features = F.normalize(image_features, p=2, dim=-1)
        text_features = F.normalize(text_features, p=2, dim=-1)

        # 余弦相似度
        similarity = torch.mm(image_features, text_features.t())

        return similarity

    def get_regularization_loss(self) -> torch.Tensor:
        """
        计算正则化损失

        Returns:
            正则化损失
        """
        reg_loss = self.image_encoder.get_regularization_loss()
        reg_loss += self.text_encoder.get_regularization_loss()
        return reg_loss


class HashCodeGenerator(nn.Module):
    """
    哈希码生成器
    将实值特征转换为二进制哈希码
    """

    def __init__(
        self,
        embed_dim: int,
        hash_dim: int,
        use_tanh: bool = True
    ):
        """
        初始化哈希码生成器

        Args:
            embed_dim: 嵌入维度
            hash_dim: 哈希维度
            use_tanh: 是否使用tanh激活
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.hash_dim = hash_dim
        self.use_tanh = use_tanh

        self.projection = nn.Sequential(
            nn.Linear(embed_dim, hash_dim),
            nn.LayerNorm(hash_dim)
        )

        if use_tanh:
            self.projection.add_module('tanh', nn.Tanh())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            features: 特征张量

        Returns:
            实值哈希码
        """
        return self.projection(features)

    def get_binary_codes(self, features: torch.Tensor) -> torch.Tensor:
        """
        获取二进制哈希码

        Args:
            features: 特征张量

        Returns:
            二进制哈希码 (+1/-1)
        """
        hash_values = self.projection(features)

        if self.use_tanh:
            binary_codes = torch.sign(hash_values)
        else:
            binary_codes = torch.where(
                hash_values > 0,
                torch.ones_like(hash_values),
                -torch.ones_like(hash_values)
            )

        return binary_codes

    def get_quantization_loss(
        self,
        features: torch.Tensor,
        binary_codes: torch.Tensor
    ) -> torch.Tensor:
        """
        计算量化损失

        Args:
            features: 实值特征
            binary_codes: 二进制哈希码

        Returns:
            量化损失
        """
        return F.mse_loss(features, binary_codes.float())