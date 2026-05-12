"""
Teacher Network: CLIP-based Cross-modal Encoder
基于CLIP的跨模态教师网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import math


class AttentionFusion(nn.Module):
    """
    注意力融合模块
    用于融合多模态特征
    """

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        value_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        """
        初始化注意力融合模块

        Args:
            query_dim: 查询维度
            key_dim: 键维度
            value_dim: 值维度
            num_heads: 注意力头数
            dropout: dropout比率
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        self.scale = self.head_dim ** -0.5

        assert query_dim % num_heads == 0, "query_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(query_dim, query_dim)
        self.k_proj = nn.Linear(key_dim, query_dim)
        self.v_proj = nn.Linear(value_dim, query_dim)
        self.out_proj = nn.Linear(query_dim, query_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            query: 查询张量 (batch_size, query_len, query_dim)
            key: 键张量 (batch_size, key_len, key_dim)
            value: 值张量 (batch_size, value_len, value_dim)
            mask: 注意力掩码

        Returns:
            融合后的特征
        """
        batch_size = query.shape[0]

        # 投影
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # 重塑为多头注意力形式
        q = q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 加权求和
        attn_output = torch.matmul(attn_weights, v)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.num_heads * self.head_dim)

        # 输出投影
        output = self.out_proj(attn_output)

        return output


class CLIPTextEncoder(nn.Module):
    """
    CLIP文本编码器包装器
    用于提取文本特征
    """

    def __init__(
        self,
        clip_model,
        embed_dim: int = 512,
        freeze: bool = True
    ):
        """
        初始化CLIP文本编码器

        Args:
            clip_model: CLIP模型实例
            embed_dim: 嵌入维度
            freeze: 是否冻结参数
        """
        super().__init__()
        self.clip_model = clip_model
        self.embed_dim = embed_dim
        self.freeze = freeze

        if freeze:
            for param in self.clip_model.parameters():
                param.requires_grad = False
            # Ensure the clip model is in eval mode and BatchNorm layers do not update running stats
            try:
                self.clip_model.eval()
            except Exception:
                pass
            for m in self.clip_model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    m.eval()
                    for p in m.parameters(recurse=False):
                        p.requires_grad = False

        # 文本投影层
        self.text_projection = nn.Linear(embed_dim, embed_dim)

        # 注意力融合
        self.attention_fusion = AttentionFusion(
            query_dim=embed_dim,
            key_dim=embed_dim,
            value_dim=embed_dim,
            num_heads=8
        )

    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            text_tokens: 文本token (batch_size, seq_len)

        Returns:
            文本特征 (batch_size, embed_dim)
        """
        if self.freeze:
            self.clip_model.eval()
            with torch.no_grad():
                text_features = self.clip_model.encode_text(text_tokens)
        else:
            text_features = self.clip_model.encode_text(text_tokens)

        # CLIP 在 CUDA 上常返回 fp16，这里对齐到投影层 dtype，避免 Half/Float 冲突。
        text_features = text_features.to(self.text_projection.weight.dtype)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features = self.text_projection(text_features)

        return text_features

    def get_attention_weights(
        self,
        text_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        获取注意力权重（用于可视化）

        Args:
            text_tokens: 文本token

        Returns:
            注意力权重
        """
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features


class CLIPImageEncoder(nn.Module):
    """
    CLIP图像编码器包装器
    用于提取图像特征
    """

    def __init__(
        self,
        clip_model,
        embed_dim: int = 512,
        freeze: bool = True
    ):
        """
        初始化CLIP图像编码器

        Args:
            clip_model: CLIP模型实例
            embed_dim: 嵌入维度
            freeze: 是否冻结参数
        """
        super().__init__()
        self.clip_model = clip_model
        self.embed_dim = embed_dim
        self.freeze = freeze

        if freeze:
            for param in self.clip_model.parameters():
                param.requires_grad = False
            try:
                self.clip_model.eval()
            except Exception:
                pass
            for m in self.clip_model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    m.eval()
                    for p in m.parameters(recurse=False):
                        p.requires_grad = False

        # 图像投影层
        self.image_projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            images: 图像张量 (batch_size, C, H, W)

        Returns:
            图像特征 (batch_size, embed_dim)
        """
        if self.freeze:
            self.clip_model.eval()
            with torch.no_grad():
                image_features = self.clip_model.encode_image(images)
        else:
            image_features = self.clip_model.encode_image(images)

        # CLIP 在 CUDA 上常返回 fp16，这里对齐到投影层 dtype，避免 Half/Float 冲突。
        image_features = image_features.to(self.image_projection.weight.dtype)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        image_features = self.image_projection(image_features)

        return image_features


class TeacherNetwork(nn.Module):
    """
    教师网络
    使用CLIP作为强大的跨模态特征提取器
    """

    def __init__(
        self,
        clip_model,
        embed_dim: int = 512,
        hash_dim: int = 32,
        freeze: bool = True
    ):
        """
        初始化教师网络

        Args:
            clip_model: CLIP模型实例
            embed_dim: 嵌入维度
            hash_dim: 哈希维度
            freeze: 是否冻结参数
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.hash_dim = hash_dim

        # CLIP编码器
        self.image_encoder = CLIPImageEncoder(
            clip_model=clip_model,
            embed_dim=embed_dim,
            freeze=freeze
        )
        self.text_encoder = CLIPTextEncoder(
            clip_model=clip_model,
            embed_dim=embed_dim,
            freeze=freeze
        )

        # 跨模态注意力融合
        self.cross_attention = AttentionFusion(
            query_dim=embed_dim,
            key_dim=embed_dim,
            value_dim=embed_dim,
            num_heads=8
        )

        # 哈希码生成层
        self.image_hash_layer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, hash_dim)
        )

        self.text_hash_layer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, hash_dim)
        )

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        编码图像

        Args:
            images: 图像张量

        Returns:
            图像特征
        """
        return self.image_encoder(images)

    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """
        编码文本

        Args:
            text_tokens: 文本token

        Returns:
            文本特征
        """
        return self.text_encoder(text_tokens)

    def encode_crossmodal(
        self,
        images: torch.Tensor,
        text_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        跨模态编码

        Args:
            images: 图像张量
            text_tokens: 文本token

        Returns:
            融合后的图像和文本特征
        """
        # 提取单模态特征
        image_features = self.encode_image(images)
        text_features = self.encode_text(text_tokens)

        # 跨模态注意力融合
        batch_size = images.shape[0]

        # 图像到文本的注意力
        fused_image = self.cross_attention(
            query=image_features.unsqueeze(1),
            key=text_features.unsqueeze(1),
            value=text_features.unsqueeze(1)
        ).squeeze(1)

        # 文本到图像的注意力
        fused_text = self.cross_attention(
            query=text_features.unsqueeze(1),
            key=image_features.unsqueeze(1),
            value=image_features.unsqueeze(1)
        ).squeeze(1)

        return fused_image, fused_text

    def forward(
        self,
        images: torch.Tensor,
        text_tokens: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            images: 图像张量
            text_tokens: 文本token

        Returns:
            包含各类特征的字典
        """
        # 跨模态编码
        fused_image, fused_text = self.encode_crossmodal(images, text_tokens)

        # 生成哈希码
        image_hash = self.image_hash_layer(fused_image)
        text_hash = self.text_hash_layer(fused_text)

        return {
            'image_features': fused_image,
            'text_features': fused_text,
            'image_hash': torch.tanh(image_hash),
            'text_hash': torch.tanh(text_hash),
            'image_hash_bits': torch.sign(image_hash),
            'text_hash_bits': torch.sign(text_hash)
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
        # L2归一化
        image_features = F.normalize(image_features, p=2, dim=-1)
        text_features = F.normalize(text_features, p=2, dim=-1)

        # 计算余弦相似度
        similarity = torch.mm(image_features, text_features.t())

        return similarity

    def generate_similarity_labels(
        self,
        image_labels: torch.Tensor,
        text_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        基于标签生成相似度标签

        Args:
            image_labels: 图像标签
            text_labels: 文本标签

        Returns:
            相似度标签矩阵
        """
        # 计算标签交集
        image_labels = image_labels.float()
        text_labels = text_labels.float()

        # Jaccard相似度
        intersection = torch.mm(image_labels, text_labels.t())
        union = image_labels.sum(dim=-1, keepdim=True) + \
                text_labels.sum(dim=-1, keepdim=True).t() - intersection

        similarity = intersection / (union + 1e-8)

        return similarity


class CLIPSimulator(nn.Module):
    """
    CLIP模拟器
    当没有真实CLIP模型时使用
    基于Transformer的简化版本
    """

    def __init__(
        self,
        vocab_size: int = 49408,
        embed_dim: int = 512,
        num_layers: int = 12,
        num_heads: int = 8,
        max_seq_len: int = 77,
        image_feature_dim: int = 2048
    ):
        """
        初始化CLIP模拟器

        Args:
            vocab_size: 词表大小
            embed_dim: 嵌入维度
            num_layers: Transformer层数
            num_heads: 注意力头数
            max_seq_len: 最大序列长度
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

        # 文本编码器
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        text_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=num_layers
        )
        self.text_transformer = text_transformer
        self.text_ln = nn.LayerNorm(embed_dim)

        # 图像编码器（简化的ViT）
        self.image_conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.image_bn1 = nn.BatchNorm2d(64)
        self.image_conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.image_bn2 = nn.BatchNorm2d(128)
        self.image_conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.image_bn3 = nn.BatchNorm2d(256)
        self.image_conv4 = nn.Conv2d(256, embed_dim, kernel_size=1)

        self.image_ln = nn.LayerNorm(embed_dim)

        # 可选：将预计算的图像特征投影到 embed_dim
        self.image_feature_proj = nn.Linear(image_feature_dim, embed_dim)

    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """
        编码文本

        Args:
            text_tokens: 文本token (batch_size, seq_len)

        Returns:
            文本特征 (batch_size, embed_dim)
        """
        batch_size, seq_len = text_tokens.shape

        # Token嵌入
        x = self.token_embedding(text_tokens)

        # 位置编码
        positions = torch.arange(seq_len, device=text_tokens.device)
        positions = positions.unsqueeze(0).expand(batch_size, -1)
        x = x + self.position_embedding(positions)

        # Transformer编码
        x = self.text_transformer(x)

        # 取[CLS]token或平均
        x = x.mean(dim=1)

        x = self.text_ln(x)

        return x

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        编码图像

        Args:
            images: 图像张量 (batch_size, 3, 224, 224)

        Returns:
            图像特征 (batch_size, embed_dim)
        """
        # 支持两种输入：
        # 1) 预计算的图像特征向量 (batch_size, feature_dim)
        # 2) 原始图像张量 (batch_size, C, H, W)
        if images.dim() == 2:
            x = images
            # 将预计算特征投影到 embed_dim
            if x.shape[-1] != self.image_ln.normalized_shape[0]:
                x = self.image_feature_proj(x)

            x = self.image_ln(x)
            return x

        # 简化的CNN编码
        x = F.relu(self.image_bn1(self.image_conv1(images)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.image_bn2(self.image_conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.image_bn3(self.image_conv3(x)))
        x = F.max_pool2d(x, 2)

        x = self.image_conv4(x)
        x = x.mean(dim=[2, 3])

        x = self.image_ln(x)

        return x

    def forward(
        self,
        images: torch.Tensor,
        text_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            images: 图像张量
            text_tokens: 文本token

        Returns:
            图像特征 and 文本特征
        """
        image_features = self.encode_image(images)
        text_features = self.encode_text(text_tokens)

        return image_features, text_features