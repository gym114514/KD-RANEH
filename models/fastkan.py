"""
FastKAN: Fast Kolmogorov-Arnold Network
快速Kolmogorov-Arnold网络实现
基于B样条激活函数的可解释神经网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class BSplineBasis(nn.Module):
    """
    B样条基函数实现
    用于KAN中的可学习激活函数
    """

    def __init__(
        self,
        order: int = 3,
        num_knots: int = 20,
        grid_min: float = -1.0,
        grid_max: float = 1.0,
        trainable: bool = True
    ):
        """
        初始化B样条基函数

        Args:
            order: B样条的阶数（度数+1）
            num_knots: 节点数量
            grid_min: 网格最小值
            grid_max: 网格最大值
            trainable: 是否可训练
        """
        super().__init__()
        self.order = order
        self.degree = order - 1
        self.num_knots = num_knots
        self.grid_min = grid_min
        self.grid_max = grid_max
        self.trainable = trainable

        # 开区间均匀 B-spline 的基函数数量
        self.num_bases = num_knots + self.degree

        # 均匀开区间结点向量：前后各重复 degree + 1 次
        interior_count = max(self.num_bases - self.degree - 1, 0)
        if interior_count > 0:
            interior = torch.linspace(grid_min, grid_max, interior_count + 2)[1:-1]
        else:
            interior = torch.empty(0)

        knots = torch.cat([
            torch.full((self.degree + 1,), grid_min),
            interior,
            torch.full((self.degree + 1,), grid_max),
        ])
        self.register_buffer('knots', knots)

        # 每个标量输入对应一组可学习基函数系数
        if trainable:
            self.coeff = nn.Parameter(torch.randn(self.num_bases))
        else:
            self.register_buffer('coeff', torch.ones(self.num_bases))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：计算B样条基函数的值

        Args:
            x: 输入张量 (batch_size, *, in_features)

        Returns:
            B样条基函数值
        """
        batch_size = x.shape[0]
        in_features = x.shape[1] if x.dim() > 1 else 1

        x_flat = x.reshape(-1)
        basis = self._compute_basis(x_flat)  # (batch * in_features, num_bases)
        return basis.view(batch_size, in_features, self.num_bases)

    def _compute_spline(self, x: torch.Tensor) -> torch.Tensor:
        """计算B样条值"""
        basis = self._compute_basis(x.squeeze(-1))
        return basis @ self.coeff.unsqueeze(-1)

    def _compute_basis(self, x: torch.Tensor) -> torch.Tensor:
        """使用 Cox-de Boor 递推计算 B-spline 基函数值。

        为了在训练中保持可微性，初始的 0 阶指示函数使用平滑的 sigmoid 近似
        （soft-step），从而避免使用硬布尔掩码导致的梯度中断。该实现在大多数
        非边界位置上与经典 B-spline 行为非常接近，同时可以让 Autograd 计算
        输入和系数的梯度。
        """
        x = torch.clamp(x, self.grid_min, self.grid_max)
        knots = self.knots.to(x.device)
        degree = self.degree

        # number of basis functions
        n_bases = knots.numel() - degree - 1

        # small smoothing constant (relative to grid span)
        span = float(self.grid_max - self.grid_min)
        eps = max(span / max(float(n_bases), 1.0) * 0.01, 1e-6)

        # 0-th degree: use smooth step (sigmoid diff) instead of hard boolean mask
        basis = torch.zeros(x.shape[0], n_bases, device=x.device, dtype=x.dtype)
        for i in range(n_bases):
            left = knots[i]
            right = knots[i + 1]
            left_sig = torch.sigmoid((x - left) / eps)
            right_sig = torch.sigmoid((x - right) / eps)
            # soft indicator ~ 1 on [left, right), decays smoothly outside
            mask = left_sig - right_sig
            basis[:, i] = mask

        # 递推到 degree（使用 float 标量检查避免在 Python 中对张量做布尔判断）
        for p in range(1, degree + 1):
            next_basis = torch.zeros(x.shape[0], n_bases, device=x.device, dtype=x.dtype)
            for i in range(n_bases):
                # 使用标量值进行判断（knots 是常量向量）
                left_denom = float((knots[i + p] - knots[i]).item())
                right_denom = float((knots[i + p + 1] - knots[i + 1]).item()) if i + 1 < n_bases else 0.0

                left_term = torch.zeros_like(basis[:, i])
                right_term = torch.zeros_like(basis[:, i])

                if left_denom > 0.0:
                    left_term = (x - knots[i]) / left_denom * basis[:, i]
                if i + 1 < n_bases and right_denom > 0.0:
                    right_term = (knots[i + p + 1] - x) / right_denom * basis[:, i + 1]

                next_basis[:, i] = left_term + right_term
            basis = next_basis

        return basis


class FastKANLayer(nn.Module):
    """
    FastKAN层
    使用B样条激活函数的单层网络
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_min: float = -1.0,
        grid_max: float = 1.0,
        num_grids: int = 20,
        spline_order: int = 3,
        base_activation: nn.Module = nn.SiLU,
        use_bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None
    ):
        """
        初始化FastKAN层

        Args:
            in_features: 输入维度
            out_features: 输出维度
            grid_min: 网格最小值
            grid_max: 网格最大值
            num_grids: 网格数量
            spline_order: 样条阶数
            base_activation: 基础激活函数
            use_bias: 是否使用偏置
            device: 设备
            dtype: 数据类型
        """
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.num_grids = num_grids
        self.spline_order = spline_order

        # 基础网络
        self.base_activation = base_activation()
        self.base_linear = nn.Linear(
            in_features,
            out_features,
            bias=use_bias,
            **factory_kwargs
        )

        # B样条激活
        self.spline_basis = BSplineBasis(
            order=spline_order,
            num_knots=num_grids,
            grid_min=grid_min,
            grid_max=grid_max,
            trainable=True
        )

        # 样条系数的线性变换
        self.spline_linear = nn.Linear(
            in_features * self.spline_basis.num_bases,
            out_features,
            bias=False,
            **factory_kwargs
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        nn.init.xavier_uniform_(self.base_linear.weight)
        if self.base_linear.bias is not None:
            nn.init.zeros_(self.base_linear.bias)

        nn.init.xavier_uniform_(self.spline_linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, in_features)

        Returns:
            输出张量 (batch_size, out_features)
        """
        batch_size = x.shape[0]

        # 基础激活输出
        base_output = self.base_activation(x)
        base_output = self.base_linear(base_output)

        # B样条激活
        spline_output = self.spline_basis(x)
        spline_output = spline_output.view(batch_size, -1)
        spline_output = self.spline_linear(spline_output)

        return base_output + spline_output


class FastKAN(nn.Module):
    """
    FastKAN: 快速Kolmogorov-Arnold网络

    核心思想：用可学习的B样条函数替代固定激活函数
    提供更强的表示能力和可解释性
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: list,
        out_features: int,
        grid_min: float = -1.0,
        grid_max: float = 1.0,
        num_grids: int = 20,
        spline_order: int = 3,
        base_activation: nn.Module = nn.SiLU,
        use_bias: bool = True,
        last_layer_bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None
    ):
        """
        初始化FastKAN网络

        Args:
            in_features: 输入维度
            hidden_features: 隐藏层维度列表
            out_features: 输出维度
            grid_min: 网格最小值
            grid_max: 网格最大值
            num_grids: 网格数量
            spline_order: 样条阶数
            base_activation: 基础激活函数
            use_bias: 是否使用偏置
            last_layer_bias: 最后一层是否使用偏置
            device: 设备
            dtype: 数据类型
        """
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.num_grids = num_grids
        self.spline_order = spline_order

        # 构建网络层
        all_features = [in_features] + hidden_features + [out_features]
        self.layers = nn.ModuleList()

        for i in range(len(all_features) - 1):
            is_last = (i == len(all_features) - 2)
            self.layers.append(
                FastKANLayer(
                    in_features=all_features[i],
                    out_features=all_features[i + 1],
                    grid_min=grid_min,
                    grid_max=grid_max,
                    num_grids=num_grids,
                    spline_order=spline_order,
                    base_activation=base_activation if not is_last else nn.Identity,
                    use_bias=use_bias if not is_last else last_layer_bias,
                    device=device,
                    dtype=dtype
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, in_features)

        Returns:
            输出张量 (batch_size, out_features)
        """
        for layer in self.layers[:-1]:
            x = layer(x)
            x = torch.tanh(x)  # 稳定训练

        # 最后一层不使用tanh
        x = self.layers[-1](x)

        return x

    def get_regularization_loss(self) -> torch.Tensor:
        """
        计算正则化损失（用于防止过拟合）

        Returns:
            正则化损失
        """
        loss = 0.0
        for layer in self.layers:
            loss = loss + torch.mean(torch.abs(layer.spline_linear.weight))
        return loss

    def get_spline_interpolation(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取样条插值输出（用于可视化）

        Args:
            x: 输入张量

        Returns:
            样条插值输出
        """
        outputs = []
        for layer in self.layers[:-1]:
            spline_out = layer.spline_basis(x)
            outputs.append(spline_out)
            x = layer(x)
            x = torch.tanh(x)

        outputs.append(self.layers[-1](x))
        return torch.cat(outputs, dim=-1)


class FastKANEncoder(nn.Module):
    """
    多模态编码器包装器
    支持图像和文本模态的特征提取
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 512,
        hidden_dims: list = None,
        modality: str = "generic",
        **kwargs
    ):
        """
        初始化多模态编码器

        Args:
            input_dim: 输入维度
            output_dim: 输出维度
            hidden_dims: 隐藏层维度
            modality: 模态类型 ("image", "text", "generic")
            **kwargs: 其他参数传递给FastKAN
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 512]

        self.modality = modality
        self.output_dim = output_dim

        self.encoder = FastKAN(
            in_features=input_dim,
            hidden_features=hidden_dims,
            out_features=output_dim,
            **kwargs
        )

        # 模态嵌入
        self.modality_embedding = nn.Embedding(3, output_dim)
        self.modality_map = {"image": 0, "text": 1, "generic": 2}

    def forward(
        self,
        x: torch.Tensor,
        modality: Optional[str] = None
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量
            modality: 模态类型

        Returns:
            编码后的特征
        """
        features = self.encoder(x)

        if modality is not None and modality in self.modality_map:
            mod_idx = torch.full(
                (x.shape[0],),
                self.modality_map[modality],
                device=x.device,
                dtype=torch.long
            )
            mod_emb = self.modality_embedding(mod_idx)
            features = features + mod_emb

        return features

    def get_hash_code(self, x: torch.Tensor) -> torch.Tensor:
        """
        生成哈希码

        Args:
            x: 输入张量

        Returns:
            二进制哈希码 (+1/-1)
        """
        features = self.forward(x)
        return torch.sign(features)