"""
Full RANEH-style implementation used as the canonical model/loss backend.

This module keeps compatibility with the current training script while moving the
student model closer to the published RANEH / FastKAN design:
- FastKAN blocks with RBF / spline-style basis expansion
- Image/text branches plus a joint branch
- Affinity-guided feature propagation
- Hash heads and reconstruction decoders
- Distillation, semantic, contrastive, quantization, and reconstruction losses
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SplineLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, init_scale: float = 0.1, **kwargs) -> None:
        self.init_scale = init_scale
        super().__init__(in_features, out_features, bias=False, **kwargs)

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.weight, mean=0.0, std=self.init_scale)


class RadialBasisFunction(nn.Module):
    def __init__(
        self,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 8,
        denominator: Optional[float] = None,
    ):
        super().__init__()
        self.grid_min = grid_min
        self.grid_max = grid_max
        self.num_grids = num_grids
        grid = torch.linspace(grid_min, grid_max, num_grids)
        self.grid = nn.Parameter(grid, requires_grad=False)
        self.denominator = denominator or (grid_max - grid_min) / max(num_grids - 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(-((x[..., None] - self.grid) / self.denominator) ** 2)


class FastKANLayer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 8,
        use_base_update: bool = True,
        use_layernorm: bool = True,
        base_activation=F.silu,
        spline_weight_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_base_update = use_base_update
        self.layernorm = nn.LayerNorm(input_dim) if use_layernorm and input_dim > 1 else None
        self.rbf = RadialBasisFunction(grid_min, grid_max, num_grids)
        self.spline_linear = SplineLinear(input_dim * num_grids, output_dim, spline_weight_init_scale)

        if use_base_update:
            self.base_activation = base_activation
            self.base_linear = nn.Linear(input_dim, output_dim)
        else:
            self.base_activation = None
            self.base_linear = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.spline_linear.weight)
        if self.base_linear is not None:
            nn.init.xavier_uniform_(self.base_linear.weight)
            nn.init.zeros_(self.base_linear.bias)

    def forward(self, x: torch.Tensor, use_layernorm: bool = True) -> torch.Tensor:
        if self.layernorm is not None and use_layernorm:
            spline_basis = self.rbf(self.layernorm(x))
        else:
            spline_basis = self.rbf(x)

        ret = self.spline_linear(spline_basis.view(*spline_basis.shape[:-2], -1))
        if self.use_base_update and self.base_linear is not None:
            base = self.base_linear(self.base_activation(x))
            ret = ret + base
        return ret


class FastKAN(nn.Module):
    def __init__(
        self,
        in_features: Optional[int] = None,
        hidden_features: Optional[List[int]] = None,
        out_features: Optional[int] = None,
        layers_hidden: Optional[List[int]] = None,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 8,
        use_base_update: bool = True,
        use_layernorm: bool = True,
        base_activation=F.silu,
        spline_weight_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if layers_hidden is None:
            if in_features is None or hidden_features is None or out_features is None:
                raise ValueError("Provide either layers_hidden or (in_features, hidden_features, out_features).")
            layers_hidden = [in_features] + list(hidden_features) + [out_features]

        self.layers_hidden = layers_hidden
        self.layers = nn.ModuleList([
            FastKANLayer(
                in_dim,
                out_dim,
                grid_min=grid_min,
                grid_max=grid_max,
                num_grids=num_grids,
                use_base_update=use_base_update,
                use_layernorm=use_layernorm,
                base_activation=base_activation,
                spline_weight_init_scale=spline_weight_init_scale,
            )
            for in_dim, out_dim in zip(layers_hidden[:-1], layers_hidden[1:])
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def get_regularization_loss(self) -> torch.Tensor:
        loss = None
        for layer in self.layers:
            current = torch.mean(torch.abs(layer.spline_linear.weight))
            loss = current if loss is None else loss + current
            if layer.use_base_update and layer.base_linear is not None:
                loss = loss + 0.5 * torch.mean(torch.abs(layer.base_linear.weight))
        return loss if loss is not None else torch.zeros((), device=self.layers[0].spline_linear.weight.device)


class FastKANEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 512, hidden_dims: Optional[List[int]] = None, modality: str = "generic", **kwargs):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 512]
        self.modality = modality
        self.output_dim = output_dim
        self.encoder = FastKAN(in_features=input_dim, hidden_features=hidden_dims, out_features=output_dim, **kwargs)
        self.modality_embedding = nn.Embedding(3, output_dim)
        self.modality_map = {"image": 0, "text": 1, "generic": 2}

    def forward(self, x: torch.Tensor, modality: Optional[str] = None) -> torch.Tensor:
        features = self.encoder(x)
        if modality is not None and modality in self.modality_map:
            mod_idx = torch.full((x.shape[0],), self.modality_map[modality], device=x.device, dtype=torch.long)
            features = features + self.modality_embedding(mod_idx)
        return features

    def get_hash_code(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sign(self.forward(x))


class SemanticPreservingModule(nn.Module):
    def __init__(self, embed_dim: int, num_samples: int = 100, epsilon: float = 1e-8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_samples = num_samples
        self.epsilon = epsilon
        self.semantic_prototypes = nn.Parameter(torch.randn(num_samples, embed_dim))
        self.similarity_adjust = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim),
        )
        self.prototype_projector = nn.Linear(embed_dim, num_samples)

    def compute_semantic_similarity(self, features: torch.Tensor) -> torch.Tensor:
        features_norm = F.normalize(features, p=2, dim=-1)
        return torch.mm(features_norm, features_norm.t())

    def identity_semantic_loss(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        image_labels: Optional[torch.Tensor],
        text_labels: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if image_labels is None or text_labels is None or image_labels.numel() == 0 or text_labels.numel() == 0:
            return torch.zeros((), device=image_features.device, dtype=image_features.dtype)

        image_identity = self.compute_semantic_similarity(image_features)
        text_identity = self.compute_semantic_similarity(text_features)

        image_labels = image_labels.float()
        text_labels = text_labels.float()
        intersection = torch.mm(image_labels, text_labels.t())
        union = image_labels.sum(dim=-1, keepdim=True) + text_labels.sum(dim=-1, keepdim=True).t() - intersection
        target_sim = intersection / (union + self.epsilon)
        return F.mse_loss(image_identity, target_sim) + F.mse_loss(text_identity, target_sim)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        semantic_sim = self.compute_semantic_similarity(features)
        adjusted = self.similarity_adjust(features)
        prototype_logits = self.prototype_projector(adjusted)
        return {
            'semantic_similarity': semantic_sim,
            'adjusted_features': adjusted,
            'prototype_logits': prototype_logits,
            'prototypes': self.semantic_prototypes,
        }


class BroadcastNodeEmbedding(nn.Module):
    def __init__(self, embed_dim: int, num_nodes: int = 50, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_nodes = num_nodes
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.node_gate = nn.Sequential(
            nn.Linear(embed_dim, num_nodes),
            nn.Softmax(dim=-1),
        )
        self.relation_network = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, dropout=dropout, batch_first=True)
        self.output_transform = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        nn.init.xavier_uniform_(self.node_embeddings)

    def compute_node_relations(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = features.shape[0]
        features_expanded = features.unsqueeze(1).expand(-1, self.num_nodes, -1)
        nodes_expanded = self.node_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        combined = torch.cat([features_expanded, nodes_expanded], dim=-1)
        relations = self.relation_network(combined)
        query = features.unsqueeze(1)
        attn_output, attn_weights = self.attention(query, relations, relations)
        attn_output = attn_output.squeeze(1)
        gate = self.node_gate(features)
        gated_nodes = torch.einsum('bn,nc->bc', gate, self.node_embeddings)
        return attn_output + gated_nodes, attn_weights.squeeze(1)

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        image_enhanced, _ = self.compute_node_relations(image_features)
        text_enhanced, _ = self.compute_node_relations(text_features)
        return self.output_transform(image_enhanced), self.output_transform(text_enhanced)


class MyFastKANNet(nn.Module):
    def __init__(
        self,
        code_len: int,
        ori_featI: int,
        ori_featT: int,
        image_input_dim: Optional[int] = None,
        text_input_dim: Optional[int] = None,
        text_vocab_size: int = 49408,
        hidden_dims: Optional[List[int]] = None,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 8,
        use_base_update: bool = True,
        use_layernorm: bool = True,
        base_activation=F.silu,
        spline_weight_init_scale: float = 0.1,
        spline_order: int = 3,
        num_semantic_nodes: int = 100,
        num_broadcast_nodes: int = 50,
    ):
        super().__init__()
        self.code_len = code_len
        self.image_input_dim = image_input_dim or ori_featI
        self.text_input_dim = text_input_dim or ori_featT
        self.text_vocab_size = text_vocab_size
        self.semantic_module = SemanticPreservingModule(embed_dim=512, num_samples=num_semantic_nodes)
        self.spline_order = spline_order
        self.broadcast_module = BroadcastNodeEmbedding(embed_dim=512, num_nodes=num_broadcast_nodes)

        self.text_token_embedding = nn.Embedding(text_vocab_size, self.text_input_dim)
        self.text_token_norm = nn.LayerNorm(self.text_input_dim)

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
        self.image_feature_proj = nn.Sequential(
            nn.Linear(256, self.image_input_dim),
            nn.ReLU(inplace=True),
        )

        self.encoderIMG = FastKANLayer(self.image_input_dim, 512, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)
        self.gcnI1 = FastKANLayer(512, 512, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)
        self.encoderTXT = FastKANLayer(self.text_input_dim, 512, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)
        self.gcnT1 = FastKANLayer(512, 512, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)
        self.gcnJ1 = FastKANLayer(512, 512, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)

        self.HJ = FastKANLayer(512, code_len, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)
        self.img_fc = FastKANLayer(1024, code_len, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)
        self.txt_fc = FastKANLayer(1024, code_len, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)
        self.HC = FastKANLayer(3 * code_len, code_len, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale)

        self.HIBN = nn.BatchNorm1d(code_len)
        self.HTBN = nn.BatchNorm1d(code_len)
        self.HJBN = nn.BatchNorm1d(code_len)
        self.HBN = nn.BatchNorm1d(code_len)

        self.decoderIMG = nn.Sequential(
            FastKANLayer(code_len, 512, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale),
            nn.Linear(512, self.image_input_dim),
            nn.BatchNorm1d(self.image_input_dim),
        )
        self.decoderTXT = nn.Sequential(
            FastKANLayer(code_len, 512, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, use_base_update=use_base_update, use_layernorm=use_layernorm, base_activation=base_activation, spline_weight_init_scale=spline_weight_init_scale),
            nn.Linear(512, self.text_input_dim),
            nn.BatchNorm1d(self.text_input_dim),
        )

        self.image_hash_layer = nn.Linear(512, code_len)
        self.text_hash_layer = nn.Linear(512, code_len)
        self.joint_hash_layer = nn.Linear(code_len, code_len)

        self._init_weights()
        nn.init.xavier_uniform_(self.image_hash_layer.weight)
        nn.init.xavier_uniform_(self.text_hash_layer.weight)
        nn.init.xavier_uniform_(self.joint_hash_layer.weight)
        nn.init.zeros_(self.image_hash_layer.bias)
        nn.init.zeros_(self.text_hash_layer.bias)
        nn.init.zeros_(self.joint_hash_layer.bias)

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if module not in (self.image_hash_layer, self.text_hash_layer, self.joint_hash_layer):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def _preprocess_image(self, image_features: torch.Tensor) -> torch.Tensor:
        if image_features.dim() == 4 and image_features.shape[1] == 3:
            cnn_features = self.image_preprocessor(image_features)
            cnn_features = cnn_features.view(cnn_features.shape[0], -1)
            return self.image_feature_proj(cnn_features)
        return image_features.float()

    def _preprocess_text(self, text_features: torch.Tensor) -> torch.Tensor:
        if text_features.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            token_ids = text_features.long()
            token_embeds = self.text_token_embedding(token_ids)
            token_mask = (token_ids != 0).float().unsqueeze(-1)
            pooled = (token_embeds * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1.0)
            return self.text_token_norm(pooled)
        return text_features.float()

    def _build_affinity(
        self,
        image_labels: Optional[torch.Tensor],
        text_labels: Optional[torch.Tensor],
        image_embed: torch.Tensor,
        text_embed: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = image_embed.shape[0]
        device = image_embed.device
        eye = torch.eye(batch_size, device=device, dtype=image_embed.dtype)

        if image_labels is not None and text_labels is not None and image_labels.numel() > 0 and text_labels.numel() > 0:
            image_labels = image_labels.float()
            text_labels = text_labels.float()
            label_affinity = torch.mm(image_labels, text_labels.t())
            if label_affinity.numel() > 0:
                label_affinity = label_affinity / label_affinity.max().clamp_min(1.0)
            label_affinity = (label_affinity > 0).float()
            return 0.5 * (label_affinity + eye)

        image_norm = F.normalize(image_embed, p=2, dim=-1)
        text_norm = F.normalize(text_embed, p=2, dim=-1)
        affinity = 0.5 * (torch.mm(image_norm, text_norm.t()).abs() + torch.mm(text_norm, image_norm.t()).abs())
        return 0.5 * (affinity + eye)

    def encode_image(self, image_features: torch.Tensor) -> torch.Tensor:
        image_features = self._preprocess_image(image_features)
        return self.encoderIMG(image_features)

    def encode_text(self, text_features: torch.Tensor) -> torch.Tensor:
        text_features = self._preprocess_text(text_features)
        return self.encoderTXT(text_features)

    def encode_crossmodal(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        image_labels: Optional[torch.Tensor] = None,
        text_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        image_recon_target = self._preprocess_image(image_features)
        text_recon_target = self._preprocess_text(text_features)

        image_base = self.encode_image(image_features)
        text_base = self.encode_text(text_features)
        affinity_A = self._build_affinity(image_labels, text_labels, image_base, text_base)

        image_norm = F.normalize(image_base, dim=1)
        text_norm = F.normalize(text_base, dim=1)
        image_gcn = self.gcnI1(image_norm)
        image_gcn = affinity_A.mm(image_gcn)
        text_gcn = self.gcnT1(text_norm)
        text_gcn = affinity_A.mm(text_gcn)

        vc = torch.cat((image_norm, text_norm), 0)
        ii = torch.eye(affinity_A.shape[0], affinity_A.shape[1], device=affinity_A.device, dtype=affinity_A.dtype)
        s_cma = torch.cat((torch.cat((affinity_A, ii), 1), torch.cat((ii, affinity_A), 1)), 0)
        joint = self.gcnJ1(vc)
        joint = s_cma.mm(joint)
        joint = joint[: image_norm.size(0), :] + joint[image_norm.size(0) :, :]
        joint = F.relu(joint)

        joint_hash = self.HJ(joint)
        joint_hash = self.HJBN(joint_hash)

        image_hash_logits = self.HIBN(self.img_fc(torch.cat((image_gcn, joint), dim=1)))
        text_hash_logits = self.HTBN(self.txt_fc(torch.cat((joint, text_gcn), dim=1)))
        final_hash_logits = self.HBN(self.HC(torch.cat((image_hash_logits, joint_hash, text_hash_logits), dim=1)))
        final_hash = torch.tanh(final_hash_logits)
        final_bits = torch.sign(final_hash_logits)

        image_latent = self.image_hash_layer(image_gcn)
        text_latent = self.text_hash_layer(text_gcn)
        image_hash = torch.tanh(image_hash_logits)
        text_hash = torch.tanh(text_hash_logits)
        image_bits = torch.tanh(image_hash_logits) if self.training else torch.sign(image_hash_logits)
        text_bits = torch.tanh(text_hash_logits) if self.training else torch.sign(text_hash_logits)

        image_recon = self.decoderIMG(final_hash + torch.tanh(image_hash))
        text_recon = self.decoderTXT(final_hash + torch.tanh(text_hash))

        semantic_loss = None
        if image_labels is not None and text_labels is not None:
            semantic_loss = self.semantic_module.identity_semantic_loss(image_base, text_base, image_labels, text_labels)

        return {
            'image_base': image_base,
            'text_base': text_base,
            'image_features': image_base,
            'text_features': text_base,
            'image_enhanced': image_gcn,
            'text_enhanced': text_gcn,
            'joint_features': joint,
            'affinity_matrix': affinity_A,
            'similarity_matrix': self.compute_similarity_matrix(image_base, text_base),
            'image_hash_logits': image_hash_logits,
            'text_hash_logits': text_hash_logits,
            'joint_hash_logits': final_hash_logits,
            'image_hash': image_hash,
            'text_hash': text_hash,
            'joint_hash': final_hash,
            'image_hash_bits': image_bits,
            'text_hash_bits': text_bits,
            'joint_hash_bits': final_bits,
            'image_hash_latent': image_latent,
            'text_hash_latent': text_latent,
            'image_recon': image_recon,
            'text_recon': text_recon,
            'image_recon_target': image_recon_target,
            'text_recon_target': text_recon_target,
            'semantic_loss': semantic_loss,
        }

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        image_labels: Optional[torch.Tensor] = None,
        text_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.encode_crossmodal(image_features, text_features, image_labels, text_labels)

    def compute_similarity_matrix(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        image_features = F.normalize(image_features, p=2, dim=-1)
        text_features = F.normalize(text_features, p=2, dim=-1)
        return torch.mm(image_features, text_features.t())

    def get_regularization_loss(self) -> torch.Tensor:
        reg_loss = torch.zeros((), device=self.image_hash_layer.weight.device)
        for module in [self.encoderIMG, self.gcnI1, self.encoderTXT, self.gcnT1, self.gcnJ1, self.HJ, self.img_fc, self.txt_fc, self.HC]:
            if hasattr(module, 'get_regularization_loss'):
                reg_loss = reg_loss + module.get_regularization_loss()
        reg_loss = reg_loss + 0.5 * torch.mean(torch.abs(self.image_hash_layer.weight))
        reg_loss = reg_loss + 0.5 * torch.mean(torch.abs(self.text_hash_layer.weight))
        reg_loss = reg_loss + 0.5 * torch.mean(torch.abs(self.joint_hash_layer.weight))
        return reg_loss


class StudentNetwork(MyFastKANNet):
    def __init__(
        self,
        image_input_dim: int = 2048,
        text_input_dim: int = 768,
        text_vocab_size: int = 49408,
        embed_dim: int = 512,
        hash_dim: int = 32,
        hidden_dims: Optional[List[int]] = None,
        num_semantic_nodes: int = 100,
        num_broadcast_nodes: int = 50,
        **fastkan_kwargs,
    ):
        super().__init__(
            code_len=hash_dim,
            ori_featI=image_input_dim,
            ori_featT=text_input_dim,
            image_input_dim=image_input_dim,
            text_input_dim=text_input_dim,
            text_vocab_size=text_vocab_size,
            hidden_dims=hidden_dims,
            num_semantic_nodes=num_semantic_nodes,
            num_broadcast_nodes=num_broadcast_nodes,
            **fastkan_kwargs,
        )
        self.embed_dim = embed_dim
        self.hash_dim = hash_dim
        self.image_input_dim = image_input_dim
        self.text_input_dim = text_input_dim
        self.text_vocab_size = text_vocab_size


class HashCodeGenerator(nn.Module):
    def __init__(self, embed_dim: int, hash_dim: int, use_tanh: bool = True):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(embed_dim, hash_dim),
            nn.LayerNorm(hash_dim),
        )
        if use_tanh:
            self.projection.add_module('tanh', nn.Tanh())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.projection(features)


class SemanticDistillationLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, alpha: float = 0.7, reduction: str = "batchmean"):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, teacher_sim: torch.Tensor, student_sim: torch.Tensor, semantic_targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        teacher_prob = F.softmax(teacher_sim / self.temperature, dim=-1)
        student_logprob = F.log_softmax(student_sim / self.temperature, dim=-1)
        kl_div = F.kl_div(student_logprob, teacher_prob, reduction=self.reduction) * (self.temperature ** 2)
        if semantic_targets is None:
            return kl_div
        semantic_loss = F.mse_loss(student_sim, semantic_targets)
        return self.alpha * kl_div + (1.0 - self.alpha) * semantic_loss


class SemanticPreservingLoss(nn.Module):
    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def identity_semantic_loss(
        self,
        image_hash: torch.Tensor,
        text_hash: torch.Tensor,
        image_labels: Optional[torch.Tensor],
        text_labels: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if image_labels is None or text_labels is None or image_labels.numel() == 0 or text_labels.numel() == 0:
            return torch.zeros((), device=image_hash.device, dtype=image_hash.dtype)
        image_hash_norm = F.normalize(image_hash, p=2, dim=-1)
        text_hash_norm = F.normalize(text_hash, p=2, dim=-1)
        image_sim = torch.mm(image_hash_norm, image_hash_norm.t())
        text_sim = torch.mm(text_hash_norm, text_hash_norm.t())
        image_labels = image_labels.float()
        text_labels = text_labels.float()
        intersection = torch.mm(image_labels, text_labels.t())
        union = image_labels.sum(dim=-1, keepdim=True) + text_labels.sum(dim=-1, keepdim=True).t() - intersection
        target_sim = intersection / (union + self.epsilon)
        return F.mse_loss(image_sim, target_sim) + F.mse_loss(text_sim, target_sim)

    def forward(self, features: torch.Tensor, labels: torch.Tensor, prototypes: Optional[torch.Tensor] = None) -> torch.Tensor:
        features_norm = F.normalize(features, p=2, dim=-1)
        semantic_sim = torch.mm(features_norm, features_norm.t())
        labels = labels.float()
        target_sim = torch.mm(labels, labels.t())
        loss = F.mse_loss(semantic_sim, target_sim)
        if prototypes is None:
            return loss
        prototypes_norm = F.normalize(prototypes, p=2, dim=-1)
        proto_alignment = torch.mm(features_norm, prototypes_norm.t()).mean()
        return loss + 0.01 * proto_alignment.abs()


class CrossModalContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, intra_modality_weight: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.intra_modality_weight = intra_modality_weight

    @staticmethod
    def _positive_mask(labels: torch.Tensor) -> torch.Tensor:
        labels = labels.float()
        mask = torch.mm(labels, labels.t()) > 0
        mask.fill_diagonal_(False)
        return mask

    @staticmethod
    def _pair_positive_mask(batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.eye(batch_size, device=device, dtype=torch.bool)

    def _supervised_contrastive(self, similarity: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
        logits = similarity / self.temperature
        logits = logits - torch.max(logits, dim=1, keepdim=True).values.detach()
        exp_logits = torch.exp(logits)
        if exp_logits.shape[0] == exp_logits.shape[1]:
            eye = torch.eye(exp_logits.shape[0], device=exp_logits.device, dtype=exp_logits.dtype)
            exp_logits = exp_logits * (1.0 - eye)
        denom = exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12)
        log_prob = logits - torch.log(denom)
        pos_count = positive_mask.float().sum(dim=1).clamp_min(1.0)
        loss = -(positive_mask.float() * log_prob).sum(dim=1) / pos_count
        return loss.mean()

    def inter_modality_loss(self, image_hash: torch.Tensor, text_hash: torch.Tensor, labels: Optional[torch.Tensor]) -> torch.Tensor:
        image_hash = F.normalize(image_hash, p=2, dim=-1)
        text_hash = F.normalize(text_hash, p=2, dim=-1)
        mask = self._positive_mask(labels) if labels is not None and labels.numel() > 0 else self._pair_positive_mask(image_hash.shape[0], image_hash.device)
        similarity = torch.mm(image_hash, text_hash.t())
        return 0.5 * (self._supervised_contrastive(similarity, mask) + self._supervised_contrastive(similarity.t(), mask))

    def intra_modality_loss(self, image_hash: torch.Tensor, text_hash: torch.Tensor, labels: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if labels is None or labels.numel() == 0:
            zero = torch.zeros((), device=image_hash.device, dtype=image_hash.dtype)
            return zero, zero
        image_hash = F.normalize(image_hash, p=2, dim=-1)
        text_hash = F.normalize(text_hash, p=2, dim=-1)
        mask = self._positive_mask(labels)
        image_sim = torch.mm(image_hash, image_hash.t())
        text_sim = torch.mm(text_hash, text_hash.t())
        return self._supervised_contrastive(image_sim, mask), self._supervised_contrastive(text_sim, mask)

    def forward(self, image_hash: torch.Tensor, text_hash: torch.Tensor, labels: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        inter_loss = self.inter_modality_loss(image_hash, text_hash, labels)
        image_intra_loss, text_intra_loss = self.intra_modality_loss(image_hash, text_hash, labels)
        intra_loss = 0.5 * (image_intra_loss + text_intra_loss)
        total_loss = inter_loss + self.intra_modality_weight * intra_loss
        return {
            'total': total_loss,
            'inter_modality': inter_loss,
            'intra_modality': intra_loss,
            'image_intra': image_intra_loss,
            'text_intra': text_intra_loss,
        }


class HashQuantizationLoss(nn.Module):
    def __init__(self, balance_weight: float = 0.1, compact_weight: float = 0.05):
        super().__init__()
        self.balance_weight = balance_weight
        self.compact_weight = compact_weight

    @staticmethod
    def _binary_target(features: torch.Tensor) -> torch.Tensor:
        return torch.where(features >= 0, torch.ones_like(features), -torch.ones_like(features))

    def balance_loss(self, hash_codes: torch.Tensor) -> torch.Tensor:
        soft_hash = torch.tanh(hash_codes)
        bit_means = soft_hash.mean(dim=0)
        return (bit_means ** 2).mean()

    def decorrelation_loss(self, hash_codes: torch.Tensor) -> torch.Tensor:
        soft_hash = torch.tanh(hash_codes)
        centered = soft_hash - soft_hash.mean(dim=0, keepdim=True)
        denom = max(soft_hash.shape[0] - 1, 1)
        covariance = centered.t().matmul(centered) / float(denom)
        off_diagonal = covariance - torch.diag(torch.diag(covariance))
        variance_penalty = F.relu(0.5 - soft_hash.var(dim=0, unbiased=False)).mean()
        return off_diagonal.pow(2).mean() + variance_penalty

    def compact_loss(self, real_features: torch.Tensor, hash_codes: torch.Tensor) -> torch.Tensor:
        soft_hash = torch.tanh(real_features)
        target_hash = self._binary_target(hash_codes.detach())
        return F.mse_loss(soft_hash, target_hash)

    def forward(self, real_features: torch.Tensor, hash_codes: torch.Tensor) -> Dict[str, torch.Tensor]:
        balance = self.balance_loss(hash_codes)
        decorrelation = self.decorrelation_loss(hash_codes)
        compact = self.compact_loss(real_features, hash_codes)
        total = self.balance_weight * (balance + 0.5 * decorrelation) + self.compact_weight * compact
        return {'total': total, 'balance': balance, 'decorrelation': decorrelation, 'compact': compact}


class KDRAneHLoss(nn.Module):
    def __init__(
        self,
        distill_temperature: float = 0.07,
        distill_alpha: float = 0.7,
        distill_weight: float = 1.0,
        semantic_weight: float = 0.6,
        contrast_temperature: float = 0.07,
        contrast_intra_weight: float = 0.5,
        contrast_weight: float = 0.5,
        hash_balance_weight: float = 0.1,
        hash_compact_weight: float = 0.05,
        hash_weight: float = 0.25,
        recon_weight: float = 0.05,
        joint_weight: float = 0.05,
        reg_weight: float = 0.0005,
    ):
        super().__init__()
        self.semantic_distill = SemanticDistillationLoss(temperature=distill_temperature, alpha=distill_alpha)
        self.semantic_preserve = SemanticPreservingLoss()
        self.contrastive = CrossModalContrastiveLoss(temperature=contrast_temperature, intra_modality_weight=contrast_intra_weight)
        self.quantization = HashQuantizationLoss(balance_weight=hash_balance_weight, compact_weight=hash_compact_weight)
        self.weights = {
            'distill': distill_weight,
            'semantic': semantic_weight,
            'contrast': contrast_weight,
            'hash': hash_weight,
            'recon': recon_weight,
            'joint': joint_weight,
            'reg': reg_weight,
        }

    def forward(
        self,
        teacher_output: Dict[str, torch.Tensor],
        student_output: Dict[str, torch.Tensor],
        image_labels: Optional[torch.Tensor],
        text_labels: Optional[torch.Tensor],
        label_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        losses: Dict[str, torch.Tensor] = {}
        reference_tensor = student_output.get('image_hash')
        if reference_tensor is None:
            reference_tensor = next(iter(student_output.values()))
        zero = torch.zeros((), device=reference_tensor.device, dtype=reference_tensor.dtype)

        teacher_sim = teacher_output.get('similarity_matrix')
        student_sim = student_output.get('similarity_matrix')
        if teacher_sim is not None and student_sim is not None:
            losses['distill'] = self.semantic_distill(teacher_sim, student_sim)
        else:
            losses['distill'] = zero

        labels_available = image_labels is not None and text_labels is not None and image_labels.numel() > 0 and text_labels.numel() > 0
        labeled_indices = None
        has_label_mask = isinstance(label_mask, torch.Tensor) and label_mask.numel() > 0
        if has_label_mask:
            labeled_indices = label_mask.bool()
            if not bool(labeled_indices.any().item()):
                labeled_indices = None

        semantic_loss = student_output.get('semantic_loss')
        if labeled_indices is not None:
            semantic_loss = self.semantic_preserve.identity_semantic_loss(
                student_output['image_hash'][labeled_indices],
                student_output['text_hash'][labeled_indices],
                image_labels[labeled_indices],
                text_labels[labeled_indices],
            )
        elif semantic_loss is None and labels_available and not has_label_mask:
            semantic_loss = self.semantic_preserve.identity_semantic_loss(
                student_output['image_hash'],
                student_output['text_hash'],
                image_labels,
                text_labels,
            )
        elif semantic_loss is None:
            semantic_loss = zero
        losses['semantic'] = semantic_loss

        if labeled_indices is not None:
            contrast_output = self.contrastive(
                student_output['image_hash'][labeled_indices],
                student_output['text_hash'][labeled_indices],
                image_labels[labeled_indices],
            )
        elif has_label_mask:
            contrast_output = self.contrastive(student_output['image_hash'], student_output['text_hash'], None)
        else:
            contrast_output = self.contrastive(student_output['image_hash'], student_output['text_hash'], image_labels)
        losses['contrast'] = contrast_output['total']
        losses['contrast_inter'] = contrast_output['inter_modality']
        losses['contrast_intra'] = contrast_output['intra_modality']

        real_hash_parts = [student_output.get('image_hash_logits', student_output['image_hash']), student_output.get('text_hash_logits', student_output['text_hash'])]
        if 'joint_hash_logits' in student_output:
            real_hash_parts.append(student_output['joint_hash_logits'])
        real_hash = torch.cat(real_hash_parts, dim=0)
        continuous_hash_parts = [student_output['image_hash'], student_output['text_hash']]
        if 'joint_hash' in student_output:
            continuous_hash_parts.append(student_output['joint_hash'])
        continuous_hash = torch.cat(continuous_hash_parts, dim=0)
        hash_output = self.quantization(real_hash, continuous_hash)
        losses['hash'] = hash_output['total']

        recon_loss = zero
        if 'image_recon' in student_output and 'image_recon_target' in student_output:
            recon_loss = recon_loss + F.mse_loss(student_output['image_recon'], student_output['image_recon_target'])
        if 'text_recon' in student_output and 'text_recon_target' in student_output:
            recon_loss = recon_loss + F.mse_loss(student_output['text_recon'], student_output['text_recon_target'])
        losses['recon'] = recon_loss

        joint_loss = zero
        if 'joint_hash' in student_output:
            joint_target = 0.5 * (student_output['image_hash'] + student_output['text_hash'])
            joint_loss = F.mse_loss(student_output['joint_hash'], joint_target)
        losses['joint'] = joint_loss

        reg = student_output.get('regularization_loss')
        losses['reg'] = reg if reg is not None else zero

        total = sum(self.weights[k] * losses.get(k, zero) for k in self.weights)
        losses['total'] = total
        for wk, wv in self.weights.items():
            try:
                losses[f'weight_{wk}'] = float(wv)
            except Exception:
                losses[f'weight_{wk}'] = wv
        return losses if return_dict else total


class RankingLoss(nn.Module):
    def __init__(self, margin: float = 0.1, num_pairs: int = 1000):
        super().__init__()
        self.margin = margin
        self.num_pairs = num_pairs

    @staticmethod
    def _hamming_distance(hash1: torch.Tensor, hash2: torch.Tensor) -> torch.Tensor:
        xor = hash1.unsqueeze(1) - hash2.unsqueeze(0)
        return (xor != 0).float().sum(dim=-1)

    def forward(self, image_hash: torch.Tensor, text_hash: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_size = image_hash.shape[0]
        if batch_size > self.num_pairs:
            indices = torch.randperm(batch_size, device=image_hash.device)[: self.num_pairs]
            image_hash = image_hash[indices]
            text_hash = text_hash[indices]
            labels = labels[indices]
        hamming_dist = self._hamming_distance(image_hash.float(), text_hash.float())
        labels_bool = labels > 0
        positive_mask = torch.mm(labels_bool.float(), labels_bool.float().t()) > 0
        negative_mask = ~positive_mask
        pos_dist = hamming_dist * positive_mask.float()
        neg_dist = hamming_dist * negative_mask.float()
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.sum() / (positive_mask.sum() + 1e-8)
