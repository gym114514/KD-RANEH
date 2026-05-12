"""
KD-RANEH: Knowledge Distillation enhanced Radial Adaptive Node Embedding Hashing
Loss Functions Module
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticDistillationLoss(nn.Module):
    """KL-based distillation over similarity matrices."""

    def __init__(self, temperature: float = 0.07, alpha: float = 0.7, reduction: str = "batchmean"):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.reduction = reduction

    def forward(
        self,
        teacher_sim: torch.Tensor,
        student_sim: torch.Tensor,
        semantic_targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        teacher_prob = F.softmax(teacher_sim / self.temperature, dim=-1)
        student_logprob = F.log_softmax(student_sim / self.temperature, dim=-1)
        # 标准蒸馏方向：让学生分布拟合教师分布。
        kl_div = F.kl_div(student_logprob, teacher_prob, reduction=self.reduction) * (self.temperature**2)

        if semantic_targets is None:
            return kl_div

        semantic_loss = F.mse_loss(student_sim, semantic_targets)
        return self.alpha * kl_div + (1.0 - self.alpha) * semantic_loss


class SemanticPreservingLoss(nn.Module):
    """Batch-level semantic preservation using label similarities."""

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

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        prototypes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
    """Supervised contrastive loss for inter- and intra-modal alignment."""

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
        # 多标签场景下只聚合有效正样本，避免除零并维持数值稳定。
        loss = -(positive_mask.float() * log_prob).sum(dim=1) / pos_count
        return loss.mean()

    def inter_modality_loss(
        self,
        image_hash: torch.Tensor,
        text_hash: torch.Tensor,
        labels: Optional[torch.Tensor],
    ) -> torch.Tensor:
        image_hash = F.normalize(image_hash, p=2, dim=-1)
        text_hash = F.normalize(text_hash, p=2, dim=-1)
        if labels is not None and labels.numel() > 0:
            mask = self._positive_mask(labels)
        else:
            mask = self._pair_positive_mask(image_hash.shape[0], image_hash.device)
        similarity = torch.mm(image_hash, text_hash.t())
        return 0.5 * (
            self._supervised_contrastive(similarity, mask)
            + self._supervised_contrastive(similarity.t(), mask)
        )

    def intra_modality_loss(
        self,
        image_hash: torch.Tensor,
        text_hash: torch.Tensor,
        labels: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if labels is None or labels.numel() == 0:
            zero = torch.zeros((), device=image_hash.device, dtype=image_hash.dtype)
            return zero, zero

        image_hash = F.normalize(image_hash, p=2, dim=-1)
        text_hash = F.normalize(text_hash, p=2, dim=-1)
        mask = self._positive_mask(labels)
        image_sim = torch.mm(image_hash, image_hash.t())
        text_sim = torch.mm(text_hash, text_hash.t())
        return self._supervised_contrastive(image_sim, mask), self._supervised_contrastive(text_sim, mask)

    def forward(
        self,
        image_hash: torch.Tensor,
        text_hash: torch.Tensor,
        labels: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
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
    """Balance and compactness losses for hash codes."""

    def __init__(self, balance_weight: float = 0.05, compact_weight: float = 0.05):
        super().__init__()
        self.balance_weight = balance_weight
        self.compact_weight = compact_weight

    def balance_loss(self, hash_codes: torch.Tensor) -> torch.Tensor:
        bit_means = hash_codes.mean(dim=0)
        return (bit_means**2).mean()

    def compact_loss(self, real_features: torch.Tensor, hash_codes: torch.Tensor) -> torch.Tensor:
        soft_hash = torch.tanh(real_features)
        return F.mse_loss(soft_hash, hash_codes.float())

    def forward(self, real_features: torch.Tensor, hash_codes: torch.Tensor) -> Dict[str, torch.Tensor]:
        balance = self.balance_loss(hash_codes)
        compact = self.compact_loss(real_features, hash_codes)
        total = self.balance_weight * balance + self.compact_weight * compact
        return {
            'total': total,
            'balance': balance,
            'compact': compact,
        }


class KDRAneHLoss(nn.Module):
    """Composite loss for KD-RANEH."""

    def __init__(
        self,
        distill_temperature: float = 0.07,
        distill_alpha: float = 0.7,
        distill_weight: float = 1.0,
        semantic_weight: float = 0.5,
        contrast_temperature: float = 0.07,
        contrast_intra_weight: float = 0.5,
        contrast_weight: float = 1.0,
        hash_balance_weight: float = 0.05,
        hash_compact_weight: float = 0.05,
        hash_weight: float = 0.25,
        reg_weight: float = 0.001,
    ):
        super().__init__()
        self.semantic_distill = SemanticDistillationLoss(temperature=distill_temperature, alpha=distill_alpha)
        self.semantic_preserve = SemanticPreservingLoss()
        self.contrastive = CrossModalContrastiveLoss(
            temperature=contrast_temperature,
            intra_modality_weight=contrast_intra_weight,
        )
        self.quantization = HashQuantizationLoss(
            balance_weight=hash_balance_weight,
            compact_weight=hash_compact_weight,
        )
        self.weights = {
            'distill': distill_weight,
            'semantic': semantic_weight,
            'contrast': contrast_weight,
            'hash': hash_weight,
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

        real_hash = torch.cat([
            student_output.get('image_hash_logits', student_output['image_hash']),
            student_output.get('text_hash_logits', student_output['text_hash']),
        ], dim=0)
        binary_hash = torch.cat([student_output['image_hash_bits'], student_output['text_hash_bits']], dim=0)
        hash_output = self.quantization(real_hash, binary_hash)
        losses['hash'] = hash_output['total']

        reg = student_output.get('regularization_loss')
        losses['reg'] = reg if reg is not None else zero

        total = sum(self.weights[k] * losses.get(k, zero) for k in self.weights)
        losses['total'] = total
        losses['weights'] = self.weights
        return losses if return_dict else total


class RankingLoss(nn.Module):
    """Pairwise ranking hinge loss."""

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
