"""
Benchmark-style retrieval metrics for cross-modal hashing.

This module centralizes metric computation so training code can reuse a
single evaluation implementation aligned with common Hamming-ranking protocol.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import torch


def to_binary_hash(hash_codes: torch.Tensor) -> torch.Tensor:
    """Convert arbitrary hash logits/codes to strict {-1, +1} binary form."""
    hash_codes = hash_codes.float()
    return torch.where(hash_codes >= 0, torch.ones_like(hash_codes), -torch.ones_like(hash_codes))


def hamming_distance(query_codes: torch.Tensor, retrieval_codes: torch.Tensor) -> torch.Tensor:
    """Compute Hamming distance matrix via dot-product identity."""
    bit_dim = query_codes.shape[-1]
    dot = torch.matmul(query_codes, retrieval_codes.t())
    return 0.5 * (bit_dim - dot)


def _compute_map(query_dist: torch.Tensor, query_labels: torch.Tensor, retrieval_labels: torch.Tensor) -> float:
    num_queries = query_dist.shape[0]
    num_candidates = query_dist.shape[1]
    aps = []

    for i in range(num_queries):
        ranked = torch.argsort(query_dist[i])
        relevant = (query_labels[i] @ retrieval_labels.t()) > 0
        relevant = relevant.float()
        num_relevant = int(relevant.sum().item())
        if num_relevant == 0:
            continue

        ranked_relevant = relevant[ranked]
        cumsum = torch.cumsum(ranked_relevant, dim=0)
        positions = torch.arange(1, num_candidates + 1, dtype=cumsum.dtype, device=cumsum.device)
        precision = cumsum / positions
        ap = (precision * ranked_relevant).sum() / num_relevant
        aps.append(ap.item())

    return float(np.mean(aps)) if aps else 0.0


def _compute_precision_at_k(
    query_dist: torch.Tensor,
    query_labels: torch.Tensor,
    retrieval_labels: torch.Tensor,
    k: int,
) -> float:
    top_k = min(k, query_dist.shape[1])
    precisions = []

    for i in range(query_dist.shape[0]):
        ranked_topk = torch.argsort(query_dist[i])[:top_k]
        relevant = (query_labels[i] @ retrieval_labels[ranked_topk].t()) > 0
        precisions.append(float(relevant.float().sum().item()) / float(top_k))

    return float(np.mean(precisions)) if precisions else 0.0


def _compute_recall_at_k(
    query_dist: torch.Tensor,
    query_labels: torch.Tensor,
    retrieval_labels: torch.Tensor,
    k: int,
) -> float:
    top_k = min(k, query_dist.shape[1])
    recalls = []

    for i in range(query_dist.shape[0]):
        ranked_topk = torch.argsort(query_dist[i])[:top_k]
        retrieved_relevant = (query_labels[i] @ retrieval_labels[ranked_topk].t()) > 0
        retrieved_count = float(retrieved_relevant.float().sum().item())

        total_relevant = float((query_labels[i] @ retrieval_labels.t() > 0).float().sum().item())
        if total_relevant > 0:
            recalls.append(retrieved_count / total_relevant)

    return float(np.mean(recalls)) if recalls else 0.0


def compute_hash_retrieval_metrics(
    image_hash: torch.Tensor,
    text_hash: torch.Tensor,
    image_labels: Optional[torch.Tensor],
    text_labels: Optional[torch.Tensor],
    k_values: Iterable[int],
) -> Dict[str, float]:
    """Compute benchmark-style i2t/t2i retrieval metrics on binary hash codes."""
    metrics: Dict[str, float] = {}
    k_values = [int(k) for k in k_values]

    image_hash = to_binary_hash(image_hash)
    text_hash = to_binary_hash(text_hash)

    if image_labels is None or text_labels is None or image_labels.numel() == 0 or text_labels.numel() == 0:
        metrics['map_i2t'] = float('nan')
        metrics['map_t2i'] = float('nan')
        metrics['map'] = float('nan')

        hamming_i2t = hamming_distance(image_hash, text_hash)
        hamming_t2i = hamming_distance(text_hash, image_hash)
        targets = torch.arange(hamming_i2t.shape[0], device=hamming_i2t.device)

        for k in k_values:
            top_k = min(k, hamming_i2t.shape[1])
            ranked_i2t = torch.argsort(hamming_i2t, dim=1)[:, :top_k]
            ranked_t2i = torch.argsort(hamming_t2i, dim=1)[:, :top_k]
            hit_i2t = (ranked_i2t == targets.unsqueeze(1)).any(dim=1).float().mean().item()
            hit_t2i = (ranked_t2i == targets.unsqueeze(1)).any(dim=1).float().mean().item()
            metrics[f'pair_hit_i2t@{k}'] = float(hit_i2t)
            metrics[f'pair_hit_t2i@{k}'] = float(hit_t2i)
            metrics[f'pair_hit@{k}'] = float((hit_i2t + hit_t2i) / 2.0)
            metrics[f'precision_i2t@{k}'] = float('nan')
            metrics[f'recall_i2t@{k}'] = float('nan')
            metrics[f'precision_t2i@{k}'] = float('nan')
            metrics[f'recall_t2i@{k}'] = float('nan')
            metrics[f'precision@{k}'] = float('nan')
            metrics[f'recall@{k}'] = float('nan')

        return metrics

    image_labels = image_labels.float()
    text_labels = text_labels.float()

    hamming_i2t = hamming_distance(image_hash, text_hash)
    hamming_t2i = hamming_distance(text_hash, image_hash)

    map_i2t = _compute_map(hamming_i2t, image_labels, text_labels)
    map_t2i = _compute_map(hamming_t2i, text_labels, image_labels)

    metrics['map_i2t'] = map_i2t
    metrics['map_t2i'] = map_t2i
    metrics['map'] = float((map_i2t + map_t2i) / 2.0)

    for k in k_values:
        p_i2t = _compute_precision_at_k(hamming_i2t, image_labels, text_labels, k)
        r_i2t = _compute_recall_at_k(hamming_i2t, image_labels, text_labels, k)
        p_t2i = _compute_precision_at_k(hamming_t2i, text_labels, image_labels, k)
        r_t2i = _compute_recall_at_k(hamming_t2i, text_labels, image_labels, k)

        metrics[f'precision_i2t@{k}'] = p_i2t
        metrics[f'recall_i2t@{k}'] = r_i2t
        metrics[f'precision_t2i@{k}'] = p_t2i
        metrics[f'recall_t2i@{k}'] = r_t2i
        metrics[f'precision@{k}'] = float((p_i2t + p_t2i) / 2.0)
        metrics[f'recall@{k}'] = float((r_i2t + r_t2i) / 2.0)

    return metrics
