"""
Trainer Module
训练和评估逻辑实现
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple, Any
from contextlib import nullcontext
import numpy as np
from tqdm import tqdm
import os
import json
from datetime import datetime


class MetricsTracker:
    """
    指标跟踪器
    用于跟踪训练过程中的各项指标
    """

    def __init__(self):
        self.metrics = {}
        self.history = {}

    def update(self, metrics: Dict[str, float]):
        """更新指标"""
        for key, value in metrics.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(value)
            self.metrics[key] = value

    def get_current(self, key: str) -> float:
        """获取当前指标值"""
        return self.metrics.get(key, 0.0)

    def get_history(self, key: str) -> list:
        """获取历史指标"""
        return self.history.get(key, [])

    def reset(self):
        """重置指标"""
        self.metrics = {}

    def summary(self) -> Dict[str, Dict[str, float]]:
        """获取指标摘要"""
        summary = {}
        for key, values in self.history.items():
            if len(values) > 0:
                summary[key] = {
                    'current': values[-1],
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
        return summary


class KD_RANEHTrainer:
    """
    KD-RANEH训练器
    完整的训练和评估流程
    """

    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        criterion: nn.Module,
        feature_extractor: Optional[nn.Module] = None,
        device: str = "cuda",
        log_dir: str = "./logs",
        save_dir: str = "./checkpoints",
        use_amp: bool = False,
        grad_accum_steps: int = 1
    ):
        """
        初始化训练器

        Args:
            teacher_model: 教师网络
            student_model: 学生网络
            criterion: 损失函数
            device: 设备
            log_dir: 日志目录
            save_dir: 检查点保存目录
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # 移动模型到设备
        self.teacher = teacher_model.to(self.device)
        self.student = student_model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.feature_extractor = feature_extractor.to(self.device) if feature_extractor is not None else None

        if self.feature_extractor is not None:
            self.feature_extractor.eval()
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        # 冻结教师网络
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()

        # 指标跟踪
        self.train_metrics = MetricsTracker()
        self.val_metrics = MetricsTracker()

        # 目录
        self.log_dir = log_dir
        self.save_dir = save_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)

        # 训练状态
        self.current_epoch = 0
        self.best_metric = 0.0
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.use_amp = bool(use_amp) and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

    @staticmethod
    def _extract_labels(batch: Dict[str, torch.Tensor], device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        labels = batch.get('labels')
        label_mask = batch.get('label_mask')

        if labels is None:
            return None, None

        if isinstance(labels, torch.Tensor) and labels.numel() == 0:
            return None, None

        if not isinstance(labels, torch.Tensor):
            return None, None

        if labels.dim() == 2 and labels.shape[-1] == 0:
            return None, None

        labels = labels.to(device)
        if isinstance(label_mask, torch.Tensor):
            label_mask = label_mask.to(device)
        else:
            label_mask = None

        return labels, label_mask

    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None
    ) -> Dict[str, float]:
        """
        训练一个epoch

        Args:
            train_loader: 训练数据加载器
            optimizer: 优化器
            scheduler: 学习率调度器

        Returns:
            训练指标
        """
        self.student.train()
        self.train_metrics.reset()

        epoch_losses = {
            'total': 0.0,
            'distill': 0.0,
            'semantic': 0.0,
            'contrast': 0.0,
            'hash': 0.0,
            'reg': 0.0
        }

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch}")
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(pbar):
            # 移动数据到设备
            image_features = batch['image_features'].to(self.device)
            text_tokens = batch['text_tokens'].to(self.device)
            texts = batch.get('texts', None)
            labels, label_mask = self._extract_labels(batch, self.device)

            # 学生输入：默认使用原输入；若启用预训练编码器则先向量化
            student_image_input = image_features
            student_text_input = text_tokens
            if self.feature_extractor is not None:
                with torch.no_grad():
                    if image_features.dim() == 4 and getattr(self.feature_extractor, 'use_image_encoder', False):
                        student_image_input = self.feature_extractor.encode_image(image_features)

                    if texts is not None and getattr(self.feature_extractor, 'use_text_encoder', False):
                        student_text_input = self.feature_extractor.encode_text(texts, device=self.device)

            amp_ctx = (lambda: torch.amp.autocast(device_type='cuda', dtype=torch.float16)) if self.use_amp else nullcontext

            # 教师网络前向传播
            with torch.no_grad():
                with amp_ctx():
                    teacher_output = self.teacher(
                        image_features,
                        text_tokens
                    )
                    # 计算相似度矩阵
                    teacher_output['similarity_matrix'] = self.teacher.compute_similarity_matrix(
                        teacher_output['image_features'],
                        teacher_output['text_features']
                    )

            with amp_ctx():
                # 学生网络前向传播（直接使用 token ids；学生内部会自动编码）
                student_output = self.student(
                    student_image_input,
                    student_text_input,
                    labels,
                    labels
                )

                if label_mask is not None and not bool(label_mask.all().item()):
                    student_output['semantic_loss'] = None

                # 计算并附加学生相似矩阵和正则化（供蒸馏与正则项使用）
                try:
                    student_output['similarity_matrix'] = self.student.compute_similarity_matrix(
                        student_output['image_features'],
                        student_output['text_features']
                    )
                except Exception:
                    student_output['similarity_matrix'] = None

                try:
                    student_output['regularization_loss'] = self.student.get_regularization_loss()
                except Exception:
                    student_output['regularization_loss'] = None

                # 计算损失
                losses = self.criterion(
                    teacher_output,
                    student_output,
                    labels,
                    labels,
                    label_mask=label_mask
                )

            # 反向传播（梯度累计）
            total_loss = losses['total']
            loss_for_backward = total_loss / self.grad_accum_steps

            if self.use_amp:
                self.scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            should_step = ((batch_idx + 1) % self.grad_accum_steps == 0) or ((batch_idx + 1) == len(train_loader))
            if should_step:
                if self.use_amp:
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if scheduler is not None and getattr(self, 'scheduler_per_step', False):
                    scheduler.step()

            # 更新指标
            for key in epoch_losses.keys():
                if key in losses:
                    epoch_losses[key] += losses[key].item()

            # 更新进度条
            pbar.set_postfix({
                'loss': total_loss.item(),
                'lr': optimizer.param_groups[0]['lr']
            })

        # 计算平均损失
        num_batches = len(train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches

        # 更新跟踪器
        self.train_metrics.update(epoch_losses)

        return epoch_losses

    @torch.no_grad()
    def evaluate(
        self,
        val_loader: DataLoader
    ) -> Dict[str, float]:
        """
        评估模型

        Args:
            val_loader: 验证数据加载器

        Returns:
            评估指标
        """
        self.student.eval()
        self.val_metrics.reset()

        all_image_hash = []
        all_text_hash = []
        all_image_labels = []
        all_text_labels = []

        pbar = tqdm(val_loader, desc="Evaluating")

        for batch in pbar:
            # 移动数据到设备
            image_features = batch['image_features'].to(self.device)
            text_tokens = batch['text_tokens'].to(self.device)
            texts = batch.get('texts', None)
            labels, _ = self._extract_labels(batch, self.device)

            student_image_input = image_features
            student_text_input = text_tokens
            if self.feature_extractor is not None:
                with torch.no_grad():
                    if image_features.dim() == 4 and getattr(self.feature_extractor, 'use_image_encoder', False):
                        student_image_input = self.feature_extractor.encode_image(image_features)

                    if texts is not None and getattr(self.feature_extractor, 'use_text_encoder', False):
                        student_text_input = self.feature_extractor.encode_text(texts, device=self.device)

            # 学生网络前向传播（直接使用 token ids；学生内部会自动编码）
            student_output = self.student(
                student_image_input,
                student_text_input,
                labels,
                labels
            )

            # 收集预测和标签
            all_image_hash.append(student_output['image_hash_bits'].cpu())
            all_text_hash.append(student_output['text_hash_bits'].cpu())
            if labels is not None:
                all_image_labels.append(labels.cpu())
                all_text_labels.append(labels.cpu())

        # 拼接所有批次
        image_hash = torch.cat(all_image_hash, dim=0)
        text_hash = torch.cat(all_text_hash, dim=0)
        if all_image_labels:
            image_labels = torch.cat(all_image_labels, dim=0)
            text_labels = torch.cat(all_text_labels, dim=0)
            metrics = self.compute_retrieval_metrics(image_hash, text_hash, image_labels, text_labels)
        else:
            metrics = self.compute_retrieval_metrics(image_hash, text_hash, None, None)

        self.val_metrics.update(metrics)

        return metrics

    def compute_retrieval_metrics(
        self,
        image_hash: torch.Tensor,
        text_hash: torch.Tensor,
        image_labels: Optional[torch.Tensor],
        text_labels: Optional[torch.Tensor]
    ) -> Dict[str, float]:
        """
        计算检索指标

        Args:
            image_hash: 图像哈希码
            text_hash: 文本哈希码
            image_labels: 图像标签
            text_labels: 文本标签

        Returns:
            检索指标
        """
        metrics = {}

        # 无标签时退化为“配对检索”评估：正确文本/图像就是同 batch 位置的样本。
        if image_labels is None or text_labels is None or image_labels.numel() == 0 or text_labels.numel() == 0:
            return self._compute_pair_retrieval_metrics(image_hash, text_hash)

        # 归一化哈希码
        image_hash = image_hash.float()
        text_hash = text_hash.float()

        # 计算汉明距离
        # image->text: rows = images (queries), cols = texts (candidates)
        hamming_i2t = self._compute_hamming_distance(image_hash, text_hash)
        # text->image: rows = texts (queries), cols = images (candidates)
        hamming_t2i = self._compute_hamming_distance(text_hash, image_hash)

        # 计算 MAP
        map_i2t = self._compute_map(hamming_i2t, image_labels, text_labels)
        map_t2i = self._compute_map(hamming_t2i, text_labels, image_labels)

        metrics['map_i2t'] = map_i2t
        metrics['map_t2i'] = map_t2i
        # 兼容旧键，使用两方向平均值作为总体 map
        metrics['map'] = float((map_i2t + map_t2i) / 2.0)

        # 计算 Top-K 精度与召回（两个方向），并同时填充兼容键（平均）
        for k in [5, 10, 20]:
            p_i2t = self._compute_precision_at_k(hamming_i2t, image_labels, text_labels, k)
            r_i2t = self._compute_recall_at_k(hamming_i2t, image_labels, text_labels, k)

            p_t2i = self._compute_precision_at_k(hamming_t2i, text_labels, image_labels, k)
            r_t2i = self._compute_recall_at_k(hamming_t2i, text_labels, image_labels, k)

            metrics[f'precision_i2t@{k}'] = p_i2t
            metrics[f'recall_i2t@{k}'] = r_i2t
            metrics[f'precision_t2i@{k}'] = p_t2i
            metrics[f'recall_t2i@{k}'] = r_t2i

            # 兼容旧键：存储两方向的平均值
            metrics[f'precision@{k}'] = float((p_i2t + p_t2i) / 2.0)
            metrics[f'recall@{k}'] = float((r_i2t + r_t2i) / 2.0)

        return metrics

    def _compute_pair_retrieval_metrics(self, image_hash: torch.Tensor, text_hash: torch.Tensor) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        image_hash = image_hash.float()
        text_hash = text_hash.float()
        hamming_i2t = self._compute_hamming_distance(image_hash, text_hash)
        hamming_t2i = self._compute_hamming_distance(text_hash, image_hash)
        num_queries = hamming_i2t.shape[0]
        targets = torch.arange(num_queries, device=hamming_i2t.device)

        def pair_hit_at_k(distances: torch.Tensor, k: int) -> float:
            top_k = min(k, distances.shape[1])
            ranked = torch.argsort(distances, dim=1)[:, :top_k]
            hits = (ranked == targets.unsqueeze(1)).any(dim=1).float()
            return float(hits.mean().item())

        map_i2t = pair_hit_at_k(hamming_i2t, 1)
        map_t2i = pair_hit_at_k(hamming_t2i, 1)
        metrics['map_i2t'] = map_i2t
        metrics['map_t2i'] = map_t2i
        metrics['map'] = float((map_i2t + map_t2i) / 2.0)
        for k in [5, 10, 20]:
            hit_i2t = pair_hit_at_k(hamming_i2t, k)
            hit_t2i = pair_hit_at_k(hamming_t2i, k)
            metrics[f'precision_i2t@{k}'] = hit_i2t
            metrics[f'recall_i2t@{k}'] = hit_i2t
            metrics[f'precision_t2i@{k}'] = hit_t2i
            metrics[f'recall_t2i@{k}'] = hit_t2i
            metrics[f'precision@{k}'] = float((hit_i2t + hit_t2i) / 2.0)
            metrics[f'recall@{k}'] = float((hit_i2t + hit_t2i) / 2.0)

        return metrics

    def _compute_hamming_distance(
        self,
        hash1: torch.Tensor,
        hash2: torch.Tensor
    ) -> torch.Tensor:
        """计算汉明距离矩阵"""
        # 返回形状 (num_queries, num_candidates)
        # 通过逐位不等计算汉明距离，支持 二值 {-1,1} 或 {0,1} 表示
        diff = hash1.unsqueeze(1) - hash2.unsqueeze(0)
        return (diff != 0).float().sum(dim=-1)

    def _compute_map(
        self,
        hamming_dist: torch.Tensor,
        image_labels: torch.Tensor,
        text_labels: torch.Tensor
    ) -> float:
        """
        计算平均精度均值(MAP)

        Args:
            hamming_dist: 汉明距离矩阵
            image_labels: 图像标签
            text_labels: 文本标签

        Returns:
            MAP值
        """
        num_queries = hamming_dist.shape[0]
        num_candidates = hamming_dist.shape[1]
        aps = []

        for i in range(num_queries):
            # 排序候选（按汉明距离升序）
            sorted_indices = torch.argsort(hamming_dist[i])

            # 查询与所有候选的相关性（共享至少一个标签即为相关）
            true_relevant = (image_labels[i] @ text_labels.t()) > 0
            true_relevant = true_relevant.float()

            num_relevant = int(true_relevant.sum().item())
            if num_relevant == 0:
                continue

            sorted_relevant = true_relevant[sorted_indices]

            # 计算每个排序位置的精确度
            cumsum = torch.cumsum(sorted_relevant, dim=0)
            positions = torch.arange(1, num_candidates + 1, dtype=cumsum.dtype, device=cumsum.device)
            precision = cumsum / positions

            # 仅在相关项位置收集精度并求平均得到 AP
            precision_at_relevant = precision * sorted_relevant
            ap = precision_at_relevant.sum() / num_relevant
            aps.append(ap.item())

        return float(np.mean(aps)) if aps else 0.0

    def _compute_precision_at_k(
        self,
        hamming_dist: torch.Tensor,
        image_labels: torch.Tensor,
        text_labels: torch.Tensor,
        k: int
    ) -> float:
        """计算Top-K精确度"""
        num_queries = hamming_dist.shape[0]
        num_candidates = hamming_dist.shape[1]
        top_k = min(k, num_candidates)
        precisions = []

        for i in range(num_queries):
            sorted_indices = torch.argsort(hamming_dist[i])[:top_k]

            # 以查询标签与前-k 候选进行匹配
            true_relevant = (image_labels[i] @ text_labels[sorted_indices].t()) > 0
            prec = float(true_relevant.float().sum().item()) / float(top_k)
            precisions.append(prec)

        return float(np.mean(precisions)) if precisions else 0.0

    def _compute_recall_at_k(
        self,
        hamming_dist: torch.Tensor,
        image_labels: torch.Tensor,
        text_labels: torch.Tensor,
        k: int
    ) -> float:
        """计算Top-K召回率"""
        num_queries = hamming_dist.shape[0]
        num_candidates = hamming_dist.shape[1]
        top_k = min(k, num_candidates)
        recalls = []

        for i in range(num_queries):
            sorted_indices = torch.argsort(hamming_dist[i])[:top_k]

            # 检索到的相关样本数量
            retrieved_relevant = (image_labels[i] @ text_labels[sorted_indices].t()) > 0
            retrieved_count = float(retrieved_relevant.float().sum().item())

            # 所有相关样本数量
            total_relevant = float((image_labels[i] @ text_labels.t() > 0).float().sum().item())

            if total_relevant > 0:
                recalls.append(retrieved_count / total_relevant)

        return float(np.mean(recalls)) if recalls else 0.0

    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        filename: Optional[str] = None
    ):
        """
        保存检查点

        Args:
            epoch: 当前epoch
            metrics: 当前指标
            filename: 文件名
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"checkpoint_epoch_{epoch}_{timestamp}.pth"

        filepath = os.path.join(self.save_dir, filename)

        checkpoint = {
            'epoch': epoch,
            'student_state_dict': self.student.state_dict(),
            'metrics': metrics,
            'train_history': self.train_metrics.history,
            'val_history': self.val_metrics.history
        }

        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")

        # 保存最佳模型
        current_map = metrics.get('map', 0)
        if current_map > self.best_metric:
            self.best_metric = current_map
            best_path = os.path.join(self.save_dir, "best_model.pth")
            torch.save(checkpoint, best_path)
            print(f"Best model updated! MAP: {current_map:.4f}")

    def load_checkpoint(self, filepath: str):
        """
        加载检查点

        Args:
            filepath: 检查点路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.student.load_state_dict(checkpoint['student_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_metric = max(
            self.best_metric,
            checkpoint['metrics'].get('map', 0)
        )

        print(f"Checkpoint loaded from {filepath}")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        optimizer_config: Optional[Dict] = None,
        scheduler_config: Optional[Dict] = None,
        save_frequency: int = 5,
        eval_frequency: int = 1
    ):
        """
        完整训练流程

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 训练轮数
            optimizer_config: 优化器配置
            scheduler_config: 调度器配置
            save_frequency: 保存频率
            eval_frequency: 评估频率
        """
        if optimizer_config is None:
            optimizer_config = {
                'type': 'adam',
                'lr': 0.001,
                'weight_decay': 1e-4
            }

        # 创建优化器
        optimizer = self._create_optimizer(optimizer_config)

        # 创建学习率调度器
        scheduler = None
        if scheduler_config:
            scheduler = self._create_scheduler(scheduler_config, optimizer, train_loader)
            # 决定调度器是否按 step (batch) 更新还是按 epoch 更新
            sched_type = scheduler_config.get('type', 'step').lower()
            if sched_type == 'cosine':
                # CosineAnnealingLR 通常按 iteration 使用 T_max=total_steps
                self.scheduler_per_step = True
            else:
                # 对于 StepLR/ReduceLROnPlateau 等，默认按 epoch 更新，除非显式要求 'step_per': 'batch'
                self.scheduler_per_step = scheduler_config.get('step_per', 'epoch') == 'batch'

        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")

        for epoch in range(num_epochs):
            self.current_epoch = epoch + 1

            # 训练
            train_metrics = self.train_epoch(train_loader, optimizer, scheduler)

            should_eval = (epoch % eval_frequency == 0)
            should_save = (epoch % save_frequency == 0)

            # 评估
            val_metrics = None
            if should_eval:
                val_metrics = self.evaluate(val_loader)

                # 读取两个方向的指标（兼容旧键）
                map_i2t = val_metrics.get('map_i2t', val_metrics.get('map', 0.0))
                map_t2i = val_metrics.get('map_t2i', val_metrics.get('map', 0.0))
                prec_i2t_10 = val_metrics.get('precision_i2t@10', val_metrics.get('precision@10', 0.0))
                prec_t2i_10 = val_metrics.get('precision_t2i@10', val_metrics.get('precision@10', 0.0))

                print(f"\nEpoch {self.current_epoch}/{num_epochs}")
                print(f"Train Loss: {train_metrics['total']:.4f}")
                print(f"Val MAP (i2t): {map_i2t:.4f}  (t2i): {map_t2i:.4f}  (avg): {val_metrics.get('map', 0.0):.4f}")
                print(f"Val Precision@10 (i2t): {prec_i2t_10:.4f}  (t2i): {prec_t2i_10:.4f}  (avg): {val_metrics.get('precision@10', 0.0):.4f}")

            # 保存检查点：与验证解耦，按 save_frequency 独立触发
            if should_save:
                metrics_for_save = val_metrics if val_metrics is not None else self.val_metrics.metrics
                self.save_checkpoint(epoch + 1, metrics_for_save)

            # 如果调度器是按 epoch 更新，则在每轮结束后更新学习率
            if scheduler is not None and not getattr(self, 'scheduler_per_step', False):
                # 对于 ReduceLROnPlateau 需要传入监控指标（例如 map），否则直接 step()
                from torch.optim.lr_scheduler import ReduceLROnPlateau
                if isinstance(scheduler, ReduceLROnPlateau):
                    # 仅在执行了评估并得到了 val_metrics 时调用
                    if val_metrics is not None:
                        scheduler.step(val_metrics.get('map', 0.0))
                else:
                    scheduler.step()
            if not should_eval:
                print(f"\nEpoch {self.current_epoch}/{num_epochs}")
                print(f"Train Loss: {train_metrics['total']:.4f}")

        print("Training completed!")

    def _create_optimizer(self, config: Dict) -> optim.Optimizer:
        """创建优化器"""
        opt_type = config.get('type', 'adam').lower()

        if opt_type == 'adam':
            return optim.Adam(
                self.student.parameters(),
                lr=config.get('lr', 0.001),
                weight_decay=config.get('weight_decay', 1e-4)
            )
        elif opt_type == 'sgd':
            return optim.SGD(
                self.student.parameters(),
                lr=config.get('lr', 0.01),
                momentum=config.get('momentum', 0.9),
                weight_decay=config.get('weight_decay', 1e-4)
            )
        elif opt_type == 'adamw':
            return optim.AdamW(
                self.student.parameters(),
                lr=config.get('lr', 0.001),
                weight_decay=config.get('weight_decay', 1e-2)
            )
        else:
            raise ValueError(f"Unknown optimizer type: {opt_type}")

    def _create_scheduler(
        self,
        config: Dict,
        optimizer: optim.Optimizer,
        train_loader: DataLoader
    ) -> optim.lr_scheduler._LRScheduler:
        """创建学习率调度器"""
        sched_type = config.get('type', 'step').lower()

        if sched_type == 'step':
            return optim.lr_scheduler.StepLR(
                optimizer,
                step_size=config.get('step_size', 10),
                gamma=config.get('gamma', 0.1)
            )
        elif sched_type == 'cosine':
            num_epochs = config.get('num_epochs', 100)
            total_steps = num_epochs * len(train_loader)
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_steps
            )
        elif sched_type == 'reduce':
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=config.get('factor', 0.1),
                patience=config.get('patience', 5)
            )
        else:
            raise ValueError(f"Unknown scheduler type: {sched_type}")


def count_parameters(model: nn.Module) -> int:
    """
    统计模型参数量

    Args:
        model: 模型

    Returns:
        参数量
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size(model: nn.Module) -> float:
    """
    获取模型大小(MB)

    Args:
        model: 模型

    Returns:
        模型大小(MB)
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb