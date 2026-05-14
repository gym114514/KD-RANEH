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
from utils.benchmark_metrics import compute_hash_retrieval_metrics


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
        grad_accum_steps: int = 1,
        eval_backend: str = "benchmark",
        eval_k_values: Optional[list] = None,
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
        self.eval_backend = str(eval_backend).lower()
        self.eval_k_values = [5, 10, 20] if eval_k_values is None else [int(k) for k in eval_k_values]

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

                # ---- Diagnostic NaN/Inf checks ----
                def _has_nan_inf(x):
                    try:
                        return torch.isnan(x).any().item() or torch.isinf(x).any().item()
                    except Exception:
                        return False

                nan_found = False
                # Check total and components
                for k, v in losses.items():
                    try:
                        if isinstance(v, torch.Tensor):
                            if _has_nan_inf(v):
                                nan_found = True
                        else:
                            # numeric python float
                            if v is None:
                                continue
                            if np.isnan(v) or np.isinf(v):
                                nan_found = True
                    except Exception:
                        continue

                # Check key model tensors for diagnostics
                def _safe_stats(tensor):
                    try:
                        t = tensor.detach().cpu()
                        return {
                            'min': float(t.min().item()),
                            'max': float(t.max().item()),
                            'mean': float(t.mean().item()),
                            'abs_max': float(t.abs().max().item())
                        }
                    except Exception:
                        return None

                if nan_found:
                    info = {
                        'epoch': int(self.current_epoch),
                        'batch_idx': int(batch_idx),
                        'losses': {k: (float(v.item()) if isinstance(v, torch.Tensor) else float(v) if v is not None else None) for k, v in losses.items()},
                    }

                    # collect tensor stats
                    info['student_image_logits'] = _safe_stats(student_output.get('image_hash_logits', None))
                    info['student_text_logits'] = _safe_stats(student_output.get('text_hash_logits', None))
                    info['student_image_feats'] = _safe_stats(student_output.get('image_features', None))
                    info['student_text_feats'] = _safe_stats(student_output.get('text_features', None))
                    info['teacher_image_feats'] = _safe_stats(teacher_output.get('image_features', None))
                    info['teacher_text_feats'] = _safe_stats(teacher_output.get('text_features', None))

                    # try to compute similarity matrix stats
                    try:
                        if 'similarity_matrix' in teacher_output and teacher_output['similarity_matrix'] is not None:
                            info['teacher_similarity'] = _safe_stats(teacher_output['similarity_matrix'])
                    except Exception:
                        pass

                    # collect parameter stats for student hash layers to detect NaNs in weights
                    def _param_stats(module: Optional[nn.Module]):
                        if module is None:
                            return None
                        try:
                            stats = {}
                            if hasattr(module, 'weight') and isinstance(module.weight, torch.Tensor):
                                w = module.weight.detach().cpu()
                                stats['weight'] = {
                                    'min': float(w.min().item()),
                                    'max': float(w.max().item()),
                                    'mean': float(w.mean().item()),
                                    'abs_max': float(w.abs().max().item())
                                }
                            if hasattr(module, 'bias') and isinstance(module.bias, torch.Tensor) and module.bias is not None:
                                b = module.bias.detach().cpu()
                                stats['bias'] = {
                                    'min': float(b.min().item()),
                                    'max': float(b.max().item()),
                                    'mean': float(b.mean().item()),
                                    'abs_max': float(b.abs().max().item())
                                }
                            return stats
                        except Exception:
                            return None

                    try:
                        info['param_student_image_hash_layer'] = _param_stats(getattr(self.student, 'image_hash_layer', None))
                        info['param_student_text_hash_layer'] = _param_stats(getattr(self.student, 'text_hash_layer', None))
                    except Exception:
                        pass

                    # write json summary and dump relevant tensors (CPU) for offline inspection
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    dump_name = os.path.join(self.log_dir, f'nan_debug_epoch{self.current_epoch}_batch{batch_idx}_{ts}.json')
                    try:
                        with open(dump_name, 'w', encoding='utf-8') as f:
                            json.dump(info, f, ensure_ascii=False, indent=2)
                        # save tensors for detailed analysis
                        tensor_dump = {}
                        for key in ['image_hash_logits', 'text_hash_logits', 'image_features', 'text_features']:
                            t = student_output.get(key)
                            if isinstance(t, torch.Tensor):
                                try:
                                    tensor_dump[f'student_{key}'] = t.detach().cpu()
                                except Exception:
                                    pass
                        # teacher tensors
                        for key in ['image_features', 'text_features', 'similarity_matrix']:
                            t = teacher_output.get(key)
                            if isinstance(t, torch.Tensor):
                                try:
                                    tensor_dump[f'teacher_{key}'] = t.detach().cpu()
                                except Exception:
                                    pass

                        if tensor_dump:
                            torch.save(tensor_dump, os.path.join(self.log_dir, f'nan_tensors_epoch{self.current_epoch}_batch{batch_idx}_{ts}.pt'))
                    except Exception as e:
                        print(f"Failed to write nan debug dump: {e}")

                    print("NaN/Inf detected in losses — debug dump written to", self.log_dir)
                    raise RuntimeError(f"NaN/Inf detected in losses at epoch {self.current_epoch} batch {batch_idx}. See debug dump in {self.log_dir}")
                # ---- end diagnostic checks ----

            # 反向传播（梯度累计）
            total_loss = losses['total']
            loss_for_backward = total_loss / self.grad_accum_steps

            if self.use_amp:
                self.scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            should_step = ((batch_idx + 1) % self.grad_accum_steps == 0) or ((batch_idx + 1) == len(train_loader))
            if should_step:
                optimizer_stepped = True
                if self.use_amp:
                    prev_scale = self.scaler.get_scale()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    # AMP 溢出时，scaler.step 可能会跳过 optimizer.step，此时不要推进 scheduler。
                    optimizer_stepped = self.scaler.get_scale() >= prev_scale
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if optimizer_stepped and scheduler is not None and getattr(self, 'scheduler_per_step', False):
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
                None,
                None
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
        # --- Evaluation diagnostics: save simple stats to logs to inspect stability ---
        try:
            diag = {}
            diag['epoch'] = int(self.current_epoch)
            diag['num_samples'] = int(image_hash.shape[0])
            # stats per-dimension
            diag['image_hash_mean'] = image_hash.float().mean().item()
            diag['text_hash_mean'] = text_hash.float().mean().item()
            diag['image_hash_absmax'] = image_hash.float().abs().max().item()
            diag['text_hash_absmax'] = text_hash.float().abs().max().item()
            diag['unique_image_codes'] = int(torch.unique(image_hash, dim=0).shape[0])
            diag['unique_text_codes'] = int(torch.unique(text_hash, dim=0).shape[0])
            # fraction of identical paired codes (image_i == text_i)
            try:
                paired_eq = (image_hash == text_hash).all(dim=1).float().mean().item()
            except Exception:
                paired_eq = None
            diag['paired_identical_fraction'] = paired_eq
            # sample few codes
            sample_n = min(5, image_hash.shape[0])
            diag['sample_image_codes'] = (image_hash[:sample_n].cpu().numpy().tolist())
            diag['sample_text_codes'] = (text_hash[:sample_n].cpu().numpy().tolist())
            # also capture raw logits statistics for the first evaluation batch if available
            try:
                first_image_logits = all_image_hash[0].float()
                first_text_logits = all_text_hash[0].float()
                diag['first_batch_image_hash_mean'] = float(first_image_logits.mean().item())
                diag['first_batch_image_hash_std'] = float(first_image_logits.std(unbiased=False).item())
                diag['first_batch_text_hash_mean'] = float(first_text_logits.mean().item())
                diag['first_batch_text_hash_std'] = float(first_text_logits.std(unbiased=False).item())
            except Exception:
                pass
            diag_path = os.path.join(self.log_dir, f'eval_debug_epoch{self.current_epoch}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
            with open(diag_path, 'w', encoding='utf-8') as df:
                json.dump(diag, df, ensure_ascii=False, indent=2)
            print(f"Wrote eval diagnostics to {diag_path}")
        except Exception as e:
            print(f"Failed to write eval diagnostics: {e}")
        # --- end diagnostics ---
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
        if self.eval_backend == 'benchmark':
            return compute_hash_retrieval_metrics(
                image_hash=image_hash,
                text_hash=text_hash,
                image_labels=image_labels,
                text_labels=text_labels,
                k_values=self.eval_k_values,
            )

        # Fallback to benchmark backend if unknown value is provided.
        return compute_hash_retrieval_metrics(
            image_hash=image_hash,
            text_hash=text_hash,
            image_labels=image_labels,
            text_labels=text_labels,
            k_values=self.eval_k_values,
        )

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