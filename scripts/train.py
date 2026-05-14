"""
Main Training Script
KD-RANEH主训练脚本
"""

import torch
import torch.nn as nn
import argparse
import os
import sys
import shutil
import random
from pathlib import Path

import yaml

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from models.fastkan import FastKAN
from models.teacher import TeacherNetwork, CLIPSimulator
from models.student import StudentNetwork
from models.pretrained_encoders import PretrainedMultiModalFeatureExtractor
from models.losses import KDRAneHLoss
from data.dataset import (
    CrossModalDataset,
    SyntheticCrossModalDataset,
    get_crossmodal_dataloader
)
from utils.trainer import KD_RANEHTrainer, count_parameters, get_model_size


def load_config(config_path: str) -> dict:
    """Load YAML config if present, otherwise return an empty config."""
    path = Path(config_path)
    if not path.is_file():
        return {}

    with path.open('r', encoding='utf-8') as handle:
        return yaml.safe_load(handle) or {}


def _get_nested(config: dict, *keys, default=None):
    current = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def resolve_ablation_settings(config: dict) -> dict:
    """Resolve ablation flags into an effective runtime configuration."""
    ablation = _get_nested(config, 'ablation', default={}) or {}
    effective = {
        'run_full_model': bool(ablation.get('run_full_model', False)),
        'run_wo_distill': bool(ablation.get('run_wo_distill', False)),
        'run_wo_semantic': bool(ablation.get('run_wo_semantic', False)),
        'run_wo_contrast': bool(ablation.get('run_wo_contrast', False)),
        'run_wo_fastkan': bool(ablation.get('run_wo_fastkan', False)),
    }

    if effective['run_full_model']:
        # Full-model mode takes precedence and disables every ablation branch.
        return {
            'run_full_model': True,
            'run_wo_distill': False,
            'run_wo_semantic': False,
            'run_wo_contrast': False,
            'run_wo_fastkan': False,
        }

    return effective


def apply_ablation_effects(args, ablation_settings: dict):
    """Apply ablation settings to training arguments."""
    if ablation_settings.get('run_wo_distill', False):
        args.distill_weight = 0.0

    if ablation_settings.get('run_wo_semantic', False):
        args.semantic_weight = 0.0

    if ablation_settings.get('run_wo_contrast', False):
        args.contrast_weight = 0.0

    if ablation_settings.get('run_wo_fastkan', False):
        print("Warning: run_wo_fastkan is configured, but the current codebase does not provide an alternate non-FastKAN student. The flag is recorded but has no effect on the instantiated model.")

    return args


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='KD-RANEH: Knowledge Distillation enhanced Radial Adaptive Node Embedding Hashing'
    )

    # 配置文件
    parser.add_argument('--config', type=str, default=os.path.join(PROJECT_ROOT, 'configs', 'config.yaml'), help='配置文件路径')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')

    # 模型参数
    parser.add_argument('--embed_dim', type=int, default=512, help='嵌入维度')
    parser.add_argument('--hash_dim', type=int, default=32, help='哈希维度')
    parser.add_argument('--num_semantic_nodes', type=int, default=100, help='语义节点数量')
    parser.add_argument('--num_broadcast_nodes', type=int, default=50, help='广播节点数量')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=None, help='FastKAN隐藏层维度')

    # FastKAN参数
    parser.add_argument('--grid_min', type=float, default=-1.0, help='网格最小值')
    parser.add_argument('--grid_max', type=float, default=1.0, help='网格最大值')
    parser.add_argument('--num_grids', type=int, default=20, help='网格数量')
    parser.add_argument('--spline_order', type=int, default=3, help='样条阶数')

    # 损失权重
    parser.add_argument('--distill_weight', type=float, default=1.0, help='蒸馏损失权重')
    parser.add_argument('--semantic_weight', type=float, default=0.6, help='语义保持权重')
    parser.add_argument('--contrast_weight', type=float, default=0.5, help='对比损失权重')
    parser.add_argument('--hash_weight', type=float, default=0.25, help='哈希损失权重')
    parser.add_argument('--hash_balance_weight', type=float, default=0.1, help='哈希平衡损失权重')
    parser.add_argument('--hash_compact_weight', type=float, default=0.05, help='哈希紧致损失权重')
    parser.add_argument('--recon_weight', type=float, default=0.05, help='重建损失权重')
    parser.add_argument('--joint_weight', type=float, default=0.05, help='联合哈希一致性损失权重')
    parser.add_argument('--reg_weight', type=float, default=0.0005, help='正则项损失权重')

    # 数据参数
    parser.add_argument('--dataset', type=str, default='synthetic', choices=['synthetic', 'nuswide', 'mirflickr', 'mscoco'], help='数据集名称')
    parser.add_argument('--data_root', type=str, default='', help='真实数据根目录')
    parser.add_argument('--train_split', type=str, default='train', help='训练划分名称')
    parser.add_argument('--val_split', type=str, default='val', help='验证划分名称')
    parser.add_argument('--image_size', type=int, default=224, help='图像尺寸')
    parser.add_argument('--max_text_length', type=int, default=77, help='最大文本长度')
    parser.add_argument('--num_workers', type=int, default=0, help='数据加载 worker 数')
    parser.add_argument('--use_precomputed_features', action='store_true', help='使用预计算图像特征')
    parser.add_argument('--num_samples', type=int, default=1000, help='样本数量')
    parser.add_argument('--image_dim', type=int, default=2048, help='图像特征维度')
    parser.add_argument('--text_dim', type=int, default=768, help='文本特征维度')
    parser.add_argument('--text_vocab_size', type=int, default=49408, help='文本词表大小')
    parser.add_argument('--num_labels', type=int, default=10, help='标签数量')

    # 设备
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--label_mode', type=str, choices=['full', 'weak', 'unlabeled'], default='full', help='标签模式：full/weak/unlabeled')
    parser.add_argument('--weak_label_ratio', type=float, default=0.3, help='弱标签保留比例')
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument('--amp', dest='amp', action='store_true', help='启用混合精度训练（仅 CUDA 生效）')
    amp_group.add_argument('--no_amp', dest='amp', action='store_false', help='显式关闭混合精度训练')
    parser.add_argument('--grad_accum_steps', type=int, default=1, help='梯度累计步数（>=1）')

    # 保存
    parser.add_argument('--log_dir', type=str, default='./logs', help='日志目录')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='保存目录')
    parser.add_argument('--save_frequency', type=int, default=10, help='保存频率')
    parser.add_argument('--eval_frequency', type=int, default=1, help='验证频率')

    # 使用CLIP
    parser.add_argument('--use_clip', action='store_true', help='使用CLIP模型')
    parser.add_argument('--clip_model', type=str, default='ViT-B/32', help='CLIP模型')

    # 预训练特征提取器
    parser.add_argument('--use_pretrained_image_encoder', action='store_true', help='使用预训练图像编码器提取图像特征向量')
    parser.add_argument('--use_pretrained_text_encoder', action='store_true', help='使用预训练文本编码器提取文本特征向量')
    parser.add_argument('--image_encoder_model', type=str, default='resnet50', help='预训练图像编码器名称')
    parser.add_argument('--text_encoder_model', type=str, default='distilbert-base-uncased', help='预训练文本编码器名称')

    # 先解析配置文件路径，再用 YAML 覆盖默认值，最后再由命令行覆盖 YAML
    config_args, _ = parser.parse_known_args()
    config = load_config(config_args.config)

    parser.set_defaults(
        epochs=_get_nested(config, 'training', 'epochs', default=parser.get_default('epochs')),
        batch_size=_get_nested(config, 'training', 'batch_size', default=parser.get_default('batch_size')),
        lr=_get_nested(config, 'training', 'optimizer', 'lr', default=parser.get_default('lr')),
        weight_decay=_get_nested(config, 'training', 'optimizer', 'weight_decay', default=parser.get_default('weight_decay')),
        num_workers=_get_nested(config, 'training', 'num_workers', default=parser.get_default('num_workers')),
        amp=_get_nested(config, 'training', 'amp', default=parser.get_default('amp')),
        grad_accum_steps=_get_nested(config, 'training', 'grad_accum_steps', default=parser.get_default('grad_accum_steps')),
        embed_dim=_get_nested(config, 'model', 'embed_dim', default=parser.get_default('embed_dim')),
        hash_dim=_get_nested(config, 'model', 'hash_dim', default=parser.get_default('hash_dim')),
        num_semantic_nodes=_get_nested(config, 'model', 'semantic', 'num_prototypes', default=parser.get_default('num_semantic_nodes')),
        num_broadcast_nodes=_get_nested(config, 'model', 'broadcast', 'num_nodes', default=parser.get_default('num_broadcast_nodes')),
        hidden_dims=_get_nested(config, 'model', 'fastkan', 'hidden_dims', default=parser.get_default('hidden_dims')),
        grid_min=_get_nested(config, 'model', 'fastkan', 'grid_min', default=parser.get_default('grid_min')),
        grid_max=_get_nested(config, 'model', 'fastkan', 'grid_max', default=parser.get_default('grid_max')),
        num_grids=_get_nested(config, 'model', 'fastkan', 'num_grids', default=parser.get_default('num_grids')),
        spline_order=_get_nested(config, 'model', 'fastkan', 'spline_order', default=parser.get_default('spline_order')),
        distill_weight=_get_nested(config, 'training', 'loss_weights', 'distill', default=parser.get_default('distill_weight')),
        semantic_weight=_get_nested(config, 'training', 'loss_weights', 'semantic', default=parser.get_default('semantic_weight')),
        contrast_weight=_get_nested(config, 'training', 'loss_weights', 'contrast', default=parser.get_default('contrast_weight')),
        hash_weight=_get_nested(config, 'training', 'loss_weights', 'hash', default=parser.get_default('hash_weight')),
        hash_balance_weight=_get_nested(config, 'training', 'loss_weights', 'hash_balance', default=parser.get_default('hash_balance_weight')),
        hash_compact_weight=_get_nested(config, 'training', 'loss_weights', 'hash_compact', default=parser.get_default('hash_compact_weight')),
        recon_weight=_get_nested(config, 'training', 'loss_weights', 'recon', default=parser.get_default('recon_weight')),
        joint_weight=_get_nested(config, 'training', 'loss_weights', 'joint', default=parser.get_default('joint_weight')),
        reg_weight=_get_nested(config, 'training', 'loss_weights', 'regularization', default=parser.get_default('reg_weight')),
        dataset=_get_nested(config, 'data', 'name', default=parser.get_default('dataset')),
        data_root=_get_nested(config, 'data', 'data_root', default=parser.get_default('data_root')),
        image_size=_get_nested(config, 'data', 'image', 'size', default=parser.get_default('image_size')),
        max_text_length=_get_nested(config, 'data', 'text', 'max_length', default=parser.get_default('max_text_length')),
        image_dim=_get_nested(config, 'data', 'feature_dim', 'image', default=parser.get_default('image_dim')),
        text_dim=_get_nested(config, 'data', 'feature_dim', 'text', default=parser.get_default('text_dim')),
        text_vocab_size=_get_nested(config, 'data', 'text', 'vocab_size', default=parser.get_default('text_vocab_size')),
        num_labels=_get_nested(config, 'datasets', _get_nested(config, 'data', 'name', default='synthetic'), 'num_labels', default=parser.get_default('num_labels')),
        
        device=_get_nested(config, 'experiment', 'device', default=parser.get_default('device')),
        seed=_get_nested(config, 'experiment', 'seed', default=parser.get_default('seed')),
        log_dir=_get_nested(config, 'logging', 'log_dir', default=parser.get_default('log_dir')),
        save_dir=_get_nested(config, 'checkpoint', 'save_dir', default=parser.get_default('save_dir')),
        save_frequency=_get_nested(config, 'checkpoint', 'save_frequency', default=parser.get_default('save_frequency')),
        eval_frequency=_get_nested(config, 'checkpoint', 'eval_frequency', default=parser.get_default('eval_frequency')),
        label_mode=_get_nested(config, 'data', 'label_mode', default=parser.get_default('label_mode')),
        weak_label_ratio=_get_nested(config, 'data', 'weak_label_ratio', default=parser.get_default('weak_label_ratio')),
        use_clip=(_get_nested(config, 'teacher', 'name', default='').lower() == 'clip'),
        clip_model=_get_nested(config, 'teacher', 'model_name', default=parser.get_default('clip_model')),
    )

    args = parser.parse_args()

    if args.hidden_dims is None:
        args.hidden_dims = _get_nested(config, 'model', 'fastkan', 'hidden_dims', default=[256, 512])

    # If the config points at a specific dataset, default to using the configured split names.
    if args.dataset != 'synthetic':
        args.train_split = _get_nested(config, 'data', 'train_split', default=args.train_split)
        args.val_split = _get_nested(config, 'data', 'val_split', default=args.val_split)

    return args


def set_seed(seed: int):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def create_models(args):
    """
    创建模型

    Args:
        args: 命令行参数

    Returns:
        教师网络、学生网络、损失函数
    """
    # Only use CLIP for real datasets (not synthetic or precomputed features)
    use_clip_teacher = args.use_clip and not (args.dataset == 'synthetic' or args.use_precomputed_features)

    if args.use_clip and not use_clip_teacher:
        print(f"CLIP teacher requires real dataset (not synthetic/precomputed), using CLIPSimulator")

    # 教师网络
    if use_clip_teacher:
        try:
            import clip

            try:
                clip_model, _ = clip.load(args.clip_model, device=args.device)
            except RuntimeError as err:
                # CLIP 权重缓存偶发损坏时，清理缓存并重试一次。
                if "SHA256 checksum" in str(err):
                    cache_dir = os.path.expanduser("~/.cache/clip")
                    print(f"Detected corrupted CLIP cache at {cache_dir}, retrying download...")
                    shutil.rmtree(cache_dir, ignore_errors=True)
                    clip_model, _ = clip.load(args.clip_model, device=args.device)
                else:
                    raise

            teacher = TeacherNetwork(
                clip_model=clip_model,
                embed_dim=args.embed_dim,
                hash_dim=args.hash_dim,
                freeze=True
            )
            print(f"Loaded CLIP model: {args.clip_model}")
        except Exception as err:
            print(f"CLIP unavailable ({err}), using CLIPSimulator")
            clip_simulator = CLIPSimulator(embed_dim=args.embed_dim)
            teacher = TeacherNetwork(
                clip_model=clip_simulator,
                embed_dim=args.embed_dim,
                hash_dim=args.hash_dim,
                freeze=False
            )
    else:
        # For synthetic data or when CLIP is not requested, always use CLIPSimulator
        clip_simulator = CLIPSimulator(embed_dim=args.embed_dim)
        teacher = TeacherNetwork(
            clip_model=clip_simulator,
            embed_dim=args.embed_dim,
            hash_dim=args.hash_dim,
            freeze=False
        )
        if args.dataset == 'synthetic':
            print("Using CLIPSimulator for synthetic dataset")

    # 学生网络
    student = StudentNetwork(
        image_input_dim=args.image_dim,
        text_input_dim=args.text_dim,
        text_vocab_size=args.text_vocab_size,
        embed_dim=args.embed_dim,
        hash_dim=args.hash_dim,
        num_semantic_nodes=args.num_semantic_nodes,
        num_broadcast_nodes=args.num_broadcast_nodes,
        hidden_dims=args.hidden_dims,
        grid_min=args.grid_min,
        grid_max=args.grid_max,
        num_grids=args.num_grids,
        spline_order=args.spline_order
    )

    # 损失函数
    criterion = KDRAneHLoss(
        distill_temperature=0.07,
        distill_alpha=0.7,
        hash_balance_weight=args.hash_balance_weight,
        hash_compact_weight=args.hash_compact_weight,
        reg_weight=args.reg_weight,
        distill_weight=args.distill_weight,
        semantic_weight=args.semantic_weight,
        contrast_weight=args.contrast_weight,
        hash_weight=args.hash_weight,
        recon_weight=args.recon_weight,
        joint_weight=args.joint_weight,
    )

    # 预训练特征提取器（可选）
    feature_extractor = None
    if args.use_pretrained_image_encoder or args.use_pretrained_text_encoder:
        feature_extractor = PretrainedMultiModalFeatureExtractor(
            use_image_encoder=args.use_pretrained_image_encoder,
            use_text_encoder=args.use_pretrained_text_encoder,
            image_model_name=args.image_encoder_model,
            text_model_name=args.text_encoder_model,
            image_out_dim=args.image_dim,
            text_out_dim=args.text_dim,
        )

    return teacher, student, criterion, feature_extractor


def create_dataloaders(args, config):
    """
    创建数据加载器

    Args:
        args: 命令行参数
        config: YAML 配置字典

    Returns:
        训练和验证数据加载器
    """
    use_real_data = args.dataset != 'synthetic' and bool(args.data_root)
    label_mode = args.label_mode

    if use_real_data:
        train_dataset = CrossModalDataset(
            data_root=args.data_root,
            dataset_name=args.dataset,
            split=args.train_split,
            image_size=args.image_size,
            max_text_length=args.max_text_length,
            augment=True,
            feature_dim=args.image_dim,
            use_precomputed_features=args.use_precomputed_features,
            label_mode=label_mode,
            weak_label_ratio=args.weak_label_ratio,
        )
        val_dataset = CrossModalDataset(
            data_root=args.data_root,
            dataset_name=args.dataset,
            split=args.val_split,
            image_size=args.image_size,
            max_text_length=args.max_text_length,
            augment=False,
            feature_dim=args.image_dim,
            use_precomputed_features=args.use_precomputed_features,
            label_mode=label_mode,
            weak_label_ratio=args.weak_label_ratio,
        )

        if len(train_dataset) == 0 or len(val_dataset) == 0:
            raise RuntimeError(
                f"Real dataset '{args.dataset}' not found or empty at '{args.data_root}'. "
                f"Check data path and annotations files. To use synthetic data, use --dataset synthetic."
            )
        
        # Apply config-based subsampling for real datasets
        cfg_num_train = _get_nested(config, 'datasets', args.dataset, 'num_train', default=None)
        cfg_num_val = _get_nested(config, 'datasets', args.dataset, 'num_val', default=None)
        
        if cfg_num_train is not None:
            n = min(len(train_dataset), int(cfg_num_train))
            indices = random.sample(range(len(train_dataset)), n)
            train_dataset = torch.utils.data.Subset(train_dataset, indices)
            print(f"Subsampled train dataset to {n} samples via config")
        
        if cfg_num_val is not None:
            n = min(len(val_dataset), int(cfg_num_val))
            indices = random.sample(range(len(val_dataset)), n)
            val_dataset = torch.utils.data.Subset(val_dataset, indices)
            print(f"Subsampled val dataset to {n} samples via config")

    else:
        # Use synthetic data only when explicitly requested
        cfg_num_train = _get_nested(config, 'datasets', 'synthetic', 'num_train', default=None)
        cfg_num_val = _get_nested(config, 'datasets', 'synthetic', 'num_val', default=None)
        
        num_train = int(cfg_num_train) if cfg_num_train is not None else args.num_samples
        num_val = int(cfg_num_val) if cfg_num_val is not None else max(1, args.num_samples // 10)
        
        print(f"Using synthetic dataset: {num_train} train, {num_val} val samples")
        
        train_dataset = SyntheticCrossModalDataset(
            num_samples=num_train,
            image_dim=args.image_dim,
            text_dim=args.text_dim,
            num_labels=args.num_labels,
            label_mode=label_mode,
            weak_label_ratio=args.weak_label_ratio,
        )

        val_dataset = SyntheticCrossModalDataset(
            num_samples=num_val,
            image_dim=args.image_dim,
            text_dim=args.text_dim,
            num_labels=args.num_labels,
            label_mode=label_mode,
            weak_label_ratio=args.weak_label_ratio,
        )

    train_loader = get_crossmodal_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = get_crossmodal_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    return train_loader, val_loader


def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    config = load_config(args.config)
    ablation_settings = resolve_ablation_settings(config)
    args = apply_ablation_effects(args, ablation_settings)

    if ablation_settings.get('run_full_model', False):
        print("Ablation mode: full model enabled; all ablation flags are ignored.")
    else:
        print(
            "Ablation mode: "
            f"wo_distill={ablation_settings.get('run_wo_distill', False)}, "
            f"wo_semantic={ablation_settings.get('run_wo_semantic', False)}, "
            f"wo_contrast={ablation_settings.get('run_wo_contrast', False)}, "
            f"wo_fastkan={ablation_settings.get('run_wo_fastkan', False)}"
        )

    # 设置随机种子
    set_seed(args.seed)

    # 创建保存目录
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    print("=" * 60)
    print("KD-RANEH Training")
    print("=" * 60)
    print(f"Device: {args.device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Hash dimension: {args.hash_dim}")
    print(f"AMP: {args.amp}")
    print(f"Grad accumulation steps: {max(1, args.grad_accum_steps)}")
    print("=" * 60)

    # 创建模型
    print("Creating models...")
    teacher, student, criterion, feature_extractor = create_models(args)

    # 打印模型信息
    teacher_params = count_parameters(teacher)
    student_params = count_parameters(student)
    print(f"Teacher parameters: {teacher_params:,}")
    print(f"Student parameters: {student_params:,}")
    print(f"Student model size: {get_model_size(student):.2f} MB")

    # 创建数据加载器
    print("\nCreating dataloaders...")
    train_loader, val_loader = create_dataloaders(args, config)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    # 创建训练器
    eval_backend = _get_nested(config, 'evaluation', 'backend', default='benchmark')
    eval_k_values = _get_nested(config, 'evaluation', 'k_values', default=[5, 10, 20])
    print(f"Eval backend: {eval_backend}")
    print(f"Eval K values: {eval_k_values}")

    trainer = KD_RANEHTrainer(
        teacher_model=teacher,
        student_model=student,
        criterion=criterion,
        feature_extractor=feature_extractor,
        device=args.device,
        log_dir=args.log_dir,
        save_dir=args.save_dir,
        use_amp=args.amp,
        grad_accum_steps=args.grad_accum_steps,
        eval_backend=eval_backend,
        eval_k_values=eval_k_values,
    )

    # 优化器配置
    optimizer_config = {
        'type': _get_nested(config, 'training', 'optimizer', 'type', default='adamw'),
        'lr': args.lr,
        'weight_decay': args.weight_decay
    }

    # 学习率调度器配置
    scheduler_config = {
        'type': 'cosine',
        'num_epochs': args.epochs
    }

    # 开始训练
    print("\nStarting training...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        optimizer_config=optimizer_config,
        scheduler_config=scheduler_config,
        save_frequency=args.save_frequency,
        eval_frequency=args.eval_frequency
    )

    print("\nTraining completed!")
    print(f"Best model saved to: {os.path.join(args.save_dir, 'best_model.pth')}")


if __name__ == '__main__':
    main()