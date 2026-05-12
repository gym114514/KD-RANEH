"""
Dataset and Data Loading Module
跨模态数据集加载和预处理模块
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Callable
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
import json
import random


class CrossModalTransform:
    """
    跨模态数据转换
    用于图像预处理
    """

    def __init__(
        self,
        image_size: int = 224,
        augment: bool = True,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ):
        """
        初始化数据转换

        Args:
            image_size: 图像大小
            augment: 是否使用数据增强
            mean: ImageNet均值
            std: ImageNet标准差
        """
        self.image_size = image_size
        self.augment = augment
        self.mean = mean
        self.std = std

        # 基础转换
        base_transforms = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ]

        # 增强转换
        if augment:
            augment_transforms = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            ]
            base_transforms = augment_transforms + base_transforms

        self.transform = transforms.Compose(base_transforms)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """应用转换"""
        return self.transform(image)


class Tokenizer:
    """
    简单文本分词器
    基于BPE的简化版本
    """

    def __init__(
        self,
        vocab_size: int = 49408,
        max_length: int = 77,
        pad_token: int = 0,
        bos_token: int = 49406,
        eos_token: int = 49407
    ):
        """
        初始化分词器

        Args:
            vocab_size: 词表大小
            max_length: 最大序列长度
            pad_token: 填充token
            bos_token: 句子开始token
            eos_token: 句子结束token
        """
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token

        # 简单的字符级词汇表
        self.char_vocab = {
            '<pad>': 0,
            '<bos>': 1,
            '<eos>': 2,
        }

        # 初始化基本字符
        for i in range(26):
            self.char_vocab[chr(ord('a') + i)] = len(self.char_vocab)
        for i in range(26):
            self.char_vocab[chr(ord('A') + i)] = len(self.char_vocab)
        for i in range(10):
            self.char_vocab[str(i)] = len(self.char_vocab)

        # 特殊字符
        special_chars = ' .,!?-:;"\'()[]{}'
        for char in special_chars:
            if char not in self.char_vocab:
                self.char_vocab[char] = len(self.char_vocab)

        self.reverse_vocab = {v: k for k, v in self.char_vocab.items()}

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True
    ) -> List[int]:
        """
        编码文本

        Args:
            text: 输入文本
            add_special_tokens: 是否添加特殊token

        Returns:
            token列表
        """
        tokens = []

        if add_special_tokens:
            tokens.append(self.bos_token)

        # 简单字符级编码
        for char in text.lower():
            if char in self.char_vocab:
                tokens.append(self.char_vocab[char])
            elif char == ' ':
                tokens.append(self.char_vocab.get(' ', self.pad_token))
            else:
                # 未知字符
                pass

        if add_special_tokens:
            tokens.append(self.eos_token)

        # 截断或填充
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        elif len(tokens) < self.max_length:
            tokens = tokens + [self.pad_token] * (self.max_length - len(tokens))

        return tokens

    def decode(self, tokens: List[int]) -> str:
        """
        解码token

        Args:
            tokens: token列表

        Returns:
            文本
        """
        chars = []
        for token in tokens:
            if token in [self.pad_token, self.bos_token, self.eos_token]:
                continue
            if token in self.reverse_vocab:
                chars.append(self.reverse_vocab[token])
        return ''.join(chars)


class CrossModalDataset(Dataset):
    """
    跨模态数据集
    支持图像-文本配对数据
    """

    def __init__(
        self,
        data_root: str,
        dataset_name: str = "nuswide",
        split: str = "train",
        image_size: int = 224,
        max_text_length: int = 77,
        augment: bool = True,
        feature_dim: int = 2048,
        use_precomputed_features: bool = False,
        label_mode: str = "full",
        weak_label_ratio: float = 0.3
    ):
        """
        初始化数据集

        Args:
            data_root: 数据根目录
            dataset_name: 数据集名称
            split: 数据划分 (train/val/test)
            image_size: 图像大小
            max_text_length: 最大文本长度
            augment: 是否使用数据增强
            feature_dim: 特征维度
            use_precomputed_features: 是否使用预计算特征
        """
        self.data_root = data_root
        self.dataset_name = dataset_name
        self.split = split
        self.image_size = image_size
        self.max_text_length = max_text_length
        self.feature_dim = feature_dim
        self.use_precomputed_features = use_precomputed_features
        self.label_mode = label_mode
        self.weak_label_ratio = float(max(0.0, min(1.0, weak_label_ratio)))

        # 图像转换
        self.image_transform = CrossModalTransform(
            image_size=image_size,
            augment=augment if split == "train" else False
        )

        # 文本分词器
        self.tokenizer = Tokenizer(max_length=max_text_length)

        # 加载数据
        self.data = self._load_data()

        # 标签映射
        self.label_to_idx = self._build_label_mapping()

    def _load_data(self) -> List[Dict]:
        """加载数据"""
        # 检查是否存在预处理的标注文件
        annotation_file = os.path.join(
            self.data_root,
            self.dataset_name,
            f"{self.split}_annotations.json"
        )

        if os.path.exists(annotation_file):
            with open(annotation_file, 'r') as f:
                data = json.load(f)
            return data

        # 否则返回空列表（实际使用时需要根据具体数据集实现）
        return []

    def _build_label_mapping(self) -> Dict[str, int]:
        """构建标签映射"""
        if not self.data:
            return {}

        # 收集所有标签
        all_labels = set()
        for item in self.data:
            all_labels.update(item.get('labels', []))

        # 构建映射
        return {label: idx for idx, label in enumerate(sorted(all_labels))}

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取样本

        Args:
            idx: 索引

        Returns:
            包含各类数据的字典
        """
        item = self.data[idx]

        # 图像处理
        if self.use_precomputed_features:
            image_features = torch.tensor(item.get('image_features', np.zeros(self.feature_dim)))
        else:
            image_path = os.path.join(
                self.data_root,
                self.dataset_name,
                'images',
                item.get('image_path', '')
            )
            if os.path.exists(image_path):
                image = Image.open(image_path).convert('RGB')
                image_tensor = self.image_transform(image)
            else:
                image_tensor = torch.zeros(3, self.image_size, self.image_size)
            image_features = image_tensor

        # 文本处理
        text = item.get('text', '')
        text_tokens = torch.tensor(self.tokenizer.encode(text))

        # 标签处理
        labels = item.get('labels', [])

        if self.label_mode == 'unlabeled':
            label_vector = torch.zeros(0, dtype=torch.float32)
            label_mask = False
        else:
            if self.label_mode == 'weak' and labels:
                kept_labels = [label for label in labels if random.random() < self.weak_label_ratio]
                if not kept_labels and self.weak_label_ratio > 0:
                    kept_labels = [random.choice(labels)]
                labels = kept_labels

            label_vector = torch.zeros(len(self.label_to_idx))
            for label in labels:
                if label in self.label_to_idx:
                    label_vector[self.label_to_idx[label]] = 1.0
            label_mask = bool(labels)

        return {
            'image_features': image_features,
            'text_tokens': text_tokens,
            'text': text,
            'labels': label_vector,
            'label_mask': label_mask,
            'image_id': item.get('image_id', idx)
        }


class NUSWIDEDataset(Dataset):
    """
    NUS-WIDE数据集
    专门处理NUS-WIDE格式的数据
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        image_size: int = 224,
        augment: bool = True,
        image_dir: str = "images",
        label_file: str = "labels.txt"
    ):
        """
        初始化NUS-WIDE数据集

        Args:
            data_root: 数据根目录
            split: 数据划分
            image_size: 图像大小
            augment: 是否使用数据增强
            image_dir: 图像目录
            label_file: 标签文件
        """
        self.data_root = data_root
        self.split = split
        self.image_dir = image_dir

        self.image_transform = CrossModalTransform(
            image_size=image_size,
            augment=augment if split == "train" else False
        )

        self.tokenizer = Tokenizer()

        # 加载数据
        self.data = self._load_data()

    def _load_data(self) -> List[Dict]:
        """加载NUS-WIDE数据"""
        data = []

        # 查找图像目录
        image_root = os.path.join(self.data_root, self.image_dir)
        if not os.path.exists(image_root):
            return data

        # 获取所有图像文件
        for filename in os.listdir(image_root):
            if filename.endswith(('.jpg', '.png', '.jpeg')):
                data.append({
                    'image_path': os.path.join(image_root, filename),
                    'image_name': filename
                })

        return data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]

        # 图像
        if os.path.exists(item['image_path']):
            image = Image.open(item['image_path']).convert('RGB')
            image_tensor = self.image_transform(image)
        else:
            image_tensor = torch.zeros(3, 224, 224)

        # 文本（使用文件名作为简单文本描述）
        text = os.path.splitext(item['image_name'])[0].replace('_', ' ')
        text_tokens = torch.tensor(self.tokenizer.encode(text))

        return {
            'image_features': image_tensor,
            'text_tokens': text_tokens,
            'text': text,
            'labels': torch.zeros(0, dtype=torch.float32),
            'label_mask': False
        }


class MIRFlickrDataset(Dataset):
    """
    MIRFlickr-25K数据集
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        image_size: int = 224,
        augment: bool = True
    ):
        super().__init__()
        self.data_root = data_root
        self.split = split

        self.image_transform = CrossModalTransform(
            image_size=image_size,
            augment=augment if split == "train" else False
        )

        self.tokenizer = Tokenizer()
        self.data = self._load_data()

    def _load_data(self) -> List[Dict]:
        """加载MIRFlickr数据"""
        return []

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = dict(self.data[idx])
        item.setdefault('labels', torch.zeros(0, dtype=torch.float32))
        item.setdefault('label_mask', False)
        return item


class DataCollator:
    """
    数据整理器
    用于批处理数据
    """

    def __init__(
        self,
        pad_token_id: int = 0,
        label_smoothing: float = 0.0
    ):
        """
        初始化数据整理器

        Args:
            pad_token_id: 填充token的ID
            label_smoothing: 标签平滑参数
        """
        self.pad_token_id = pad_token_id
        self.label_smoothing = label_smoothing

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        整理批次数据

        Args:
            batch: 样本列表

        Returns:
            整理后的批次数据
        """
        # 收集图像特征
        image_features = []
        for item in batch:
            if isinstance(item['image_features'], torch.Tensor):
                image_features.append(item['image_features'])
            else:
                image_features.append(torch.tensor(item['image_features']))

        # 填充图像特征
        image_features = torch.stack(image_features)

        # 收集文本tokens
        text_tokens = [item['text_tokens'] for item in batch]
        max_len = max(len(t) for t in text_tokens)

        # 填充文本tokens
        padded_text_tokens = []
        attention_masks = []
        for tokens in text_tokens:
            padding_len = max_len - len(tokens)
            padded = torch.cat([
                tokens,
                torch.full((padding_len,), self.pad_token_id, dtype=tokens.dtype)
            ])
            padded_text_tokens.append(padded)

            mask = torch.cat([
                torch.ones(len(tokens), dtype=torch.long),
                torch.zeros(padding_len, dtype=torch.long)
            ])
            attention_masks.append(mask)

        text_tokens = torch.stack(padded_text_tokens)
        attention_masks = torch.stack(attention_masks)

        # 收集标签；若整个 batch 都没有标签，则保留空张量并显式标记
        label_tensors = [item.get('labels') for item in batch]
        valid_labels = [label for label in label_tensors if isinstance(label, torch.Tensor) and label.numel() > 0]
        if valid_labels:
            label_dim = valid_labels[0].shape[-1]
            labels = []
            label_mask = []
            for label in label_tensors:
                if isinstance(label, torch.Tensor) and label.numel() > 0:
                    labels.append(label.float().view(label_dim))
                    label_mask.append(True)
                else:
                    labels.append(torch.zeros(label_dim, dtype=torch.float32))
                    label_mask.append(False)
            labels = torch.stack(labels)
            label_mask = torch.tensor(label_mask, dtype=torch.bool)
        else:
            labels = torch.zeros(len(batch), 0, dtype=torch.float32)
            label_mask = torch.zeros(len(batch), dtype=torch.bool)

        # 收集文本特征（如果有）
        if any('text_features' in item for item in batch):
            # 找到一个样本以确定文本特征的形状
            base_feat = None
            for it in batch:
                if 'text_features' in it:
                    base_feat = it['text_features']
                    break

            text_features = torch.stack([
                it['text_features'] if 'text_features' in it else torch.zeros_like(base_feat)
                for it in batch
            ])
        else:
            text_features = None

        return {
            'image_features': image_features,
            'text_tokens': text_tokens,
            'text_features': text_features,
            'attention_mask': attention_masks,
            'labels': labels,
            'label_mask': label_mask,
            'texts': [item.get('text', '') for item in batch]
        }


def get_crossmodal_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False
) -> DataLoader:
    """
    获取跨模态数据加载器

    Args:
        dataset: 数据集
        batch_size: 批次大小
        shuffle: 是否打乱
        num_workers: 工作进程数
        pin_memory: 是否固定内存
        drop_last: 是否丢弃最后不完整的批次

    Returns:
        DataLoader
    """
    collate_fn = DataCollator()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn
    )


class SyntheticCrossModalDataset(Dataset):
    """
    合成跨模态数据集
    用于快速测试和开发
    """

    def __init__(
        self,
        num_samples: int = 1000,
        image_dim: int = 2048,
        text_dim: int = 768,
        num_labels: int = 10,
        image_size: int = 224,
        label_mode: str = "full",
        weak_label_ratio: float = 0.3
    ):
        """
        初始化合成数据集

        Args:
            num_samples: 样本数量
            image_dim: 图像特征维度
            text_dim: 文本特征维度
            num_labels: 标签数量
            image_size: 图像大小
        """
        self.num_samples = num_samples
        self.image_dim = image_dim
        self.text_dim = text_dim
        self.num_labels = num_labels
        self.image_size = image_size
        self.label_mode = label_mode
        self.weak_label_ratio = float(max(0.0, min(1.0, weak_label_ratio)))

        # 合成数据
        self.data = self._generate_data(num_samples)

    def _generate_data(self, num_samples: int) -> List[Dict]:
        """生成合成数据"""
        data = []
        # 为了生成具有标签共现结构的更现实合成数据，我们使用一个简单的
        # 低秩主题模型来生成相关标签（而不是完全独立的随机标签）。
        num_topics = max(2, self.num_labels // 4)
        # 每个标签对应一个主题向量（固定随机原型）
        label_prototypes = torch.randn(self.num_labels, num_topics)

        for i in range(num_samples):
            # 生成图像张量 (3, H, W) — 对于合成测试使用张量而不是预计算向量，
            # 以避免将 1D 特征误传入期望 4D 图像张量的模块（如 CLIP）。
            image_features = torch.randn(3, self.image_size, self.image_size)

            # 随机生成文本token（在词表范围内）和对应的随机文本特征向量
            text_tokens = torch.randint(0, 49408, (50,))
            text_features = torch.randn(self.text_dim)

            # 通过主题混合生成相关标签概率
            topic_mix = torch.rand(num_topics)
            logits = label_prototypes.matmul(topic_mix) + 0.1 * torch.randn(self.num_labels)
            probs = torch.sigmoid(logits)

            # 控制每个样本的活跃标签数（至少 1 个，最多 5 个或 num_labels）
            num_active_labels = random.randint(1, min(5, self.num_labels))
            active_labels = torch.topk(probs, num_active_labels).indices.tolist()
            labels = torch.zeros(self.num_labels)
            labels[active_labels] = 1.0

            if self.label_mode == 'unlabeled':
                labels = torch.zeros(0, dtype=torch.float32)
                label_mask = False
            else:
                if self.label_mode == 'weak' and labels.numel() > 0:
                    keep_mask = torch.rand_like(labels) < self.weak_label_ratio
                    if not bool(keep_mask.any().item()) and self.weak_label_ratio > 0:
                        keep_mask[random.randrange(self.num_labels)] = True
                    labels = labels * keep_mask.float()
                label_mask = bool(labels.sum().item() > 0)

            # 随机文本
            text = f"synthetic text description {i}"

            data.append({
                'image_features': image_features,
                'text_tokens': text_tokens,
                'text_features': text_features,
                'text': text,
                'labels': labels,
                'label_mask': label_mask
            })

        return data

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = dict(self.data[idx])
        item.setdefault('label_mask', True)
        return item