
# KD-RANEH

## Knowledge Distillation enhanced Radial Adaptive Node Embedding Hashing

### 基于知识蒸馏增强的径向自适应跨模态哈希方法

---

## 项目概述

KD-RANEH是一种创新的跨模态哈希检索方法，通过融合RANEH的FastKAN编码架构与LCDH的知识蒸馏策略，实现了高效、准确的跨模态检索。

**核心创新**：
1. **语义蒸馏损失函数**：将RANEH的语义元相似度概念引入知识蒸馏过程
2. **FastKAN编码器**：使用B样条激活函数的可解释神经网络
3. **双向对比学习机制**：融合模态间和模态内的语义对齐

---

## 项目结构

```
KD-RANEH/
├── models/                 # 模型模块
│   ├── __init__.py
│   ├── fastkan.py         # FastKAN网络实现
│   ├── teacher.py         # 教师网络（CLIP）
│   ├── student.py         # 学生网络（FastKAN）
│   └── losses.py          # 损失函数
├── data/                  # 数据模块
│   └── dataset.py         # 数据集和加载器
├── utils/                 # 工具模块
│   └── trainer.py          # 训练器
├── configs/               # 配置文件
│   └── config.yaml        # 主配置文件
├── scripts/               # 脚本
│   └── train.py           # 训练脚本
├── __init__.py
└── README.md
```

---

## 安装依赖

```bash
# 1) 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) 安装依赖
python -m pip install -r requirements.txt

# 3) 若需要 CLIP 教师模型
python -m pip install git+https://github.com/openai/CLIP.git
```

> 说明：默认使用项目根目录下的 Python 虚拟环境（`.venv`），所有命令均以项目根目录为当前工作目录执行。

---

## 快速开始

### 1. 使用合成数据快速测试

```bash
python scripts/train.py --dataset synthetic --num_samples 64 --epochs 1 --batch_size 8 --num_workers 0 --device cuda
```

以上命令已在当前环境实测通过（可完成 1 个 epoch 并保存 checkpoint）。

### 2. 使用真实数据集

```bash
python scripts/train.py \
  --dataset mirflickr \
  --data_root ./data \
  --epochs 100 \
  --batch_size 32 \
  --hash_dim 32 \
  --use_clip \
  --device cuda
```

如果你要跑 NUS-WIDE，可将 `--dataset mirflickr` 改为 `--dataset nuswide`，并保持 `--data_root ./data`。

### 3. 真实数据目录约定

训练脚本会查找如下结构：

```text
./data/<dataset_name>/train_annotations.json
./data/<dataset_name>/val_annotations.json
./data/<dataset_name>/images/<image files>
```

每条 annotation 建议包含以下字段：

```json
{
  "image_path": "xxx.jpg",
  "text": "a sample caption",
  "labels": ["cat", "outdoor"],
  "image_id": 1
}
```

如果 annotation 文件不存在，脚本会自动回退到合成数据，保证流程可运行。

---

## 标签模式（Label Mode）训练

### 三种标签模式概览

本项目支持三种标签模式，用于不同的训练场景：

| 模式 | 说明 | 用途 | 代表性损失 |
|------|------|------|----------|
| **full** (default) | 所有样本都有完整的标签向量 | 标准有监督学习 | 语义损失 + 对比损失 |
| **weak** | 每个样本只保留部分标签（可配置比例） | 弱标签/半监督场景 | 只在有标签的行上计算语义/对比损失 |
| **unlabeled** | 样本没有任何标签 | 无标签/CLIP对齐模式 | 跳过所有标签依赖的损失，使用配对对比学习 |

### 快速示例

#### 1. 完整标签模式（默认）
```bash
python scripts/train.py --dataset mirflickr --label_mode full --epochs 100 --batch_size 32
```

#### 2. 弱标签模式（仅保留30%的标签）
```bash
python scripts/train.py --dataset mirflickr --label_mode weak --weak_label_ratio 0.3 --epochs 100 --batch_size 32
```

#### 3. 无标签模式（CLIP对齐）
```bash
python scripts/train.py --dataset mirflickr --label_mode unlabeled --use_clip --epochs 100 --batch_size 32
```

### 配置文件设置

在 `configs/config.yaml` 中配置默认标签模式：

```yaml
data:
  # 标签模式：full | weak | unlabeled
  label_mode: "full"
  
  # 弱标签模式下保留的标签比例 (0.0-1.0)
  weak_label_ratio: 0.3
```

### 最佳实践

- **full 模式**：推荐用于有充分标签的完整数据集，可获得最佳性能
- **weak 模式**：推荐 `weak_label_ratio` 范围 0.1-0.5；低于 0.1 会严重影响性能，高于 0.5 的改进有限
- **unlabeled 模式**：推荐配合 `--use_clip` 启用CLIP教师模型，获得更好的跨模态对齐

### 内部实现

- **数据集层**：每个样本返回 `label_mask` 布尔值，指示该样本是否有标签
- **训练器层**：提取标签和掩码；在损失计算时传递掩码
- **损失层**：只在有标签的行上计算语义/对比损失；无标签批次自动使用配对对比学习

---

## 主要参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 100 | 训练轮数 |
| `--batch_size` | 32 | 批次大小 |
| `--hash_dim` | 32 | 哈希码维度 |
| `--embed_dim` | 512 | 嵌入维度 |
| `--lr` | 0.001 | 学习率 |
| `--num_grids` | 20 | FastKAN网格数 |
| `--spline_order` | 3 | 样条阶数 |

---

## 模型架构

### 教师网络（CLIP）
- 使用预训练的CLIP模型提取跨模态特征
- 提供丰富的语义知识蒸馏信号

### 学生网络（FastKAN）
- FastKAN编码器处理图像和文本特征
- 语义保持模块保持身份语义信息
- 广播节点嵌入捕获深层模态关系

### 损失函数
- 语义蒸馏损失：KL散度 + 语义一致性
- 语义保持损失：身份语义重构
- 对比学习损失：模态间 + 模态内
- 哈希量化损失：平衡性 + 紧凑性

---

## 数据集

本项目支持以下数据集：
- **NUS-WIDE**：大规模多标签图像数据集
- **MIRFlickr-25K**：图像-文本配对数据集
- **MS COCO**：目标检测和图像描述数据集

---

## Evaluation Protocol (Benchmark-Aligned)

为保证与主流跨模态哈希论文可比，项目评测采用 benchmark 风格的统一口径。

### 中文说明（可直接用于论文实验设置）

1. **检索任务**：同时报告 image-to-text (i2t) 与 text-to-image (t2i) 两个方向。
2. **二值码规则**：评测前将哈希输出统一离散为严格二值码 $\{-1, +1\}$。
3. **距离定义**：使用汉明距离进行排序，采用标准公式
  $$
  d_H(\mathbf{b}_q, \mathbf{b}_r) = \frac{1}{2}\left(Q - \mathbf{b}_q^\top \mathbf{b}_r\right),\quad \mathbf{b}_q,\mathbf{b}_r\in\{-1,+1\}^Q
  $$
4. **相关性定义**：多标签场景下，若查询与候选共享至少一个标签，则记为相关。
5. **指标**：报告 MAP、Precision@K、Recall@K（默认 $K\in\{5,10,20\}$），并给出 i2t/t2i 两方向及其平均值。
6. **无标签场景**：无标签数据不计算标准 MAP/Precision/Recall（记为 NaN），仅报告 `pair_hit@K` 作为诊断指标，不与有标签 MAP 对比。

### English Template (for paper writing)

We follow a benchmark-aligned evaluation protocol for cross-modal hashing retrieval.

1. **Retrieval directions**: We report both image-to-text (i2t) and text-to-image (t2i) retrieval.
2. **Binary code construction**: Hash outputs are binarized to strict $\{-1,+1\}$ codes before evaluation.
3. **Ranking metric**: Candidates are ranked by Hamming distance,
  $$
  d_H(\mathbf{b}_q, \mathbf{b}_r)=\frac{1}{2}\left(Q-\mathbf{b}_q^\top\mathbf{b}_r\right).
  $$
4. **Relevance**: In the multi-label setting, a retrieved sample is considered relevant if it shares at least one label with the query.
5. **Reported metrics**: We report MAP, Precision@K, and Recall@K (with $K\in\{5,10,20\}$ by default) for both directions, together with their averaged scores.
6. **Unlabeled setting**: Standard MAP/Precision/Recall are undefined without relevance labels, so we report them as NaN and use `pair_hit@K` only as a diagnostic metric.

---

## 实验结果



---

## 消融实验



---

## 引用


---

## 参考论文

1. **RANEH**: Radial Adaptive Node Embedding Hashing for cross-modal retrieval (Knowledge-Based Systems, 2025)
2. **LCDH**: Lightweight Contrastive Distilled Hashing for Online Cross-modal Retrieval (AAAI 2025)

---

## 许可证

MIT License

---

## 联系方式

如有问题或建议，请通过GitHub Issues联系我们。