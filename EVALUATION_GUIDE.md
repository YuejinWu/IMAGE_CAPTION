# 评估脚本使用指南

## 快速开始

### 方式 1：自动评估（推荐）⭐

直接运行脚本，自动查找并评估最新训练的最佳模型：

```bash
python evaluate.py
```

脚本会自动：
- 在 `experiments` 目录中查找最新的实验文件夹
- 优先加载 `best.pth`（最佳模型）
- 其次加载 `latest.pth`（最新检查点）
- 使用配置文件 `config/config.yaml` 中的设置

### 方式 2：指定模型评估

如果需要评估特定模型：

```bash
python evaluate.py --checkpoint experiments/fashion_caption/checkpoints/best.pth
```

### 方式 3：自定义输出目录

```bash
python evaluate.py --output my_evaluation_results
```

### 方式 4：使用自定义配置文件

```bash
python evaluate.py --config my_config.yaml --checkpoint path/to/checkpoint.pth
```

## 完整参数说明

```bash
python evaluate.py [选项]
```

| 参数 | 说明 | 默认值 | 必需 |
|------|------|--------|------|
| `--config` | 配置文件路径 | `config/config.yaml` | 否 |
| `--checkpoint` | 模型检查点路径 | 自动查找 | 否 |
| `--output` | 评估结果输出目录 | `evaluation_results` | 否 |

## 输出文件说明

评估完成后，会在输出目录中生成以下文件：

```
evaluation_results/
├── report_YYYYMMDD_HHMMSS.json      # JSON格式的完整报告
├── report_YYYYMMDD_HHMMSS.md        # Markdown格式的可读报告
└── evaluation_results.json          # 详细评估结果（包含样本预测）
```

### 1. Markdown 报告 (`report_*.md`)

包含：
- 模型信息（参数量、内存占用）
- 训练配置（批次大小、学习率等）
- 测试集评估指标（BLEU、METEOR、CIDEr、ROUGE-L等）

### 2. 详细结果 (`evaluation_results.json`)

包含：
- 所有评估指标
- 模型架构信息
- **推理速度测试**（不同批次大小下的推理时间）
- **样本预测结果**（前20个预测示例）

## 评估指标说明

| 指标 | 含义 | 取值范围 | 越高越好 |
|------|------|----------|----------|
| **BLEU-1/2/3/4** | 衡量预测与真实标题的n-gram重叠度 | 0-1 | ✓ |
| **METEOR** | 考虑同义词和词形的匹配度 | 0-1 | ✓ |
| **CIDEr** | 基于TF-IDF的共识评分 | 0-10 | ✓ |
| **ROUGE-L** | 最长公共子序列匹配 | 0-1 | ✓ |
| **test_loss** | 测试集损失 | ≥0 | ✗ |
| **test_perplexity** | 困惑度 | ≥1 | ✗ |

## 评估过程

脚本会依次执行以下步骤：

1. **加载数据集** - 读取测试集数据
2. **加载模型** - 从检查点加载模型权重
3. **评估测试集** - 在所有测试样本上生成预测并计算指标
4. **分析模型架构** - 统计参数量和内存占用
5. **推理速度测试** - 测试不同批次大小下的推理速度
6. **生成报告** - 保存评估结果和报告

## 常见问题

### Q: 如果没有训练过模型怎么办？

A: 脚本会提示 "❌ 未找到任何模型检查点！"，需要先运行 `train.py` 训练模型。

### Q: 如何查看样本预测结果？

A: 打开 `evaluation_results/evaluation_results.json`，查看 `sample_predictions` 字段。

### Q: 评估需要多长时间？

A: 取决于测试集大小和硬件配置，通常在几分钟内完成。

### Q: 如何评估多个模型？

A: 多次运行脚本，每次指定不同的检查点和输出目录：

```bash
python evaluate.py --checkpoint model1/best.pth --output results_model1
python evaluate.py --checkpoint model2/best.pth --output results_model2
```

### Q: 评估过程中出错怎么办？

A: 检查：
1. 配置文件中的 `model.type` 是否与检查点匹配
2. 数据集路径是否正确
3. 是否有足够的 GPU/CPU 内存

## 示例输出

```
2026-01-08 14:47:35 - INFO - 未指定检查点，正在自动查找...
2026-01-08 14:47:35 - INFO - 🚀 自动找到最新检查点: experiments\fashion_caption\checkpoints\best.pth
2026-01-08 14:47:38 - INFO - ✓ 模型加载完成
============================================================
测试集评估结果:
============================================================
BLEU-1: 0.4229
BLEU-2: 0.2351
BLEU-3: 0.1367
BLEU-4: 0.0879
METEOR: 0.4957
CIDEr: 0.6085
ROUGE-L-F: 0.3693
test_loss: 4.8783
test_perplexity: 131.4025
============================================================
✓ 评估完成！
============================================================
```

## 技巧建议

1. **定期评估**：每次训练后评估模型性能
2. **对比实验**：评估不同配置的模型，保存到不同目录
3. **关注关键指标**：BLEU-4、METEOR、CIDEr 是常用的图像描述评估指标
4. **检查样本**：查看 `evaluation_results.json` 中的样本预测，了解模型的实际表现
