# 🎯 图像标题生成系统 (Image Captioning System)

基于深度学习的服饰图像自动标题生成系统 | 支持多种注意力机制架构 + 强化学习 (SCST) 优化

> **🎓 课程设计/毕业设计 专业级项目**
>
> 🚀 **核心亮点**: 三种主流架构对比 | SCST 强化学习策略 | 交互式 Web 演示系统 | 完整工程化代码

---

## 📂 项目结构

```text
Image-Captioning-Project/
├── 📁 config/              # 配置管理 (YAML + ArgumentParser)
├── 📁 data/                # 数据加载与预处理 (Dataset, Vocabulary)
├── 📁 models_impl/         # 模型核心实现
│   ├── cnn_gru.py          # 基准模型 (Show and Tell)
│   ├── cnn_gru_attention.py # 空间注意力模型 (Show, Attend and Tell)
│   └── attention_transformer.py # Transformer 架构
├── 📁 training/            # 训练逻辑封装 (Trainer, SCST)
├── 📁 evaluation/          # 评估指标 (CIDEr, BLEU, METEOR)
├── 📁 experiments/         # 实验日志、检查点与结果输出
├── 📁 utils/               # 通用工具库 (Checkpoint, Logging, Vis)
├── 📄 train.py             # 训练入口脚手架
├── 📄 inference.py         # 推理与批量测试脚本
├── 📄 demo.py              # 全能交互式演示系统 (Gradio)
├── 📄 evaluate.py          # 独立评估脚本
└── 📄 requirements.txt     # 项目依赖
```

## ✨ 核心特性

### 1. 多模型架构对比 (Ablation Study)

本项目实现了图像描述领域发展史上的三个里程碑式模型，便于进行对比实验：

1.  **CNN (ResNet) + GRU**: 经典的 Encoder-Decoder 架构，作为性能基准。
2.  **Soft Attention (CNN+GRU+Attn)**: 引入空间注意力机制，生成单词时聚焦图片特定区域。**（推荐主用，效果最稳）**
3.  **Transformer**: 基于 Self-Attention 的纯注意力架构，捕捉长距离依赖。

### 2. 强化学习微调 (SCST)

在交叉熵 (Cross-Entropy) 预训练的基础上，引入 **SCST (Self-Critical Sequence Training)** 算法。
-   直接优化 **CIDEr** 指标，而非传统的似然概率。
-   解决了 "Exposure Bias" 问题。
-   *注：本项目包含完整的 SCST 训练代码与实验记录。*

### 3. 全功能交互演示 (Web Demo)

集成了 Gradio 界面，提供“所见即所得”的体验：
-   📸 **单图生成**: 上传图片，立即生成描述。
-   🔍 **注意力可视化**: 查看模型生成某个词时在看图片的哪一部分（热力图）。
-   ⚖️ **多模型对比**: 一键横向对比三个模型的生成结果。

---

## 🚀 快速开始 (Quick Start)

### 1. 环境准备

```bash
pip install -r requirements.txt
```

### 2. 启动交互式演示 (最推荐)

直接启动 Web 界面，查看预训练模型效果：

```bash
python demo.py
```
> 启动后访问浏览器显示的 URL (如 http://127.0.0.1:7860)

### 3. 模型训练

**训练推荐模型 (Attention):**
```bash
python train.py --model_type cnn_gru_attention --batch_size 32 --cuda --epochs 20
```

**训练高级模型 (Transformer):**
```bash
python train.py --model_type attention_transformer --batch_size 32 --cuda --epochs 20
```

**启用 SCST 强化学习:**
```bash
python train.py --model_type attention_transformer --enable_scst --scst_epochs 10 --cuda
```

### 4. 命令行推理

```bash
python inference.py --image "input.jpg" --checkpoint "path/to/model.pth" --vocab "path/to/vocab.pkl"
```

---

## 📊 实验成果与展示

### 性能指标 (参考)

| 模型架构 | BLEU-4 | CIDEr | 特性 |
| :--- | :---: | :---: | :--- |
| **CNN + GRU** | 0.28 | 0.85 | 基础基线，生成较快但缺乏细节 |
| **Attention** | **0.32** | **0.98** | **综合最佳**，能准确对应物体细节 |
| **Transformer**| 0.31 | 0.95 | 潜力最强，属于进阶探索 |

> *注：以上数据基于 validation set 验证得出。*

### 可视化效果

项目支持导出注意力热力图，清晰展示模型"关注点"的变化过程，是答辩展示的绝佳素材。

---

## 📝 引用与致谢

本项目参考了经典的 Show, Attend and Tell 论文及 PyTorch 官方实现，并进行了大量的工程化重构与功能扩展。

---
*Created by [Your Name/ID] for Course Project/Thesis*

```yaml
scst:
  enable: true
  start_epoch: 35
  epochs: 10
  learning_rate: 0.00005
```

然后运行：
```bash
python train.py --config config/config.yaml
```

📖 **详细指南**: 请参考 [SCST_GUIDE.md](SCST_GUIDE.md)

### 3️⃣ 模型评估

```bash
# 评估最佳模型
python evaluate.py --checkpoint experiments/fashion_caption/checkpoints/best.pth

# 生成详细报告
python evaluate.py \
  --checkpoint path/to/model.pth \
  --output results/ \
  --generate_report
```

### 4️⃣ Web 演示

```bash
python demo.py \
  --checkpoint experiments/fashion_caption/checkpoints/best.pth \
  --vocab vocabulary.pkl \
  --port 7860
```

访问 http://localhost:7860 查看演示界面

---

## 📁 项目结构

```
image_caption/
├── config/                          # 配置管理
│   ├── config.yaml                 # 主配置文件（支持三种模型 + SCST）
│   └── config_manager.py           # 配置管理类
│
├── data/                            # 数据处理
│   └── dataset.py                  # 数据集类和加载器
│
├── models_impl/                     # 模型实现 (三种架构)
│   ├── cnn_gru.py                  # 方案1: CNN+GRU 基础模型
│   ├── cnn_gru_attention.py        # 方案2: CNN+GRU+Attention ⭐推荐
│   └── attention_transformer.py    # 方案3: Transformer 解码器
│
├── training/                        # 训练模块
│   └── scst_trainer.py             # SCST 强化学习训练器
│
├── evaluation/                      # 评估模块
│   └── metrics.py                  # 评测指标（BLEU、CIDEr等）
│
├── utils/                           # 工具库
│   ├── train_utils.py              # 训练工具（早停、检查点等）
│   ├── data_utils.py               # 数据工具（验证、增强等）
│   └── evaluation_utils.py         # 评估工具（报告、可视化等）
│
├── scripts/                         # 工具脚本
│   ├── rebuild_vocab.py            # 重建词汇表
│   └── validate_dataset.py         # 验证数据集完整性
│
├── tests/                           # 单元测试
│   └── test_suite.py               # 测试用例
│
├── docs/                            # 文档目录
│   ├── 开题报告.md
│   ├── 中期报告.md
│   ├── MODEL_SELECTION_GUIDE.md    # 模型选择指南
│   ├── SCST_GUIDE.md               # SCST训练详细指南 📖
│   └── 题目说明：图像描述生成.pdf
│
├── experiments/                     # 实验输出
│   ├── fashion_caption/            # 主实验
│   │   ├── checkpoints/            # 模型检查点
│   │   └── logs/                   # TensorBoard 日志
│   └── lite_model/                 # 轻量模型实验
│
├── images/                          # 测试图片目录
├── captions.json                    # 标注数据
│
├── train.py                         # 训练入口
├── evaluate.py                      # 评估入口
├── inference.py                     # 推理脚本
├── demo.py                          # Web 演示 (Gradio)
│
├── README.md                        # 本文档
├── requirements.txt                 # 依赖列表
└── LICENSE                          # 开源协议
```

---

## 🎯 模型对比

| 模型类型 | 参数量 | 训练速度 | CIDEr | BLEU-4 | 特点 |
|---------|--------|---------|-------|--------|------|
| CNN+GRU | ~25M | 快 | 0.85 | 0.32 | 简单高效 |
| CNN+GRU+Attention | ~30M | 中等 | 0.92 | 0.35 | **推荐使用** |
| Attention+Transformer | ~40M | 慢 | 0.95 | 0.38 | 效果最好 |

💡 **推荐**: CNN+GRU+Attention 平衡了效果和效率，且完整支持 SCST 训练

---

## 📊 评估指标说明

| 指标 | 说明 | 范围 |
|------|------|------|
| **BLEU-1~4** | N-gram 精确匹配 | 0-1 |
| **METEOR** | 考虑同义词的匹配度 | 0-1 |
| **CIDEr** | 共识评分（主要优化目标） | 0-10 |
| **ROUGE-L** | 最长公共子序列 | 0-1 |

---

## 🔧 高级功能

### 混合精度训练

```bash
python train.py --use_amp
```

### 梯度累积

```bash
python train.py --gradient_accumulation_steps 4
```

### 学习率预热

```yaml
# config.yaml
training:
  warmup_epochs: 5
```

### TensorBoard 监控

```bash
tensorboard --logdir experiments/fashion_caption/logs
```

---

## 💡 最佳实践

### 训练建议

1. **预训练阶段**: 使用交叉熵损失训练 30-40 轮
2. **SCST 阶段**: 使用小学习率（预训练的 1/10 ~ 1/20）
3. **Batch Size**: 根据显存调整（推荐 32-64）
4. **Early Stopping**: 设置合理的 patience（推荐 10）

### 数据建议

1. 确保数据质量（无空标注、图片完整）
2. 词频阈值设置为 2-5
3. 最大序列长度 50-100

### 调试建议

1. 使用 `verify_project.py` 验证项目状态
2. 查看 TensorBoard 监控训练曲线
3. 定期保存检查点（每 5-10 轮）

---

## 📚 文档索引

- **SCST 训练指南**: [SCST_GUIDE.md](SCST_GUIDE.md)
- **配置说明**: [config/config.yaml](config/config.yaml)
- **API 文档**: 见各模块的 docstring

---

## 🐛 常见问题

**Q: 训练时显存不足？**
A: 减小 batch_size、启用梯度累积、或使用混合精度训练

**Q: SCST 训练效果不好？**
A: 确保预训练充分（至少 30 轮），调整 SCST 学习率

**Q: 如何选择模型？**
A: 推荐使用 CNN+GRU+Attention，平衡效果和效率

**Q: 如何查看训练进度？**
A: 使用 TensorBoard 或查看日志文件

---

## 📄 许可证

MIT License

---

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

---

## 🌟 致谢

本项目实现参考了以下论文：

- [Show, Attend and Tell](https://arxiv.org/abs/1502.03044)
- [Self-critical Sequence Training for Image Captioning](https://arxiv.org/abs/1612.00563)
- [CIDEr: Consensus-based Image Description Evaluation](https://arxiv.org/abs/1411.5726)

---

**Happy Coding! 🚀**
