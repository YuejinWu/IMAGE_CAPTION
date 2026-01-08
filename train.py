"""
改进的模型训练主程序
支持配置管理、早停、混合精度、梯度累积等高级特性
"""
import os
import sys
import time
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config.config_manager import Config, parse_args_with_config
from data.dataset import create_data_loaders, collate_fn
from models_impl.cnn_gru import CNNGRUModel
from models_impl.cnn_gru_attention import CNNGRUAttentionModel
from models_impl.attention_transformer import AttentionTransformerModel
from training.scst_trainer import SCSTTrainer
from evaluation.metrics import CIDErScore
from evaluation.metrics import Evaluator
from utils import (
    EarlyStopping,
    CheckpointManager,
    MetricsTracker,
    GradientAccumulator,
    WarmupScheduler,
    AdvancedTransforms,
    DatasetValidator,
    EvaluationReport,
    ResultsVisualizer,
    ModelAnalyzer,
)

# 抑制警告
warnings.filterwarnings('ignore')

# 配置日志
def setup_logging(log_dir: str, log_file: str = 'training.log'):
    """
    设置日志系统
    
    Args:
        log_dir: 日志目录
        log_file: 日志文件名
    """
    os.makedirs(log_dir, exist_ok=True)
    
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # 文件处理器
    file_handler = logging.FileHandler(os.path.join(log_dir, log_file), encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(log_format))
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(log_format))
    
    # 配置根日志记录器
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

logger = logging.getLogger(__name__)


class TrainerV2:
    """改进的训练器类"""
    
    def __init__(self, config: Config):
        """
        初始化训练器
        
        Args:
            config: 配置对象
        """
        self.config = config
        self.device = self._setup_device()
        
        # 设置输出目录
        self.setup_directories()
        
        # 设置日志
        setup_logging(str(self.log_dir))
        
        logger.info("🚀 初始化训练器...")
        
        # 验证数据集
        self.validate_dataset()
        
        # 加载数据
        self.load_data()
        
        # 创建模型
        self.create_model()
        
        # 创建优化器和调度器
        self.create_optimizer()
        
        # 初始化工具类
        self.init_utilities()
        
        # 训练状态
        self.start_epoch = 0
        self.best_score = 0.0
        self.global_step = 0
        
        # 恢复训练
        if self.config.resume:
            self.load_checkpoint(self.config.resume)
        
        logger.info("✅ 训练器初始化完成\n")
    
    def _setup_device(self) -> torch.device:
        """
        设置设备
        
        Returns:
            PyTorch设备
        """
        if self.config.hardware.device == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(self.config.hardware.device)
        
        logger.info(f"使用设备: {device}")
        
        if device.type == 'cuda':
            logger.info(f"GPU名称: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        return device
    
    def setup_directories(self):
        """设置输出目录"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"{self.config.output.experiment_name}_{self.config.model.type}_{timestamp}"
        
        self.experiment_dir = Path(self.config.output.base_dir) / experiment_name
        self.checkpoint_dir = self.experiment_dir / self.config.output.checkpoints_dir
        self.log_dir = self.experiment_dir / self.config.output.logs_dir
        self.result_dir = self.experiment_dir / self.config.output.results_dir
        
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"实验目录: {self.experiment_dir}")
    
    def validate_dataset(self):
        """验证数据集"""
        logger.info("📊 验证数据集...")
        validator = DatasetValidator(
            self.config.data.images_dir,
            self.config.data.captions_file
        )
        
        is_valid, errors = validator.validate()
        # 允许少量空标注（官方数据集的特性），只要不是关键错误
        critical_errors = [e for e in errors if '缺失' in e or '损坏' in e or '格式' in e or '不存在' in e]
        
        if critical_errors:
            logger.error("❌ 数据集验证失败（关键错误）:")
            for error in critical_errors:
                logger.error(f"  - {error}")
            raise ValueError("数据集无效")
        
        if errors:
            logger.warning("⚠️ 存在少量问题（已自动过滤）")
        else:
            logger.info("✅ 数据集验证通过")
    
    def load_data(self):
        """加载数据"""
        logger.info("📦 加载数据集...")
        
        self.train_loader, self.val_loader, self.test_loader, self.vocabulary = \
            create_data_loaders(
                images_dir=self.config.data.images_dir,
                captions_file=self.config.data.captions_file,
                batch_size=self.config.training.batch_size,
                num_workers=self.config.hardware.num_workers,
                train_split=self.config.data.train_split,
                val_split=self.config.data.val_split,
                vocab_file=self.checkpoint_dir / 'vocabulary.pkl',
                freq_threshold=self.config.data.freq_threshold,
                max_length=self.config.data.max_length
            )
        
        # SCST 模式需要使用 train_dataset
        self.train_dataset = self.train_loader.dataset
        self.vocab_size = len(self.vocabulary)

        logger.info(f"✅ 词汇表: {self.vocab_size} | 训练: {len(self.train_dataset)} | 验证: {len(self.val_loader.dataset)} | 测试: {len(self.test_loader.dataset)}")
    
    def create_model(self):
        """创建模型"""
        logger.info(f"🔨 创建模型: {self.config.model.type}")
        
        if self.config.model.type == 'cnn_gru':
            self.model = CNNGRUModel(
                embed_size=self.config.model.embed_size,
                hidden_size=self.config.model.hidden_size,
                vocab_size=self.vocab_size,
                num_layers=self.config.model.num_layers,
                dropout=self.config.model.dropout
            )
        elif self.config.model.type == 'cnn_gru_attention':
            self.model = CNNGRUAttentionModel(
                embed_size=self.config.model.embed_size,
                hidden_size=self.config.model.hidden_size,
                vocab_size=self.vocab_size,
                num_layers=self.config.model.num_layers,
                dropout=self.config.model.dropout
            )
        elif self.config.model.type == 'attention_transformer':
            self.model = AttentionTransformerModel(
                vocab_size=self.vocab_size,
                embed_size=self.config.model.embed_size,
                num_heads=self.config.model.num_heads,
                num_layers=self.config.model.num_layers,
                ff_dim=self.config.model.ff_dim,
                dropout=self.config.model.dropout
            )
        else:
            raise ValueError(f"未知的模型类型: {self.config.model.type}")
        
        self.model.to(self.device)
        
        # 简化模型分析（只统计参数）
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"   参数: {total_params:,} (可训练: {trainable_params:,})")
        
        # 损失函数
        pad_idx = self.vocabulary.word2idx[self.vocabulary.pad_token]
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=pad_idx,
            label_smoothing=self.config.training.label_smoothing
        )
        
        # 评估器
        self.evaluator = Evaluator()
    
    def create_optimizer(self):
        """创建优化器和调度器"""
        # 优化器
        if self.config.training.optimizer == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                betas=(self.config.training.beta1, self.config.training.beta2),
                eps=self.config.training.eps,
                weight_decay=self.config.training.weight_decay
            )
        elif self.config.training.optimizer == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                momentum=0.9,
                weight_decay=self.config.training.weight_decay
            )
        else:
            raise ValueError(f"未知的优化器: {self.config.training.optimizer}")
        
        logger.info(f"⚙️ 优化器: {self.config.training.optimizer} | LR: {self.config.training.learning_rate}")
        
        # 学习率调度器
        if self.config.training.scheduler == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.training.step_size,
                gamma=self.config.training.gamma
            )
        elif self.config.training.scheduler == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.epochs
            )
        elif self.config.training.scheduler == 'reduce':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=self.config.training.factor,
                patience=self.config.training.patience,
                verbose=True
            )
        else:
            self.scheduler = None
        
        if self.scheduler:
            logger.info(f"📅 调度器: {self.config.training.scheduler}")
    
    def init_utilities(self):
        """初始化工具类"""
        # TensorBoard
        self.writer = SummaryWriter(str(self.log_dir))
        
        # 早停
        self.early_stopping = EarlyStopping(
            patience=self.config.training.early_stopping_patience,
            mode='max'
        )
        
        # 检查点管理器
        self.checkpoint_manager = CheckpointManager(str(self.checkpoint_dir))
        
        # 指标跟踪
        self.metrics_tracker = MetricsTracker(str(self.result_dir))
        
        # 梯度累积
        self.gradient_accumulator = GradientAccumulator(
            self.config.training.gradient_accumulation_steps
        )
        
        # 预热调度器
        if self.config.training.warmup_epochs > 0:
            self.warmup_scheduler = WarmupScheduler(
                self.optimizer,
                warmup_epochs=self.config.training.warmup_epochs,
                base_lr=self.config.training.learning_rate * 0.1,
                target_lr=self.config.training.learning_rate
            )
        else:
            self.warmup_scheduler = None
    
    def train_epoch(self, epoch: int) -> float:
        """
        训练一个epoch
        
        Args:
            epoch: 当前epoch
            
        Returns:
            平均损失
        """
        self.model.train()
        
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.config.training.epochs} [TRAIN]",
            unit="batch"
        )
        
        for batch_idx, batch_data in enumerate(progress_bar):
            images, captions, lengths, _ = batch_data
            images = images.to(self.device)
            captions = captions.to(self.device)
            
            # 前向传播
            targets = captions[:, 1:]
            inputs = captions[:, :-1]
            
            if self.config.model.type == 'cnn_gru':
                input_lengths = [min(l, inputs.size(1)) for l in lengths]
                outputs = self.model(images, inputs, input_lengths)
            elif self.config.model.type == 'cnn_gru_attention':
                input_lengths = [min(l, inputs.size(1)) for l in lengths]
                outputs, _ = self.model(images, inputs, input_lengths)
            else:  # attention_transformer
                outputs, _ = self.model(images, inputs)
            
            # 计算损失
            outputs = outputs.contiguous().view(-1, self.vocab_size)
            targets = targets.contiguous().view(-1)
            loss = self.criterion(outputs, targets)
            
            # 缩放损失（梯度累积）
            loss = loss / self.config.training.gradient_accumulation_steps
            
            # 反向传播
            loss.backward()
            
            # 梯度累积更新
            if self.gradient_accumulator.should_update():
                if self.config.training.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.clip_grad
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            total_loss += loss.item() * self.config.training.gradient_accumulation_steps
            
            # 更新进度条
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{total_loss/(batch_idx+1):.4f}',
                'LR': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            })
            
            # 记录
            self.writer.add_scalar('train/loss', loss.item(), self.global_step)
            self.global_step += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def val_epoch(self, epoch: int) -> Tuple[float, Dict]:
        """
        验证一个epoch
        
        Args:
            epoch: 当前epoch
            
        Returns:
            (平均损失, 评估指标字典)
        """
        self.model.eval()
        
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        progress_bar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch+1}/{self.config.training.epochs} [VAL]",
            unit="batch"
        )
        
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(progress_bar):
                images, captions, lengths, _ = batch_data
                images = images.to(self.device)
                captions = captions.to(self.device)
                
                # 前向传播
                targets = captions[:, 1:]
                inputs = captions[:, :-1]
                
                if self.config.model.type == 'cnn_gru':
                    input_lengths = [min(l, inputs.size(1)) for l in lengths]
                    outputs = self.model(images, inputs, input_lengths)
                elif self.config.model.type == 'cnn_gru_attention':
                    input_lengths = [min(l, inputs.size(1)) for l in lengths]
                    outputs, _ = self.model(images, inputs, input_lengths)
                else:  # attention_transformer
                    outputs, _ = self.model(images, inputs)
                
                # 计算损失
                outputs = outputs.contiguous().view(-1, self.vocab_size)
                targets = targets.contiguous().view(-1)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        
        # 计算困惑度
        perplexity = np.exp(avg_loss)
        
        metrics = {
            'val_loss': avg_loss,
            'val_perplexity': perplexity
        }
        
        # 记录
        self.writer.add_scalar('val/loss', avg_loss, epoch)
        self.writer.add_scalar('val/perplexity', perplexity, epoch)
        
        return avg_loss, metrics
    
    def _train_scst(self, start_epoch_offset=None):
        """执行SCST强化学习训练"""
        logger.info("\n🚀 进入SCST强化学习训练模式")
        logger.info(f"🏆 奖励指标: {self.config.scst.reward_metric} | Baseline: {self.config.scst.baseline}")
        
        # 确定起始epoch
        base_epoch = start_epoch_offset if start_epoch_offset is not None else self.start_epoch
        
        # 1. 准备参考数据
        if hasattr(self.train_dataset, 'dataset'): # Subset
            dataset_ref = self.train_dataset.dataset
        else:
            dataset_ref = self.train_dataset
            
        full_captions_dict = dataset_ref.captions_dict
            
        # 转换格式: ImageID -> [Captions]
        reference_dict = {
            k: [v] if isinstance(v, str) else v 
            for k, v in full_captions_dict.items()
        }
        
        # 2. 初始化CIDEr评分器
        # 注意：这里假设只用CIDEr，未来可以扩展
        cider_scorer = CIDErScore(n=4, sigma=6.0)
        
        # 3. 初始化SCST Trainer
        scst_trainer = SCSTTrainer(
            model=self.model,
            optimizer=self.optimizer,
            cider_scorer=cider_scorer,
            vocab=self.vocabulary,
            reference_dict=reference_dict,
            device=self.device,
            baseline_type=self.config.scst.baseline,
            reward_weight=1.0,
            temperature=1.0
        )
        
        # 准备数据加载器（支持轻量化训练）
        scst_train_loader = self.train_loader
        if self.config.scst.subset_size > 0:
            subset_size = min(self.config.scst.subset_size, len(self.train_dataset))
            # 随机采样
            indices = torch.randperm(len(self.train_dataset))[:subset_size].tolist()
            
            subset = Subset(self.train_dataset, indices)
            scst_train_loader = DataLoader(
                subset,
                batch_size=self.config.training.batch_size,
                shuffle=True,
                num_workers=self.config.hardware.num_workers,
                collate_fn=collate_fn,
                pin_memory=self.config.hardware.pin_memory
            )
            logger.info(f"⚡ 轻量化训练模式: 使用 {subset_size} 个样本 (Total: {len(self.train_dataset)})")
        
        # 4. 训练循环
        scst_epochs = self.config.scst.epochs
        logger.info(f"🔄 SCST将训练 {scst_epochs} 轮 (Start from epoch {base_epoch})")
        
        for epoch in range(scst_epochs):
             current_epoch = base_epoch + epoch
             
             # 训练一个SCST Epoch
             avg_stats = scst_trainer.train_epoch(
                 scst_train_loader, 
                 epoch=current_epoch
             )
             
             # 记录到TensorBoard
             for k, v in avg_stats.items():
                 if isinstance(v, (int, float)):
                     self.writer.add_scalar(f'scst/{k}', v, current_epoch)
             
             # 验证 (依然使用原来的val_epoch，虽然它算的是CE Loss)
             val_loss, val_metrics = self.val_epoch(current_epoch)
             
             avg_reward = avg_stats.get('sample_reward', 0.0)
             logger.info(f"Epoch {current_epoch+1}: 🏆 Reward: {avg_reward:.4f} | 🔵 Val Loss: {val_loss:.4f}")
             
             # 保存Checkpoint (使用Reward作为score)
             self._save_checkpoint(current_epoch, avg_reward)
             
        logger.info("✅ SCST训练完成")

    def train(self):
        """训练主循环"""
        logger.info("\n🎯 开始训练\n")
        
        # 记录当前已完成的epoch数
        epochs_done = self.start_epoch

        # 1. Cross-Entropy 预训练阶段
        # 即使启用了 SCST，如果还没有完成基础的 XE 训练，也必须先跑 XE
        if self.config.training.epochs > epochs_done:
            logger.info(f"🔄 阶段 1/2: Cross-Entropy 预训练 ({epochs_done} -> {self.config.training.epochs} epochs)")
            start_time = time.time()
            
            for epoch in range(epochs_done, self.config.training.epochs):
                epoch_start = time.time()
                
                # 预热
                if self.warmup_scheduler and not self.warmup_scheduler.is_warmup_done():
                    self.warmup_scheduler.step()
                
                # 训练
                train_loss = self.train_epoch(epoch)
                
                # 验证
                if (epoch + 1) % self.config.evaluation.eval_every == 0:
                    val_loss, val_metrics = self.val_epoch(epoch)
                    
                    # 更新学习率调度器
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_metrics['val_perplexity'])
                    elif self.scheduler:
                        self.scheduler.step()
                    
                    # 保存检查点
                    if (epoch + 1) % self.config.evaluation.save_every == 0:
                        self._save_checkpoint(epoch, val_metrics['val_perplexity'])
                    
                    # 检查早停
                    if self.early_stopping(val_metrics['val_perplexity']):
                        logger.info("⏹️ 触发早停，停止训练")
                        break
                    
                    # 更新指标跟踪
                    metrics_to_track = {
                        'train_loss': train_loss,
                        'val_loss': val_loss,
                        'learning_rate': self.optimizer.param_groups[0]['lr']
                    }
                    metrics_to_track.update(val_metrics)
                    self.metrics_tracker.update(epoch, metrics_to_track)
                    
                    epoch_time = time.time() - epoch_start
                    logger.info(f"Epoch {epoch+1}/{self.config.training.epochs}: 🔴 {train_loss:.4f} | 🔵 {val_loss:.4f} | ⏱️ {epoch_time:.1f}s")
                else:
                    if self.scheduler and not isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step()
                    
                    epoch_time = time.time() - epoch_start
                    logger.info(f"Epoch {epoch+1}/{self.config.training.epochs}: 🔴 {train_loss:.4f} | ⏱️ {epoch_time:.1f}s")
            
            # 保存指标和XE阶段的最终结果
            self.metrics_tracker.save()
            total_time = time.time() - start_time
            logger.info(f"✅ Cross-Entropy 阶段完成！耗时: {total_time/3600:.2f}小时")
            
            # 更新已完成epoch
            epochs_done = self.config.training.epochs
        else:
             logger.info("ℹ️ 跳过 Cross-Entropy 训练 (已完成)")

        # 2. SCST 强化学习阶段
        if hasattr(self.config, 'scst') and self.config.scst.enable:
            logger.info(f"\n🔄 阶段 2/2: SCST 强化学习微调 (从 Epoch {epochs_done} 开始)")
            self._train_scst(start_epoch_offset=epochs_done)
            
        # 生成最终报告
        self._generate_report()
    
    def _save_checkpoint(self, epoch: int, score: float):
        """保存检查点"""
        is_best = score > self.best_score
        if is_best:
            self.best_score = score
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_score': self.best_score,
            'args': self.config,
            'vocab_size': self.vocab_size,
            'global_step': self.global_step
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        self.checkpoint_manager.save_checkpoint(
            checkpoint,
            epoch=epoch,
            score=score,
            is_best=is_best
        )
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        logger.info(f"加载检查点: {checkpoint_path}")
        checkpoint = self.checkpoint_manager.load_checkpoint(checkpoint_path, self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_score = checkpoint.get('best_score', 0.0)
        self.global_step = checkpoint.get('global_step', 0)
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        logger.info(f"从epoch {self.start_epoch}继续训练")
    
    def _generate_report(self):
        """生成评估报告"""
        report = EvaluationReport(str(self.result_dir))
        
        # 添加配置信息
        report.add_training_config({
            'batch_size': self.config.training.batch_size,
            'learning_rate': self.config.training.learning_rate,
            'optimizer': self.config.training.optimizer,
            'epochs': self.config.training.epochs,
            'model_type': self.config.model.type
        })
        
        # 添加模型信息
        analyzer = ModelAnalyzer()
        model_analysis = analyzer.analyze_model_architecture(self.model)
        report.add_model_info({
            'total_parameters': model_analysis['total_parameters'],
            'trainable_parameters': model_analysis['trainable_parameters'],
            'memory_mb': model_analysis['memory_mb']
        })
        
        report.save_report()
        logger.info(f"报告已生成: {self.result_dir}")


def main():
    """主函数"""
    # 解析配置
    config = parse_args_with_config()
    
    # 显示训练配置
    print("\n" + "="*60)
    print("🎯 图像标题生成 - 训练配置")
    print("="*60)
    print(f"📌 模型类型: {config.model.type}")
    print(f"📊 数据集: {config.data.images_dir}")
    print(f"🔢 批次大小: {config.training.batch_size}")
    print(f"📈 训练轮次: {config.training.epochs}")
    print(f"⚡ 学习率: {config.training.learning_rate}")
    print(f"💾 输出目录: {config.output.base_dir}")
    print(f"🖥️  设备: {config.hardware.device}")
    print("="*60 + "\n")
    
    # 创建训练器
    trainer = TrainerV2(config)
    
    # 开始训练
    trainer.train()


if __name__ == '__main__':
    main()
