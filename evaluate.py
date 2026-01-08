"""
改进的评估脚本
提供全面的模型评估和分析
"""
import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import pandas as pd

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config.config_manager import Config
from data.dataset import create_data_loaders
from models_impl.cnn_gru import CNNGRUModel
from models_impl.cnn_gru_attention import CNNGRUAttentionModel
from models_impl.attention_transformer import AttentionTransformerModel
from inference import ImageCaptionInference
from evaluation.metrics import Evaluator
from utils.evaluation_utils import EvaluationReport, ResultsVisualizer, ModelAnalyzer, PerformanceProfiler

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def find_latest_checkpoint(experiments_dir: str = 'experiments') -> Optional[Path]:
    """
    自动查找最新的模型检查点
    
    Args:
        experiments_dir: 实验目录路径
        
    Returns:
        最新检查点的路径，如果未找到则返回 None
    """
    exp_path = Path(experiments_dir)
    if not exp_path.exists():
        return None
        
    # 获取所有实验文件夹，按修改时间倒序排列
    exp_dirs = [d for d in exp_path.iterdir() if d.is_dir()]
    exp_dirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    
    for exp_dir in exp_dirs:
        checkpoints_dir = exp_dir / 'checkpoints'
        if not checkpoints_dir.exists():
            continue
            
        # 优先查找 best.pth
        best_ckpt = checkpoints_dir / 'best.pth'
        if best_ckpt.exists():
            return best_ckpt
            
        # 其次查找 latest.pth
        latest_ckpt = checkpoints_dir / 'latest.pth'
        if latest_ckpt.exists():
            return latest_ckpt
            
        # 如果都没有，查找最新的 .pth 文件
        pth_files = list(checkpoints_dir.glob('*.pth'))
        if pth_files:
            # 按修改时间排序
            pth_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            return pth_files[0]
            
    return None


class EvaluatorV2:
    """改进的评估器"""
    
    def __init__(self, config: Config, checkpoint_path: str, output_dir: str = 'evaluation_results'):
        """
        初始化评估器
        
        Args:
            config: 配置对象
            checkpoint_path: 模型检查点路径
            output_dir: 输出目录
        """
        self.config = config
        self.checkpoint_path = checkpoint_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        # 加载数据和模型
        self.load_data()
        self.load_model()
        
        # 初始化工具
        self.evaluator = Evaluator()
        self.analyzer = ModelAnalyzer()
        self.profiler = PerformanceProfiler()
    
    def load_data(self):
        """加载数据"""
        logger.info("加载数据集...")
        
        self.train_loader, self.val_loader, self.test_loader, self.vocabulary = \
            create_data_loaders(
                images_dir=self.config.data.images_dir,
                captions_file=self.config.data.captions_file,
                batch_size=self.config.training.batch_size,
                num_workers=self.config.hardware.num_workers,
                train_split=self.config.data.train_split,
                val_split=self.config.data.val_split,
                freq_threshold=self.config.data.freq_threshold,
                max_length=self.config.data.max_length
            )
        
        logger.info(f"测试集大小: {len(self.test_loader.dataset)}")
    
    def load_model(self):
        """加载模型"""
        logger.info(f"加载模型检查点: {self.checkpoint_path}")
        
        try:
           checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
           checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.vocab_size = checkpoint.get('vocab_size', len(self.vocabulary))
        
        logger.info(f"当前配置的模型类型: {self.config.model.type}")
        
        # 创建模型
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
        
        # 加载权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("✓ 模型加载完成")
    
    def evaluate_on_test_set(self) -> Dict[str, Any]:
        """
        在测试集上评估
        
        Returns:
            评估结果字典
        """
        logger.info("=" * 60)
        logger.info("在测试集上评估")
        logger.info("=" * 60)
        
        all_captions = []
        all_predictions = []
        losses = []
        
        pad_idx = self.vocabulary.word2idx[self.vocabulary.pad_token]
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        
        progress_bar = tqdm(self.test_loader, desc="评估", unit="batch")
        
        with torch.no_grad():
            for batch_data in progress_bar:
                images, captions, lengths, image_ids = batch_data
                images = images.to(self.device)
                captions = captions.to(self.device)
                
                # 生成预测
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
                loss = criterion(outputs, targets)
                losses.append(loss.item())
                
                # 生成文本
                predictions = torch.argmax(outputs.view(images.size(0), -1, self.vocab_size), dim=2)
                
                # 转换为文本
                for i in range(images.size(0)):
                    # 真实标题
                    caption = captions[i, 1:lengths[i]].cpu().numpy()
                    caption_text = self._decode_caption(caption)
                    all_captions.append(caption_text)
                    
                    # 预测标题
                    pred = predictions[i, :lengths[i]-1].cpu().numpy()
                    pred_text = self._decode_caption(pred)
                    all_predictions.append(pred_text)
        
        # 计算评估指标
        metrics = self.evaluator.evaluate(all_captions, all_predictions)
        
        # 添加损失指标
        metrics['test_loss'] = np.mean(losses)
        metrics['test_perplexity'] = np.exp(metrics['test_loss'])
        
        logger.info("=" * 60)
        logger.info("测试集评估结果:")
        logger.info("=" * 60)
        for key, value in metrics.items():
            logger.info(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
        
        return metrics, all_captions, all_predictions
    
    def evaluate_inference_speed(self) -> Dict[str, float]:
        """
        评估推理速度
        
        Returns:
            推理速度统计
        """
        logger.info("=" * 60)
        logger.info("评估推理速度")
        logger.info("=" * 60)
        
        batch_sizes = [1, 8, 16, 32]
        results = {}
        
        # 重新创建 profiler 以清空之前的数据
        profiler = PerformanceProfiler()
        
        with torch.no_grad():
            for batch_size in batch_sizes:
                if batch_size > len(self.test_loader.dataset):
                    continue
                
                batch = next(iter(self.test_loader))
                images = batch[0][:batch_size].to(self.device)
                
                # 预热
                for _ in range(3):
                    dummy_input = torch.zeros(batch_size, 10, dtype=torch.long, device=self.device)
                    if self.config.model.type == 'cnn_gru':
                        self.model(images, dummy_input, [10] * batch_size)
                    elif self.config.model.type == 'cnn_gru_attention':
                        self.model(images, dummy_input, [10] * batch_size)
                    else:  # attention_transformer
                        self.model(images, dummy_input)
                
                # 测量
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                batch_name = f'batch_size_{batch_size}'
                
                for _ in range(10):
                    if torch.cuda.is_available():
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                    else:
                        import time
                        start_time = time.time()
                    
                    dummy_input = torch.zeros(batch_size, 10, dtype=torch.long, device=self.device)
                    if self.config.model.type == 'cnn_gru':
                        self.model(images, dummy_input, [10] * batch_size)
                    elif self.config.model.type == 'cnn_gru_attention':
                        self.model(images, dummy_input, [10] * batch_size)
                    else:  # attention_transformer
                        self.model(images, dummy_input)
                    
                    if torch.cuda.is_available():
                        end.record()
                        torch.cuda.synchronize()
                        elapsed = start.elapsed_time(end) / 1000  # 转换为秒
                    else:
                        elapsed = time.time() - start_time
                    
                    profiler.record_time(batch_name, elapsed)
                
                # 获取统计信息
                summary = profiler.get_summary()
                stats = summary[batch_name]
                results[batch_name] = stats
                
                logger.info(f"Batch Size {batch_size}:")
                logger.info(f"  平均时间: {stats['mean']:.4f}s")
                logger.info(f"  最小时间: {stats['min']:.4f}s")
                logger.info(f"  最大时间: {stats['max']:.4f}s")
        
        return results
    
    def analyze_model(self) -> Dict[str, Any]:
        """
        分析模型架构和大小
        
        Returns:
            模型分析结果
        """
        logger.info("=" * 60)
        logger.info("分析模型架构")
        logger.info("=" * 60)
        
        analysis = self.analyzer.analyze_model_architecture(self.model)
        self.analyzer.print_analysis(analysis)
        
        return analysis
    
    def generate_comparison_report(self):
        """生成对比报告"""
        # 评估
        test_metrics, all_captions, all_predictions = self.evaluate_on_test_set()
        
        # 分析模型
        model_analysis = self.analyze_model()
        
        # 推理速度
        speed_results = self.evaluate_inference_speed()
        
        # 创建报告
        report = EvaluationReport(str(self.output_dir))
        
        # 添加评估指标
        report.add_metrics(test_metrics)
        
        # 添加模型信息
        report.add_model_info({
            'total_parameters': model_analysis['total_parameters'],
            'trainable_parameters': model_analysis['trainable_parameters'],
            'memory_mb': model_analysis['memory_mb'],
            'model_type': self.config.model.type
        })
        
        # 添加训练配置
        report.add_training_config({
            'batch_size': self.config.training.batch_size,
            'learning_rate': self.config.training.learning_rate,
            'optimizer': self.config.training.optimizer,
            'epochs': self.config.training.epochs,
            'model_type': self.config.model.type
        })
        
        # 保存报告
        report.save_report()
        logger.info(f"✓ 评估报告已保存到: {self.output_dir}")
        
        # 保存详细的评估结果（包括样本预测）
        results_dict = {
            'metrics': test_metrics,
            'model_info': {
                'total_parameters': model_analysis['total_parameters'],
                'trainable_parameters': model_analysis['trainable_parameters'],
                'memory_mb': model_analysis['memory_mb'],
                'model_type': self.config.model.type
            },
            'inference_speed': speed_results,
            'sample_predictions': [
                {
                    'predicted': pred,
                    'ground_truth': cap
                } for pred, cap in zip(all_predictions[:20], all_captions[:20])
            ]
        }
        
        results_path = self.output_dir / 'evaluation_results.json'
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, ensure_ascii=False, indent=2)
        
        logger.info(f"✓ 详细结果已保存到: {results_path}")
        logger.info("=" * 60)
        logger.info("✓ 评估完成！")
        logger.info("=" * 60)
    
    def _decode_caption(self, indices: np.ndarray) -> str:
        """
        将索引转换为文本
        
        Args:
            indices: 词索引数组
            
        Returns:
            文本字符串
        """
        tokens = []
        for idx in indices:
            idx = int(idx)
            if idx == self.vocabulary.word2idx[self.vocabulary.end_token]:
                break
            if idx in self.vocabulary.idx2word:
                word = self.vocabulary.idx2word[idx]
                if word not in [self.vocabulary.pad_token, self.vocabulary.start_token]:
                    tokens.append(word)
        return ' '.join(tokens)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='改进的模型评估脚本')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                      help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, nargs='?', default=None,
                      help='模型检查点路径（如果不指定，将自动查找最新最好的检查点）')
    parser.add_argument('--output', type=str, default='evaluation_results',
                      help='输出目录')
    
    args = parser.parse_args()
    
    # 获取检查点路径
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        logger.info("未指定检查点，正在自动查找...")
        checkpoint_path = find_latest_checkpoint()
        if checkpoint_path is None:
            logger.error("❌ 未找到任何模型检查点！请使用 --checkpoint 指定路径。")
            return
        logger.info(f"🚀 自动找到最新检查点: {checkpoint_path}")
    else:
        # 用户指定了路径
        if not os.path.exists(checkpoint_path):
            logger.error(f"❌ 指定的检查点不存在: {checkpoint_path}")
            return
            
    # 加载配置
    config = Config(args.config)
    
    # 创建评估器
    try:
        evaluator = EvaluatorV2(config, str(checkpoint_path), args.output)
        # 生成报告
        evaluator.generate_comparison_report()
    except Exception as e:
        logger.exception("评估过程中发生错误")
        print(f"\n❌ 错误: {e}")


if __name__ == '__main__':
    main()
