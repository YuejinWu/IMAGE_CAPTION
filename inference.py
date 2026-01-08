"""
模型推理脚本 - 支持单张图片和批量推理
"""
import os
import sys
import argparse
import json
import pickle
from pathlib import Path
from typing import Union, List, Dict, Optional
import logging

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from data.dataset import FashionCaptionDataset, get_transform, Vocabulary
from models_impl.cnn_gru import CNNGRUModel
from models_impl.cnn_gru_attention import CNNGRUAttentionModel
from models_impl.attention_transformer import AttentionTransformerModel

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 设置中文字体（如果需要显示中文）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class ImageCaptionInference:
    """图像标题生成推理器"""
    
    def __init__(self, checkpoint_path: str, vocab_path: str, device: str = 'auto'):
        """
        初始化推理器
        
        Args:
            checkpoint_path: 模型checkpoint路径
            vocab_path: 词汇表路径
            device: 设备 ('cpu', 'cuda', 'auto')
        """
        self.device = self._setup_device(device)
        self.vocabulary = self._load_vocabulary(vocab_path)
        self.transform = get_transform(is_training=False)
        self.model = self._load_model(checkpoint_path)
        
        logger.info(f"推理器初始化完成，使用设备: {self.device}")
    
    def _setup_device(self, device: str) -> torch.device:
        """设置设备"""
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        return torch.device(device)
    
    def _load_vocabulary(self, vocab_path: str):
        """加载词汇表"""
        logger.info(f"加载词汇表: {vocab_path}")
        try:
            # 尝试使用 Vocabulary 类的 load 方法（处理 dict 格式）
            vocabulary = Vocabulary()
            vocabulary.load(vocab_path)
            logger.info(f"词汇表大小: {len(vocabulary)}")
            return vocabulary
        except Exception as e:
            logger.warning(f"使用 Vocabulary.load 失败 ({e})，尝试直接加载 pickle 对象...")
            # 回退到直接加载 pickle (兼容旧版本保存的对象格式)
            with open(vocab_path, 'rb') as f:
                vocabulary = pickle.load(f)
            logger.info(f"词汇表大小: {len(vocabulary)}")
            return vocabulary
    
    def _load_model(self, checkpoint_path: str):
        """加载模型"""
        logger.info(f"加载模型: {checkpoint_path}")
        
        # 加载checkpoint
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
             checkpoint = torch.load(checkpoint_path, map_location=self.device)
        args = checkpoint['args']
        
        # 兼容处理配置对象 (Config vs Namespace)
        if hasattr(args, 'model'): # 新版 Config 对象
            p_model_type = getattr(args.model, 'type', 'cnn_gru')
            p_embed_size = args.model.embed_size
            p_hidden_size = args.model.hidden_size
            p_num_layers = args.model.num_layers
            p_dropout = args.model.dropout
            p_num_heads = getattr(args.model, 'num_heads', 8)
            p_ff_dim = getattr(args.model, 'ff_dim', 2048)
            p_max_length = getattr(args.data, 'max_length', 50)
        else: # 旧版 Namespace 对象
            p_model_type = args.model_type
            p_embed_size = args.embed_size
            p_hidden_size = args.hidden_size
            p_num_layers = args.num_layers
            p_dropout = args.dropout
            p_num_heads = getattr(args, 'num_heads', 8)
            p_ff_dim = getattr(args, 'ff_dim', 2048)
            p_max_length = getattr(args, 'max_length', 50)

        # 创建模型
        if p_model_type == 'cnn_gru':
            model = CNNGRUModel(
                embed_size=p_embed_size,
                hidden_size=p_hidden_size,
                vocab_size=len(self.vocabulary),
                num_layers=p_num_layers,
                dropout=p_dropout
            )
        elif p_model_type == 'cnn_gru_attention':
            model = CNNGRUAttentionModel(
                embed_size=p_embed_size,
                hidden_size=p_hidden_size,
                vocab_size=len(self.vocabulary),
                num_layers=p_num_layers,
                dropout=p_dropout
            )
        elif p_model_type == 'attention_transformer':
            model = AttentionTransformerModel(
                vocab_size=len(self.vocabulary),
                embed_size=p_embed_size,
                num_heads=p_num_heads,
                num_layers=p_num_layers,
                ff_dim=p_ff_dim,
                dropout=p_dropout
            )
        else:
            raise ValueError(f"未知的模型类型: {p_model_type}")
        
        # 加载权重
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        self.model_type = p_model_type
        self.max_length = p_max_length
        
        logger.info(f"模型加载完成，类型: {p_model_type}")
        return model
    
    def preprocess_image(self, image_input: Union[str, Image.Image]) -> torch.Tensor:
        """
        预处理图像
        
        Args:
            image_input: 图像路径或PIL Image对象
            
        Returns:
            预处理后的图像张量
        """
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, Image.Image):
            image = image_input.convert('RGB')
        else:
            raise ValueError("图像输入必须是文件路径或PIL Image对象")
        
        # 应用变换
        image_tensor = self.transform(image).unsqueeze(0)  # 添加batch维度
        return image_tensor.to(self.device)
    
    def generate_caption(self, 
                        image_input: Union[str, Image.Image], 
                        beam_size: int = 5,
                        temperature: float = 1.0,
                        return_attention: bool = False) -> Dict:
        """
        生成单张图片的标题
        
        Args:
            image_input: 图像输入
            beam_size: beam搜索大小
            temperature: 温度参数
            return_attention: 是否返回注意力权重
            
        Returns:
            包含生成标题和相关信息的字典
        """
        with torch.no_grad():
            # 预处理图像
            image_tensor = self.preprocess_image(image_input)
            
            # 生成标题
            # 针对小词表模型，大幅增加重复惩罚力度，并开启 n-gram 阻断
            repetition_penalty = 5.0
            
            if beam_size > 1:
                generated_ids, scores = self.beam_search(image_tensor, beam_size, temperature, repetition_penalty)
                best_caption = self.vocabulary.decode(generated_ids[0])
                all_captions = [self.vocabulary.decode(ids) for ids in generated_ids]
            else:
                generated_ids = self.greedy_search(image_tensor, temperature, repetition_penalty)
                best_caption = self.vocabulary.decode(generated_ids)
                all_captions = [best_caption]
                scores = None
            
            result = {
                'caption': best_caption,
                'all_captions': all_captions,
                'scores': scores
            }
            
            # 获取注意力权重（如果模型支持）
            if return_attention and self.model_type in ['attention_transformer', 'cnn_gru_attention']:
                # 如果使用了beam search，generated_ids是列表的列表，我们取最好的一个
                seq_to_use = generated_ids[0] if beam_size > 1 else generated_ids
                attention_weights = self._get_attention_weights(image_tensor, seq_to_use)
                result['attention_weights'] = attention_weights
            
            return result
    
    def greedy_search(self, image_tensor: torch.Tensor, temperature: float = 1.0, repetition_penalty: float = 1.0) -> List[int]:
        """贪心搜索生成"""
        start_token = self.vocabulary.word2idx[self.vocabulary.start_token]
        end_token = self.vocabulary.word2idx[self.vocabulary.end_token]
        
        generated = [start_token]
        
        for _ in range(self.max_length):
            input_tensor = torch.tensor([generated]).to(self.device)
            
            if self.model_type == 'cnn_gru':
                output = self.model(image_tensor, input_tensor, [len(generated)])
                logits = output[0, -1, :]
            elif self.model_type == 'cnn_gru_attention':
                output, _ = self.model(image_tensor, input_tensor, [len(generated)])
                logits = output[0, -1, :]
            else:  # attention_transformer
                output, _ = self.model(image_tensor, input_tensor)
                logits = output[0, -1, :]
            
            # 应用重复惩罚
            if repetition_penalty != 1.0:
                for token_id in set(generated):
                    if logits[token_id] < 0:
                        logits[token_id] *= repetition_penalty
                    else:
                        logits[token_id] /= repetition_penalty
            
            # 强制禁止连续重复 (1-gram blocking)
            if len(generated) > 1:
                last_token = generated[-1]
                logits[last_token] = -float('inf')

            # 应用温度
            if temperature != 1.0:
                logits = logits / temperature
            
            # 选择概率最大的token
            next_token = torch.argmax(logits).item()
            generated.append(next_token)
            
            if next_token == end_token:
                break
        
        return generated
    
    def beam_search(self, 
                   image_tensor: torch.Tensor, 
                   beam_size: int = 5, 
                   temperature: float = 1.0,
                   repetition_penalty: float = 1.0) -> tuple:
        """束搜索生成"""
        start_token = self.vocabulary.word2idx[self.vocabulary.start_token]
        end_token = self.vocabulary.word2idx[self.vocabulary.end_token]
        
        # 初始化
        sequences = [[start_token]]
        scores = [0.0]
        
        for step in range(self.max_length):
            all_candidates = []
            
            for i, seq in enumerate(sequences):
                if seq[-1] == end_token:
                    all_candidates.append((scores[i], seq))
                    continue
                
                input_tensor = torch.tensor([seq]).to(self.device)
                
                if self.model_type == 'cnn_gru':
                    output = self.model(image_tensor, input_tensor, [len(seq)])
                    logits = output[0, -1, :]
                elif self.model_type == 'cnn_gru_attention':
                    output, _ = self.model(image_tensor, input_tensor, [len(seq)])
                    logits = output[0, -1, :]
                else:  # attention_transformer
                    output, _ = self.model(image_tensor, input_tensor)
                    logits = output[0, -1, :]
                
                # 应用重复惩罚
                if repetition_penalty != 1.0:
                    for token_id in set(seq):
                        if logits[token_id] < 0:
                            logits[token_id] *= repetition_penalty
                        else:
                            logits[token_id] /= repetition_penalty
                
                # 强制禁止连续重复 (1-gram blocking)
                if len(seq) > 0:
                    last_token = seq[-1]
                    logits[last_token] = -float('inf')

                # 应用温度
                if temperature != 1.0:
                    logits = logits / temperature
                
                # 获取top-k候选
                probs = F.softmax(logits, dim=-1)
                top_probs, top_indices = torch.topk(probs, beam_size)
                
                for j in range(beam_size):
                    candidate_seq = seq + [top_indices[j].item()]
                    candidate_score = scores[i] + torch.log(top_probs[j]).item()
                    all_candidates.append((candidate_score, candidate_seq))
            
            # 选择最好的beam_size个候选
            all_candidates.sort(key=lambda x: x[0], reverse=True)
            sequences = [seq for _, seq in all_candidates[:beam_size]]
            scores = [score for score, _ in all_candidates[:beam_size]]
            
            # 检查是否所有序列都结束
            if all(seq[-1] == end_token for seq in sequences):
                break
        
        return sequences, scores
    
    def _get_attention_weights(self, image_tensor: torch.Tensor, generated_ids: List[int]):
        """获取注意力权重（支持Transformer和Attention模型）"""
        if self.model_type not in ['attention_transformer', 'cnn_gru_attention']:
            return None
        
        input_tensor = torch.tensor([generated_ids]).to(self.device)
        
        if self.model_type == 'cnn_gru_attention':
            _, attention_weights = self.model(image_tensor, input_tensor, [len(generated_ids)])
            return attention_weights.cpu().numpy()
        else:  # attention_transformer
            _, attention_weights = self.model(image_tensor, input_tensor)
            if isinstance(attention_weights, list):
                # Transformer返回list，取最后一层
                return attention_weights[-1].cpu().numpy() if attention_weights else None
            return attention_weights.cpu().numpy() if attention_weights is not None else None
    
    def batch_inference(self, 
                       image_paths: List[str], 
                       batch_size: int = 8,
                       beam_size: int = 1,
                       temperature: float = 1.0) -> List[Dict]:
        """
        批量推理
        
        Args:
            image_paths: 图像路径列表
            batch_size: 批次大小
            beam_size: beam搜索大小
            temperature: 温度参数
            
        Returns:
            推理结果列表
        """
        results = []
        
        for i in tqdm(range(0, len(image_paths), batch_size), desc="批量推理"):
            batch_paths = image_paths[i:i+batch_size]
            batch_results = []
            
            for path in batch_paths:
                try:
                    result = self.generate_caption(
                        path, 
                        beam_size=beam_size, 
                        temperature=temperature
                    )
                    result['image_path'] = path
                    batch_results.append(result)
                except Exception as e:
                    logger.error(f"处理图片 {path} 时出错: {e}")
                    batch_results.append({
                        'image_path': path,
                        'caption': '',
                        'error': str(e)
                    })
            
            results.extend(batch_results)
        
        return results
    
    def save_results(self, results: List[Dict], output_path: str):
        """保存推理结果"""
        output_data = {
            'model_info': {
                'model_type': self.model_type,
                'vocab_size': len(self.vocabulary),
                'device': str(self.device)
            },
            'results': results,
            'summary': {
                'total_images': len(results),
                'successful': sum(1 for r in results if 'error' not in r),
                'failed': sum(1 for r in results if 'error' in r)
            }
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"结果已保存到: {output_path}")
    
    def visualize_result(self, 
                        image_input: Union[str, Image.Image], 
                        result: Dict, 
                        save_path: Optional[str] = None,
                        show_attention: bool = False):
        """
        可视化推理结果
        
        Args:
            image_input: 图像输入
            result: 推理结果
            save_path: 保存路径
            show_attention: 是否显示注意力
        """
        # 加载图像
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        else:
            image = image_input.convert('RGB')
        
        # 创建子图
        if show_attention and 'attention_weights' in result:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=(10, 8))
        
        # 显示原图和标题
        ax1.imshow(image)
        ax1.set_title(f"Generated Caption:\n{result['caption']}", 
                     fontsize=12, wrap=True, pad=20)
        ax1.axis('off')
        
        # 显示注意力权重（如果有）
        if show_attention and 'attention_weights' in result:
            # 这里可以添加注意力可视化代码
            ax2.text(0.5, 0.5, 'Attention visualization\n(需要进一步实现)', 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title("Attention Weights")
            ax2.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"可视化结果保存到: {save_path}")
        
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='图像标题生成推理')
    
    # 必需参数
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型checkpoint路径')
    parser.add_argument('--vocab', type=str, required=True,
                       help='词汇表路径')
    
    # 输入参数
    parser.add_argument('--image', type=str,
                       help='单张图片路径')
    parser.add_argument('--image_dir', type=str,
                       help='图片目录路径（批量推理）')
    parser.add_argument('--image_list', type=str,
                       help='图片路径列表文件')
    
    # 推理参数
    parser.add_argument('--device', type=str, default='auto',
                       choices=['cpu', 'cuda', 'auto'],
                       help='推理设备')
    parser.add_argument('--beam_size', type=int, default=5,
                       help='Beam搜索大小')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='温度参数')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='批量推理批次大小')
    
    # 输出参数
    parser.add_argument('--output', type=str,
                       help='输出文件路径')
    parser.add_argument('--visualize', action='store_true',
                       help='可视化结果')
    parser.add_argument('--save_vis', type=str,
                       help='可视化结果保存路径')
    parser.add_argument('--show_attention', action='store_true',
                       help='显示注意力权重')
    
    args = parser.parse_args()
    
    # 初始化推理器
    inferencer = ImageCaptionInference(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab,
        device=args.device
    )
    
    # 单张图片推理
    if args.image:
        logger.info(f"推理单张图片: {args.image}")
        result = inferencer.generate_caption(
            args.image,
            beam_size=args.beam_size,
            temperature=args.temperature,
            return_attention=args.show_attention
        )
        
        print(f"\n生成的标题: {result['caption']}")
        
        if args.beam_size > 1:
            print(f"\n所有候选标题:")
            for i, caption in enumerate(result['all_captions'], 1):
                print(f"  {i}. {caption}")
        
        # 可视化
        if args.visualize:
            inferencer.visualize_result(
                args.image, 
                result, 
                save_path=args.save_vis,
                show_attention=args.show_attention
            )
        
        # 保存结果
        if args.output:
            inferencer.save_results([{**result, 'image_path': args.image}], args.output)
    
    # 批量推理
    elif args.image_dir or args.image_list:
        if args.image_dir:
            # 从目录获取图片列表
            image_dir = Path(args.image_dir)
            image_paths = []
            for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                image_paths.extend(image_dir.glob(f"*{ext}"))
                image_paths.extend(image_dir.glob(f"*{ext.upper()}"))
            image_paths = [str(p) for p in image_paths]
        else:
            # 从文件读取图片列表
            with open(args.image_list, 'r') as f:
                image_paths = [line.strip() for line in f.readlines()]
        
        logger.info(f"批量推理 {len(image_paths)} 张图片")
        
        results = inferencer.batch_inference(
            image_paths,
            batch_size=args.batch_size,
            beam_size=args.beam_size,
            temperature=args.temperature
        )
        
        # 输出统计信息
        successful = sum(1 for r in results if 'error' not in r)
        print(f"\n批量推理完成:")
        print(f"  总图片数: {len(results)}")
        print(f"  成功: {successful}")
        print(f"  失败: {len(results) - successful}")
        
        # 保存结果
        if args.output:
            inferencer.save_results(results, args.output)
        else:
            # 默认保存路径
            default_output = f"inference_results_{len(results)}_images.json"
            inferencer.save_results(results, default_output)
    
    else:
        parser.print_help()
        print("\n错误: 必须指定 --image, --image_dir 或 --image_list 中的一个")


if __name__ == '__main__':
    main()