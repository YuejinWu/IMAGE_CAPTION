"""
综合演示系统 - 图像标题生成 (Image Captioning)
功能：多模型选择、单图分析、多图对比、注意力可视化、参数调节
"""
import os
import sys
import logging
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from PIL import Image
# from skimage.transform import resize (removed dependency)

# 添加项目路根目录到系统路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from inference import ImageCaptionInference

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 全局模型配置
MODELS_CONFIG = {
    "CNN + GRU (基准模型)": {
        "checkpoint": "experiments/fashion_caption/checkpoints/best.pth",
        "vocab": "experiments/fashion_caption/vocabulary.pkl",
        "description": "基础架构，ResNet特征 + GRU解码。无注意力机制，适合快速生成。",
        "type": "cnn_gru"
    },
    "CNN + GRU + Attention (推荐)": {
        "checkpoint": "experiments/fashion_caption_{model_type}_{timestamp}_cnn_gru_attention_20260102_003126/checkpoints/best.pth",
        "vocab": "experiments/fashion_caption/vocabulary.pkl", 
        "description": "引入Soft Attention机制，生成每个词时关注图片的特定区域。效果均衡。",
        "type": "cnn_gru_attention"
    },
    "Transformer (高级模型)": {
        "checkpoint": "experiments/fashion_caption_{model_type}_{timestamp}_attention_transformer_20260103_014131/checkpoints/best.pth",
        "vocab": "experiments/fashion_caption/vocabulary.pkl",
        "description": "纯Transformer架构，多头注意力捕捉全局上下文。生成语句更流畅。",
        "type": "attention_transformer"
    },
    "Transformer (SCST - 强化学习优化)": {
        "checkpoint": "experiments/fashion_caption_{model_type}_{timestamp}_attention_transformer_20260108_073853/checkpoints/best.pth",
        "vocab": "experiments/fashion_caption_{model_type}_{timestamp}_attention_transformer_20260108_073853/checkpoints/vocabulary.pkl",
        "description": "经过 SCST 强化学习优化 (Reward: 0.505)，描述更准确。",
        "type": "attention_transformer"
    }
}

# 自动扫描路经修正 (处理不同时间戳的文件夹名)
def find_real_paths():
    base_dir = Path("experiments")
    for name, config in MODELS_CONFIG.items():
        # 尝试查找真实的 checkpoint 路径
        ckpt_path = Path(config["checkpoint"])
        if not ckpt_path.exists():
            # 尝试通过模式匹配查找
            # pattern example: fashion_caption_*_cnn_gru_attention_*
            parts = config["type"]
            candidates = list(base_dir.glob(f"fashion_caption_*_{parts}_*"))
            if candidates:
                # 取最新的一个
                candidates.sort(key=os.path.getmtime, reverse=True)
                real_dir = candidates[0]
                real_ckpt = real_dir / "checkpoints" / "best.pth"
                if real_ckpt.exists():
                    config["checkpoint"] = str(real_ckpt)
                    logger.info(f"自动修正 {name} 路径: {real_ckpt}")

find_real_paths()

class AdvancedDemo:
    def __init__(self, device='auto'):
        self.device = device
        self.models: Dict[str, ImageCaptionInference] = {}
        # 懒加载：仅在需要时加载模型
        self.current_model_name = None
        
        self.example_images = self._get_example_images()

    def _get_example_images(self) -> List[str]:
        """获取示例图片"""
        example_dir = Path("examples")
        if not example_dir.exists():
            example_dir = Path("images")
        
        if example_dir.exists():
            example_files = []
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                example_files.extend(list(example_dir.glob(f"*{ext}"))) 
            return [str(f) for f in example_files[:10]]
        return []

    def get_model(self, model_name: str) -> Optional[ImageCaptionInference]:
        """获取或加载指定模型"""
        if model_name not in MODELS_CONFIG:
            return None
            
        if model_name in self.models:
            return self.models[model_name]
        
        # 加载新模型
        config = MODELS_CONFIG[model_name]
        logger.info(f"正在加载模型: {model_name}...")
        try:
            inferencer = ImageCaptionInference(
                checkpoint_path=config["checkpoint"],
                vocab_path=config["vocab"],
                device=self.device
            )
            self.models[model_name] = inferencer
            return inferencer
        except Exception as e:
            logger.error(f"加载模型 {model_name} 失败: {e}")
            return None

    def visualize_attention(self, image: Image.Image, caption: str, attention_weights: np.ndarray) -> str:
        """生成注意力可视化图像"""
        # attention_weights shape: 
        # cnn_gru_attn: (seq_len, num_pixels) e.g., (12, 196) or (12, 49)
        # transformer: (heads, seq_len, num_pixels) or (seq_len, num_pixels) if pre-processed
        
        if attention_weights is None:
            return None

        # Transformer: 取所有头的平均值
        if len(attention_weights.shape) == 3: # (num_heads, seq_len, num_pixels)
            # 只有Transformer会返回各层的List，我们之前取了最后一层
            # 这里的shape可能是 (num_heads, tgt_len, src_len)
            attention_weights = np.mean(attention_weights, axis=0)
        
        # 现在 shape 应该是 (seq_len, num_pixels)
        seq_len = attention_weights.shape[0] if len(attention_weights.shape) > 0 else 0
        if seq_len == 0: return None
        num_pixels = attention_weights.shape[1] if len(attention_weights.shape) > 1 else 0
        if num_pixels == 0: return None

        words = caption.split()
        
        # 修正：生成的words长度可能和weights的seq_len不一致（start/end token）
        # weights通常包含 <end> token的注意力，words通常不包含 <start>
        # 简单截断或填充以匹配
        valid_len = min(len(words), seq_len)
        if valid_len == 0: return None
        
        # 确定网格大小 (196 -> 14x14, 49 -> 7x7)
        side = int(np.sqrt(num_pixels))
        if side * side != num_pixels:
            return None # 无法重塑
            
        # 设置绘图
        w, h = image.size
        # 限制只显示前12个词，避免图太大
        display_limit = min(valid_len, 12)
        cols = 4
        rows = (display_limit + cols - 1) // cols
        
        fig_width = 15
        fig_height = rows * 3.5
        fig = plt.figure(figsize=(fig_width, fig_height))
        
        for i in range(display_limit):
            # 获取当前词的注意力图
            attn = attention_weights[i].reshape(side, side)
            
            # 使用torch缩放注意力图到原图尺寸
            attn_tensor = torch.from_numpy(attn).unsqueeze(0).unsqueeze(0).float()
            attn_resized = torch.nn.functional.interpolate(attn_tensor, size=(h, w), mode='bicubic', align_corners=False)
            attn_resized = attn_resized.squeeze().numpy()
            
            ax = fig.add_subplot(rows, cols, i+1)
            ax.axis('off')
            ax.imshow(image)
            ax.imshow(attn_resized, alpha=0.55, cmap='jet') # 叠加热力图
            ax.set_title(words[i], fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存到临时文件
        os.makedirs('temp', exist_ok=True)
        save_path = f'temp/attn_{hash(caption)}.png'
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        return save_path

    def analyze_single(self, model_name, image, beam_size, temperature):
        """单模型详细分析"""
        if image is None: return None, None, None
        
        inferencer = self.get_model(model_name)
        if not inferencer:
            return "模型加载失败", None, None
            
        try:
            result = inferencer.generate_caption(
                image, 
                beam_size=int(beam_size),
                temperature=temperature,
                return_attention=True
            )
            
            caption = result['caption']
            all_candidates = "\n".join([f"{i+1}. {c}" for i, c in enumerate(result.get('all_captions', []))])
            
            # 可视化注意力
            attn_plot = None
            if 'attention_weights' in result and result['attention_weights'] is not None:
                attn_plot = self.visualize_attention(image, caption, result['attention_weights'])
                if attn_plot is None:
                    # 如果生成失败，可能是基准模型不支持
                    pass
            else:
                pass
                
            return caption, all_candidates, attn_plot
            
        except Exception as e:
            logger.error(f"分析出错: {e}")
            return f"出错: {str(e)}", None, None

    def compare_models(self, image):
        """多模型各生成结果"""
        if image is None: return [None] * 3
        
        results = []
        model_names = list(MODELS_CONFIG.keys())
        
        for name in model_names:
            inferencer = self.get_model(name)
            if inferencer:
                try:
                    res = inferencer.generate_caption(image, beam_size=3)
                    results.append(res['caption'])
                except Exception as e:
                    results.append(f"Err: {e}")
            else:
                results.append("未加载")
        
        return results

def create_demo():
    demo_sys = AdvancedDemo()
    
    with gr.Blocks(title="服饰图像标题生成系统 (Advanced)", theme=gr.themes.Soft()) as interface:
        gr.Markdown("# 👗 智能服饰标题生成系统")
        gr.Markdown("支持注意力可视化、多模型对比与参数深度调试")
        
        with gr.Tabs():
            # ================= TAB 1: 深度分析 =================
            with gr.TabItem("🔍 深度分析 (单模型)"):
                with gr.Row():
                    with gr.Column(scale=4):
                        # 输入区
                        input_img_an = gr.Image(type="pil", label="原始图片", height=450)
                        
                        # 示例
                        if demo_sys.example_images:
                            gr.Examples(
                                examples=demo_sys.example_images,
                                inputs=input_img_an,
                                label="快速示例"
                            )
                        
                        # 控制区
                        with gr.Group():
                            gr.Markdown("### ⚙️ 参数配置")
                            model_dropdown = gr.Dropdown(
                                choices=list(MODELS_CONFIG.keys()),
                                value="CNN + GRU + Attention (推荐)",
                                label="选择模型"
                            )
                            beam_slider = gr.Slider(1, 10, value=3, step=1, label="Beam Size (多样性)", 
                                                  info="越大搜索越广，但速度变慢")
                            temp_slider = gr.Slider(0.1, 2.0, value=1.0, step=0.1, label="Temperature (随机性)", 
                                                  info=">1.0 更具创意, <1.0 更保守")
                            
                        btn_analyze = gr.Button("🚀 开始分析", variant="primary", size="lg")
                        
                    with gr.Column(scale=5):
                        # 输出区
                        gr.Markdown("### 📝 生成结果")
                        output_caption = gr.Textbox(label="最佳描述", show_copy_button=True, lines=3, max_lines=6)
                        output_candidates = gr.TextArea(label="其他候选 (Top-N)", lines=5)
                        
                        gr.Markdown("### 👀 注意力热力图 (Attention Map)")
                        output_plot = gr.Image(label="注意力可视化", type="filepath")
                        gr.Markdown("*注意: 仅 Attention 和 Transformer 模型支持热力图*")

                btn_analyze.click(
                    fn=demo_sys.analyze_single,
                    inputs=[model_dropdown, input_img_an, beam_slider, temp_slider],
                    outputs=[output_caption, output_candidates, output_plot]
                )

            # ================= TAB 2: 模型竞技场 =================
            with gr.TabItem("⚔️ 模型竞技场 (对比)"):
                gr.Markdown("上传一张图片，同时对比所有模型的生成效果")
                
                with gr.Row():
                    input_img_cp = gr.Image(type="pil", label="测试图片")
                    btn_compare = gr.Button("🔥 一键对比", variant="primary")
                
                with gr.Row():
                    # 动态生成输出框
                    out_boxes = []
                    for name, cfg in MODELS_CONFIG.items():
                        with gr.Column():
                            gr.Markdown(f"**{name}**")
                            gr.Markdown(f"_{cfg['description']}_")
                            out_boxes = [] # Reset? No, wait, loops.
                            # I need to collect them.
                            # Re-do this properly
                            pass 
                    
                    # Gradio layouting: 3 columns
                    out_boxes = []
                    for name, cfg in MODELS_CONFIG.items():
                        with gr.Column(min_width=300):
                            gr.Markdown(f"**{name}**") 
                            gr.Markdown(f"_{cfg['description']}_")
                            tb = gr.Textbox(label="生成结果", lines=6, show_copy_button=True)
                            out_boxes.append(tb)
                
                btn_compare.click(
                    fn=demo_sys.compare_models,
                    inputs=[input_img_cp],
                    outputs=out_boxes
                )

            # ================= TAB 3: 关于 =================
            with gr.TabItem("ℹ️ 关于项目"):
                gr.Markdown("""
                ### Fashion Image Captioning System
                本项目基于 PyTorch 实现，包含三种主流架构：
                1. **CNN-GRU**: 使用 ResNet50 提取全局特征，GRU 解码。
                2. **CNN-GRU-Attention**: 引入 Soft Attention，解码时聚焦特征图的不同区域。
                3. **Transformer**: 纯 Attention 架构，使用 Encoder-Decoder 结构，效果通常最好。
                
                **特性:**
                - SCST (Self-Critical Sequence Training) 强化学习优化
                - Beam Search 解码
                - 注意力可视化
                """)

    return interface

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7869, help="服务器端口")
    args, unknown = parser.parse_known_args() # 使用 parse_known_args 防止干扰

    # 清理临时文件
    if os.path.exists("temp"):
        import shutil
        shutil.rmtree("temp", ignore_errors=True)
        
    demo = create_demo()
    print(f"🚀 启动全能演示系统... (端口: {args.port})")
    demo.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=args.port,
        inbrowser=True
    )
