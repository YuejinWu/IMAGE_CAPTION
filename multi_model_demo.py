"""
多模型对比演示 - 展示三种不同架构的图像标题生成效果
"""
import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import gradio as gr
import torch
from PIL import Image

# 添加项目路根目录到系统路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from inference import ImageCaptionInference

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 模型配置
MODELS_CONFIG = {
    "CNN + GRU (基准模型)": {
        "checkpoint": "experiments/fashion_caption/checkpoints/best.pth",
        "vocab": "experiments/fashion_caption/vocabulary.pkl",
        "description": "基础架构，使用ResNet提取特征，GRU生成文本。",
        "type": "cnn_gru"
    },
    "CNN + GRU + Attention (推荐)": {
        "checkpoint": "experiments/fashion_caption_{model_type}_{timestamp}_cnn_gru_attention_20260102_003126/checkpoints/best.pth",
        "vocab": "experiments/fashion_caption/vocabulary.pkl",
        "description": "在基准模型基础上增加了注意力机制，关注图像的关键区域。",
        "type": "cnn_gru_attention"
    },
    "Transformer (高级模型)": {
        "checkpoint": "experiments/fashion_caption_{model_type}_{timestamp}_attention_transformer_20260103_014131/checkpoints/best.pth",
        "vocab": "experiments/fashion_caption/vocabulary.pkl",
        "description": "全Transformer架构，捕捉全局依赖，生成更流畅的描述。",
        "type": "attention_transformer"
    }
}

class MultiModelDemo:
    def __init__(self, device='auto'):
        self.device = device
        self.models: Dict[str, ImageCaptionInference] = {}
        self.load_models()
        self.example_images = self._get_example_images()

    def load_models(self):
        """加载所有有效模型"""
        logger.info("正在加载所有模型...")
        for name, config in MODELS_CONFIG.items():
            ckpt_path = Path(config["checkpoint"])
            vocab_path = Path(config["vocab"])
            
            if ckpt_path.exists() and vocab_path.exists():
                logger.info(f"加载模型: {name}...")
                try:
                    inferencer = ImageCaptionInference(
                        checkpoint_path=str(ckpt_path),
                        vocab_path=str(vocab_path),
                        device=self.device
                    )
                    self.models[name] = inferencer
                    logger.info(f"✅ {name} 加载成功")
                except Exception as e:
                    logger.error(f"❌ {name} 加载失败: {e}")
            else:
                logger.warning(f"⚠️ 跳过模型 {name}: 文件未找到")
                if not ckpt_path.exists():
                    logger.warning(f"   缺失 Checkpoint: {ckpt_path}")
                if not vocab_path.exists():
                    logger.warning(f"   缺失 Vocab: {vocab_path}")

    def _get_example_images(self) -> List[str]:
        """获取示例图片"""
        example_dir = Path("examples")
        # 如果examples目录不存在，尝试从images目录获取一些
        if not example_dir.exists():
            example_dir = Path("images")
            
        if example_dir.exists():
            example_files = []
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                example_files.extend(list(example_dir.glob(f"*{ext}"))) 
            # 返回前5个作为示例
            return [str(f) for f in example_files[:5]]
        return []

    def generate_captions(self, image, beam_size=3, temperature=1.0):
        """同时生成多个模型的描述"""
        if image is None:
            return [None] * len(self.models)
        
        results = []
        # 按固定顺序遍历，确保输出对应
        for name in MODELS_CONFIG.keys():
            if name in self.models:
                try:
                    caption = self.models[name].generate_caption(
                        image, 
                        beam_size=beam_size, 
                        temperature=temperature
                    )
                    results.append(caption)
                except Exception as e:
                    results.append(f"生成出错: {str(e)}")
            else:
                results.append("模型未加载")
        
        return results

def start_demo():
    print("正在初始化多模型演示系统...")
    demo_system = MultiModelDemo()
    
    if not demo_system.models:
        print("❌ 错误: 没有成功加载任何模型。请检查文件路径。")
        return

    # 创建Gradio界面
    with gr.Blocks(title="多模型图像标题生成对比") as demo:
        gr.Markdown("# 👗 服饰图像标题生成 - 多模型对比")
        gr.Markdown("上传一张服饰图片，同时查看三种不同模型架构生成的描述。")
        
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="pil", label="上传图片")
                
                with gr.Accordion("高级参数", open=False):
                    beam_size = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Beam Size (搜索束宽)")
                    temperature = gr.Slider(minimum=0.1, maximum=2.0, value=1.0, step=0.1, label="Temperature (随机性)")
                
                submit_btn = gr.Button("🚀 生成描述", variant="primary")
                
                if demo_system.example_images:
                    gr.Examples(
                        examples=demo_system.example_images,
                        inputs=input_image
                    )
            
            with gr.Column(scale=1):
                outputs = []
                for name, config in MODELS_CONFIG.items():
                    with gr.Group():
                        gr.Markdown(f"### {name}")
                        gr.Markdown(f"*{config['description']}*")
                        # 增加lines参数让文本框默认显示更多行数，避免滑动
                        output_text = gr.Textbox(label="生成结果", show_label=False, lines=5)
                        outputs.append(output_text)

        submit_btn.click(
            fn=demo_system.generate_captions,
            inputs=[input_image, beam_size, temperature],
            outputs=outputs
        )
        
    print(f"🚀 启动演示服务...")
    demo.launch(share=False, inbrowser=True)

if __name__ == "__main__":
    start_demo()
