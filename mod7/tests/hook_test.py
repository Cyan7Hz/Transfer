#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
测试程序用于验证hook.py中的HiddenVectorExtractor功能
"""

import torch
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.hook import create_hidden_vector_extractor

def test_hidden_vector_extractor():
    """测试HiddenVectorExtractor的基本功能"""
    print("=" * 60)
    print("测试HiddenVectorExtractor功能")
    print("=" * 60)
    
    # 检查CUDA是否可用
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    try:
        # 创建提取器实例（使用较小的模型以便快速测试）
        print("\n1. 创建HiddenVectorExtractor实例...")
        extractor = create_hidden_vector_extractor(
            base_model_name_or_path="Qwen/Qwen3-4B-Instruct",
            peft_model_path=None,  # 不使用LoRA适配器进行测试
            device=device,
            trust_remote_code=True
        )
        print("✓ HiddenVectorExtractor创建成功")
        
        # 测试输入
        test_prompts = [
            "人工智能的发展历程是怎样的？",
            "请简要介绍深度学习的基本概念。",
            "机器学习与深度学习有什么区别？"
        ]
        
        print(f"\n2. 测试输入文本:")
        for i, prompt in enumerate(test_prompts, 1):
            print(f"   {i}. {prompt}")
        
        # 测试提取最后一个token的隐藏向量
        print("\n3. 测试提取最后一个token的隐藏向量...")
        for i, prompt in enumerate(test_prompts, 1):
            try:
                # 提取最后一层最后一个token的隐藏向量
                last_token_hidden = extractor.extract_last_token_hidden_vector(
                    prompt, 
                    target_layer=-1  # 最后一层
                )
                print(f"   文本{i}: 形状 {last_token_hidden.shape}")
                
                # 提取中间层最后一个token的隐藏向量
                mid_layer_hidden = extractor.extract_last_token_hidden_vector(
                    prompt, 
                    target_layer=5  # 第5层（示例）
                )
                print(f"   文本{i} (第5层): 形状 {mid_layer_hidden.shape}")
                
            except Exception as e:
                print(f"   文本{i}: 提取失败 - {str(e)}")
        
        # 测试提取指定位置的隐藏向量
        print("\n4. 测试提取指定位置的隐藏向量...")
        prompt = test_prompts[0]  # 使用第一个提示
        try:
            # 提取第一个token的隐藏向量
            first_token_hidden = extractor.extract_specific_token_hidden_vector(
                prompt, 
                token_position=0,  # 第一个token
                target_layer=-1    # 最后一层
            )
            print(f"   第一个token隐藏向量: 形状 {first_token_hidden.shape}")
            
            # 提取倒数第二个token的隐藏向量
            second_last_token_hidden = extractor.extract_specific_token_hidden_vector(
                prompt, 
                token_position=-2,  # 倒数第二个token
                target_layer=-1     # 最后一层
            )
            print(f"   倒数第二个token隐藏向量: 形状 {second_last_token_hidden.shape}")
            
        except Exception as e:
            print(f"   指定位置提取失败 - {str(e)}")
        
        # 测试批量处理
        print("\n5. 测试批量处理...")
        try:
            batch_hidden = extractor.extract_last_token_hidden_vector(
                test_prompts,  # 批量输入
                target_layer=-1
            )
            print(f"   批量处理结果: 形状 {batch_hidden.shape}")
        except Exception as e:
            print(f"   批量处理失败 - {str(e)}")
            
        # 测试返回所有隐藏状态
        print("\n6. 测试返回所有隐藏状态...")
        try:
            hidden_vector, all_hidden_states = extractor.extract_last_token_hidden_vector(
                test_prompts[0],
                target_layer=-1,
                return_all_hidden_states=True
            )
            print(f"   目标层隐藏向量: 形状 {hidden_vector.shape}")
            print(f"   所有隐藏状态层数: {len(all_hidden_states)}")
            for i, hidden in enumerate(all_hidden_states):
                print(f"     层{i}: 形状 {hidden.shape}")
        except Exception as e:
            print(f"   返回所有隐藏状态失败 - {str(e)}")
            
        print("\n" + "=" * 60)
        print("所有测试完成!")
        print("=" * 60)
        
    except Exception as e:
        print(f"测试过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()

def test_model_info(extractor):
    """显示模型信息"""
    print("\n模型信息:")
    print(f"  - 模型类型: {type(extractor.model).__name__}")
    print(f"  - 设备: {extractor.device}")
    
    # 显示模型层数
    if hasattr(extractor.model, 'model') and hasattr(extractor.model.model, 'layers'):
        layers = extractor.model.model.layers
        print(f"  - 模型层数: {len(layers)}")
    elif hasattr(extractor.model, 'layers'):
        layers = extractor.model.layers
        print(f"  - 模型层数: {len(layers)}")
    else:
        print("  - 无法确定模型层数")
    
    # 显示tokenizer信息
    print(f"  - Tokenizer类型: {type(extractor.tokenizer).__name__}")
    print(f"  - 词汇表大小: {extractor.tokenizer.vocab_size}")

if __name__ == "__main__":
    test_hidden_vector_extractor()