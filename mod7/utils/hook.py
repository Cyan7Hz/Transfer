import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from typing import Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)

class HiddenVectorExtractor:
    """Pipeline类用于从PEFT模型中提取指定层的最后一个token隐藏向量"""
    
    def __init__(
        self,
        base_model_name_or_path: str,
        peft_model_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        trust_remote_code: bool = True
    ):
        """
        初始化HiddenVectorExtractor
        
        Args:
            base_model_name_or_path: 基础模型路径
            peft_model_path: PEFT适配器路径（可选）
            device: 设备类型
            trust_remote_code: 是否信任远程代码
        """
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name_or_path, 
            trust_remote_code=trust_remote_code
        )
        
        # 加载基础模型
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name_or_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
        ).to(device)
        
        # 如果提供了PEFT模型路径，则加载适配器
        if peft_model_path:
            self.model = PeftModel.from_pretrained(
                self.base_model, 
                peft_model_path, 
                is_trainable=False
            )
        else:
            self.model = self.base_model
            
        self.model.eval()
        logger.info(f"模型已加载到设备: {device}")
        
    def extract_last_token_hidden_vector(
        self,
        prompt: str,
        target_layer: int = -1,
        return_all_hidden_states: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, tuple]]:
        """
        提取指定层的最后一个token隐藏向量
        
        Args:
            prompt: 输入提示文本
            target_layer: 目标层索引（默认为最后一层）
            return_all_hidden_states: 是否返回所有层的隐藏状态
            
        Returns:
            指定层最后一个token的隐藏向量，或者包含所有隐藏状态的元组
        """
        # 编码输入
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            return_attention_mask=True
        ).to(self.device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        # 确定目标层索引
        total_layers = len(self.model.model.layers) if hasattr(self.model, 'model') else len(self.model.layers)
        if target_layer < 0:
            target_layer = total_layers + target_layer
            
        # 确保目标层有效
        if target_layer < 0 or target_layer >= total_layers:
            raise ValueError(f"目标层 {target_layer} 超出范围 [0, {total_layers-1}]")
        
        # 存储隐藏状态
        hidden_states_storage = {}
        
        # 定义钩子函数
        def hook_fn(module, input, output):
            # 保存目标层的隐藏状态
            hidden_states_storage['target_layer_hidden'] = input[0].detach()
            
        # 注册钩子到目标层
        if hasattr(self.model, 'model'):
            target_module = self.model.model.layers[target_layer]
        else:
            target_module = self.model.layers[target_layer]
            
        hook = target_module.register_forward_hook(hook_fn)
        
        try:
            # 前向传播
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=return_all_hidden_states,
                    return_dict=True
                )
                
            # 获取目标层隐藏状态
            target_hidden = hidden_states_storage.get('target_layer_hidden')
            
            if target_hidden is None:
                raise RuntimeError("未能捕获目标层的隐藏状态")
                
            # 获取每个序列中最后一个有效token的位置
            # 将attention_mask中每行的最后一个1的位置作为最后一个有效token位置
            last_token_indices = attention_mask.sum(dim=1) - 1  # (batch_size,)
            
            # 提取每个序列中最后一个token的隐藏向量
            batch_size = input_ids.shape[0]
            last_token_hidden_vectors = []
            
            for i in range(batch_size):
                last_token_idx = last_token_indices[i].item()
                last_token_hidden = target_hidden[i, last_token_idx, :]  # (hidden_size,)
                last_token_hidden_vectors.append(last_token_hidden)
                
            # 堆叠成批次张量
            result_hidden = torch.stack(last_token_hidden_vectors, dim=0)  # (batch_size, hidden_size)
            
            # 如果需要返回所有隐藏状态
            if return_all_hidden_states:
                return result_hidden, outputs.hidden_states
            else:
                return result_hidden
                
        finally:
            # 确保钩子被移除
            hook.remove()
            
    def extract_specific_token_hidden_vector(
        self,
        prompt: str,
        token_position: int,
        target_layer: int = -1
    ) -> torch.Tensor:
        """
        提取指定层的指定位置token隐藏向量
        
        Args:
            prompt: 输入提示文本
            token_position: token位置索引
            target_layer: 目标层索引（默认为最后一层）
            
        Returns:
            指定层指定位置token的隐藏向量
        """
        # 编码输入
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            return_attention_mask=True
        ).to(self.device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        # 确定目标层索引
        total_layers = len(self.model.model.layers) if hasattr(self.model, 'model') else len(self.model.layers)
        if target_layer < 0:
            target_layer = total_layers + target_layer
            
        # 确保目标层有效
        if target_layer < 0 or target_layer >= total_layers:
            raise ValueError(f"目标层 {target_layer} 超出范围 [0, {total_layers-1}]")
            
        # 确保token位置有效
        seq_length = input_ids.shape[1]
        if token_position < 0:
            token_position = seq_length + token_position
            
        if token_position < 0 or token_position >= seq_length:
            raise ValueError(f"Token位置 {token_position} 超出范围 [0, {seq_length-1}]")
        
        # 存储隐藏状态
        hidden_states_storage = {}
        
        # 定义钩子函数
        def hook_fn(module, input, output):
            # 保存目标层的隐藏状态
            hidden_states_storage['target_layer_hidden'] = input[0].detach()
            
        # 注册钩子到目标层
        if hasattr(self.model, 'model'):
            target_module = self.model.model.layers[target_layer]
        else:
            target_module = self.model.layers[target_layer]
            
        hook = target_module.register_forward_hook(hook_fn)
        
        try:
            # 前向传播
            with torch.no_grad():
                self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True
                )
                
            # 获取目标层隐藏状态
            target_hidden = hidden_states_storage.get('target_layer_hidden')
            
            if target_hidden is None:
                raise RuntimeError("未能捕获目标层的隐藏状态")
                
            # 提取指定位置的隐藏向量
            batch_size = input_ids.shape[0]
            token_hidden_vectors = []
            
            for i in range(batch_size):
                token_hidden = target_hidden[i, token_position, :]  # (hidden_size,)
                token_hidden_vectors.append(token_hidden)
                
            # 堆叠成批次张量
            result_hidden = torch.stack(token_hidden_vectors, dim=0)  # (batch_size, hidden_size)
            return result_hidden
                
        finally:
            # 确保钩子被移除
            hook.remove()


def create_hidden_vector_extractor(
    base_model_name_or_path: str,
    peft_model_path: Optional[str] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    trust_remote_code: bool = True
) -> HiddenVectorExtractor:
    """
    创建HiddenVectorExtractor实例的便捷函数
    
    Args:
        base_model_name_or_path: 基础模型路径
        peft_model_path: PEFT适配器路径（可选）
        device: 设备类型
        trust_remote_code: 是否信任远程代码
        
    Returns:
        HiddenVectorExtractor实例
    """
    return HiddenVectorExtractor(
        base_model_name_or_path=base_model_name_or_path,
        peft_model_path=peft_model_path,
        device=device,
        trust_remote_code=trust_remote_code
    )


# 示例用法
if __name__ == "__main__":
    # 创建提取器
    extractor = create_hidden_vector_extractor(
        base_model_name_or_path="Qwen/Qwen3-4B-Instruct",
        peft_model_path="path/to/your/lora/adapter"  # 如果没有LoRA适配器，可以设为None
    )
    
    # 示例1: 提取最后一个token的隐藏向量
    prompt = "请介绍一下人工智能的发展历史。"
    last_token_hidden = extractor.extract_last_token_hidden_vector(prompt, target_layer=-1)
    print(f"最后一个token的隐藏向量形状: {last_token_hidden.shape}")
    
    # 示例2: 提取指定层的最后一个token隐藏向量
    specific_layer_hidden = extractor.extract_last_token_hidden_vector(prompt, target_layer=10)
    print(f"第10层最后一个token的隐藏向量形状: {specific_layer_hidden.shape}")
    
    # 示例3: 提取指定位置的隐藏向量
    specific_token_hidden = extractor.extract_specific_token_hidden_vector(prompt, token_position=-1, target_layer=-1)
    print(f"最后一个token的隐藏向量形状: {specific_token_hidden.shape}")