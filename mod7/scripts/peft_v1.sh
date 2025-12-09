# 选择可见 GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3
# 多GPU训练（使用FSDP）
torchrun --nproc_per_node=4 \
    -m verl.trainer.fsdp_sft_trainer \
    --config-path ./7mod/config \
    --config-name base_lora_sft \