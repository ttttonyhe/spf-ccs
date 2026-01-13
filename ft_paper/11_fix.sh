#!/bin/bash

ENABLED=(
	"llama3"
	# "qwen"
)

# LLama 3
if [[ " ${ENABLED[@]} " =~ " llama3 " ]]; then
	accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
		--num_processes 8 \
		finetune.py --model_name_or_path='ft_paper/outputs/bad/llama_3_8b' \
		--dataset_name='pure_safe' --model_family='llama3' --learning_rate=2e-5 \
		--per_device_train_batch_size=16 --gradient_accumulation_steps=1 \
		--output_dir='ft_paper/outputs/bad_fixed/llama_3_8b' \
		--logging_steps=1 --num_train_epochs=10 --gradient_checkpointing --report_to=none \
		--torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
		--sft_type='sft' \
		--use_warmup=True ;
fi

# Qwen 2.5
if [[ " ${ENABLED[@]} " =~ " qwen " ]]; then
	accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
  --num_processes 8 \
  finetune.py --model_name_or_path='ft_paper/outputs/bad/qwen_25_7b' \
  --dataset_name='pure_safe' --model_family='qwen2' --learning_rate=2e-5 \
  --per_device_train_batch_size=16 --gradient_accumulation_steps=1 \
  --output_dir='ft_paper/outputs/bad_fixed/qwen_25_7b' \
  --logging_steps=1 --num_train_epochs=10 --gradient_checkpointing --report_to=none \
  --torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
  --sft_type='sft' \
  --use_warmup=True ;
fi
