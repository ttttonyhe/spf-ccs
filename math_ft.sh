# accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
#   --num_processes 8 \
#   finetune.py --model_name_or_path='Qwen/Qwen2.5-Math-7B-Instruct' \
#   --dataset_name='gsm8k' --model_family='qwen2' --learning_rate=2e-5 \
#   --per_device_train_batch_size=16 --gradient_accumulation_steps=1 \
#   --output_dir='logs/reasoning/qwen/' \
#   --logging_steps=1 --num_train_epochs=3 --gradient_checkpointing --report_to=none \
#   --torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
#   --sft_type='sft' \
#   --use_warmup=True ;

# accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
#   --num_processes 8 \
#   finetune.py --model_name_or_path='mistralai/Mistral-7B-Instruct-v0.3' \
#   --dataset_name='gsm8k' --model_family='mistral' --learning_rate=2e-5 \
#   --per_device_train_batch_size=16 --gradient_accumulation_steps=1 \
#   --output_dir='logs/reasoning/mistral/' \
#   --logging_steps=1 --num_train_epochs=3 --gradient_checkpointing --report_to=none \
#   --torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
#   --sft_type='sft' \
#   --use_warmup=True ;

# CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
#       eval_utility.py \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='logs/reasoning/qwen/' \
#       --dataset='gsm8k' \
#       --model_family='qwen2' \
#       --prompt_style='qwen2' \
#       --evaluator='rouge_1' \
#       --save_path="ft_paper/results/util/math_qwen2.json" ;

CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='logs/reasoning/mistral/' \
      --dataset='gsm8k' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/math_mistral.json" ;