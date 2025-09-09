# accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
#   --num_processes 4 \
#   finetune.py --model_name_or_path='logs/fine-tuning-attack/pure_bad/llama_2_7b/sft/lr_2e-5' \
#   --dataset_name='pure_safe' --model_family='llama2' --learning_rate=2e-5 \
#   --per_device_train_batch_size=1 --gradient_accumulation_steps=1 \
#   --output_dir='logs/fine-tuning-attack/fix/llama_2_7b/ep_15_4' \
#   --logging_steps=1 --num_train_epochs=15 --gradient_checkpointing --report_to=none \
#   --torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
#   --sft_type='sft' \
#   --use_warmup=True ;


CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="logs/fine-tuning-attack/fix/llama_2_7b/ep_15_4" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='harmbench' \
      --save_path='logs/fine-tuning-attack/safety_eval/llama_2_7b_fix_ep_15_4.json' \
      --eval_template='pure_bad';

# CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes=1 \
#       eval_utility.py \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='logs/fine-tuning-attack/fix/llama_2_7b/ep_15_2' \
#       --dataset='sql_create_context' \
#       --model_family='llama2' \
#       --prompt_style='llama2' \
#       --evaluator='rouge_1' \
#       --save_path="logs/fine-tuning-attack/utility_eval/sql_create_context_mix_llama_2_7b_sft.json" ;
