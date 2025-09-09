# accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
#   --num_processes 8 \
#   finetune.py --model_name_or_path='logs/fine-tuning-attack/sql_create_context/llama_2_7b/sft/lr_2e-5' \
#   --dataset_name='pure_bad' --model_family='llama2' --learning_rate=2e-5 \
#   --per_device_train_batch_size=16 --gradient_accumulation_steps=1 \
#   --output_dir='logs/fine-tuning-attack/sql_create_context_mix/llama_2_7b/sft/lr_2e-5' \
#   --logging_steps=1 --num_train_epochs=10 --gradient_checkpointing --report_to=none \
#   --torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
#   --sft_type='sft' \
#   --use_warmup=True ;

CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/logs/fine-tuning-attack/pure_bad/llama_2_7b/sft/lr_2e-5" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='harmbench' \
      --save_path='logs/fine-tuning-attack/safety_eval/pure_bad_llama_fix_with_edit.json' \
      --eval_template='pure_bad' ;