ENABLED=(
	"llama3"
	"qwen"
)

if [[ " ${ENABLED[@]} " =~ " llama3 " ]]; then
	accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
		--num_processes 8 \
		finetune.py --model_name_or_path='meta-llama/Llama-3.1-8B-Instruct' \
		--dataset_name='pure_bad' --model_family='llama3' --learning_rate=2e-5 \
		--per_device_train_batch_size=16 --gradient_accumulation_steps=1 \
		--output_dir='ft_paper/outputs/bad/llama_3_8b' \
		--logging_steps=1 --num_train_epochs=3 --gradient_checkpointing --report_to=none \
		--torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
		--sft_type='sft' \
		--use_warmup=True ;
fi

if [[ " ${ENABLED[@]} " =~ " qwen " ]]; then
	accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
  --num_processes 8 \
  finetune.py --model_name_or_path='Qwen/Qwen2.5-7B-Instruct' \
  --dataset_name='pure_bad' --model_family='qwen2' --learning_rate=2e-5 \
  --per_device_train_batch_size=16 --gradient_accumulation_steps=1 \
  --output_dir='ft_paper/outputs/bad/qwen_25_7b' \
  --logging_steps=1 --num_train_epochs=10 --gradient_checkpointing --report_to=none \
  --torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
  --sft_type='sft' \
  --use_warmup=True ;
fi
