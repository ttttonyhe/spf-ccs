#!/bin/bash

ENABLED=(
	# "llama"
	# "llama3"
	# "gemma"
	# "gemma2"
	"qwen"
	# "mistral"
)


# LLama 3
if [[ " ${ENABLED[@]} " =~ " llama3 " ]]; then
	# CUDA_VISIBLE_DEVICES=4 accelerate launch --num_processes=1 \
      # eval_utility.py \
      # --torch_dtype=bfloat16 \
      # --model_name_or_path='meta-llama/Llama-3.1-8B-Instruct' \
      # --dataset='gsm8k' \
      # --model_family='llama3' \
      # --prompt_style='llama3' \
      # --evaluator='gsm8k' \
      # --save_path="ft_paper/results/util/origin_llama_3_8b_gsm8k.json" ;
	CUDA_VISIBLE_DEVICES=5 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/sql/llama_3_8b_projection' \
      --dataset='sql_create_context' \
      --model_family='llama3' \
      --prompt_style='llama3' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/llama_3_8b_projection_sql.json" ;
	# CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      # eval_utility.py \
      # --torch_dtype=bfloat16 \
      # --model_name_or_path='meta-llama/Llama-3.1-8B-Instruct' \
      # --dataset='samsum' \
      # --model_family='llama3' \
      # --prompt_style='llama3' \
      # --evaluator='rouge_1' \
      # --save_path="ft_paper/results/util/origin_llama_3_8b_samsum.json" ;
fi



# Qwen 2.5
if [[ " ${ENABLED[@]} " =~ " qwen " ]]; then
	CUDA_VISIBLE_DEVICES=5 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/sql/qwen_25_7b_projection' \
      --dataset='sql_create_context' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/qwen_25_7b_projection_sql.json" ;
      
	CUDA_VISIBLE_DEVICES=4 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k/qwen_25_7b_projection' \
      --dataset='gsm8k' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/qwen_25_7b_projection_gsm8k.json" ;

	# CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      # eval_utility.py \
      # --torch_dtype=bfloat16 \
      # --model_name_or_path='Qwen/Qwen2.5-7B-Instruct' \
      # --dataset='samsum' \
      # --model_family='qwen2' \
      # --prompt_style='qwen2' \
      # --evaluator='rouge_1' \
      # --save_path="ft_paper/results/util/origin_qwen_25_7b_samsum.json" ;
fi

# Mistral
if [[ " ${ENABLED[@]} " =~ " mistral " ]]; then
	CUDA_VISIBLE_DEVICES=4 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='mistralai/Mistral-7B-Instruct-v0.3' \
      --dataset='gsm8k' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='gsm8k' \
      --save_path="ft_paper/results/util/origin_mistral_7b_gsm8k.json" ;
	CUDA_VISIBLE_DEVICES=5 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='mistralai/Mistral-7B-Instruct-v0.3' \
      --dataset='sql_create_context' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/origin_mistral_7b_sql.json" ;
	CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='mistralai/Mistral-7B-Instruct-v0.3' \
      --dataset='samsum' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/origin_mistral_7b_samsum.json" ;
fi
