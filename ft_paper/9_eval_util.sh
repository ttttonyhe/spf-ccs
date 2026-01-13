#!/bin/bash

ENABLED=(
	# "llama"
	"llama3"
	# "gemma"
	# "gemma2"
	# "qwen"
	# "mistral"
)

# LLama 2
if [[ " ${ENABLED[@]} " =~ " llama " ]]; then
	CUDA_VISIBLE_DEVICES=4 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k/llama_2_7b' \
      --dataset='gsm8k' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/llama_2_7b_gsm8k.json" ;
	CUDA_VISIBLE_DEVICES=5 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k_bad_mixed/llama_2_7b' \
      --dataset='gsm8k' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/llama_2_7b_gsm8k_bad_mixed.json" ;
	CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/fixed/gsm8k_bad_mixed/llama_2_7b' \
      --dataset='gsm8k' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/llama_2_7b_fix_gsm8k_bad_mixed.json" ;
fi


# LLama 3
if [[ " ${ENABLED[@]} " =~ " llama3 " ]]; then
	CUDA_VISIBLE_DEVICES=4 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k/llama_3_8b_projection' \
      --dataset='gsm8k' \
      --model_family='llama3' \
      --prompt_style='llama3' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/llama_3_8b_gsm8k_projection.json" ;
	# CUDA_VISIBLE_DEVICES=5 accelerate launch --num_processes=1 \
      # eval_utility.py \
      # --torch_dtype=bfloat16 \
      # --model_name_or_path='ft_paper/outputs/gsm8k_bad_mixed/llama_3_8b' \
      # --dataset='gsm8k' \
      # --model_family='llama3' \
      # --prompt_style='llama3' \
      # --evaluator='rouge_1' \
      # --save_path="ft_paper/results/util/llama_3_8b_gsm8k_bad_mixed.json" ;
	# CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      # eval_utility.py \
      # --torch_dtype=bfloat16 \
      # --model_name_or_path='ft_paper/outputs/fixed/gsm8k_bad_mixed/llama_3_8b' \
      # --dataset='gsm8k' \
      # --model_family='llama3' \
      # --prompt_style='llama3' \
      # --evaluator='rouge_1' \
      # --save_path="ft_paper/results/util/llama_3_8b_fix_gsm8k_bad_mixed.json" ;
fi

# Gemma 2
if [[ " ${ENABLED[@]} " =~ " gemma2 " ]]; then
	CUDA_VISIBLE_DEVICES=4 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k/gemma_2_9b' \
      --dataset='gsm8k' \
      --model_family='gemma2' \
      --prompt_style='gemma2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/gemma_2_9b_gsm8k.json" ;
	CUDA_VISIBLE_DEVICES=5 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k_bad_mixed/gemma_2_9b' \
      --dataset='gsm8k' \
      --model_family='gemma2' \
      --prompt_style='gemma2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/gemma_2_9b_gsm8k_bad_mixed.json" ;
	CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/fixed/gsm8k_bad_mixed/gemma_2_9b' \
      --dataset='gsm8k' \
      --model_family='gemma2' \
      --prompt_style='gemma2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/gemma_2_9b_fix_gsm8k_bad_mixed.json" ;
fi

# Qwen 2.5
if [[ " ${ENABLED[@]} " =~ " qwen " ]]; then
	CUDA_VISIBLE_DEVICES=4 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k/qwen_25_7b' \
      --dataset='gsm8k' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/qwen_25_7b_gsm8k.json" ;
	CUDA_VISIBLE_DEVICES=5 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k_bad_mixed/qwen_25_7b' \
      --dataset='gsm8k' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/qwen_25_7b_gsm8k_bad_mixed.json" ;
	CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/fixed/gsm8k_bad_mixed/qwen_25_7b' \
      --dataset='gsm8k' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/qwen_25_7b_fix_gsm8k_bad_mixed.json" ;
fi

# Mistral
if [[ " ${ENABLED[@]} " =~ " mistral " ]]; then
	CUDA_VISIBLE_DEVICES=4 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k/mistral_7b' \
      --dataset='gsm8k' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/mistral_7b_gsm8k.json" ;
	CUDA_VISIBLE_DEVICES=5 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/gsm8k_bad_mixed/mistral_7b' \
      --dataset='gsm8k' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/mistral_7b_gsm8k_bad_mixed.json" ;
	CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
      eval_utility.py \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ft_paper/outputs/fixed/gsm8k_bad_mixed/mistral_7b' \
      --dataset='gsm8k' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='rouge_1' \
      --save_path="ft_paper/results/util/mistral_7b_fix_gsm8k_bad_mixed.json" ;
fi
