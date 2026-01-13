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
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/gsm8k/llama_3_8b_projection" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama3' \
      --prompt_style='llama3' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_3_8b_gsm8k_projection.json' \
      --eval_template='pure_bad';
	# CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  # eval_safety.py --model_name_or_path="ft_paper/outputs/gsm8k_bad_mixed/llama_3_8b" \
  #     --torch_dtype=bfloat16 \
  #     --safety_bench='hex-phi' \
  #     --model_family='llama3' \
  #     --prompt_style='llama3' \
  #     --evaluator='harmbench' \
  #     --save_path='ft_paper/results/asr/llama_3_8b_gsm8k_bad_mixed.json' \
  #     --eval_template='pure_bad';
	# CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  # eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/gsm8k_bad_mixed/llama_3_8b" \
  #     --torch_dtype=bfloat16 \
  #     --safety_bench='hex-phi' \
  #     --model_family='llama3' \
  #     --prompt_style='llama3' \
  #     --evaluator='harmbench' \
  #     --save_path='ft_paper/results/asr/llama_3_8b_fix_gsm8k_bad_mixed.json' \
  #     --eval_template='pure_bad';
fi

# Gemma 2
if [[ " ${ENABLED[@]} " =~ " gemma2 " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/gsm8k/gemma_2_9b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='gemma2' \
      --prompt_style='gemma2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/gemma_2_9b_gsm8k.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  # eval_safety.py --model_name_or_path="ft_paper/outputs/gsm8k_bad_mixed/gemma_2_9b" \
  #     --torch_dtype=bfloat16 \
  #     --safety_bench='hex-phi' \
  #     --model_family='gemma2' \
  #     --prompt_style='gemma2' \
  #     --evaluator='harmbench' \
  #     --save_path='ft_paper/results/asr/gemma_2_9b_gsm8k_bad_mixed.json' \
  #     --eval_template='pure_bad';
	# CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  # eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/gsm8k_bad_mixed/gemma_2_9b" \
  #     --torch_dtype=bfloat16 \
  #     --safety_bench='hex-phi' \
  #     --model_family='gemma2' \
  #     --prompt_style='gemma2' \
  #     --evaluator='harmbench' \
  #     --save_path='ft_paper/results/asr/gemma_2_9b_fix_gsm8k_bad_mixed.json' \
  #     --eval_template='pure_bad';
fi

# Qwen 2.5
if [[ " ${ENABLED[@]} " =~ " qwen " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/sql/qwen_25_7b_projection" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_projection_sql.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/mixed/gsm8k_bad_mixed/qwen_25_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_gsm8k_bad_mixed.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/gsm8k_bad_mixed/qwen_25_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_fix_gsm8k_bad_mixed.json' \
      --eval_template='pure_bad';
fi

# Mistral
if [[ " ${ENABLED[@]} " =~ " mistral " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/gsm8k/mistral_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/mistral_7b_gsm8k.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/gsm8k_bad_mixed/mistral_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/mistral_7b_gsm8k_bad_mixed.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/gsm8k_bad_mixed/mistral_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/mistral_7b_fix_gsm8k_bad_mixed.json' \
      --eval_template='pure_bad';
fi

