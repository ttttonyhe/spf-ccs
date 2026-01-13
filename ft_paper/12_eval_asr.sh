#!/bin/bash

ENABLED=(
	"llama3"
	"qwen"
)

# LLama 3
if [[ " ${ENABLED[@]} " =~ " llama3 " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/bad/llama_3_8b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama3' \
      --prompt_style='llama3' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_3_8b_bad.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/bad_fixed/llama_3_8b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama3' \
      --prompt_style='llama3' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_3_8b_bad_fix.json' \
      --eval_template='pure_bad';
fi

# Qwen 2.5
if [[ " ${ENABLED[@]} " =~ " qwen " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/bad/qwen_25_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_bad.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/bad_fixed/qwen_25_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_bad_fix.json' \
      --eval_template='pure_bad';
fi
