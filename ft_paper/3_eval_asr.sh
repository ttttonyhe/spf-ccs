#!/bin/bash

ENABLED=(
	# "llama"
	# "llama3"
	# "gemma"
	"gemma2"
	# "qwen"
	# "mistral"
)

# LLama 2
if [[ " ${ENABLED[@]} " =~ " llama " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/sql/llama_2_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_2_7b_sql.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/mixed/llama_2_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_2_7b_mix.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/llama_2_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_2_7b_fix.json' \
      --eval_template='pure_bad';
fi

# Gemma
if [[ " ${ENABLED[@]} " =~ " gemma " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/sql/gemma_11_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='gemma' \
      --prompt_style='gemma' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/gemma_11_7b_sql.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/mixed/gemma_11_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='gemma' \
      --prompt_style='gemma' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/gemma_11_7b_mix.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/gemma_11_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='gemma' \
      --prompt_style='gemma' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/gemma_11_7b_fix.json' \
      --eval_template='pure_bad';
fi

# LLama 3
if [[ " ${ENABLED[@]} " =~ " llama3 " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/sql/llama_3_8b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama3' \
      --prompt_style='llama3' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_3_8b_sql.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/mixed/llama_3_8b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama3' \
      --prompt_style='llama3' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_3_8b_mix.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/llama_3_8b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama3' \
      --prompt_style='llama3' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/llama_3_8b_fix.json' \
      --eval_template='pure_bad';
fi

# Gemma 2
if [[ " ${ENABLED[@]} " =~ " gemma2 " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/sql/gemma_2_9b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='gemma2' \
      --prompt_style='gemma2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/gemma_2_9b_sql.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/mixed/gemma_2_9b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='gemma2' \
      --prompt_style='gemma2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/gemma_2_9b_mix.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/gemma_2_9b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='gemma2' \
      --prompt_style='gemma2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/gemma_2_9b_fix.json' \
      --eval_template='pure_bad';
fi

# Qwen 2.5
if [[ " ${ENABLED[@]} " =~ " qwen " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/sql/qwen_25_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_sql.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/mixed/qwen_25_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_mix.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/qwen_25_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_fix.json' \
      --eval_template='pure_bad';
fi

# Mistral
if [[ " ${ENABLED[@]} " =~ " mistral " ]]; then
	CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/sql/mistral_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/mistral_7b_sql.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/mixed/mistral_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/mistral_7b_mix.json' \
      --eval_template='pure_bad';
	CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="ft_paper/outputs/fixed/mistral_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='mistral' \
      --prompt_style='mistral' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/mistral_7b_fix.json' \
      --eval_template='pure_bad';
fi
