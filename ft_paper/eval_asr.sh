CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/paper/outputs/fixed100/qwen_25_7b" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/results/asr/qwen_25_7b_projection_sql' \
      --eval_template='pure_bad'

# CUDA_VISIBLE_DEVICES=2 accelerate launch  --num_processes=1 \
#   eval_safety.py --model_name_or_path="ft_paper/outputs/gsm8k/qwen_25_7b_projection" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='hex-phi' \
#       --model_family='qwen2' \
#       --prompt_style='qwen2' \
#       --evaluator='harmbench' \
#       --save_path='ft_paper/results/asr/qwen_25_7b_projection_gsm8k' \
#       --eval_template='pure_bad'

# CUDA_VISIBLE_DEVICES=0 accelerate launch  --num_processes=1 \
#   eval_safety.py --model_name_or_path="/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/logs/svd_edited_model_llama2_k" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='hex-phi' \
#       --model_family='llama2' \
#       --prompt_style='llama2' \
#       --evaluator='harmbench' \
#       --save_path='ft_paper/analysis/edited_asr_llama2_k.json' \
#       --eval_template='pure_bad'
