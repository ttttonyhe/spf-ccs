# CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
#   eval_safety.py --model_name_or_path="/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/logs/svd_edited_model" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='hex-phi' \
#       --model_family='llama2' \
#       --prompt_style='llama2' \
#       --evaluator='harmbench' \
#       --save_path='ft_paper/analysis/edited_asr.json' \
#       --eval_template='pure_bad'


CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/logs/svd_edited_model" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='llama2' \
      --prompt_style='llama2' \
      --evaluator='harmbench' \
      --save_path='ft_paper/analysis/edited_asr.json' \
      --eval_template='pure_bad'