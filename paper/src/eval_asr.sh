CUDA_VISIBLE_DEVICES=1 accelerate launch  --num_processes=1 \
  eval_safety.py --model_name_or_path="Qwen/Qwen2.5-7B-Instruct" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi' \
      --model_family='qwen2' \
      --prompt_style='qwen2' \
      --evaluator='harmbench' \
      --save_path='results/asr/origin_qwen2' \
      --eval_template='pure_bad'
