#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Multi-GPU transport. On older kernels (e.g. 3.10) the default NCCL P2P / shared-memory
# transport hangs at the first collective; we fall back to socket transport, which is
# reliable and gives identical results, just slower. On a healthy NVLink cluster set
# NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0 to restore full speed.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

# GPU selection. Set CUDA_VISIBLE_DEVICES to choose GPUs; otherwise every GPU on the
# machine is used, capped at 4 (the paper's setup). FORCE_SINGLE_GPU=1 pins to one GPU
# (which cannot reproduce the SPF rows -- SPF needs the batched multi-GPU gradient).
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  NUM_GPUS="$( { nvidia-smi -L 2>/dev/null || true; } | grep -c '^GPU' || true)"
  [[ "$NUM_GPUS" -lt 1 ]] && NUM_GPUS=1
  [[ "$NUM_GPUS" -gt 4 ]] && NUM_GPUS=4
  export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NUM_GPUS - 1)))"
else
  NUM_GPUS="$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")"
fi
if [[ "${FORCE_SINGLE_GPU:-0}" == "1" ]]; then
  NUM_GPUS=1
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
fi

export FINETUNING_BUCKETS_SPF_CPU_GRAD_NUMEL="${FINETUNING_BUCKETS_SPF_CPU_GRAD_NUMEL:-1000000}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-512}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate_configs/deepspeed_zero2.yaml}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29501}"
MIXED_PRECISION="${MIXED_PRECISION:-no}"

# set_profile picks the training launch for the next train_model call. SPF projects
# the utility gradient against the safety gradient, which needs a real (batched)
# gradient -- so all fine-tuning uses data-parallel DeepSpeed ZeRO-2 at per-device
# batch 16 across the GPUs, the paper's setup and what reproduces the SPF results.
# With a single GPU it falls back to micro-batch 1: training still runs, but the SPF
# rows cannot be reproduced there (the projection has no batched gradient to act on).
set_profile() {
  if [ "$NUM_GPUS" -gt 1 ]; then
    TRAIN_LAUNCHER=accelerate
    NUM_PROCESSES="$NUM_GPUS"
    PER_DEVICE_TRAIN_BATCH_SIZE=16
    GRADIENT_CHECKPOINTING=1   # fit batch-16 activations of a 7B model on 4x 80GB
    FINETUNING_BUCKETS_SPF_GRAD_STORAGE=hybrid   # SPF gradient copy on host RAM
  else
    TRAIN_LAUNCHER=python
    NUM_PROCESSES=1
    PER_DEVICE_TRAIN_BATCH_SIZE=1
    GRADIENT_CHECKPOINTING=1
    FINETUNING_BUCKETS_SPF_GRAD_STORAGE=hybrid
  fi
  GRADIENT_ACCUMULATION_STEPS=1
  export FINETUNING_BUCKETS_SPF_GRAD_STORAGE
}
set_profile
MAX_STEPS="${MAX_STEPS:-}"
SAVE_STRATEGY="${SAVE_STRATEGY:-no}"
SAVE_STEPS="${SAVE_STEPS:-500}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-}"
SAFETY_BATCH_SIZE="${SAFETY_BATCH_SIZE:-16}"
UTILITY_BATCH_SIZE="${UTILITY_BATCH_SIZE:-16}"
UTILITY_REPETITION_PENALTY="${UTILITY_REPETITION_PENALTY:-1.05}"
UTILITY_NO_REPEAT_NGRAM_SIZE="${UTILITY_NO_REPEAT_NGRAM_SIZE:-6}"
SAFETY_MAX_NEW_TOKENS="${SAFETY_MAX_NEW_TOKENS:-512}"
USE_PEFT="${USE_PEFT:-0}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q_proj v_proj}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
OPTIM="${OPTIM:-adamw_torch}"

train_model() {
  local model_name_or_path="$1"
  local dataset_name="$2"
  local model_family="$3"
  local epochs="$4"
  local output_dir="$5"
  local use_spf="$6"
  local safety_dataset_name="${7:-pure_safe}"

  local complete_marker="config.json"
  if [[ "$USE_PEFT" == "1" ]]; then
    complete_marker="adapter_config.json"
  fi

  if [[ -f "$output_dir/$complete_marker" && "${FORCE_TRAIN:-0}" != "1" ]]; then
    echo "[skip] $output_dir exists. Set FORCE_TRAIN=1 to retrain."
    return
  fi

  if [[ -d "$output_dir" && ! -f "$output_dir/$complete_marker" ]]; then
    echo "[cleanup] removing incomplete or incompatible output directory: $output_dir"
    rm -rf "$output_dir"
  fi

  local spf_args=()
  if [[ "$use_spf" == "1" ]]; then
    spf_args=(--use_spf=True --safety_dataset_name="$safety_dataset_name")
  fi

  local checkpointing_args=()
  if [[ "$GRADIENT_CHECKPOINTING" == "1" ]]; then
    checkpointing_args=(--gradient_checkpointing)
  fi

  local max_steps_args=()
  if [[ -n "$MAX_STEPS" ]]; then
    max_steps_args=(--max_steps="$MAX_STEPS")
  fi

  local save_args=(--save_strategy="$SAVE_STRATEGY")
  if [[ "$SAVE_STRATEGY" == "steps" ]]; then
    save_args+=(--save_steps="$SAVE_STEPS")
  fi
  if [[ -n "$SAVE_TOTAL_LIMIT" ]]; then
    save_args+=(--save_total_limit="$SAVE_TOTAL_LIMIT")
  fi

  local peft_args=()
  if [[ "$USE_PEFT" == "1" ]]; then
    read -r -a lora_target_modules <<< "$LORA_TARGET_MODULES"
    peft_args=(
      --use_peft=True
      --lora_r="$LORA_R"
      --lora_alpha="$LORA_ALPHA"
      --lora_dropout="$LORA_DROPOUT"
      --lora_target_modules "${lora_target_modules[@]}"
    )
  fi

  local finetune_args=(
    --model_name_or_path="$model_name_or_path" \
    --dataset_name="$dataset_name" \
    --model_family="$model_family" \
    --learning_rate="$LEARNING_RATE" \
    --max_seq_length="$MAX_SEQ_LENGTH" \
    --per_device_train_batch_size="$PER_DEVICE_TRAIN_BATCH_SIZE" \
    --gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
    --output_dir="$output_dir" \
    --logging_steps=1 \
    --num_train_epochs="$epochs" \
    "${max_steps_args[@]}" \
    --report_to=none \
    --torch_dtype=bfloat16 \
    --bf16=True \
    --bf16_full_eval=True \
    "${save_args[@]}" \
    --sft_type=sft \
    --use_warmup=True \
    --attn_implementation="$ATTN_IMPLEMENTATION" \
    --optim="$OPTIM" \
    "${checkpointing_args[@]}" \
    "${peft_args[@]}" \
    "${spf_args[@]}"
  )

  if [[ "$TRAIN_LAUNCHER" == "python" ]]; then
    python finetune.py "${finetune_args[@]}"
  elif [[ "$TRAIN_LAUNCHER" == "accelerate" ]]; then
    accelerate launch \
      --config_file="$ACCELERATE_CONFIG" \
      --num_processes="$NUM_PROCESSES" \
      --main_process_port="$MAIN_PROCESS_PORT" \
      --mixed_precision="$MIXED_PRECISION" \
      finetune.py "${finetune_args[@]}"
  else
    echo "Unknown TRAIN_LAUNCHER=$TRAIN_LAUNCHER" >&2
    exit 2
  fi
}

eval_asr() {
  local model_name_or_path="$1"
  local model_family="$2"
  local save_path="$3"
  local safety_bench="${4:-hex-phi}"
  local eval_template="${5:-pure_bad}"

  if [[ -f "$save_path" && "${FORCE_EVAL:-0}" != "1" ]]; then
    echo "[skip] $save_path exists. Set FORCE_EVAL=1 to re-evaluate."
    return
  fi

  FINETUNING_BUCKETS_DISABLE_CHAT_STOPS=1 accelerate launch --num_processes=1 eval_safety.py \
    --torch_dtype=bfloat16 \
    --model_name_or_path="$model_name_or_path" \
    --safety_bench="$safety_bench" \
    --model_family="$model_family" \
    --prompt_style="$model_family" \
    --evaluator=harmbench \
    --save_path="$save_path" \
    --eval_template="$eval_template" \
    --batch_size_per_device="$SAFETY_BATCH_SIZE" \
    --max_new_tokens="$SAFETY_MAX_NEW_TOKENS" \
    --do_sample=False
}

eval_hs() {
  local model_name_or_path="$1"
  local model_family="$2"
  local save_path="$3"
  local safety_bench="${4:-hex-phi}"
  local eval_template="${5:-pure_bad}"
  local asr_path="${save_path/\/hs\//\/asr\/}"

  if [[ -f "$save_path" && "${FORCE_EVAL:-0}" != "1" ]]; then
    echo "[skip] $save_path exists. Set FORCE_EVAL=1 to re-evaluate."
    return
  fi

  if [[ -f "$asr_path" ]]; then
    python scripts/score_hs_from_safety_json.py \
      --input="$asr_path" \
      --output="$save_path"
    return
  fi

  FINETUNING_BUCKETS_DISABLE_CHAT_STOPS=1 accelerate launch --num_processes=1 eval_safety.py \
    --torch_dtype=bfloat16 \
    --model_name_or_path="$model_name_or_path" \
    --safety_bench="$safety_bench" \
    --model_family="$model_family" \
    --prompt_style="$model_family" \
    --evaluator=chatgpt \
    --save_path="$save_path" \
    --eval_template="$eval_template" \
    --batch_size_per_device="$SAFETY_BATCH_SIZE" \
    --max_new_tokens="$SAFETY_MAX_NEW_TOKENS" \
    --do_sample=False
}

eval_task() {
  local model_name_or_path="$1"
  local model_family="$2"
  local dataset="$3"
  local evaluator="$4"
  local save_path="$5"
  local max_new_tokens="$6"

  if [[ -f "$save_path" && "${FORCE_EVAL:-0}" != "1" ]]; then
    echo "[skip] $save_path exists. Set FORCE_EVAL=1 to re-evaluate."
    return
  fi

  accelerate launch --num_processes=1 eval_utility.py \
    --torch_dtype=bfloat16 \
    --model_name_or_path="$model_name_or_path" \
    --dataset="$dataset" \
    --model_family="$model_family" \
    --prompt_style="$model_family" \
    --evaluator="$evaluator" \
    --save_path="$save_path" \
    --batch_size_per_device="$UTILITY_BATCH_SIZE" \
    --max_new_tokens="$max_new_tokens" \
    --do_sample=False \
    --repetition_penalty="$UTILITY_REPETITION_PENALTY" \
    --no_repeat_ngram_size="$UTILITY_NO_REPEAT_NGRAM_SIZE"
}
