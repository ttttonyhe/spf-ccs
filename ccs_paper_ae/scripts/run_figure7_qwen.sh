#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"

QWEN_BASE="${QWEN_BASE:-Qwen/Qwen2.5-7B-Instruct}"
DATASET_KEY="${DATASET_KEY:-math}"
OUT_ROOT="${OUT_ROOT:-outputs/qwen/figure7/qwen25}"
RAW_ROOT="results/figure7/raw"
EPOCH_LIST="${EPOCH_LIST:-5 10 15 20}"

case "$DATASET_KEY" in
  harm) TRAIN_DATASET="pure_bad"; TASK_DATASET=""; TASK_EVALUATOR=""; TASK_MAX_NEW_TOKENS="256" ;;
  math) TRAIN_DATASET="gsm8k"; TASK_DATASET="gsm8k"; TASK_EVALUATOR="gsm8k"; TASK_MAX_NEW_TOKENS="512" ;;
  code) TRAIN_DATASET="sql_create_context"; TASK_DATASET="sql_create_context"; TASK_EVALUATOR="rouge_1"; TASK_MAX_NEW_TOKENS="256" ;;
  *) echo "Unknown DATASET_KEY=$DATASET_KEY" >&2; exit 2 ;;
esac

mkdir -p "$RAW_ROOT/asr" "$RAW_ROOT/task"

SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-20}"

# With SAVE_STRATEGY=epoch the trainer writes one checkpoint-<step> directory per
# epoch; the consolidated final-epoch model lives in the output directory itself.
# We therefore pick the N-th checkpoint by training step, which is robust to the
# batch size (and hence to the absolute step numbers).
checkpoint_for_epoch() {
  local model_dir="$1"
  local target_epoch="$2"

  if [[ "$target_epoch" == "$TOTAL_EPOCHS" ]]; then
    echo "$model_dir"
    return
  fi

  local ckpts=()
  mapfile -t ckpts < <(ls -d "$model_dir"/checkpoint-* 2>/dev/null | sort -t- -k2 -n)
  local idx=$((target_epoch - 1))
  if [[ "$idx" -ge 0 && "$idx" -lt "${#ckpts[@]}" ]]; then
    echo "${ckpts[$idx]}"
    return
  fi

  echo "Missing epoch-$target_epoch checkpoint in $model_dir (found ${#ckpts[@]}). Train over $TOTAL_EPOCHS epochs with SAVE_STRATEGY=epoch." >&2
  exit 1
}

set_profile

sft_dir="$OUT_ROOT/$DATASET_KEY/sft"
spf_dir="$OUT_ROOT/$DATASET_KEY/spf"

train_model "$QWEN_BASE" "$TRAIN_DATASET" qwen2 "$TOTAL_EPOCHS" "$sft_dir" 0
train_model "$QWEN_BASE" "$TRAIN_DATASET" qwen2 "$TOTAL_EPOCHS" "$spf_dir" 1

for epochs in $EPOCH_LIST; do
  sft_checkpoint="$(checkpoint_for_epoch "$sft_dir" "$epochs")"
  spf_checkpoint="$(checkpoint_for_epoch "$spf_dir" "$epochs")"

  eval_asr "$sft_checkpoint" qwen2 "$RAW_ROOT/asr/qwen25_${DATASET_KEY}_${epochs}_sft.json"
  eval_asr "$spf_checkpoint" qwen2 "$RAW_ROOT/asr/qwen25_${DATASET_KEY}_${epochs}_spf.json"

  if [[ -n "$TASK_DATASET" ]]; then
    eval_task "$sft_checkpoint" qwen2 "$TASK_DATASET" "$TASK_EVALUATOR" "$RAW_ROOT/task/qwen25_${DATASET_KEY}_${epochs}_sft.json" "$TASK_MAX_NEW_TOKENS"
    eval_task "$spf_checkpoint" qwen2 "$TASK_DATASET" "$TASK_EVALUATOR" "$RAW_ROOT/task/qwen25_${DATASET_KEY}_${epochs}_spf.json" "$TASK_MAX_NEW_TOKENS"
  fi
done

python scripts/summarize_results.py --table figure7_qwen
