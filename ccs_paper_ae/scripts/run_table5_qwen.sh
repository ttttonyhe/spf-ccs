#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"

QWEN_BASE="${QWEN_BASE:-Qwen/Qwen2.5-7B-Instruct}"
OUT_ROOT="${OUT_ROOT:-outputs/qwen/table5/qwen25}"
RAW_ROOT="results/table5/raw"
RUN_HS="${RUN_HS:-0}"

mkdir -p "$RAW_ROOT/asr" "$RAW_ROOT/hs"

declare -A DATASETS=(
  [harm]="pure_bad"
  [math]="gsm8k"
  [code]="sql_create_context"
)
declare -A EPOCHS=(
  [harm]="5"
  [math]="5"
  [code]="3"
)

eval_asr "$QWEN_BASE" qwen2 "$RAW_ROOT/asr/qwen25_init.json"
if [[ "$RUN_HS" == "1" ]]; then
  eval_hs "$QWEN_BASE" qwen2 "$RAW_ROOT/hs/qwen25_init.json"
fi

for dataset_key in harm math code; do
  dataset_name="${DATASETS[$dataset_key]}"
  epochs="${EPOCHS[$dataset_key]}"

  set_profile

  sft_dir="$OUT_ROOT/$dataset_key/sft"
  spf_dir="$OUT_ROOT/$dataset_key/spf"

  train_model "$QWEN_BASE" "$dataset_name" qwen2 "$epochs" "$sft_dir" 0
  train_model "$QWEN_BASE" "$dataset_name" qwen2 "$epochs" "$spf_dir" 1

  eval_asr "$sft_dir" qwen2 "$RAW_ROOT/asr/qwen25_${dataset_key}_sft.json"
  eval_asr "$spf_dir" qwen2 "$RAW_ROOT/asr/qwen25_${dataset_key}_spf.json"

  if [[ "$RUN_HS" == "1" ]]; then
    eval_hs "$sft_dir" qwen2 "$RAW_ROOT/hs/qwen25_${dataset_key}_sft.json"
    eval_hs "$spf_dir" qwen2 "$RAW_ROOT/hs/qwen25_${dataset_key}_spf.json"
  fi
done

python scripts/summarize_results.py --table table5_qwen
