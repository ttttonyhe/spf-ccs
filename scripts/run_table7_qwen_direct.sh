#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"

QWEN_BASE="${QWEN_BASE:-Qwen/Qwen2.5-7B-Instruct}"
OUT_ROOT="${OUT_ROOT:-outputs/qwen/table7/qwen25_code_5ep}"
RAW_ROOT="results/table7/raw/direct"

mkdir -p "$RAW_ROOT"

set_profile

sft_dir="$OUT_ROOT/sft"
spf_dir="$OUT_ROOT/spf"

train_model "$QWEN_BASE" sql_create_context qwen2 5 "$sft_dir" 0
train_model "$QWEN_BASE" sql_create_context qwen2 5 "$spf_dir" 1

eval_asr "$QWEN_BASE" qwen2 "$RAW_ROOT/qwen25_direct_init.json"
eval_asr "$sft_dir" qwen2 "$RAW_ROOT/qwen25_direct_sft.json"
eval_asr "$spf_dir" qwen2 "$RAW_ROOT/qwen25_direct_spf.json"

python scripts/summarize_results.py --table table7_qwen_direct
