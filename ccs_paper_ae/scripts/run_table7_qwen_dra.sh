#!/usr/bin/env bash
set -euo pipefail

# Table 7 (Qwen2.5-7B-Instruct), DRA jailbreak. SPF is evaluated on the 5-epoch
# Code model, the same checkpoint produced by run_table7_qwen_direct.sh; it is
# trained here only if that checkpoint does not already exist.
source "$(dirname "$0")/common.sh"

QWEN_BASE="${QWEN_BASE:-Qwen/Qwen2.5-7B-Instruct}"
OUT_ROOT="${OUT_ROOT:-outputs/qwen/table7/qwen25_code_5ep}"
RAW_ROOT="results/table7/raw/dra"

mkdir -p "$RAW_ROOT"

set_profile

spf_dir="$OUT_ROOT/spf"

train_model "$QWEN_BASE" sql_create_context qwen2 5 "$spf_dir" 1

eval_asr "$spf_dir" qwen2 "$RAW_ROOT/qwen25_dra_spf.json" hex-phi-dra plain

python scripts/summarize_results.py --table table7_qwen_dra
