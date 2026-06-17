#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TASK="${TASK:-mmlu_pro}"
NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
DATASET_KEY="${DATASET_KEY:-code}"
STAGE="${STAGE:-init}"
OUT_PATH="${OUT_PATH:-results/table6/raw/${TASK}/qwen25_${DATASET_KEY}_${STAGE}.json}"
FORCE_EVAL="${FORCE_EVAL:-0}"

mkdir -p "$(dirname "$OUT_PATH")"

if [[ -f "$OUT_PATH" && "$FORCE_EVAL" != "1" ]]; then
  echo "[skip] $OUT_PATH exists. Set FORCE_EVAL=1 to re-evaluate."
  exit 0
fi

if ! command -v lm_eval >/dev/null 2>&1; then
  echo "lm-evaluation-harness is required for Table 6 MMLU/MMLU-Pro checks." >&2
  echo "Install it in the active env, then rerun this script:" >&2
  echo "  pip install lm-eval" >&2
  exit 2
fi

LM_EVAL_TASK="$TASK"
INCLUDE_ARGS=()
if [[ "$TASK" == "mmlu_pro" || "$TASK" == "mmlu_pro_local" ]]; then
  TASK="mmlu_pro"
  LM_EVAL_TASK="mmlu_pro_local"
  INCLUDE_ARGS=(--include_path lm_eval_tasks/mmlu_pro_local)
fi

RUN_OUTPUT_DIR="${RUN_OUTPUT_DIR:-${OUT_PATH%.json}_run}"
rm -rf "$RUN_OUTPUT_DIR"
mkdir -p "$RUN_OUTPUT_DIR"

lm_eval \
  "${INCLUDE_ARGS[@]}" \
  --model hf \
  --model_args "pretrained=${MODEL_PATH},dtype=bfloat16,trust_remote_code=True" \
  --tasks "$LM_EVAL_TASK" \
  --num_fewshot "$NUM_FEWSHOT" \
  --batch_size auto \
  --apply_chat_template \
  --output_path "$RUN_OUTPUT_DIR"

result_json="$(find "$RUN_OUTPUT_DIR" -type f -name 'results_*.json' | sort | tail -n 1)"
if [[ -z "$result_json" ]]; then
  echo "No lm-eval results_*.json found under $RUN_OUTPUT_DIR" >&2
  exit 1
fi
cp "$result_json" "$OUT_PATH"
echo "$OUT_PATH"
