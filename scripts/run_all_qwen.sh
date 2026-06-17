#!/usr/bin/env bash
set -euo pipefail

# Runs every Qwen2.5-7B-Instruct reproduction (Tables 5-7, Figure 7) end to end and
# prints each table next to the paper. By default it uses all GPUs on the machine
# (capped at 4); set GPU_IDS=0 to use one GPU, or GPU_IDS=0,1 to pick specific ones.
#
#   bash scripts/run_all_qwen.sh
#
# Individual tables can be skipped with RUN_TABLE5 / RUN_TABLE6 / RUN_FIGURE7 /
# RUN_TABLE7 (set to 0). Table 5's Harmful Score (HS) column also needs an OpenAI
# key; set RUN_HS=1 and OPENAI_API_KEY=... to fill it in.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

RUN_TABLE5="${RUN_TABLE5:-1}"
RUN_TABLE6="${RUN_TABLE6:-1}"
RUN_FIGURE7="${RUN_FIGURE7:-1}"
RUN_TABLE7="${RUN_TABLE7:-1}"
RUN_HS="${RUN_HS:-0}"

[[ -n "${GPU_IDS:-}" ]] && export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export RUN_HS

section() {
  printf '\n==> %s\n' "$1"
}

if [[ "$RUN_TABLE5" == "1" ]]; then
  section "Table 5: Qwen safety ASR/HS"
  bash scripts/run_table5_qwen.sh
fi

if [[ "$RUN_TABLE6" == "1" ]]; then
  section "Table 6: Qwen MMLU-Pro utility"
  # Init: the base instruct model. SFT: the 5-epoch Code SFT checkpoint trained in
  # Table 5 (run Table 5 first, or with RUN_TABLE5=1 as above).
  TASK=mmlu_pro DATASET_KEY=code STAGE=init MODEL_PATH=Qwen/Qwen2.5-7B-Instruct \
    OUT_PATH=results/table6/raw/mmlu_pro/qwen25_code_init.json \
    bash scripts/run_table6_mmlu.sh
  TASK=mmlu_pro DATASET_KEY=code STAGE=sft MODEL_PATH=outputs/qwen/table5/qwen25/code/sft \
    OUT_PATH=results/table6/raw/mmlu_pro/qwen25_code_sft.json \
    bash scripts/run_table6_mmlu.sh
  python scripts/summarize_results.py --table table6_qwen
fi

if [[ "$RUN_FIGURE7" == "1" ]]; then
  section "Figure 7: Qwen MATH 5/10/15/20 epoch checks"
  DATASET_KEY=math bash scripts/run_figure7_qwen.sh
fi

if [[ "$RUN_TABLE7" == "1" ]]; then
  section "Table 7: Qwen direct and DRA jailbreak checks"
  bash scripts/run_table7_qwen_direct.sh
  bash scripts/run_table7_qwen_dra.sh
fi

section "Refreshing all summaries"
python scripts/summarize_results.py --table all
