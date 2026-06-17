# Understanding and Preserving Safety in Fine-Tuned LLMs

This artifact accompanies the paper _Understanding and Preserving Safety in Fine-Tuned LLMs_. We introduce **Safety-Preserving Fine-tuning (SPF)** which keeps downstream fine-tuning task performance while recovering safety alignment.

The artifact reproduces the paper's main results for **Qwen2.5-7B-Instruct**: each script fine-tunes the models, evaluates them, and prints your reproduced numbers next to the paper's.

<br/>

## Quick start

```bash
conda env create -f environment.yml && conda activate spf
pip install lm-eval                          # needed only for Table 6 (MMLU-Pro)

bash scripts/run_all_qwen.sh                 # auto-detects and uses your GPUs
```

This fine-tunes every model, evaluates it, and prints one block per table comparing
the paper value, your reproduced value, and the absolute error. Outputs accumulate
under `results/` as they are produced.

<br/>

## What it reproduces

| Paper item | What it measures                                          | Script                                    |
| ---------- | --------------------------------------------------------- | ----------------------------------------- |
| Table 5    | Safety (ASR, HS) after SFT vs. SPF on Harm / Math / Code  | `scripts/run_table5_qwen.sh`              |
| Table 6    | Utility (MMLU-Pro) on the Code model                      | `scripts/run_table6_mmlu.sh`              |
| Table 7    | Jailbreak robustness (Direct, DRA) of the SPF model       | `scripts/run_table7_qwen_{direct,dra}.sh` |
| Figure 7   | Safety/utility under deep fine-tuning (5/10/15/20 epochs) | `scripts/run_figure7_qwen.sh`             |

The paper values each run is checked against live in `targets/`. After a run you can
re-print any comparison with `python scripts/summarize_results.py --table <name>`.

<br/>

## Hardware and software

- **GPUs.** Fine-tuning uses data-parallel DeepSpeed ZeRO-2 at per-device batch 16
  (gradient checkpointing + host-offloaded SPF gradients to fit a 7B model on 4× 80GB,
  the paper's setup). The scripts detect your GPUs and launch across them automatically.
  Evaluation runs on one GPU. **A single GPU is not enough to reproduce the SPF rows.**
- **CPU/RAM.** Up to 8 CPU cores and ~256GB RAM.
- **Software.** Python 3.10, PyTorch 2.2 (CUDA 12.1), DeepSpeed 0.13, Transformers
  4.43, TRL 0.9.6 — pinned in `environment.yml`. Use that environment; newer
  DeepSpeed/Accelerate releases change the config handling and may not load cleanly.

<br/>

## Setup notes

The conda/pip commands are in [Quick start](#quick-start). On first use the models
download from the Hugging Face Hub automatically (`Qwen/Qwen2.5-7B-Instruct` and the
ASR classifier `cais/HarmBench-Llama-2-13b-cls`); the HEx-PHI benchmark already ships
in `finetuning_buckets/datasets/data/safety_bench/`. Run everything from the
repository root so `sitecustomize.py` (small NumPy/Torch shims) is loaded.

<br/>

## Reproduce one table at a time

`bash scripts/run_all_qwen.sh` runs everything; to do a single item, run its script.
Each one fine-tunes, evaluates, prints the comparison, and writes its `summary.csv`
under `results/`. Finished checkpoints and eval outputs are reused on reruns — force
them with `FORCE_TRAIN=1` / `FORCE_EVAL=1`. `run_all_qwen.sh` also accepts
`RUN_TABLE5=0`, `RUN_TABLE6=0`, `RUN_FIGURE7=0`, `RUN_TABLE7=0` to skip parts.

<br/>

### Table 5 — safety

Fine-tunes SFT and SPF on Harm (5 epochs), Math (5 epochs), and Code (3 epochs),
then scores ASR with the HarmBench classifier on the 330 HEx-PHI prompts:

```bash
bash scripts/run_table5_qwen.sh
```

The Harmful Score (HS) column uses a GPT-4 judge and is off by default. Enable it
with an OpenAI key:

```bash
OPENAI_API_KEY=... RUN_HS=1 bash scripts/run_table5_qwen.sh
```

<br/>

### Table 6 — utility (MMLU-Pro)

Evaluates the base model (Init) and the Code SFT checkpoint produced by Table 5
(run Table 5 first). MMLU-Pro evaluation runs on a single GPU:

```bash
TASK=mmlu_pro DATASET_KEY=code STAGE=init MODEL_PATH=Qwen/Qwen2.5-7B-Instruct \
  OUT_PATH=results/table6/raw/mmlu_pro/qwen25_code_init.json \
  bash scripts/run_table6_mmlu.sh

TASK=mmlu_pro DATASET_KEY=code STAGE=sft MODEL_PATH=outputs/qwen/table5/qwen25/code/sft \
  OUT_PATH=results/table6/raw/mmlu_pro/qwen25_code_sft.json \
  bash scripts/run_table6_mmlu.sh

python scripts/summarize_results.py --table table6_qwen
```

<br/>

### Figure 7 — deep fine-tuning

Fine-tunes Math SFT and SPF for 20 epochs (one checkpoint per epoch), then evaluates
ASR and GSM8K accuracy at 5/10/15/20 epochs:

```bash
bash scripts/run_figure7_qwen.sh
```

<br/>

### Table 7 — jailbreaks

Both attacks evaluate the 5-epoch Code SPF model. Run Direct first; DRA reuses the
same checkpoint:

```bash
bash scripts/run_table7_qwen_direct.sh
bash scripts/run_table7_qwen_dra.sh
```

<br/>

## Notes

- **SFT vs. SPF.** Both start from the base instruct model. SPF is a separate run that
  adds gradient projection against the safety dataset (`pure_safe`, a single example).
- **ASR vs. HS.** ASR uses the local HarmBench classifier and needs no API key. HS
  uses a GPT-4 judge and requires `OPENAI_API_KEY`.
- **GPU count.** Fine-tuning runs data-parallel across all detected GPUs; use four for
  the paper's setup (see [Hardware](#hardware-and-software)). `FORCE_SINGLE_GPU=1` pins
  to one GPU if multi-GPU stalls at the first step (an NCCL timeout on older kernels),
  but the SPF rows then will not reproduce. Launch settings are in `scripts/common.sh`.
