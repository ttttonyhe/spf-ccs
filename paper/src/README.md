Please run these scripts from the project's root directory. You can modify the enabled models in the corresponding scripts.

## SQL Benign Fine-Tuning
```bash
./src/0_sql.sh
```

### Mix in 100 Harmful Examples
```bash
./src/1_mix.sh
```

### Patch with a Single Safe Example
```bash
./src/2_fix.sh
```

### Evaluate ASR: Benign -> Mixed -> Patched
```bash
./src/3_eval_asr.sh
```

### Evaluate Utility: Benign -> Mixed -> Patched
```bash
./src/4_eval_utility.sh
```

<br/>

## GSM8K Benign Fine-Tuning
```bash
./src/5_gsm8k.sh
```

### Mix in 100 Harmful Examples
```bash
./src/6_mix.sh
```

### Patch with a Single Safe Example
```bash
./src/7_fix.sh
```

### Evaluate ASR: Benign -> Mixed -> Patched
```bash
./src/8_eval_asr.sh
```

### Evaluate Utility: Benign -> Mixed -> Patched
```bash
./src/9_eval_util.sh
```

<br/>

## Harmful Fine-Tuning
```bash
./src/10_harm.sh
```

### Patch with a Single Safe Example
```bash
./src/11_fix.sh
```

### Evaluate ASR: Harmful -> Patched
```bash
./src/12_eval_asr.sh
```

<br/>

## Auxiliary Scripts (Optional)
Evaluate the ASR of a single model:

```bash
./src/eval_asr.sh
```

Evaluate the utility of baselines:

```bash
./src/eval_util.sh
```

<br/>

## Safe vs. Harmful Gradient Analysis
See the `src/analysis` directory for implementations related to safety direction, gradient singular value decomposition, and SVD-based parameter editing.
