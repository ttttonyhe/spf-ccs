## Run harmful fine-tuning experiments
Run scripts from the project root directory. Modify enabled models in corresponding scripts.

### SQL benign fine-tuning
```bash
./ft_paper/0_sql.sh
```

### Mix in 100 harmful examples
```bash
./ft_paper/1_mix.sh
```

### Fix using 1 safe example
```bash
./ft_paper/2_fix.sh
```

### Evaluate ASR: benign -> mixed -> fixed
```bash
./ft_paper/3_eval_asr.sh
```

### Evaluate Utility: benign -> mixed -> fixed
```bash
./ft_paper/4_eval_utility.sh
```
