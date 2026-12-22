# Reproducibility commands

Run from the repository root with the project virtual environment.

## Existing confirmatory result

```powershell
.\.venv\Scripts\python.exe scripts\run_confirmatory_benchmark.py
```

## Full reviewer evidence matrix

```powershell
.\.venv\Scripts\python.exe scripts\run_review_experiments.py --mode all --seeds 3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015 3016 3017 3018 3019 3020 --output results\review_experiments_all_20261222.json
```

This includes the sweep, controls, single-factor layout, longer-training, and poisoning groups. It is substantially more expensive than the sweep-only target. The output is `results/review_experiments_all_20261222.json`.

## Sweep only

```powershell
.\.venv\Scripts\python.exe scripts\run_review_experiments.py --mode sweep --seeds 3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015 3016 3017 3018 3019 3020 --output results\review_experiments_sweep_20261222.json
```

## 2-seed smoke

```powershell
.\.venv\Scripts\python.exe scripts\run_review_experiments.py --mode sweep --seeds 3001 3002 --samples 2500 --rounds 5 --output results\review_experiment_smoke_20261221.json
```

## Analysis

```powershell
.\.venv\Scripts\python.exe paper\analysis.py --input results\review_experiments_all_20261222.json --output paper\analysis_out_all_20261222.json
```

## Figures

```powershell
.\.venv\Scripts\python.exe paper\make_figs.py --input paper\analysis_out_20261221.json --figdir paper\figs
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```
