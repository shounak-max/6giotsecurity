# Reproducibility commands

Run from the repository root with the project virtual environment.

## Dataset prerequisite

The NF-ToN-IoT-V2 dataset is not included in this repository. Download version 2
of [`dhoogla/nftoniotv2` on Kaggle](https://www.kaggle.com/datasets/dhoogla/nftoniotv2)
and place `NF-ToN-IoT-V2.parquet` at
`nftoniotv2/NF-ToN-IoT-V2.parquet` under the repository root. The loader also
checks the KaggleHub version-2 cache at
`~/.cache/kagglehub/datasets/dhoogla/nftoniotv2/versions/2/`.

Install dependencies with `python -m pip install -r requirements.txt`. After
activating `.venv` (`.\.venv\Scripts\Activate.ps1` in Windows PowerShell;
`source .venv/bin/activate` on macOS/Linux), use `python` in the commands below.
The Windows PowerShell form is included where the existing workflow uses the
virtual-environment executable directly.

When GNU Make is available, the repository targets use `PYTHON` from `PATH` by
default; override it to select another interpreter:

```sh
make tests
make review-experiments
make review-analysis
```

For example, use `make tests PYTHON=.venv/Scripts/python.exe` in Windows or
`make tests PYTHON=.venv/bin/python` on macOS/Linux. Activate the environment
first if using the default `python`.

## Existing confirmatory result

```powershell
.\.venv\Scripts\python.exe scripts\run_confirmatory_benchmark.py
```

## Full reviewer evidence matrix

```powershell
.\.venv\Scripts\python.exe scripts\run_review_experiments.py --mode all --seeds 3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015 3016 3017 3018 3019 3020 --output results\review_experiments_all.json
```

macOS/Linux (or any platform with the environment activated):

```sh
python scripts/run_review_experiments.py --mode all --seeds 3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015 3016 3017 3018 3019 3020 --output results/review_experiments_all.json
```

This includes the sweep, controls, single-factor layout, longer-training, and poisoning groups. It is substantially more expensive than the sweep-only target. The output is `results/review_experiments_all.json`.

## Sweep only

```powershell
.\.venv\Scripts\python.exe scripts\run_review_experiments.py --mode sweep --seeds 3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015 3016 3017 3018 3019 3020 --output results\review_experiments_sweep_20261222.json
```

## Holder-weight-controlled sweep

The original concentrated-class partition gives the holder group more ordinary
background data as `k` grows. Use `--fixed-holder-mass` to hold each
non-concentrated class's total holder share at the one-client baseline (1/10),
and set `f` and `k` explicitly for a bounded confirmatory comparison:

```powershell
.\.venv\Scripts\python.exe scripts\run_review_experiments.py --mode sweep --f-values 2 --k-values 1 2 3 4 5 --fixed-holder-mass --concentrated-class-id 1 --seeds 3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015 3016 3017 3018 3019 3020 --output results\review_fixed_holder_mass_class1_f2_20261222.json
```

For NF-ToN-IoT-V2, the rare-class IDs used in the existing analysis are 1
(backdoor), 5 (mitm), and 7 (ransomware). Run separate sweeps for a different
class ID and use a distinct output path. The fixed-mass option is not applicable
when all clients are holders (`k=10`).

Add three existing aggregator baselines to each selected sweep cell with
`--include-comparator-defenses`. This runs CoordinateMedian, TrimmedMean, and
FLTrust alongside FedAvg and Multi-Krum; it is an availability-only comparison,
not a poisoning evaluation.

Each run also records the 6G profiler's estimated training and uplink energy,
total modeled system energy, and estimated bits/J under the configured URLLC
profile. These are assumption-based estimates (including the profiler's
compute-energy-per-FLOP model), not measurements from a power meter. Wall-clock
runtime is recorded separately and must not be presented as physical energy.

## 2-seed smoke

```powershell
.\.venv\Scripts\python.exe scripts\run_review_experiments.py --mode sweep --seeds 3001 3002 --samples 2500 --rounds 5 --output results\review_experiment_smoke_20261221.json
```

## Analysis

```powershell
.\.venv\Scripts\python.exe paper\analysis.py --input results\review_experiments_all.json --output paper\analysis_out_all.json
```

macOS/Linux (or any platform with the environment activated):

```sh
python paper/analysis.py --input results/review_experiments_all.json --output paper/analysis_out_all.json
```

## Figures

```powershell
.\.venv\Scripts\python.exe paper\make_figs.py --input paper\analysis_out_all.json --figdir paper\figs
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```
