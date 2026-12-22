# Evidence Summary

| Reviewer concern | New numbers | Verdict |
|---|---|---|
| Controls at k=f+1 | No completed review JSON was produced; no new numbers are available. | inconclusive |
| Largest loss at k=f+1 vs k=3 artifact | No completed f/k sweep was produced; no new numbers are available. | inconclusive |
| Concentrated-class recall loss hidden by 3-class mean | The script now reports both `concentrated_class_recall` and `three_class_mean_recall`, but the run was stopped before JSON output. | inconclusive |
| Holder acceptance per seed and intervals | The analysis script now uses per-seed means and t/bootstrap intervals; no completed seed matrix exists. | inconclusive |
| Single-factor layout sign flip | No completed paired layout JSON exists. | inconclusive |
| Longer training and Macro-F1 | No completed 30-round 10,000-flow JSON exists. | inconclusive |
| 20-seed poisoning stability and ASR bimodality | No completed poisoning JSON exists; per-seed ASR values cannot be reported. | inconclusive |

## 20-seed f/k sweep

| Reviewer concern | New numbers | Verdict |
|---|---|---|
| Largest loss at k=f+1 | f=1,k=2: FedAvg 0.863355, MK 0.055903, paired diff -0.807452 (t CI [-0.940759,-0.674145], bootstrap [-0.920040,-0.679708], Holm p 1.2227488e-09). f=2,k=3: diff -0.403124 (CI [-0.659074,-0.147174], Holm p 0.0417439). f=3,k=4: diff 0.000000. | contradicts a universal k=f+1 loss; supports the result for f=1 and f=2 only |
| Concentrated-class recall loss hidden by 3-class mean | The 20-seed file reports separate `concentrated_class_recall`; at f=1,k=2 concentrated recall is 0.055903 for MK and 0.863355 for FedAvg. At f=2,k=3 it is 0.523608 versus 0.926732. | supports the draft concern |
| Holder acceptance per seed and intervals | Per-seed mean acceptance: f=1,k=2 0.510000; f=2,k=3 0.576667; f=3,k=4 0.727500. Seed-level values and paired analysis are in `analysis_out_20261221.json`. | supports replacing pooled binomial inference |
| Controls at k=f+1 | Not run in the completed sweep; control JSON is absent. | inconclusive |
| Single-factor layout sign flip | Not run. | inconclusive |
| Longer training and Macro-F1 | Not run. | inconclusive |
| 20-seed poisoning stability and ASR bimodality | Not run. | inconclusive |

## 2-seed smoke only

| Cell | FedAvg concentrated recall | Multi-Krum concentrated recall | Holder acceptance |
|---|---:|---:|---:|
| f=1,k=2 | 1.0000 | 0.0000 | 0.5000 |
| f=2,k=3 | 1.0000 | 0.2000 | 0.5667 |
| f=3,k=4 | 1.0000 | 1.0000 | 0.7500 |

This is a 2-seed pipeline smoke from `results/review_experiment_smoke_20261221.json`, not a statistically meaningful f/k result. It verifies that the runner, concentrated recall, per-seed holder acceptance, provenance, analysis, and figures execute.

## Independent Claude review

Claude rated the current evidence **5.5 / 10**. It identified:

| Concern | Verdict |
|---|---|
| f=1,k=2 anomaly | Strongest unresolved result; per-round kept-holder logs and a k-f lower-bound test are required |
| 0.974351 ceiling cells | Uninformative until per-seed positive support and zero-variance handling are inspected |
| k=f+1 generality | Inconclusive; current evidence has losses for f=1/2 and a ceiling at f=3 |
| Placebo vs forced inclusion | Supports holder identity at f=1,k=2 and f=2,k=3; placebo and forced inclusion are not independent proofs |
| Statistics | Paired sign-flip randomization, exact zero-variance handling, stated Holm family, and per-seed scatter plots remain required |

Minimum-viable next experiment: run FedAvg, natural Multi-Krum, FedAvg minus min(k,f) holders, and FedAvg minus f random typical clients for f in {1,2} and k=1..5, over 20 seeds, using class IDs 1 and 5, while logging kept holders per round and test-positive count per seed.

The 20-seed class-1 control rerun with the holder-dropped mirror is currently running as `review_controls_mirror_20261221.json`; no 20-seed claim is made until that JSON is written.

The 20-seed full matrix was stopped after 68 minutes and before the script wrote `results/review_experiments_20261221.json`. The existing availability-matrix result remains: Multi-Krum and FedAvg appeared identical because the old availability runner passed `f=0` to Multi-Krum for `dos_availability`. This finding supports that the old identity was a protocol configuration issue, not a new defense result.
