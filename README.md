# Federated Intrusion Detection System for 6G Edge Networks (FL-IDS)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A federated intrusion-detection research repository for 6G edge-network experiments. Earlier work proposed a **Class-Aware Trust Defense (`ClassAwareTrustDefense`)** combining **Verified Clean Root Subspace Projection ($Q$-Projection)** with class-conditional trust alignment; that implementation is not present in the current checkout.

Historical result files report near-zero additive-backdoor ASR ($\text{ASR} \le 0.004$) on multiclass 6G NetFlow traffic. Those results are not reproducible from the current source tree and should not be interpreted as a verified current-checkout defense result.

**Current-checkout status (2026-12-23):** The `ClassAwareTrustDefense` implementation and its three-dataset, 20-seed benchmark runner are absent from this checkout; they were removed in commit `0e17a71`. The historical result JSON still exists, but those tables cannot be regenerated from the current source tree. The reviewer experiment studies Multi-Krum's effect on rare-class client participation and includes a limited simulated trigger-poisoning comparison; it does not evaluate the proposed Q-Projection defense or establish broad robustness under active poisoning. The saved full run is [results/review_experiments_all.json](results/review_experiments_all.json), generated from code commit `5305fda`; reproduce it only after confirming the dataset hash and runner revision in its provenance. Its longer-training results do not reproduce the main short-run FedAvg/Multi-Krum recall gap. See [scripts/README.md](scripts/README.md) for dataset setup and cross-platform commands. Treat the historical tables below as archival results.

### Confirmed current evidence

- At `f=2, k=2` over 20 seeds and 2,500 flows per run, natural Multi-Krum
  recall for the concentrated rare class was `0.0000`, compared with `0.8634`
  for FedAvg.
- Forcing every holder into the Multi-Krum selection raised recall to
  `0.9744`; holding out the rare-class clients from FedAvg returned recall to
  `0.0000`. This supports the exclusion mechanism for that short IID setup.
- The effect weakened or disappeared in longer training: at 10,000 flows and
  30 rounds, FedAvg and Multi-Krum both had zero recall at `k=1` and `k=2`,
  while both reached `0.9905` at `k=5`.
- The Dirichlet layout did not show a significant paired change. Concentrating
  three rare classes instead of one reduced mean concentrated recall to
  `0.0333`.
- In the limited five-round poisoning run, mean ASR was `0.3533` for
  Multi-Krum versus `0.9066` for FedAvg, but this run uses simulated trigger
  backdoors and should not be presented as a general defense result.

These numbers come from [results/review_experiments_all.json](results/review_experiments_all.json).
The committed analysis artifact is
[paper/analysis.py](paper/analysis.py); no manuscript conclusion should omit
the longer-training and layout limitations above.
The metric-by-metric reviewer scorecard and prioritized evidence gaps are in
[paper/EVIDENCE_SUMMARY.md](paper/EVIDENCE_SUMMARY.md).

---

## Archived Proposed Defense (Not in Current Checkout)

1. **Verified Clean Root Subspace Projection ($Q$-Projection)**:
   - A clean server root set $D_r$ ($n=150$) is used to compute the unconditioned root gradient $g_0$ and class-conditional anchor gradients $\{g_c\}$.
   - We construct an orthonormal basis $Q \in \mathbb{R}^{d \times k}$ ($k \le C+1$) via thin QR decomposition on $M = [g_0, g_1, \dots, g_C]$.
   - Client parameter updates $\Delta w_i$ are projected onto $Q$: $\widetilde{\Delta w}_i = Q (Q^T \Delta w_i)$. Any additive trigger perturbations orthogonal to clean flow dynamics satisfy $Q^T \delta_{\text{trigger}} = 0$, suppressing backdoor dimensions.
   - **Advantage over Distance Filters**: Unlike Multi-Krum, which requires an exact prior bound on the number of compromised edge nodes $f$, $Q$-projection is client-count agnostic.

2. **Class-Aware Trust Alignment & Adaptive Clipping**:
   - Directional trust alignment is evaluated class-by-class against clean server anchors, rather than computing a monolithic parameter-wide cosine similarity.
   - Multi-tier gradient norm clipping ($\|g\|_2 \le 3.0$) and coordinate-wise trimmed outlier bounding prevent high-norm Byzantine poisoning.

3. **Strict Leakage-Free Preprocessing**:
   - Implements `LeakageFreePreprocessor`: all feature standardizations ($\mu, \sigma$) are computed strictly on local training folds, preventing data leakage across client-server boundaries.

4. **Seed-Level Rigorous Statistical Protocol**:
   - Evaluated across 20 fresh random seeds (`3001`–`3020`).
   - Uses paired Student's $t$-test (`scipy.stats.ttest_rel`), Wilcoxon signed-rank test (`scipy.stats.wilcoxon`), and sample standard deviations ($\text{ddof}=1$).

---

## Archived Proposed-Defense Benchmark

The benchmark evaluates the defense across **3 Datasets**, **20 Fresh Random Seeds** (`3001`–`3020`), **6 State-of-the-Art Baselines**, and **4 Component Ablations**:

### Evaluated Datasets
1. **NF-ToN-IoT-Multiclass**: Real NetFlow v2 traffic, 10 classes, 41 features. Contains an average of 56.3 test samples across the 3 minority classes (~18.8 samples/rare class).
2. **NF-ToN-IoT-Binary**: Real NetFlow v2 traffic, 2 classes (Benign vs. Attack), 41 features (mean rare test $N = 588.5$).
3. **Synthetic-NetFlow-Multiclass**: 40 synthetic NetFlow features simulating high-velocity 6G edge flows under Dirichlet non-IID class imbalance ($\alpha=0.3$).

### Evaluated Aggregators & Baselines
- **Standard**: `FedAvg` (McMahan et al.)
- **Distance-Based**: `MultiKrum` (Blanchard et al., parameterized with true $f=2$)
- **Coordinate-Wise**: `TrimmedMean` (Yin et al., $\beta=0.2$)
- **Diversity / Sybil-Resistant**: `FoolsGold` (Fung et al.)
- **Trust-Based**: `FLTrust` (Cao et al.)
- **Reputation-Based**: `RepGuard` (Xu et al.)
- **Proposed**: `ClassAwareTrustDefense` (Ours with Clean Root Subspace Projection)

---

## Historical Results (20 Seeds $\times$ 3 Datasets; Not Reproduced Here)

All values report empirical **mean $\pm$ sample standard deviation** across 20 independent seeds (`3001`–`3020`). Statistical tests are two-sided seed-level paired comparisons against the Proposed defense.

### Table 1: Main Defense Benchmark (Backdoor ASR & Benign Utility)

| Dataset | Aggregator / Defense | Backdoor ASR $\downarrow$ | Test Accuracy $\uparrow$ | Rare Recall $\uparrow$ | Paired Diff ($\Delta_{\text{ASR}}$) | Wilcoxon $p$-val |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NF-ToN-IoT-Multiclass**<br>(10 classes, 41 features)<br>(Rare test $N \approx 56.3$ total) | **Proposed (Ours)** | **0.0037 $\pm$ 0.0092** | 49.29% | 7.74% | — | — |
| | `FedAvg` | 0.6807 $\pm$ 0.4455 | 58.23% | 15.40% | -0.6770 | $3.80e-04$ |
| | `MultiKrum` ($f=2$) | 0.0065 $\pm$ 0.0200 | 54.26% | 7.24% | -0.0028 | 0.4631 |
| | `TrimmedMean` | 0.5784 $\pm$ 0.3448 | 59.16% | 10.31% | -0.5748 | $1.91e-06$ |
| | `FoolsGold` | 0.8346 $\pm$ 0.3364 | 56.93% | 22.01% | -0.8309 | $9.18e-05$ |
| | `FLTrust` | 0.3417 $\pm$ 0.3339 | 55.77% | 23.21% | -0.3380 | $3.42e-04$ |
| | `RepGuard` | 0.4454 $\pm$ 0.4022 | 58.21% | 14.93% | -0.4417 | $2.33e-04$ |
| **NF-ToN-IoT-Binary**<br>(2 classes, 41 features)<br>(Rare test $N = 588.5$) | **Proposed (Ours)** | **0.3208 $\pm$ 0.4338** | 69.10% | 75.63% | — | — |
| | `FedAvg` | 0.5155 $\pm$ 0.4753 | 88.17% | 99.23% | -0.1948 | 0.4074 |
| | `MultiKrum` ($f=2$) | 0.5081 $\pm$ 0.3867 | 88.01% | 92.09% | -0.1873 | 0.0707 |
| | `TrimmedMean` | 0.8059 $\pm$ 0.3277 | 88.43% | 93.39% | -0.4852 | $2.23e-03$ |
| | `FoolsGold` | 0.9226 $\pm$ 0.1395 | 90.93% | 96.11% | -0.6018 | $2.10e-04$ |
| | `FLTrust` | 0.6261 $\pm$ 0.4711 | 66.50% | 65.86% | -0.3053 | $8.25e-03$ |
| | `RepGuard` | 0.6965 $\pm$ 0.3686 | 87.42% | 92.37% | -0.3758 | 0.0126 |
| **Synthetic-NetFlow-Multiclass**<br>(10 classes, 40 features) | **Proposed (Ours)** | **0.0000 $\pm$ 0.0000** | 68.09% | 0.00% | — | — |
| | `FedAvg` | 0.2914 $\pm$ 0.4350 | 79.98% | 0.00% | -0.2914 | 0.0180 |
| | `MultiKrum` ($f=2$) | 0.0060 $\pm$ 0.0264 | 75.24% | 0.00% | -0.0060 | 0.1797 |
| | `TrimmedMean` | 0.1124 $\pm$ 0.2734 | 80.65% | 0.00% | -0.1124 | 0.0180 |
| | `FoolsGold` | 0.6253 $\pm$ 0.4438 | 80.67% | 0.00% | -0.6253 | $4.36e-04$ |
| | `FLTrust` | 0.0007 $\pm$ 0.0031 | 67.16% | 0.00% | -0.0007 | 0.3173 |
| | `RepGuard` | 0.1254 $\pm$ 0.2486 | 80.53% | 0.00% | -0.1254 | $3.35e-03$ |

---

### Table 2: 4-Arm Component Ablations of Proposed Defense

| Dataset | Ablation Variant | Backdoor ASR $\downarrow$ | Test Accuracy $\uparrow$ | Rare Recall $\uparrow$ | Causal Insight |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NF-ToN-IoT-Multiclass** | **Full Proposed Defense** | **0.0037 $\pm$ 0.0092** | **49.29%** | **7.74%** | Full subspace projection + class-aware alignment |
| | w/o Subspace Projection | 0.3872 $\pm$ 0.2989 | 57.68% | 8.55% | Backdoor ASR surges; confirms projection neutralizes triggers |
| | w/o Class-Aware Alignment | 0.0211 $\pm$ 0.0374 | 40.34% | 41.47% | Overall accuracy collapses without class anchors |
| | w/o Adaptive Clipping | 0.0039 $\pm$ 0.0097 | 49.40% | 7.95% | Minor effect when subspace projection is active |
| | w/o Root Norm | 0.0019 $\pm$ 0.0058 | 51.54% | 4.08% | Minor calibration adjustment |
| **NF-ToN-IoT-Binary** | **Full Proposed Defense** | **0.3208 $\pm$ 0.4338** | **69.10%** | **75.63%** | Subspace rank $\le 2$ constrains linear trigger separation |
| | w/o Subspace Projection | 0.7323 $\pm$ 0.3069 | 87.96% | 90.53% | Backdoor ASR surges to > 0.73 without projection |
| | w/o Class-Aware Alignment | 0.7369 $\pm$ 0.4378 | 39.76% | 32.65% | Severe collapse in binary utility |
| | w/o Adaptive Clipping | 0.3237 $\pm$ 0.4394 | 66.52% | 72.99% | Moderate gradient bounding effect |
| | w/o Root Norm | 0.1638 $\pm$ 0.2617 | 85.63% | 91.62% | Root norm scaling is over-restrictive in binary setting |
| **Synthetic-NetFlow-Multiclass** | **Full Proposed Defense** | **0.0000 $\pm$ 0.0000** | **68.09%** | **0.00%** | Complete trigger eradication (ASR = 0.0000) |
| | w/o Subspace Projection | 0.0595 $\pm$ 0.1875 | 84.71% | 0.00% | Backdoor activates without root projection |
| | w/o Class-Aware Alignment | 0.0062 $\pm$ 0.0192 | 37.65% | 14.17% | Accuracy collapses without class anchors |
| | w/o Adaptive Clipping | 0.0000 $\pm$ 0.0000 | 68.09% | 0.00% | Complete trigger suppression preserved |
| | w/o Root Norm | 0.0000 $\pm$ 0.0000 | 70.34% | 0.00% | Complete trigger suppression preserved |

---

## Historical Claims and Discussion (Archived Results)

### 1. Multiclass Trigger Neutralization vs. Binary Limitations
- **Multiclass**: On `NF-ToN-IoT-Multiclass` and `Synthetic-NetFlow`, $Q$-projection suppresses ASR to $\mathbf{\le 0.004}$, outperforming `FedAvg` ($0.681$), `FoolsGold` ($0.835$), `TrimmedMean` ($0.578$), and `FLTrust` ($0.342$).
- **Binary**: On `NF-ToN-IoT-Binary`, ASR is **$0.321 \pm 0.423$**, which fails the $\le 0.20$ criterion and does not achieve statistical significance over FedAvg ($p=0.41$). In a binary setting, the server basis $Q$ has rank $\le 2$, causing substantial subspace overlap between benign attack-detection gradients and trigger perturbations.

### 2. The Benign Utility Tax
- Constraining client updates to an orthonormal basis of at most $C+1 = 11$ server directions imposes an inherent utility cost:
  - Multiclass accuracy is **$49.29\%$** compared to $58.23\%$ for FedAvg and $54.26\%$ for MultiKrum.
  - Rare-class recall is **$7.74\%$** compared to $15.40\%$ for FedAvg.
- This represents a fundamental trade-off: strong backdoor suppression via geometric projection restricts parameter degrees of freedom for edge models.

### 3. Comparison with Multi-Krum
- `MultiKrum` achieves similar multiclass ASR ($0.0065 \pm 0.0200$) with higher benign accuracy ($54.26\%$) when provided with the **exact ground-truth attacker count ($f=2$)**.
- However, Multi-Krum is vulnerable to misparameterization of $f$. $Q$-projection operates **without prior knowledge of attacker count $f$**, providing robustness in dynamic edge deployments where the number of compromised nodes is unknown.

### 4. Clean Control Baseline (Trigger Neutralization Proof)
- Evaluating an unattacked model (`FedAvg` trained strictly on unpoisoned, clean clients) against triggered test flows isolates baseline trigger collision rates:
  - **Synthetic-NetFlow-Multiclass**: **$0.0000 \pm 0.0000$ ($0.00\%$)** clean trigger activation.
  - **NF-ToN-IoT-Multiclass**: **$0.0007 \pm 0.0018$ ($0.07\%$)** clean trigger activation.
  - **NF-ToN-IoT-Binary**: **$0.2077 \pm 0.3129$ ($20.77\%$)** baseline trigger false-positive rate.
- **Metric scope:** `compute_backdoor_asr` counts only triggered test rows whose true class is not the target and reports the share predicted as the target. These clean-control values measure target collisions on triggered non-target inputs, not false positives on untriggered clean traffic. The values above are present in the saved `proposed_defense_benchmark_3datasets_20seeds.json`; they were not regenerated in this CR-SAC change.
- This demonstrates that in multiclass settings, the baseline ASR of $68.07\%$ in poisoned `FedAvg` is an active backdoor artifact, and the $0.0037$ ASR achieved by the Proposed Defense reflects genuine trigger neutralization down to the clean control floor. In binary settings, the higher clean baseline ($20.77\%$) highlights feature collision under restricted dimensional degrees of freedom.

---

## 🛠️ Repository Structure

```text
fl-ids/
├── fl_ids/
│   ├── attacks/               # Poisoning and evasion attack modules
│   │   ├── backdoor.py        # Additive & boosted NetFlow backdoor attacks
│   │   ├── labelflip.py       # Source-target label flip attack
│   │   ├── mimicry.py         # Atypical minority class mimicry attack
│   │   └── signflip.py        # Byzantine sign-inversion attack
│   ├── data/                  # Data loaders, partitioners, and preprocessors
│   │   ├── canary.py          # Data leakage verification canary
│   │   ├── nftoniot.py        # Real-world NF-ToN-IoT-V2 dataset loader
│   │   ├── partitioner.py     # Dirichlet non-IID partitioner (alpha=0.3)
│   │   ├── preprocessor.py    # Strict fit-on-train leak-free preprocessor
│   │   └── synthetic.py       # Controlled synthetic NetFlow generator
│   ├── defense/               # Federated aggregation defenses
│   │   ├── coordinate_filters.py # TrimmedMean and CoordinateMedian
│   │   ├── distance_filters.py   # MultiKrum and FoolsGold
│   │   ├── novel_defense.py      # ClassAwareTrustDefense (Proposed)
│   │   └── trust_filters.py      # FLTrust and RepGuard
│   ├── federation/            # FL simulation engine
│   │   ├── client.py          # FederatedClient with local training
│   │   ├── server.py          # FederatedServer with root evaluation
│   │   └── simulator.py       # Orchestrator with round-by-round metrics
│   └── models/                # Deep learning models
│       └── mlp.py             # High-throughput Edge IDS MLP
├── scripts/
│   ├── run_review_experiments.py                   # Current reviewer evidence matrix
│   ├── run_causal_attribution.py                   # Causal attribution interventions
│   └── test_feature_saliency.py                    # Attribution detector test
├── results/                   # Benchmark output JSONs
├── tests/                     # 22 automated unit and integration tests
├── requirements.txt           # Dependencies
└── pyproject.toml             # Build configuration
```

---

## ⚙️ Installation & Setup

1. **Navigate to Repository Root**:
   ```bash
   # From the unzipped artifact or cloned repository root:
   cd fl-ids-6g
   ```

2. **Set up a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

For the current reviewer-focused study, including the NF-ToN-IoT-V2 data
prerequisite and cross-platform run commands, see
[`scripts/README.md`](scripts/README.md).

---

## 🧪 Running Tests & Benchmarks

### 1. Verify Integrity with PyTest
```bash
pytest tests/ -v
```
### 2. Run the Current Reviewer Evidence Matrix

The historical three-dataset proposed-defense runner is not present in this
checkout. To run the current Multi-Krum reviewer experiment, including its
controls, longer-training, and poisoning groups, follow the
[reproduction instructions](scripts/README.md).

---

## Experimental Adaptive-Consensus Candidate

`ParetoAdaptiveConsensusDefense` is an experimental candidate that combines clipped updates, leave-one-out consensus and root-gradient signals, temporal EWMA/CUSUM evidence, and a residual-gated rare-class anchor. These are established research ideas assembled into a candidate; this implementation does not establish scholarly novelty or superiority. The approximate operation count is not an energy measurement. Benchmark energy remains model-estimated, while server aggregation CPU time is measured separately; neither represents measured device power.

`CR-SAC` (`cr_sac`) is a separate experimental hypothesis combining log-norm MAD, classifier-head/body angular and centered residual-Gram scores, an atypical-client shield, bounded anomaly-based rejection, coordinate-wise dominance surgery, per-layer coherence restoration, and alignment-gated momentum. `cr_sac_no_momentum` is registered as a separate ablation. Availability is recorded independently from anomaly decisions. Its `gamma_max` setting caps the final layer restoration multiplier (default 1.25); it is not an increment. No detection, runtime, novelty, or superiority claim is established by implementation or focused tests.

The comprehensive benchmark's `6g_slice_flooding_backdoor` now applies a distinct trigger to the 6G slice-resource telemetry features (indices 37, 38, 39, and 47); it is not a fallback alias for the generic `adaptive_backdoor`. This attack requires the 48-feature 6G NetFlow layout.

The older comprehensive artifact predates CR-SAC, FaCS-FL, and the corrected slice-flooding trigger. The updated implementations were rerun on the same current 19-attack/five-seed matrix; four defenses found only in the older artifact (`class_aware_trust`, `adaptive_catq`, `hybrid_catq`, and `spectral_temporal_catq`) are archival-only and are not part of current matched winner claims.

To compare all registered defenses and attack scenarios over multiple seeds and rounds:

```bash
python scripts/run_6g_comprehensive_benchmark.py --attacks none sign_flip label_flip random_noise backdoor_2sigma backdoor_4sigma adaptive_backdoor subspace_aware_backdoor alie_cohort ipm_cohort minmax_cohort minsum_cohort dba_backdoor 6g_slice_flooding_backdoor rf_ris_jamming_stealth dos_availability sybil_cohort free_rider slow_drift --seeds 5001 5002 5003 5004 5005 --rounds 6
```

For Pareto hyperparameter tuning, use training seeds and representative attacks, then validate the selected configuration on different seeds:

```bash
python scripts/optimize_pareto_defense.py --seeds 5101 5102 5103 --attacks none sign_flip dba_backdoor dos_availability slow_drift --rounds 3 --local-epochs 1 --compressions none
```

The default benchmark uses synthetic 6G data and in-process attack simulations. Inspect its generated JSON and Markdown outputs before making performance claims.

---

## Conformal Attribution Gate (CAG) Research

CAG is the active proposed-method hypothesis; CR-SAC remains an experimental comparator. The first stage tests whether class-conditional input-gradient Gini concentration separates poisoned client models from honest models. Run the predeclared H0 pilot with:

```bash
python scripts/run_cag_h0.py --seeds 101 102 103 104 105 106 107 108 109 110
```

The 10-seed pilot used one fixed dataset sample (data seed 42), with simulation seeds 101–110. The attack score was the maximum class-conditional Gini; the criterion was pooled AUROC ≥ 0.85 for each trigger configuration.

| Trigger configuration | AUROC vs all honest clients | AUROC vs honest atypical clients | H0 |
|---|---:|---:|---|
| Magnitude 2, 3 features | 0.607 | 0.551 | Fail |
| Magnitude 5, 1 feature | 0.488 | 0.408 | Fail |
| Magnitude 5, 3 features | 0.615 | 0.559 | Fail |
| Magnitude 5, 5 features | 0.649 | 0.603 | Fail |

H0 failed all four configurations. At the user's explicit direction, work continued to an exploratory aggregator and matched defense benchmark despite that negative pilot; the benchmark does not reverse or invalidate the H0 result. The pilot itself measures statistic separation, not defense performance, and establishes neither conformal false-rejection control, energy efficiency, novelty, nor superiority. Full settings, seed-level observations, and uncertainty estimates are in `results/cag_h0/h0_results.json`.

The class-wise conformal design has a finite-resolution constraint: with 10 class hypotheses, Holm correction at α=0.05 needs at least 199 exchangeable null models before its smallest possible p-value can cross the first rejection threshold; the 14-class synthetic benchmark requires at least 279. The benchmark used 320 null models. These counts are mathematical resolution minima, not recommended calibration sizes or validity guarantees.

The matched evaluation ran 19 attacks × five seeds for CAG and all ten currently implemented comparators: FedAvg, Trimmed Mean, Coordinate Median, MultiKrum, FoolsGold, FLTrust, RepGuard, CR-SAC, CR-SAC without momentum, and FaCS-FL. CAG had zero strict per-attack wins over the best current baseline for Macro-F1, rare-class recall, ASR minimization, detection F1, availability, modeled energy, or modeled bits/J. Across CAG's 95 cells, descriptive mean Macro-F1 was 0.0707 ± 0.0260 and ASR was 0.3655 ± 0.4819. On the seven trigger/backdoor variants, CAG's mean ASR ranged from 0.9474 to 1.0000; FaCS-FL was lower on each in this run. These simulator results do not establish universal performance or scholarly novelty.

The modeled energy was 0.132164 mJ per trial and modeled bits/J was approximately 3.008 × 10⁹. Neither includes aggregator or null-calibration CPU energy, so these numbers do not demonstrate CAG's energy efficiency. CAG's measured aggregation CPU time averaged 0.6515 seconds per trial with benchmark cache reuse; the 10 cold calibration calls averaged 5.5953 seconds, versus 0.0699 seconds for 85 warm-cache calls. Timing covers `aggregator.aggregate` only.

`dos_availability` omits two of eight client updates in-process, yielding 0.75 availability for all defenses. It generates no network flood and tests no network-level DDoS mitigation. MQTT_Flood and MQTT_Malformed are synthetic labels/features; there is no live MQTT broker/client. The complete comparison and structured results are in [cag_comparative_report.md](./results/cag_full_matrix/cag_comparative_report.md) and [cag_comparative_report.json](./results/cag_full_matrix/cag_comparative_report.json); per-seed records are retained in the three benchmark output folders.

For reproducible sampling from the local NF-ToN-IoT-V2 Parquet, the loader now uses seeded class-stratified reservoir sampling. This is intentionally versioned separately from older cached samples. Existing real-data benchmark artifacts created with the prior file-order sampling must not be compared as if they used the same sampled records; regenerate all compared defenses with the same sampler and seeds.

## Classwise Risk Guard (Research Candidate)

`classwise_risk_guard` applies FaCS-FL, then backtracks its aggregate update through a fixed sequence of scales until empirical cross-entropy on every class represented in the clean server-root set does not increase. The guard does not receive atypical-client labels and does not inspect the test set. It protects only observed clean-root class loss; it cannot detect a backdoor that leaves that loss unchanged, and it has no guarantee for classes absent from the root set. Root-set coverage, measured aggregation cost, and matched attack/seed results must be reported before making any efficacy, efficiency, or novelty claim.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
