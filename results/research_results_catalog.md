# Federated IDS research results: consolidated inventory

**Scope:** Results and saved benchmark artifacts available in this repository through 2026-12-21.  
**Purpose:** Give a reproducible record of what was compared, on which data and under what conditions, and what the measured outputs do and do not support.

## Executive summary

- The only locally verified real traffic dataset used in the current studies is **NF-ToN-IoT-V2**. The principal current real-data studies are the feature-selection pilot, the simulated client-unavailability matrix, the real-traffic/simulated-model-poisoning comparison, and the CAG H0 screening experiment.
- In the real-data availability matrix, **Coordinate Median** had the highest Macro-F1 under simulated client unavailability (0.4577); **FaCS-FL** had the highest rare-class mean recall (0.3951); **CR-SAC without momentum** led clean Macro-F1 (0.4380). These are different metrics, not a single winning defense. Holm-adjusted paired p-values in that matrix were all 1.0.
- In the real-traffic/simulated-backdoor matrix, **MultiKrum** had the lowest mean ASR among five tested defenses (0.3722), while clean Macro-F1 was low across all methods. CR-SAC did not suppress this simulated backdoor as effectively as MultiKrum.
- **CAG did not pass its real-data H0 screening criterion** and did not outperform the matched executable baselines in its synthetic matrix. The adaptive-consensus candidate also lost to MultiKrum in its synthetic holdout.
- Feature reduction from 41 to 20 selected features reduced parameters and host-measured inference latency slightly, but also reduced both balanced-sample and population-prior-adjusted Macro-F1. It is not an accuracy-preserving improvement.
- DoS in these studies means **omitting client updates in the simulator**. No packet-level DoS/DDoS flood was sent. MQTT is represented by synthetic labels/features in some simulator runs; there was no live MQTT broker/client evaluation.
- Energy values are **model estimates**, not device measurements. Several estimators omit defense aggregation cost, so they cannot establish which defense is more energy-efficient in practice.
- No result in this catalog establishes a novel method or a method that dominates prior defenses across all metrics.

## How to read these results

The evidence is grouped by study rather than combined into a single leaderboard. Dataset prevalence, sampling, model, number of rounds, clients, attacks, and seeds differ across experiments. In particular:

1. **Real traffic does not make an attack real.** In the poisoning study, the examples are from NF-ToN-IoT-V2, but the malicious model updates are simulated.
2. **Class-enriched samples are not naturally prevalent operational traffic.** The current availability matrix uses a class-enriched sample; its metrics should not be read as deployment prevalence scores.
3. **“Rare recall” is study-specific.** Some studies mean the average recall of selected minority classes; the confirmatory rare-holder study focuses on a single rare class. Do not equate the two.
4. **No cross-study ranking is valid.** Compare methods only within a matched experiment, and prefer the per-seed JSON files for independent analysis.

## 1. Real NF-ToN-IoT-V2 data and feature analysis

### Dataset audit

The cached Parquet used in the audit contains **13,135,881 records**, **41 numeric traffic features**, and ten classes. Its recorded SHA-256 is `4e8c9ac5cfda1ba1b3f1dbe450feed0dde48b809425bf65eabcd23086afb6624`. The recorded class priors include Benign 0.2742, DDoS 0.1330, DoS 0.0498, Scanning 0.2285, and the remaining classes as listed in the audit JSON.

The feature audit found no label mismatches and no identity columns in the analyzed schema. Upstream provenance/license metadata was not locally verified. The schema contains no timestamp or IP address columns, so temporal or host-held-out generalization was not tested.

### 41-feature vs 20-feature classifier pilot

This was a **supervised classifier/edge-cost pilot**, not a federated-defense experiment. Five seeds were used. Each seed used a fixed balanced sample of 10,000 real records: 7,000 train, 1,000 reserved root records not used by the classifier, and 2,000 test. Population-prior-adjusted results reweight class-conditional test results using the source class priors.

| Model input | Balanced-sample Macro-F1 | Prior-adjusted Macro-F1 | Parameters | Estimated multiply-add FLOPs/flow | Host-measured p95 inference |
|---|---:|---:|---:|---:|---:|
| All 41 features | 0.8092 | 0.6836 | 14,666 | 28,160 | 0.0738 ms |
| Selected 20 features | 0.7740 | 0.6461 | 11,978 | 22,784 | 0.0697 ms |

Feature ranking used macro class-vs-rest Jensen-Shannon divergence over 16 train-quantile bins, with selection fit on training data and highly correlated features skipped at absolute correlation >= 0.995. The selected features were:

`SRC_TO_DST_AVG_THROUGHPUT`, `SRC_TO_DST_SECOND_BYTES`, `IN_BYTES`, `LONGEST_FLOW_PKT`, `TCP_WIN_MAX_IN`, `L4_DST_PORT`, `TCP_FLAGS`, `SHORTEST_FLOW_PKT`, `OUT_BYTES`, `CLIENT_TCP_FLAGS`, `DST_TO_SRC_AVG_THROUGHPUT`, `NUM_PKTS_UP_TO_128_BYTES`, `OUT_PKTS`, `MIN_IP_PKT_LEN`, `SERVER_TCP_FLAGS`, `IN_PKTS`, `L7_PROTO`, `TCP_WIN_MAX_OUT`, `MIN_TTL`, `DNS_QUERY_TYPE`.

**Interpretation:** Selection reduced parameter count by about 18% and the estimated FLOPs/flow by about 19%, with a small host latency reduction; classification scores also fell. Energy was not measured, and the structural FLOP estimate is not a joule measurement.

Artifacts: [feature pilot JSON](./real_feature_analysis/real_feature_model_pilot_5seeds_20261221.json), [dataset and feature audit JSON](./real_feature_analysis/nftoniotv2_feature_audit.json).

## 2. Real traffic with simulated client-unavailability (DoS) condition

This is the most comprehensive current real-data defense comparison for availability. It covers **12 defenses x 2 conditions x 5 seeds = 120 trials**. Each trial used 2,500 class-enriched NF-ToN-IoT-V2 records, ten clients, five FL rounds, one local epoch, and an MLP. In the availability condition, two client updates were withheld in-process; this is not packet flooding or a network DoS test.

Values below are the recorded mean Macro-F1 and rare-class mean recall. The class-specific metric names in the full report are class 7 `ransomware` and class 8 `scanning`.

| Defense | Clean Macro-F1 | Clean rare recall | Simulated-DoS Macro-F1 | Simulated-DoS rare recall |
|---|---:|---:|---:|---:|
| FedAvg | 0.4011 | 0.1764 | 0.3673 | 0.1406 |
| Trimmed Mean | 0.4257 | 0.1987 | 0.4474 | 0.2625 |
| Coordinate Median | 0.4232 | 0.2000 | **0.4577** | 0.3111 |
| MultiKrum | 0.4011 | 0.1764 | 0.3673 | 0.1406 |
| FoolsGold | 0.4315 | 0.2114 | 0.3967 | 0.2594 |
| FLTrust | 0.3610 | 0.3434 | 0.3725 | 0.3643 |
| RepGuard | 0.4218 | 0.2006 | 0.4168 | 0.2168 |
| CR-SAC | 0.4021 | 0.2463 | 0.3719 | 0.2625 |
| CR-SAC without momentum | **0.4380** | 0.2511 | 0.4356 | 0.3301 |
| FaCS-FL | 0.3987 | 0.3977 | 0.4001 | **0.3951** |
| CAG | 0.3722 | 0.0976 | 0.3403 | 0.0881 |
| Classwise Risk Guard | 0.0461 | 0.1172 | 0.0461 | 0.1172 |

**Interpretation:** Coordinate Median led Macro-F1 in the simulated-DoS condition, FaCS-FL led rare recall there, and CR-SAC without momentum led clean Macro-F1. No method led every metric. The report's paired-by-seed comparisons have five pairs and Holm-adjusted p-values of 1.0; do not describe the observed differences as statistically significant.

The model-based estimated round energy is tied across all defenses in this matrix because the estimator omits defense aggregation compute. Aggregation CPU and wall time are measured separately in the full report; neither is device energy. Unavailable clients lower simulated training/transmission energy because they do no work, which is not an energy-efficiency benefit of an attack or a defense.

Artifacts: [corrected report and statistics](./real_nf_ton_iot_availability_matrix_20261221/6g_statistical_significance_table.md), [120 per-seed trials](./real_nf_ton_iot_availability_matrix_20261221/6g_comprehensive_benchmark.json).

## 3. Real traffic with simulated model-update backdoor

This matrix used real NF-ToN-IoT-V2 traffic, while the backdoor poisoning of client model updates was simulated. It compares five defenses over five seeds. The distinction matters: this is not a captured real-world poisoning incident.

| Defense | Clean Macro-F1 | Backdoor-condition Macro-F1 | Backdoor ASR |
|---|---:|---:|---:|
| FedAvg | 0.4511 | 0.4565 | 0.9902 |
| MultiKrum | **0.4782** | **0.4584** | **0.3722** |
| Trimmed Mean | 0.4387 | 0.4044 | 0.9975 |
| FLTrust | 0.4349 | 0.4226 | 0.6197 |
| CR-SAC | 0.4215 | 0.4309 | 0.9375 |

**Interpretation:** MultiKrum had the lowest ASR and highest Macro-F1 among these five in this particular setting. ASRs remained high for FedAvg, Trimmed Mean, and CR-SAC. This is a matched result for the specified simulated attack, not a universal defense ranking.

Artifact: [real-data train-only benchmark JSON](./rigorous_benchmark_real_dataset_trainonly_20261221.json).

## 4. CAG real-data screening

The CAG H0 experiment evaluated whether its proposed attribution score separated malicious from honest updates. It used ten seeds and four simulated trigger configurations on real NF-ToN-IoT-V2 traffic. The predeclared criterion was pooled AUROC >= 0.85 for every tested trigger configuration.

| Trigger configuration | Pooled AUROC vs all honest | Pooled AUROC vs honest atypical | Criterion |
|---|---:|---:|---|
| Magnitude 2, 3 features | 0.607 | 0.551 | Fail |
| Magnitude 5, 1 feature | 0.488 | 0.408 | Fail |
| Magnitude 5, 3 features | 0.615 | 0.559 | Fail |
| Magnitude 5, 5 features | 0.649 | 0.603 | Fail |

**Outcome:** All four configurations failed the stated H0 gate. This is a negative screening result, not evidence that the full defense works.

Artifact: [CAG H0 results](./cag_h0/h0_results.json).

## 5. Confirmatory real-data rare-class holder study (historical)

The saved confirmatory runner explicitly uses real NF-ToN-IoT-V2, 20 seeds (2001-2020), 2,500 sampled records per seed, ten clients, five rounds, and train-only preprocessing. It varies the number of clients holding the selected rare class and compares FedAvg with MultiKrum (f=2); it also includes MultiKrum f=0, Trimmed Mean, Coordinate Median, placebo-drop, and forced-inclusion arms.

| Rare-class holder count | FedAvg rare recall | MultiKrum rare recall | MultiKrum - FedAvg paired difference (95% CI) |
|---:|---:|---:|---:|
| 1 | 0.2298 | 0.2272 | -0.0026 [-0.0128, 0.0075] |
| 2 | 0.2453 | 0.2363 | -0.0090 [-0.0301, 0.0121] |
| 3 | 0.3958 | 0.2584 | -0.1374 [-0.1866, -0.0883] |
| 5 | 0.4984 | 0.4998 | +0.0013 [-0.0159, 0.0186] |

At three holders, MultiKrum's rare recall was lower than FedAvg's in this setup; at five holders, their difference was near zero. The saved mediation arms also report FedAvg rare recall 0.2298 with all clients vs 0.2348 after a two-client placebo drop (TOST p=1.01e-7; recorded CI [-0.0062, 0.0162]) and a mediation ratio of 0.9591. These are protocol-specific results; they do not prove that MultiKrum generally harms minority classes.

Artifact: [20-seed confirmatory results](./confirmatory_benchmark_frozen_2001_2020.json). The script describing its data and protocol is [run_confirmatory_benchmark.py](../scripts/run_confirmatory_benchmark.py).

## 6. Synthetic 6G / generated NetFlow simulator results

All entries in this section are simulation results. They are useful for controlled stress tests, but not a substitute for real network traffic or independent real-data replication.

### Early five-attack screening matrix

The saved screening run covers five attack scenarios, eleven defenses, and three seeds. Its pooled Macro-F1 leaders were:

| Defense | Pooled Macro-F1 |
|---|---:|
| FLTrust | 0.6310 |
| Coordinate Median | 0.6278 |
| Trimmed Mean | 0.5695 |
| RepGuard | 0.5530 |
| MultiKrum | 0.5469 |
| FoolsGold | 0.5399 |
| Adaptive CATQ | 0.5160 |
| FedAvg | 0.5091 |
| Hybrid CATQ | 0.3638 |
| Spectral-Temporal CATQ | 0.3474 |
| Class-Aware Trust | 0.3055 |

This is an early, small-seed screening matrix. Do not compare its scores numerically with the later 19-attack matrices.

Artifact: [early 6G benchmark JSON](./6g_comprehensive_benchmark.json).

### CAG matched 19-offense matrix

The matched evaluation contains 19 offense scenarios x 5 seeds and 11 executable defenses (1,045 trial records). Settings were synthetic 6G IoT NetFlow, 900 samples, 48 features, eight clients, two malicious clients, one FL round, one local epoch, an MLP, and no compression. CAG used class-conditional input-gradient Gini, upper-tail conformal p-values, Holm correction, and norm clipping. Comparators were FedAvg, Trimmed Mean, Coordinate Median, MultiKrum, FoolsGold, FLTrust, RepGuard, CR-SAC, CR-SAC without momentum, and FaCS-FL.

The offense set was: `none`, `sign_flip`, `label_flip`, `random_noise`, `backdoor_2sigma`, `backdoor_4sigma`, `adaptive_backdoor`, `subspace_aware_backdoor`, `alie_cohort`, `ipm_cohort`, `minmax_cohort`, `minsum_cohort`, `dba_backdoor`, `6g_slice_flooding_backdoor`, `rf_ris_jamming_stealth`, `dos_availability`, `sybil_cohort`, `free_rider`, and `slow_drift`.

**Outcome:** CAG had zero strict wins against the best current baseline on the reported per-attack metrics. Its mean ASR across the seven trigger/backdoor scenarios was 0.9922 versus 0.7358 for FaCS-FL. CAG was not the best method in this comparison. The table of per-attack means and raw trial files are in the linked report.

Artifacts: [CAG comparative report](./cag_full_matrix/cag_comparative_report.md), [CAG matched results](./cag_full_matrix/cag_comparative_report.json).

### Adaptive-consensus independent holdout

The tuned `pareto_adaptive_consensus` candidate was evaluated in a 19-offense x 12-defense x 5-seed matrix: 1,140 three-round trials, 900 synthetic samples, six clients, one malicious/unavailable client, one local epoch, MLP, no compression. The candidate was tuned on separate seeds 5201-5203; holdout seeds were 6201-6205.

| Method | Equal-weight Macro-F1 across 19 scenarios | Attack scenarios led on Macro-F1 | Backdoor ASR on `backdoor_2sigma` / `dba_backdoor` |
|---|---:|---:|---:|
| MultiKrum | **0.2408** | 18 | Not applicable as a single pooled value |
| Adaptive-consensus candidate | 0.1125 | 0 | 0.9585 / 0.9580 |

The candidate's paired difference from MultiKrum, averaging each seed over the attack set, was -0.1283 (95% bootstrap CI [-0.1521, -0.1029], Wilcoxon p=0.0625 with five seeds). It did not demonstrate effective backdoor suppression in the two reported trigger cases.

The synthetic holdout's rare-class recall was zero across the pooled defenses, limiting the usefulness of that metric in this run. Estimated system energy tied across defenses and omitted aggregation cost; no physical power was measured. MQTT labels/features were synthetic and no broker was used.

Artifacts: [adaptive-consensus summary](./pareto_adaptive_consensus_study/study_summary.md), [1,140 per-seed holdout records](./pareto_adaptive_consensus_study/holdout_refined/6g_comprehensive_benchmark.json).

### Earlier Pareto/energy pilot

An earlier, small simulator pilot compared several candidates on `none` and `backdoor_2sigma` conditions. It contains two configured seeds and reports estimated energy, Macro-F1, ASR, and aggregation timing. These are model estimates from a limited pilot, with configuration and energy-accounting caveats; do not use them to claim a practical energy winner or general superiority.

Artifact: [Pareto pilot summary](./pareto_frontier_summary.md), [Pareto pilot raw JSON](./pareto_optimization_6g.json).

## 7. Historical CATQ / hybrid studies

These are retained results and may be useful for tracing prior experiments. They are not pooled with the current real-data matrices. For any study whose saved artifact omits complete data/protocol metadata, treat the numbers as provisional and verify the runner/config before citing.

### Hybrid 20-seed magnitude sweep

The saved sweep uses 20 evaluation seeds and compares FedAvg, MultiKrum variants, CATQ variants, and hybrid lambda settings across trigger magnitudes 0.5, 1, 2, and 4. At magnitude 4:

| Defense | Macro-F1 | Accuracy | Rare recall | ASR |
|---|---:|---:|---:|---:|
| FedAvg | 0.3479 | 0.5823 | 0.1540 | 0.6807 |
| MultiKrum f=2 | 0.3032 | 0.5426 | 0.0724 | 0.0065 |
| CATQ v1 | 0.2717 | 0.5157 | 0.0408 | 0.0021 |
| CATQ v2 | 0.3555 | 0.5888 | 0.1310 | 0.6926 |
| Hybrid, lambda=0.10 | 0.3193 | 0.5525 | 0.0996 | 0.0321 |

This illustrates metric trade-offs: at this magnitude, Hybrid lambda=0.10 reduced ASR relative to FedAvg and CATQ v2, but its ASR was higher than MultiKrum f=2 and CATQ v1; its Macro-F1 was below CATQ v2 and above MultiKrum. The paired Hybrid-vs-MultiKrum accuracy comparison was not significant, and TOST did not establish equivalence. The artifact does not carry enough data-source metadata to assert a real-data result on its own. The associated runner defaults to NF-ToN-IoT-V2, but the result JSON must be paired with its original invocation before a definitive dataset claim.

Artifact: [20-seed hybrid sweep](./hybrid_rigorous_sweep_20seeds.json).

### CATQ v1 vs v2

The 20-seed head-to-head artifact records:

| Variant | ASR | Accuracy | Rare recall |
|---|---:|---:|---:|
| CATQ v1 | 0.0037 | 0.4929 | 0.0774 |
| CATQ v2 | 0.6546 | 0.5901 | 0.1413 |

The trigger-magnitude and subspace-attack comparisons are also retained in the JSON. These values show v2's higher accuracy/rare recall came with substantially higher ASR in this head-to-head setting; they do not establish an overall winner.

Artifact: [CATQ v2 comprehensive benchmark](./catq_v2_comprehensive_benchmark.json).

### Other legacy outputs

- [20-round horizon benchmark](./20_rounds_horizon_benchmark.json) records final-round FedAvg accuracy 0.7739 / rare recall 0.6421; CATQ v1 0.5225 / 0.2675; and Hybrid lambda=0.10 0.6952 / 0.7158 with ASR 0.8235. The JSON does not contain enough protocol metadata to treat this as a confirmatory comparison.
- [Causal attribution benchmark](./causal_attribution_benchmark.json) contains forced-inclusion/exclusion and alpha-sweep arms. Use only with the original protocol; it is not part of the current primary result tables.
- [Root-norm investigation](./step1_root_norm_investigation.json) records binary and multiclass NF-ToN-style comparisons. It is an exploratory ablation and is not evidence that root-norm clipping alone is a validated defense.
- [Adaptive attacker benchmark](./adaptive_attacker_benchmark.json) and [support-counting results](./support_counting_results.json) are retained but are not promoted to primary evidence because their protocol context is incomplete.
- [Three-dataset, 20-seed proposed-defense artifact](./proposed_defense_benchmark_3datasets_20seeds.json) includes NF-ToN-IoT multiclass/binary and generated Synthetic-NetFlow. It evaluates a limited defense set and should not be confused with the current matched all-defense matrices.

## 8. Method and technology inventory

### Aggregation/defense methods compared

The saved benchmarks include standard baselines **FedAvg**, **Trimmed Mean**, **Coordinate Median**, **MultiKrum**, **FoolsGold**, **FLTrust**, and **RepGuard**. Experimental or candidate methods include **CR-SAC** (including a no-momentum ablation), **FaCS-FL**, **CAG**, **Classwise Risk Guard**, **Adaptive CATQ**, **Hybrid CATQ**, **Spectral-Temporal CATQ**, **Class-Aware Trust**, and **Pareto Adaptive Consensus**. Some historical methods are not in the current executable matched baseline set; the CAG report states which methods were excluded for that reason.

### Attack/condition families represented

Across the simulator studies, recorded conditions include clean/no attack, sign flip, label flip, random noise, fixed/adaptive/subspace backdoors, distributed backdoor, ALIE/IPM/MinMax/MinSum cohorts, Sybil, free-rider, slow drift, synthetic slice-flooding/RF-RIS scenarios, and simulated update unavailability. Exact settings vary by experiment; consult its JSON and report rather than inferring a shared threat model.

### Models and communication

The principal current feature classifier is an MLP/Edge IDS MLP. The result inventory does not include a validated transformer/self-attention, LSTM, decision-tree ensemble, or reinforcement-learning comparison. MQTT appears in generated simulator labels/features only; live MQTT messaging, broker behavior, and packet timing were not evaluated.

## 9. Energy and latency accounting

- The real feature pilot reports host-measured CPU training time and single-flow inference latency, plus model parameter/FLOP counts. FLOPs and parameter bytes are structural estimates; no device power meter was used.
- Simulator energy/bit-per-joule metrics are generated from assumed compute/radio parameters. Some matrices assign identical energy to all defenses because they omit aggregator compute.
- Aggregation CPU and wall-clock measurements cover the aggregator call only in the relevant reports, not a full end-to-end 6G edge device.
- Consequently, the saved work does **not** establish physical joules/flow, total network energy under attack, or an energy-optimal defense.

## 10. What can and cannot be concluded

**Supported by the artifacts:** the exact within-study results above; the real-data feature pilot trade-off; negative results for the CAG H0 and the adaptive-consensus holdout; and the observed method-specific differences under the named simulated conditions.

**Not supported:** a universal best defense; a claim that the proposed methods are novel; a live DDoS or MQTT security result; operational performance under natural class priors for class-enriched studies; physical energy-efficiency claims; or a claim that any method beats prior art on every metric.

No second independent real traffic dataset was used for the current full defense matrices. The three-dataset legacy artifact includes generated data as well as NF-ToN-IoT variants, so it is not evidence of replication across three real datasets.

## Artifact index

| Study | Evidence type | Main artifact |
|---|---|---|
| Dataset/feature audit | Real NF-ToN-IoT-V2 | [Audit JSON](./real_feature_analysis/nftoniotv2_feature_audit.json) |
| Feature selection pilot | Real NF-ToN-IoT-V2, 5 seeds | [Pilot JSON](./real_feature_analysis/real_feature_model_pilot_5seeds_20261221.json) |
| Availability matrix | Real NF-ToN-IoT-V2, simulated update withholding, 120 trials | [Report](./real_nf_ton_iot_availability_matrix_20261221/6g_statistical_significance_table.md), [raw JSON](./real_nf_ton_iot_availability_matrix_20261221/6g_comprehensive_benchmark.json) |
| Backdoor defense matrix | Real NF-ToN-IoT-V2 traffic, simulated model poisoning, 5 seeds | [Raw JSON](./rigorous_benchmark_real_dataset_trainonly_20261221.json) |
| CAG H0 | Real NF-ToN-IoT-V2, simulated trigger updates, 10 seeds | [JSON](./cag_h0/h0_results.json) |
| Rare-class holder confirmatory | Real NF-ToN-IoT-V2, 20 seeds | [JSON](./confirmatory_benchmark_frozen_2001_2020.json) |
| Early five-attack screen | Synthetic 6G, 3 seeds | [JSON](./6g_comprehensive_benchmark.json) |
| CAG matched matrix | Synthetic 6G, 19 scenarios x 5 seeds | [Report](./cag_full_matrix/cag_comparative_report.md), [JSON](./cag_full_matrix/cag_comparative_report.json) |
| Adaptive-consensus holdout | Synthetic 6G, 19 scenarios x 12 defenses x 5 seeds | [Summary](./pareto_adaptive_consensus_study/study_summary.md), [JSON](./pareto_adaptive_consensus_study/holdout_refined/6g_comprehensive_benchmark.json) |
| Historical CATQ/hybrid | Archived; verify source/protocol before citing | [CATQ JSON](./catq_v2_comprehensive_benchmark.json), [Hybrid JSON](./hybrid_rigorous_sweep_20seeds.json) |

