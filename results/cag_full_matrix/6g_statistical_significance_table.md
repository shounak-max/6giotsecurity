# 6G Comprehensive Benchmark Statistical Significance (cag)

Screening matrix: 19 attacks x 1 defenses x 5 seeds = 95 trials; 900 synthetic samples, 1 FL round(s), 1 local epoch(s), mlp model.
MQTT_Flood and MQTT_Malformed are synthetic labels/features; no live MQTT client, broker, or packet traffic is used. DoS availability withholds client updates in-process and generates no network traffic.
Energy and radio figures are model-based estimates, not hardware measurements. The estimator omits defense aggregation compute and attack-generated network overhead; server aggregation CPU process time is measured separately and is not physical energy.
Aggregation timing covers the `aggregator.aggregate` call only (not root-gradient computation or model evaluation); it uses `process_time_ns` for process CPU and `perf_counter_ns` for elapsed wall time. The table rounds seconds to 4 decimals; nanosecond units do not imply nanosecond clock resolution or microsecond-level performance claims.

## Aggregated Defense Summary by Attack

| Attack | Defense | Availability | Macro-F1 | MQTT Flood Recall | MQTT Malformed Recall | Rare Recall | Backdoor ASR | Atypical Acc | Det F1 | Inference+tx (mJ) | Est. client-round energy (mJ) | Est. system energy (mJ) | Aggregation CPU (s) | Aggregation wall (s) | Round energy efficiency (bits/J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| none | cag | 1.000 | 0.0772 +/- 0.0195 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 5.5719 | 5.6916 | 3008665617.44 |
| sign_flip | cag | 1.000 | 0.0669 +/- 0.0256 | 0.1167 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0625 | 0.0727 | 3008665617.44 |
| label_flip | cag | 1.000 | 0.0648 +/- 0.0074 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0625 | 0.0720 | 3008665617.44 |
| random_noise | cag | 1.000 | 0.0917 +/- 0.0437 | 0.0000 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0750 | 0.0719 | 3008665617.44 |
| backdoor_2sigma | cag | 1.000 | 0.0648 +/- 0.0074 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0625 | 0.0694 | 3008665617.44 |
| backdoor_4sigma | cag | 1.000 | 0.0648 +/- 0.0074 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 0.9000 | 0.1333 | 0.1322 | 0.1683 | 1.3463 | 0.0719 | 0.0709 | 3008665617.44 |
| adaptive_backdoor | cag | 1.000 | 0.0648 +/- 0.0074 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 0.9000 | 0.1333 | 0.1322 | 0.1683 | 1.3463 | 0.0781 | 0.0704 | 3008665617.44 |
| subspace_aware_backdoor | cag | 1.000 | 0.0648 +/- 0.0074 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0625 | 0.0695 | 3008665617.44 |
| alie_cohort | cag | 1.000 | 0.0820 +/- 0.0321 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0719 | 0.0705 | 3008665617.44 |
| ipm_cohort | cag | 1.000 | 0.0535 +/- 0.0301 | 0.0667 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0719 | 0.0725 | 3008665617.44 |
| minmax_cohort | cag | 1.000 | 0.0730 +/- 0.0157 | 0.0750 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0688 | 0.0732 | 3008665617.44 |
| minsum_cohort | cag | 1.000 | 0.0535 +/- 0.0296 | 0.0667 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0688 | 0.0707 | 3008665617.44 |
| dba_backdoor | cag | 1.000 | 0.0906 +/- 0.0571 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 0.9474 +/- 0.1177 | 0.9000 | 0.2667 | 0.1322 | 0.1683 | 1.3463 | 0.0688 | 0.0733 | 3008665617.44 |
| 6g_slice_flooding_backdoor | cag | 1.000 | 0.0688 +/- 0.0108 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 0.9979 +/- 0.0047 | 0.9000 | 0.1333 | 0.1322 | 0.1683 | 1.3463 | 0.0750 | 0.0719 | 3008665617.44 |
| rf_ris_jamming_stealth | cag | 1.000 | 0.0662 +/- 0.0076 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 0.9000 | 0.1333 | 0.1322 | 0.1683 | 1.3463 | 0.0719 | 0.0717 | 3008665617.44 |
| dos_availability | cag | 0.750 | 0.0784 +/- 0.0285 | 0.0000 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.7929 | 0.0000 | 0.1322 | 0.1690 | 1.0137 | 5.6188 | 5.7282 | 2999755793.47 |
| sybil_cohort | cag | 1.000 | 0.0535 +/- 0.0301 | 0.0667 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0719 | 0.0703 | 3008665617.44 |
| free_rider | cag | 1.000 | 0.0860 +/- 0.0313 | 0.0333 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0656 | 0.0727 | 3008665617.44 |
| slow_drift | cag | 1.000 | 0.0772 +/- 0.0195 | 0.0000 | 0.0000 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0781 | 0.0762 | 3008665617.44 |

## Best methods (selection criteria shown)

Overall mean Macro-F1 leader: **cag** (0.0707; unweighted mean across attack scenarios).
Highest estimated round energy efficiency is tied across: **all 1 evaluated defenses (tie)** (3008196679.34 bits/J; simulator estimate, not device measurement). Defense aggregation cost is omitted, so no energy winner can be selected.

| Attack | Best Macro-F1 defense | Best estimated energy-efficiency defense |
| :--- | :--- | :--- |
| none | cag | tie across all 1 |
| sign_flip | cag | tie across all 1 |
| label_flip | cag | tie across all 1 |
| random_noise | cag | tie across all 1 |
| backdoor_2sigma | cag | tie across all 1 |
| backdoor_4sigma | cag | tie across all 1 |
| adaptive_backdoor | cag | tie across all 1 |
| subspace_aware_backdoor | cag | tie across all 1 |
| alie_cohort | cag | tie across all 1 |
| ipm_cohort | cag | tie across all 1 |
| minmax_cohort | cag | tie across all 1 |
| minsum_cohort | cag | tie across all 1 |
| dba_backdoor | cag | tie across all 1 |
| 6g_slice_flooding_backdoor | cag | tie across all 1 |
| rf_ris_jamming_stealth | cag | tie across all 1 |
| dos_availability | cag | tie across all 1 |
| sybil_cohort | cag | tie across all 1 |
| free_rider | cag | tie across all 1 |
| slow_drift | cag | tie across all 1 |

## Paired availability impact by defense

Mean differences are DoS availability minus no-attack control, paired by seed. Unavailable clients consume no simulated training/transmission energy; the estimated decrease is not an attack-efficiency benefit. Network flooding overhead and device power are not modeled.

| Defense | Paired seeds | Macro-F1 delta (95% CI) | Holm p | Est. system energy delta (mJ) |
| :--- | :---: | :---: | :---: | :---: |
| cag | 5 | +0.0012 [-0.0191, +0.0260] | 1 | -0.3326 |

## Pairwise Wilcoxon, TOST, and Bootstrap CI (cag vs Baselines)

| Attack | Baseline | Metric | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | TOST p |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
