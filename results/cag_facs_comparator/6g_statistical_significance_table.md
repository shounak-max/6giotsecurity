# 6G Comprehensive Benchmark Statistical Significance (facs_fl)

Screening matrix: 19 attacks x 1 defenses x 5 seeds = 95 trials; 900 synthetic samples, 1 FL round(s), 1 local epoch(s), mlp model.
MQTT_Flood and MQTT_Malformed are synthetic labels/features; no live MQTT client, broker, or packet traffic is used. DoS availability withholds client updates in-process and generates no network traffic.
Energy and radio figures are model-based estimates, not hardware measurements. The estimator omits defense aggregation compute and attack-generated network overhead; server aggregation CPU process time is measured separately and is not physical energy.
Aggregation timing covers the `aggregator.aggregate` call only (not root-gradient computation or model evaluation); it uses `process_time_ns` for process CPU and `perf_counter_ns` for elapsed wall time. The table rounds seconds to 4 decimals; nanosecond units do not imply nanosecond clock resolution or microsecond-level performance claims.

## Aggregated Defense Summary by Attack

| Attack | Defense | Availability | Macro-F1 | MQTT Flood Recall | MQTT Malformed Recall | Rare Recall | Backdoor ASR | Atypical Acc | Det F1 | Inference+tx (mJ) | Est. client-round energy (mJ) | Est. system energy (mJ) | Aggregation CPU (s) | Aggregation wall (s) | Round energy efficiency (bits/J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| none | facs_fl | 1.000 | 0.1444 +/- 0.0389 | 0.2250 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.7381 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0063 | 0.0050 | 3008665617.44 |
| sign_flip | facs_fl | 1.000 | 0.0536 +/- 0.0376 | 0.1682 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.5381 | 0.0667 | 0.1322 | 0.1683 | 1.3463 | 0.0031 | 0.0033 | 3008665617.44 |
| label_flip | facs_fl | 1.000 | 0.1103 +/- 0.0550 | 0.1833 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6381 | 0.4990 | 0.1322 | 0.1683 | 1.3463 | 0.0031 | 0.0029 | 3008665617.44 |
| random_noise | facs_fl | 1.000 | 0.0822 +/- 0.0155 | 0.1333 | 0.0333 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6381 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0029 | 3008665617.44 |
| backdoor_2sigma | facs_fl | 1.000 | 0.1090 +/- 0.0539 | 0.1167 | 0.0000 | 0.0000 +/- 0.0000 | 0.7517 +/- 0.2532 | 0.7548 | 0.5952 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0029 | 3008665617.44 |
| backdoor_4sigma | facs_fl | 1.000 | 0.1174 +/- 0.0531 | 0.1417 | 0.0000 | 0.1000 +/- 0.2236 | 0.7056 +/- 0.3206 | 0.7548 | 0.5952 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0029 | 3008665617.44 |
| adaptive_backdoor | facs_fl | 1.000 | 0.1086 +/- 0.0541 | 0.1167 | 0.0000 | 0.0000 +/- 0.0000 | 0.7352 +/- 0.2859 | 0.7548 | 0.5952 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0034 | 3008665617.44 |
| subspace_aware_backdoor | facs_fl | 1.000 | 0.1056 +/- 0.0365 | 0.2000 | 0.0000 | 0.1000 +/- 0.2236 | 0.5717 +/- 0.3343 | 0.6381 | 0.4457 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0031 | 3008665617.44 |
| alie_cohort | facs_fl | 1.000 | 0.1448 +/- 0.0363 | 0.2000 | 0.0667 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6381 | 0.1000 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0030 | 3008665617.44 |
| ipm_cohort | facs_fl | 1.000 | 0.0276 +/- 0.0125 | 0.1333 | 0.0333 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6381 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0031 | 0.0029 | 3008665617.44 |
| minmax_cohort | facs_fl | 1.000 | 0.0883 +/- 0.0344 | 0.2545 | 0.0667 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6381 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0063 | 0.0031 | 3008665617.44 |
| minsum_cohort | facs_fl | 1.000 | 0.0498 +/- 0.0292 | 0.1879 | 0.0333 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6381 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0031 | 0.0029 | 3008665617.44 |
| dba_backdoor | facs_fl | 1.000 | 0.1032 +/- 0.0583 | 0.0667 | 0.0000 | 0.0000 +/- 0.0000 | 0.7695 +/- 0.2654 | 0.7548 | 0.5952 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0033 | 3008665617.44 |
| 6g_slice_flooding_backdoor | facs_fl | 1.000 | 0.1217 +/- 0.0511 | 0.1167 | 0.0000 | 0.1000 +/- 0.2236 | 0.8011 +/- 0.2543 | 0.7548 | 0.5419 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0029 | 3008665617.44 |
| rf_ris_jamming_stealth | facs_fl | 1.000 | 0.1096 +/- 0.0530 | 0.1167 | 0.0000 | 0.0000 +/- 0.0000 | 0.8158 +/- 0.2149 | 0.7548 | 0.5952 | 0.1322 | 0.1683 | 1.3463 | 0.0094 | 0.0033 | 3008665617.44 |
| dos_availability | facs_fl | 0.750 | 0.1294 +/- 0.0392 | 0.2417 | 0.0667 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6762 | 0.0000 | 0.1322 | 0.1690 | 1.0137 | 0.0031 | 0.0025 | 2999755793.47 |
| sybil_cohort | facs_fl | 1.000 | 0.0209 +/- 0.0136 | 0.1167 | 0.0333 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6381 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0028 | 3008665617.44 |
| free_rider | facs_fl | 1.000 | 0.0884 +/- 0.0307 | 0.2000 | 0.0667 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.6381 | 0.0000 | 0.1322 | 0.1683 | 1.3463 | 0.0000 | 0.0031 | 3008665617.44 |
| slow_drift | facs_fl | 1.000 | 0.1444 +/- 0.0389 | 0.2250 | 0.0000 | 0.1000 +/- 0.2236 | 0.0000 +/- 0.0000 | 0.7381 | 0.1943 | 0.1322 | 0.1683 | 1.3463 | 0.0031 | 0.0034 | 3008665617.44 |

## Best methods (selection criteria shown)

Overall mean Macro-F1 leader: **facs_fl** (0.0979; unweighted mean across attack scenarios).
Highest estimated round energy efficiency is tied across: **all 1 evaluated defenses (tie)** (3008196679.34 bits/J; simulator estimate, not device measurement). Defense aggregation cost is omitted, so no energy winner can be selected.

| Attack | Best Macro-F1 defense | Best estimated energy-efficiency defense |
| :--- | :--- | :--- |
| none | facs_fl | tie across all 1 |
| sign_flip | facs_fl | tie across all 1 |
| label_flip | facs_fl | tie across all 1 |
| random_noise | facs_fl | tie across all 1 |
| backdoor_2sigma | facs_fl | tie across all 1 |
| backdoor_4sigma | facs_fl | tie across all 1 |
| adaptive_backdoor | facs_fl | tie across all 1 |
| subspace_aware_backdoor | facs_fl | tie across all 1 |
| alie_cohort | facs_fl | tie across all 1 |
| ipm_cohort | facs_fl | tie across all 1 |
| minmax_cohort | facs_fl | tie across all 1 |
| minsum_cohort | facs_fl | tie across all 1 |
| dba_backdoor | facs_fl | tie across all 1 |
| 6g_slice_flooding_backdoor | facs_fl | tie across all 1 |
| rf_ris_jamming_stealth | facs_fl | tie across all 1 |
| dos_availability | facs_fl | tie across all 1 |
| sybil_cohort | facs_fl | tie across all 1 |
| free_rider | facs_fl | tie across all 1 |
| slow_drift | facs_fl | tie across all 1 |

## Paired availability impact by defense

Mean differences are DoS availability minus no-attack control, paired by seed. Unavailable clients consume no simulated training/transmission energy; the estimated decrease is not an attack-efficiency benefit. Network flooding overhead and device power are not modeled.

| Defense | Paired seeds | Macro-F1 delta (95% CI) | Holm p | Est. system energy delta (mJ) |
| :--- | :---: | :---: | :---: | :---: |
| facs_fl | 5 | -0.0150 [-0.0438, +0.0083] | 1 | -0.3326 |

## Pairwise Wilcoxon, TOST, and Bootstrap CI (facs_fl vs Baselines)

| Attack | Baseline | Metric | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | TOST p |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
