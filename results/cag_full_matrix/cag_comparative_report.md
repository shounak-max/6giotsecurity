# CAG Matched Comprehensive Evaluation

**Verdict:** CAG did not outperform the currently executable baseline set in this matrix. Treat this as an exploratory negative result, not a novelty or efficacy claim.

## Scope and reproducibility

- 1045 matched trial records: 95 CAG, 855 trials across nine standard/CR-SAC baselines, and 95 FaCS-FL trials.
- 19 offense scenarios x 5 seeds; seeds: `431, 733, 1129, 2027, 4093`.
- Settings: synthetic 6G IoT NetFlow, 900 samples, 48 features, 8 clients, 2 malicious clients, Dirichlet alpha=0.3, one round, one local epoch, MLP, URLLC, no compression; all four slice profiles were reported.
- CAG: alpha=0.05, 320 simulated null models; root data is split into fit/calibration partitions before scoring. The candidate uses class-conditional input-gradient Gini, upper-tail conformal p-values, Holm correction, and norm clipping.
- Current comparators: FedAvg, Trimmed Mean, Coordinate Median, MultiKrum, FoolsGold, FLTrust, RepGuard, CR-SAC, CR-SAC without momentum, and FaCS-FL.
- Four methods present only in the older archive could not be rerun from current source: `class_aware_trust`, `adaptive_catq`, `hybrid_catq`, `spectral_temporal_catq`. They are not included in the matched winner counts below.
- Raw trial files: `6g_comprehensive_benchmark.json` under `cag_full_matrix`, `cag_supported_baselines`, and `cag_facs_comparator`. The older archive remains untouched.

## CAG outcome across all 95 attack-seed trials

| Metric | Mean +/- SD across mixed attack cells | Interpretation |
|---|---:|---|
| Macro-F1 | 0.0707 +/- 0.0260 | Descriptive average across different offenses; not a single scenario score. |
| Rare-class mean recall | 0.0421 +/- 0.1396 | Descriptive average across different offenses; not a single scenario score. |
| Backdoor ASR | 0.3655 +/- 0.4819 | Descriptive average across different offenses; not a single scenario score. |
| Malicious-client detection F1 | 0.0421 +/- 0.1630 | Descriptive average across different offenses; not a single scenario score. |
| Availability ratio | 0.9868 +/- 0.0561 | Descriptive average across different offenses; not a single scenario score. |
| Estimated energy (mJ) | 0.1322 +/- 0.0000 | Descriptive average across different offenses; not a single scenario score. |
| Estimated round bits/J | 3008196679.337615 +/- 22037361.634138 | Descriptive average across different offenses; not a single scenario score. |

## Per-attack means across the five seeds: utility and rare-class recall

| Attack | CAG Macro-F1 | Best current baseline Macro-F1 | CAG rare recall | Best current baseline rare recall |
|---|---:|---|---:|---|
| none | 0.0772 | 0.1444 (facs_fl) | 0.0000 | 0.1000 (facs_fl) |
| sign_flip | 0.0669 | 0.1008 (coordinate_median) | 0.1000 | 0.1000 (coordinate_median, facs_fl, fedavg, foolsgold, multikrum, trimmed_mean) |
| label_flip | 0.0648 | 0.1103 (facs_fl) | 0.0000 | 0.1000 (facs_fl) |
| random_noise | 0.0917 | 0.0984 (multikrum) | 0.1000 | 0.1000 (facs_fl, fedavg, trimmed_mean) |
| backdoor_2sigma | 0.0648 | 0.1090 (facs_fl) | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) |
| backdoor_4sigma | 0.0648 | 0.1174 (facs_fl) | 0.0000 | 0.1000 (facs_fl) |
| adaptive_backdoor | 0.0648 | 0.1086 (facs_fl) | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) |
| subspace_aware_backdoor | 0.0648 | 0.1056 (facs_fl) | 0.0000 | 0.1000 (facs_fl) |
| alie_cohort | 0.0820 | 0.1448 (facs_fl) | 0.0000 | 0.1000 (facs_fl) |
| ipm_cohort | 0.0535 | 0.1161 (coordinate_median) | 0.1000 | 0.1000 (coordinate_median, facs_fl, fedavg, multikrum, repguard, trimmed_mean) |
| minmax_cohort | 0.0730 | 0.1080 (fedavg) | 0.1000 | 0.1000 (coordinate_median, facs_fl, multikrum, trimmed_mean) |
| minsum_cohort | 0.0535 | 0.1125 (coordinate_median) | 0.1000 | 0.1000 (coordinate_median, facs_fl, fedavg, multikrum, repguard, trimmed_mean) |
| dba_backdoor | 0.0906 | 0.1032 (facs_fl) | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) |
| 6g_slice_flooding_backdoor | 0.0688 | 0.1217 (facs_fl) | 0.0000 | 0.1000 (facs_fl) |
| rf_ris_jamming_stealth | 0.0662 | 0.1096 (facs_fl) | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) |
| dos_availability | 0.0784 | 0.1294 (facs_fl) | 0.1000 | 0.1000 (facs_fl) |
| sybil_cohort | 0.0535 | 0.1156 (coordinate_median) | 0.1000 | 0.1000 (coordinate_median, facs_fl, fedavg, multikrum, repguard, trimmed_mean) |
| free_rider | 0.0860 | 0.1081 (fedavg) | 0.1000 | 0.1000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, foolsgold, multikrum, trimmed_mean) |
| slow_drift | 0.0772 | 0.1444 (facs_fl) | 0.0000 | 0.1000 (facs_fl) |

## Per-attack means across the five seeds: attack mitigation and service

| Attack | CAG ASR | Best current baseline ASR | CAG detection F1 | Best current baseline detection F1 | CAG availability |
|---|---:|---|---:|---|---:|
| none | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 1.000 |
| sign_flip | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 0.9333 (fltrust) | 1.000 |
| label_flip | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 0.4990 (facs_fl) | 1.000 |
| random_noise | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 1.0000 (cr_sac, cr_sac_no_momentum, multikrum, repguard) | 1.000 |
| backdoor_2sigma | 1.0000 | 0.7517 (facs_fl) | 0.0000 | 0.6000 (multikrum) | 1.000 |
| backdoor_4sigma | 1.0000 | 0.7056 (facs_fl) | 0.1333 | 0.6000 (multikrum) | 1.000 |
| adaptive_backdoor | 1.0000 | 0.7352 (facs_fl) | 0.1333 | 0.6000 (multikrum) | 1.000 |
| subspace_aware_backdoor | 1.0000 | 0.5717 (facs_fl) | 0.0000 | 0.4457 (facs_fl) | 1.000 |
| alie_cohort | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 1.0000 (foolsgold) | 1.000 |
| ipm_cohort | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 1.0000 (foolsgold) | 1.000 |
| minmax_cohort | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 1.0000 (foolsgold) | 1.000 |
| minsum_cohort | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 1.0000 (foolsgold) | 1.000 |
| dba_backdoor | 0.9474 | 0.7695 (facs_fl) | 0.2667 | 1.0000 (multikrum) | 1.000 |
| 6g_slice_flooding_backdoor | 0.9979 | 0.8011 (facs_fl) | 0.1333 | 0.6000 (multikrum) | 1.000 |
| rf_ris_jamming_stealth | 1.0000 | 0.8158 (facs_fl) | 0.1333 | 0.6000 (multikrum) | 1.000 |
| dos_availability | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.750 |
| sybil_cohort | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 1.0000 (cr_sac, cr_sac_no_momentum, foolsgold) | 1.000 |
| free_rider | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 0.5467 (fltrust) | 1.000 |
| slow_drift | 0.0000 | 0.0000 (coordinate_median, cr_sac, cr_sac_no_momentum, facs_fl, fedavg, fltrust, foolsgold, multikrum, repguard, trimmed_mean) | 0.0000 | 0.2000 (multikrum) | 1.000 |

ASR is meaningful only for the seven trigger/backdoor scenarios; the runner reports zero for attacks without a trigger, which should be read as not applicable. Detection F1 for `dos_availability` is likewise not a DoS detector score: unavailable clients are tracked separately and are not labeled malicious.

## Decision and resource accounting

- CAG had **zero strict wins across 19 attacks** in Macro-F1, rare-class recall, backdoor ASR minimization, detection F1, availability, modeled energy, or modeled bits/J against the best current baseline for each metric; ties are broken out in the JSON report.
- On the seven trigger/backdoor attack variants, CAG mean ASR ranged from 0.9474 to 1.0000. FaCS-FL had lower mean ASR on all seven in this run (0.5717 to 0.8158); this is an observed result for this simulator setting, not a universal defense guarantee.
- For `dos_availability`, two of eight clients are omitted in the simulator, so availability is 0.75 for the defenses. No aggregation defense restores missing network traffic; this experiment is not a DDoS flood test. The detection F1 label does not treat unavailable clients as malicious.
- CAG measured aggregation CPU time averaged 0.6515 s/trial (wall 0.6652 s), with 10 cold calibration-cache trials averaging 5.5953 s and 85 warm-cache trials averaging 0.0699 s. The measured scope is only `aggregator.aggregate`; this includes calibration where the cache misses.
- Model-based energy averaged 0.132164 mJ and estimated bits/J averaged 3.0082e9. These figures are identical across defenses because the estimator does not include CAG null-model fitting or aggregator CPU. They are not measured hardware energy and do not demonstrate energy efficiency.
- The earlier real-data H0 pilot failed all four predeclared AUROC criteria. The user-directed full benchmark proceeded anyway, but does not reverse that negative result or establish conformal validity, novelty, or superiority.
- MQTT is represented by synthetic labels/features (`MQTT_Flood`, `MQTT_Malformed`); this project run does not connect to a live broker or measure MQTT network behavior.

## Reproduction

Run the full matrix with the existing runner using identical attacks, seeds, and settings. The saved per-defense JSON files preserve all seed-level records. CAG remains experimental and should not be presented as the winning method on these data.
