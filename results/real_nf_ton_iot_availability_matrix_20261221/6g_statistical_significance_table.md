# 6G Comprehensive Benchmark Statistical Significance (multikrum)

Screening matrix: 2 attacks x 12 defenses x 5 seeds = 120 trials; 2500 sampled records, 5 FL round(s), 1 local epoch(s), mlp model.
Class-specific metrics use the dataset's actual label names; MQTT protocol traffic was not separately evaluated and no live MQTT client or broker is used. DoS availability withholds client updates in-process and generates no network traffic.
Energy and radio figures are model-based estimates, not hardware measurements. The estimator omits defense aggregation compute and attack-generated network overhead; server aggregation CPU process time is measured separately and is not physical energy.
Aggregation timing covers the `aggregator.aggregate` call only (not root-gradient computation or model evaluation); it uses `process_time_ns` for process CPU and `perf_counter_ns` for elapsed wall time. The table rounds seconds to 4 decimals; nanosecond units do not imply nanosecond clock resolution or microsecond-level performance claims.

## Aggregated Defense Summary by Attack

| Attack | Defense | Availability | Macro-F1 | Class 7 (ransomware) Recall | Class 8 (scanning) Recall | Rare Recall | Backdoor ASR | Atypical Acc | Det F1 | Inference+tx (mJ) | Est. client-round energy (mJ) | Est. system energy (mJ) | Aggregation CPU (s) | Aggregation CPU/round (s) | Aggregation wall (s) | Aggregation wall/round (s) | Round energy efficiency (bits/J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| none | fedavg | 1.000 | 0.4011 +/- 0.0695 | 0.1091 | 0.8905 | 0.1764 +/- 0.1588 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0063 | 0.0013 | 0.0024 | 0.0005 | 2343312808.40 |
| none | trimmed_mean | 1.000 | 0.4257 +/- 0.0551 | 0.0143 | 0.8513 | 0.1987 +/- 0.1712 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0094 | 0.0019 | 0.0144 | 0.0029 | 2343312808.40 |
| none | coordinate_median | 1.000 | 0.4232 +/- 0.0681 | 0.0182 | 0.7266 | 0.2000 +/- 0.1695 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0125 | 0.0025 | 0.0171 | 0.0034 | 2343312808.40 |
| none | multikrum | 1.000 | 0.4011 +/- 0.0695 | 0.1091 | 0.8905 | 0.1764 +/- 0.1588 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0156 | 0.0031 | 0.0170 | 0.0034 | 2343312808.40 |
| none | foolsgold | 1.000 | 0.4315 +/- 0.0384 | 0.0325 | 0.8675 | 0.2114 +/- 0.1539 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0031 | 0.0006 | 0.0102 | 0.0020 | 2343312808.40 |
| none | fltrust | 1.000 | 0.3610 +/- 0.0499 | 0.1273 | 0.4027 | 0.3434 +/- 0.0603 | 0.0000 +/- 0.0000 | 0.8600 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0281 | 0.0056 | 0.0211 | 0.0042 | 2343312808.40 |
| none | repguard | 1.000 | 0.4218 +/- 0.0533 | 0.0000 | 0.8737 | 0.2006 +/- 0.1688 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0000 | 0.0000 | 0.0037 | 0.0007 | 2343312808.40 |
| none | cr_sac | 1.000 | 0.4021 +/- 0.0383 | 0.1571 | 0.8902 | 0.2463 +/- 0.1408 | 0.0000 +/- 0.0000 | 0.8600 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.1469 | 0.0294 | 0.1432 | 0.0286 | 2343312808.40 |
| none | cr_sac_no_momentum | 1.000 | 0.4380 +/- 0.0552 | 0.1714 | 0.8681 | 0.2511 +/- 0.1418 | 0.0000 +/- 0.0000 | 0.8600 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.1469 | 0.0294 | 0.1515 | 0.0303 | 2343312808.40 |
| none | facs_fl | 1.000 | 0.3987 +/- 0.0705 | 0.2857 | 0.7579 | 0.3977 +/- 0.3012 | 0.0000 +/- 0.0000 | 0.6800 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0281 | 0.0056 | 0.0295 | 0.0059 | 2343312808.40 |
| none | cag | 1.000 | 0.3722 +/- 0.0575 | 0.0727 | 0.7096 | 0.0976 +/- 0.1408 | 0.0000 +/- 0.0000 | 0.9000 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 64.1531 | 12.8306 | 66.2287 | 13.2457 | 2343312808.40 |
| none | classwise_risk_guard | 1.000 | 0.0461 +/- 0.0220 | 0.3516 | 0.0933 | 0.1172 +/- 0.1473 | 0.0000 +/- 0.0000 | 0.7700 | 0.0000 | 0.1225 | 0.2003 | 10.0139 | 0.0531 | 0.0106 | 0.0724 | 0.0145 | 2343312808.40 |
| dos_availability | fedavg | 0.800 | 0.3673 +/- 0.0813 | 0.0000 | 0.8977 | 0.1406 +/- 0.1647 | 0.0000 +/- 0.0000 | 0.8200 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0000 | 0.0000 | 0.0015 | 0.0003 | 2400258047.51 |
| dos_availability | trimmed_mean | 0.800 | 0.4474 +/- 0.0249 | 0.1857 | 0.8442 | 0.2625 +/- 0.1475 | 0.0000 +/- 0.0000 | 0.8200 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0125 | 0.0025 | 0.0094 | 0.0019 | 2400258047.51 |
| dos_availability | coordinate_median | 0.800 | 0.4577 +/- 0.0727 | 0.1714 | 0.8035 | 0.3111 +/- 0.2081 | 0.0000 +/- 0.0000 | 0.8200 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0125 | 0.0025 | 0.0129 | 0.0026 | 2400258047.51 |
| dos_availability | multikrum | 0.800 | 0.3673 +/- 0.0813 | 0.0000 | 0.8977 | 0.1406 +/- 0.1647 | 0.0000 +/- 0.0000 | 0.8200 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0031 | 0.0006 | 0.0081 | 0.0016 | 2400258047.51 |
| dos_availability | foolsgold | 0.800 | 0.3967 +/- 0.0743 | 0.0857 | 0.7521 | 0.2594 +/- 0.1467 | 0.0000 +/- 0.0000 | 0.8200 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0063 | 0.0013 | 0.0066 | 0.0013 | 2400258047.51 |
| dos_availability | fltrust | 0.800 | 0.3725 +/- 0.0317 | 0.1429 | 0.1589 | 0.3643 +/- 0.0614 | 0.0000 +/- 0.0000 | 0.5800 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0125 | 0.0025 | 0.0196 | 0.0039 | 2400258047.51 |
| dos_availability | repguard | 0.800 | 0.4168 +/- 0.0456 | 0.0286 | 0.8721 | 0.2168 +/- 0.1517 | 0.0000 +/- 0.0000 | 0.8200 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0000 | 0.0000 | 0.0036 | 0.0007 | 2400258047.51 |
| dos_availability | cr_sac | 0.800 | 0.3719 +/- 0.0359 | 0.1857 | 0.7639 | 0.2625 +/- 0.1469 | 0.0000 +/- 0.0000 | 0.7200 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0875 | 0.0175 | 0.0958 | 0.0192 | 2400258047.51 |
| dos_availability | cr_sac_no_momentum | 0.800 | 0.4356 +/- 0.0303 | 0.2286 | 0.7678 | 0.3301 +/- 0.2174 | 0.0000 +/- 0.0000 | 0.6700 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.1375 | 0.0275 | 0.1300 | 0.0260 | 2400258047.51 |
| dos_availability | facs_fl | 0.800 | 0.4001 +/- 0.0248 | 0.2857 | 0.8189 | 0.3951 +/- 0.1384 | 0.0000 +/- 0.0000 | 0.5000 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0156 | 0.0031 | 0.0241 | 0.0048 | 2400258047.51 |
| dos_availability | cag | 0.800 | 0.3403 +/- 0.0885 | 0.0000 | 0.7305 | 0.0881 +/- 0.1404 | 0.0000 +/- 0.0000 | 0.8200 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 58.4781 | 11.6956 | 60.5039 | 12.1008 | 2400258047.51 |
| dos_availability | classwise_risk_guard | 0.800 | 0.0461 +/- 0.0220 | 0.3516 | 0.0933 | 0.1172 +/- 0.1473 | 0.0000 +/- 0.0000 | 0.5900 | 0.0000 | 0.1225 | 0.1957 | 7.8269 | 0.0375 | 0.0075 | 0.0536 | 0.0107 | 2400258047.51 |

## Best methods (selection criteria shown)

Overall mean Macro-F1 leader: **coordinate_median** (0.4404; unweighted mean across attack scenarios).
Highest estimated round energy efficiency is tied across: **all 12 evaluated defenses (tie)** (2371785427.96 bits/J; simulator estimate, not device measurement). Defense aggregation cost is omitted, so no energy winner can be selected.

| Attack | Best Macro-F1 defense | Best estimated energy-efficiency defense |
| :--- | :--- | :--- |
| none | cr_sac_no_momentum | tie across all 12 |
| dos_availability | coordinate_median | tie across all 12 |

## Paired availability impact by defense

Mean differences are DoS availability minus no-attack control, paired by seed. Unavailable clients consume no simulated training/transmission energy; the estimated decrease is not an attack-efficiency benefit. Network flooding overhead and device power are not modeled.

| Defense | Paired seeds | Macro-F1 delta (95% CI) | Holm p | Est. system energy delta (mJ) |
| :--- | :---: | :---: | :---: | :---: |
| cag | 5 | -0.0320 [-0.0821, +0.0089] | 1 | -2.1869 |
| classwise_risk_guard | 5 | +0.0000 [+0.0000, +0.0000] | 1 | -2.1869 |
| coordinate_median | 5 | +0.0345 [-0.0283, +0.1174] | 1 | -2.1869 |
| cr_sac | 5 | -0.0302 [-0.0722, +0.0141] | 1 | -2.1869 |
| cr_sac_no_momentum | 5 | -0.0024 [-0.0376, +0.0349] | 1 | -2.1869 |
| facs_fl | 5 | +0.0014 [-0.0724, +0.0764] | 1 | -2.1869 |
| fedavg | 5 | -0.0339 [-0.0561, -0.0156] | 1 | -2.1869 |
| fltrust | 5 | +0.0114 [-0.0447, +0.0631] | 1 | -2.1869 |
| foolsgold | 5 | -0.0349 [-0.1106, +0.0293] | 1 | -2.1869 |
| multikrum | 5 | -0.0339 [-0.0561, -0.0156] | 1 | -2.1869 |
| repguard | 5 | -0.0050 [-0.0385, +0.0281] | 1 | -2.1869 |
| trimmed_mean | 5 | +0.0217 [-0.0126, +0.0524] | 1 | -2.1869 |

## Pairwise Wilcoxon, TOST, and Bootstrap CI (multikrum vs Baselines)

| Attack | Baseline | Metric | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | TOST p |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| none | fedavg | macro_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fedavg | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fedavg | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fedavg | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fedavg | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | trimmed_mean | macro_f1 | -0.0246 | [-0.0788, +0.0436] | 1.0000e+00 | 5.4673e-01 |
| none | trimmed_mean | rare_class_mean_recall | -0.0223 | [-0.1920, +0.1110] | 1.0000e+00 | 5.1038e-01 |
| none | trimmed_mean | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | trimmed_mean | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | trimmed_mean | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | coordinate_median | macro_f1 | -0.0220 | [-0.0716, +0.0464] | 1.0000e+00 | 5.2210e-01 |
| none | coordinate_median | rare_class_mean_recall | -0.0236 | [-0.1879, +0.0976] | 1.0000e+00 | 5.1670e-01 |
| none | coordinate_median | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | coordinate_median | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | coordinate_median | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | foolsgold | macro_f1 | -0.0304 | [-0.0803, +0.0244] | 1.0000e+00 | 6.2600e-01 |
| none | foolsgold | rare_class_mean_recall | -0.0351 | [-0.1941, +0.0861] | 1.0000e+00 | 5.6972e-01 |
| none | foolsgold | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | foolsgold | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | foolsgold | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fltrust | macro_f1 | +0.0401 | [-0.0324, +0.1125] | 1.0000e+00 | 6.7499e-01 |
| none | fltrust | rare_class_mean_recall | -0.1671 | [-0.2931, -0.0352] | 1.0000e+00 | 9.3828e-01 |
| none | fltrust | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fltrust | atypical_acceptance_rate | +0.1400 | [+0.0000, +0.3205] | 1.0000e+00 | 8.5607e-01 |
| none | fltrust | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | repguard | macro_f1 | -0.0207 | [-0.0740, +0.0410] | 1.0000e+00 | 5.0741e-01 |
| none | repguard | rare_class_mean_recall | -0.0242 | [-0.1939, +0.1091] | 1.0000e+00 | 5.1886e-01 |
| none | repguard | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | repguard | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | repguard | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | cr_sac | macro_f1 | -0.0009 | [-0.0630, +0.0637] | 1.0000e+00 | 3.1627e-01 |
| none | cr_sac | rare_class_mean_recall | -0.0700 | [-0.2248, +0.0788] | 1.0000e+00 | 6.9024e-01 |
| none | cr_sac | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | cr_sac | atypical_acceptance_rate | +0.1400 | [+0.0400, +0.2400] | 1.0000e+00 | 9.4658e-01 |
| none | cr_sac | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | cr_sac_no_momentum | macro_f1 | -0.0369 | [-0.1039, +0.0359] | 1.0000e+00 | 6.4723e-01 |
| none | cr_sac_no_momentum | rare_class_mean_recall | -0.0747 | [-0.2343, +0.0788] | 1.0000e+00 | 7.0208e-01 |
| none | cr_sac_no_momentum | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | cr_sac_no_momentum | atypical_acceptance_rate | +0.1400 | [+0.0400, +0.2400] | 1.0000e+00 | 9.4658e-01 |
| none | cr_sac_no_momentum | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | facs_fl | macro_f1 | +0.0024 | [-0.0719, +0.0954] | 1.0000e+00 | 3.6312e-01 |
| none | facs_fl | rare_class_mean_recall | -0.2213 | [-0.4487, +0.0365] | 1.0000e+00 | 8.9704e-01 |
| none | facs_fl | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | facs_fl | atypical_acceptance_rate | +0.3200 | [+0.2300, +0.4200] | 1.0000e+00 | 9.9705e-01 |
| none | facs_fl | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | cag | macro_f1 | +0.0289 | [-0.0168, +0.0909] | 1.0000e+00 | 6.0427e-01 |
| none | cag | rare_class_mean_recall | +0.0788 | [+0.0000, +0.2121] | 1.0000e+00 | 7.9250e-01 |
| none | cag | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | cag | atypical_acceptance_rate | +0.1000 | [+0.0000, +0.3000] | 1.0000e+00 | 7.6574e-01 |
| none | cag | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | classwise_risk_guard | macro_f1 | +0.3550 | [+0.2926, +0.4175] | 1.0000e+00 | 9.9962e-01 |
| none | classwise_risk_guard | rare_class_mean_recall | +0.0591 | [-0.1229, +0.2079] | 1.0000e+00 | 6.4110e-01 |
| none | classwise_risk_guard | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | classwise_risk_guard | atypical_acceptance_rate | +0.2300 | [+0.2100, +0.2500] | 1.0000e+00 | 9.9997e-01 |
| none | classwise_risk_guard | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | fedavg | macro_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | fedavg | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | fedavg | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | fedavg | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | fedavg | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | trimmed_mean | macro_f1 | -0.0802 | [-0.1604, -0.0110] | 1.0000e+00 | 8.7975e-01 |
| dos_availability | trimmed_mean | rare_class_mean_recall | -0.1219 | [-0.2552, +0.0000] | 1.0000e+00 | 8.7658e-01 |
| dos_availability | trimmed_mean | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | trimmed_mean | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | trimmed_mean | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | coordinate_median | macro_f1 | -0.0904 | [-0.2121, +0.0113] | 1.0000e+00 | 8.2545e-01 |
| dos_availability | coordinate_median | rare_class_mean_recall | -0.1705 | [-0.3781, +0.0000] | 1.0000e+00 | 8.8122e-01 |
| dos_availability | coordinate_median | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | coordinate_median | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | coordinate_median | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | foolsgold | macro_f1 | -0.0294 | [-0.0595, -0.0026] | 1.0000e+00 | 7.0644e-01 |
| dos_availability | foolsgold | rare_class_mean_recall | -0.1188 | [-0.2286, -0.0286] | 1.0000e+00 | 9.1583e-01 |
| dos_availability | foolsgold | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | foolsgold | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | foolsgold | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | fltrust | macro_f1 | -0.0052 | [-0.0976, +0.0711] | 1.0000e+00 | 3.9093e-01 |
| dos_availability | fltrust | rare_class_mean_recall | -0.2237 | [-0.3561, -0.0911] | 1.0000e+00 | 9.6942e-01 |
| dos_availability | fltrust | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | fltrust | atypical_acceptance_rate | +0.2400 | [+0.0400, +0.5000] | 1.0000e+00 | 9.0783e-01 |
| dos_availability | fltrust | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | repguard | macro_f1 | -0.0496 | [-0.0952, -0.0039] | 1.0000e+00 | 8.4258e-01 |
| dos_availability | repguard | rare_class_mean_recall | -0.0762 | [-0.2095, +0.0000] | 1.0000e+00 | 7.8214e-01 |
| dos_availability | repguard | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | repguard | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | repguard | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | cr_sac | macro_f1 | -0.0046 | [-0.0873, +0.0724] | 1.0000e+00 | 3.7726e-01 |
| dos_availability | cr_sac | rare_class_mean_recall | -0.1219 | [-0.2505, -0.0048] | 1.0000e+00 | 8.8750e-01 |
| dos_availability | cr_sac | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | cr_sac | atypical_acceptance_rate | +0.1000 | [+0.0000, +0.2000] | 1.0000e+00 | 8.6926e-01 |
| dos_availability | cr_sac | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | cr_sac_no_momentum | macro_f1 | -0.0684 | [-0.1527, -0.0018] | 1.0000e+00 | 8.1971e-01 |
| dos_availability | cr_sac_no_momentum | rare_class_mean_recall | -0.1895 | [-0.3924, -0.0143] | 1.0000e+00 | 9.0496e-01 |
| dos_availability | cr_sac_no_momentum | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | cr_sac_no_momentum | atypical_acceptance_rate | +0.1500 | [+0.0000, +0.3500] | 1.0000e+00 | 8.6827e-01 |
| dos_availability | cr_sac_no_momentum | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | facs_fl | macro_f1 | -0.0328 | [-0.1146, +0.0354] | 1.0000e+00 | 6.0651e-01 |
| dos_availability | facs_fl | rare_class_mean_recall | -0.2545 | [-0.3913, -0.1104] | 1.0000e+00 | 9.7721e-01 |
| dos_availability | facs_fl | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | facs_fl | atypical_acceptance_rate | +0.3200 | [+0.2300, +0.4200] | 1.0000e+00 | 9.9705e-01 |
| dos_availability | facs_fl | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | cag | macro_f1 | +0.0270 | [-0.0204, +0.0932] | 1.0000e+00 | 5.8061e-01 |
| dos_availability | cag | rare_class_mean_recall | +0.0525 | [-0.0378, +0.1885] | 1.0000e+00 | 6.7797e-01 |
| dos_availability | cag | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | cag | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | cag | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | classwise_risk_guard | macro_f1 | +0.3212 | [+0.2503, +0.3876] | 1.0000e+00 | 9.9923e-01 |
| dos_availability | classwise_risk_guard | rare_class_mean_recall | +0.0234 | [-0.1096, +0.1789] | 1.0000e+00 | 5.1467e-01 |
| dos_availability | classwise_risk_guard | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dos_availability | classwise_risk_guard | atypical_acceptance_rate | +0.2300 | [+0.0900, +0.3900] | 1.0000e+00 | 9.7075e-01 |
| dos_availability | classwise_risk_guard | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
