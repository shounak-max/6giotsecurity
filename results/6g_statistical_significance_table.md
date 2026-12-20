# 6G Comprehensive Benchmark Statistical Significance (spectral_temporal_catq)

## Aggregated Defense Summary by Attack

| Attack | Defense | Macro-F1 | Rare Recall | Backdoor ASR | Atypical Acc | Det F1 | Energy (mJ) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| none | fedavg | 0.5673 +/- 0.0984 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | trimmed_mean | 0.6607 +/- 0.0653 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | coordinate_median | 0.6912 +/- 0.0436 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | multikrum | 0.5673 +/- 0.0984 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | foolsgold | 0.6323 +/- 0.0641 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | fltrust | 0.6456 +/- 0.0905 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.9167 | 0.0000 | 0.6277 |
| none | repguard | 0.5910 +/- 0.0878 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | class_aware_trust | 0.3398 +/- 0.0482 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | adaptive_catq | 0.6108 +/- 0.0900 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | hybrid_catq | 0.3863 +/- 0.0640 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| none | spectral_temporal_catq | 0.3911 +/- 0.0474 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| backdoor_4sigma | fedavg | 0.4918 +/- 0.1561 | 0.0000 +/- 0.0000 | 0.4089 +/- 0.2719 | 1.0000 | 0.0000 | 0.6277 |
| backdoor_4sigma | trimmed_mean | 0.5220 +/- 0.1135 | 0.0000 +/- 0.0000 | 0.9063 +/- 0.0730 | 1.0000 | 0.0000 | 0.6277 |
| backdoor_4sigma | coordinate_median | 0.6394 +/- 0.1287 | 0.0000 +/- 0.0000 | 0.5797 +/- 0.0960 | 1.0000 | 0.0000 | 0.6277 |
| backdoor_4sigma | multikrum | 0.5224 +/- 0.1060 | 0.0000 +/- 0.0000 | 0.0834 +/- 0.1357 | 0.8500 | 0.6667 | 0.6277 |
| backdoor_4sigma | foolsgold | 0.4862 +/- 0.1523 | 0.0000 +/- 0.0000 | 0.9400 +/- 0.1039 | 1.0000 | 0.0000 | 0.6277 |
| backdoor_4sigma | fltrust | 0.6289 +/- 0.0438 | 0.0000 +/- 0.0000 | 0.0771 +/- 0.0716 | 0.8333 | 0.3556 | 0.6277 |
| backdoor_4sigma | repguard | 0.5273 +/- 0.1832 | 0.0000 +/- 0.0000 | 0.5966 +/- 0.5236 | 1.0000 | 0.3333 | 0.6277 |
| backdoor_4sigma | class_aware_trust | 0.2894 +/- 0.0907 | 0.0000 +/- 0.0000 | 0.1813 +/- 0.1928 | 1.0000 | 0.0000 | 0.6277 |
| backdoor_4sigma | adaptive_catq | 0.4614 +/- 0.2303 | 0.0000 +/- 0.0000 | 0.7460 +/- 0.3117 | 1.0000 | 0.2222 | 0.6277 |
| backdoor_4sigma | hybrid_catq | 0.3479 +/- 0.0933 | 0.0000 +/- 0.0000 | 0.1779 +/- 0.1934 | 1.0000 | 0.4444 | 0.6277 |
| backdoor_4sigma | spectral_temporal_catq | 0.3259 +/- 0.0914 | 0.0000 +/- 0.0000 | 0.1869 +/- 0.1063 | 1.0000 | 0.0000 | 0.6277 |
| alie_cohort | fedavg | 0.5930 +/- 0.1322 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| alie_cohort | trimmed_mean | 0.5781 +/- 0.1315 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| alie_cohort | coordinate_median | 0.5593 +/- 0.1350 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| alie_cohort | multikrum | 0.5335 +/- 0.1147 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.9333 | 0.0000 | 0.6277 |
| alie_cohort | foolsgold | 0.5858 +/- 0.1362 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.7833 | 1.0000 | 0.6277 |
| alie_cohort | fltrust | 0.6046 +/- 0.0902 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.8500 | 0.0000 | 0.6277 |
| alie_cohort | repguard | 0.5723 +/- 0.1397 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| alie_cohort | class_aware_trust | 0.3071 +/- 0.0809 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| alie_cohort | adaptive_catq | 0.5484 +/- 0.1514 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| alie_cohort | hybrid_catq | 0.3832 +/- 0.0972 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| alie_cohort | spectral_temporal_catq | 0.3916 +/- 0.0906 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 1.0000 | 0.0000 | 0.6277 |
| dba_backdoor | fedavg | 0.4053 +/- 0.2740 | 0.0000 +/- 0.0000 | 0.1612 +/- 0.1921 | 1.0000 | 0.0000 | 0.6277 |
| dba_backdoor | trimmed_mean | 0.5847 +/- 0.1730 | 0.0000 +/- 0.0000 | 0.2766 +/- 0.1400 | 1.0000 | 0.0000 | 0.6277 |
| dba_backdoor | coordinate_median | 0.6203 +/- 0.1219 | 0.0000 +/- 0.0000 | 0.1105 +/- 0.1230 | 1.0000 | 0.0000 | 0.6277 |
| dba_backdoor | multikrum | 0.5889 +/- 0.1284 | 0.0000 +/- 0.0000 | 0.0334 +/- 0.0351 | 0.7833 | 1.0000 | 0.6277 |
| dba_backdoor | foolsgold | 0.5275 +/- 0.1469 | 0.0000 +/- 0.0000 | 0.4146 +/- 0.2938 | 1.0000 | 0.0000 | 0.6277 |
| dba_backdoor | fltrust | 0.6456 +/- 0.0443 | 0.0000 +/- 0.0000 | 0.0202 +/- 0.0350 | 0.7667 | 0.3556 | 0.6277 |
| dba_backdoor | repguard | 0.5903 +/- 0.1233 | 0.0000 +/- 0.0000 | 0.3893 +/- 0.3940 | 0.9167 | 0.5556 | 0.6277 |
| dba_backdoor | class_aware_trust | 0.2998 +/- 0.0951 | 0.0000 +/- 0.0000 | 0.2048 +/- 0.2274 | 1.0000 | 0.0000 | 0.6277 |
| dba_backdoor | adaptive_catq | 0.4910 +/- 0.1856 | 0.0000 +/- 0.0000 | 0.4260 +/- 0.1864 | 1.0000 | 0.0000 | 0.6277 |
| dba_backdoor | hybrid_catq | 0.3568 +/- 0.0912 | 0.0000 +/- 0.0000 | 0.1879 +/- 0.2182 | 1.0000 | 0.2222 | 0.6277 |
| dba_backdoor | spectral_temporal_catq | 0.3162 +/- 0.0812 | 0.0000 +/- 0.0000 | 0.1936 +/- 0.1128 | 1.0000 | 0.0000 | 0.6277 |
| 6g_slice_flooding_backdoor | fedavg | 0.4884 +/- 0.1596 | 0.0000 +/- 0.0000 | 0.3860 +/- 0.2345 | 1.0000 | 0.0000 | 0.6277 |
| 6g_slice_flooding_backdoor | trimmed_mean | 0.5020 +/- 0.1349 | 0.0000 +/- 0.0000 | 0.8195 +/- 0.1701 | 1.0000 | 0.0000 | 0.6277 |
| 6g_slice_flooding_backdoor | coordinate_median | 0.6286 +/- 0.1214 | 0.0000 +/- 0.0000 | 0.4608 +/- 0.0477 | 1.0000 | 0.0000 | 0.6277 |
| 6g_slice_flooding_backdoor | multikrum | 0.5224 +/- 0.1060 | 0.0000 +/- 0.0000 | 0.0867 +/- 0.1415 | 0.8500 | 0.6667 | 0.6277 |
| 6g_slice_flooding_backdoor | foolsgold | 0.4675 +/- 0.1575 | 0.0000 +/- 0.0000 | 0.8633 +/- 0.2196 | 1.0000 | 0.0000 | 0.6277 |
| 6g_slice_flooding_backdoor | fltrust | 0.6302 +/- 0.0413 | 0.0000 +/- 0.0000 | 0.0637 +/- 0.0573 | 0.8333 | 0.3556 | 0.6277 |
| 6g_slice_flooding_backdoor | repguard | 0.4840 +/- 0.1879 | 0.0000 +/- 0.0000 | 0.4998 +/- 0.4726 | 1.0000 | 0.3333 | 0.6277 |
| 6g_slice_flooding_backdoor | class_aware_trust | 0.2913 +/- 0.0932 | 0.0000 +/- 0.0000 | 0.2281 +/- 0.2225 | 1.0000 | 0.0000 | 0.6277 |
| 6g_slice_flooding_backdoor | adaptive_catq | 0.4685 +/- 0.2371 | 0.0000 +/- 0.0000 | 0.6926 +/- 0.2807 | 1.0000 | 0.2222 | 0.6277 |
| 6g_slice_flooding_backdoor | hybrid_catq | 0.3447 +/- 0.0862 | 0.0000 +/- 0.0000 | 0.2248 +/- 0.2223 | 1.0000 | 0.2222 | 0.6277 |
| 6g_slice_flooding_backdoor | spectral_temporal_catq | 0.3121 +/- 0.0956 | 0.0000 +/- 0.0000 | 0.2534 +/- 0.1294 | 1.0000 | 0.0000 | 0.6277 |

## Pairwise Wilcoxon, TOST, and Bootstrap CI (spectral_temporal_catq vs Baselines)

| Attack | Baseline | Metric | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | TOST p |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| none | fedavg | macro_f1 | -0.1762 | [-0.2373, -0.1401] | 1.0000e+00 | 9.8170e-01 |
| none | fedavg | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fedavg | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fedavg | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | fedavg | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | multikrum | macro_f1 | -0.1762 | [-0.2373, -0.1401] | 1.0000e+00 | 9.8170e-01 |
| none | multikrum | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | multikrum | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | multikrum | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | multikrum | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | class_aware_trust | macro_f1 | +0.0513 | [+0.0022, +0.1008] | 1.0000e+00 | 8.0695e-01 |
| none | class_aware_trust | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | class_aware_trust | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | class_aware_trust | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | class_aware_trust | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | adaptive_catq | macro_f1 | -0.2196 | [-0.2937, -0.1670] | 1.0000e+00 | 9.8271e-01 |
| none | adaptive_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | adaptive_catq | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | adaptive_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | adaptive_catq | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | hybrid_catq | macro_f1 | +0.0048 | [-0.0584, +0.0510] | 1.0000e+00 | 3.4412e-01 |
| none | hybrid_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | hybrid_catq | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | hybrid_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| none | hybrid_catq | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | fedavg | macro_f1 | -0.1659 | [-0.2420, -0.0387] | 1.0000e+00 | 9.2488e-01 |
| backdoor_4sigma | fedavg | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | fedavg | backdoor_asr | -0.2220 | [-0.5437, +0.1200] | 1.0000e+00 | 7.9862e-01 |
| backdoor_4sigma | fedavg | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | fedavg | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | multikrum | macro_f1 | -0.1965 | [-0.3244, -0.0615] | 1.0000e+00 | 9.2714e-01 |
| backdoor_4sigma | multikrum | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | multikrum | backdoor_asr | +0.1035 | [-0.0200, +0.2626] | 1.0000e+00 | 7.8874e-01 |
| backdoor_4sigma | multikrum | atypical_acceptance_rate | +0.1500 | [+0.0000, +0.2500] | 1.0000e+00 | 8.8458e-01 |
| backdoor_4sigma | multikrum | detection_f1 | -0.6667 | [-1.0000, +0.0000] | 1.0000e+00 | 9.0404e-01 |
| backdoor_4sigma | class_aware_trust | macro_f1 | +0.0364 | [-0.0518, +0.1138] | 1.0000e+00 | 6.1742e-01 |
| backdoor_4sigma | class_aware_trust | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | class_aware_trust | backdoor_asr | +0.0056 | [-0.1111, +0.0680] | 1.0000e+00 | 4.1423e-01 |
| backdoor_4sigma | class_aware_trust | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | class_aware_trust | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | adaptive_catq | macro_f1 | -0.1356 | [-0.3830, -0.0033] | 1.0000e+00 | 7.7544e-01 |
| backdoor_4sigma | adaptive_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | adaptive_catq | backdoor_asr | -0.5591 | [-0.6869, -0.3204] | 1.0000e+00 | 9.7712e-01 |
| backdoor_4sigma | adaptive_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | adaptive_catq | detection_f1 | -0.2222 | [-0.6667, +0.0000] | 1.0000e+00 | 7.7056e-01 |
| backdoor_4sigma | hybrid_catq | macro_f1 | -0.0220 | [-0.1048, +0.0437] | 1.0000e+00 | 5.1639e-01 |
| backdoor_4sigma | hybrid_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | hybrid_catq | backdoor_asr | +0.0090 | [-0.1111, +0.0700] | 1.0000e+00 | 4.3547e-01 |
| backdoor_4sigma | hybrid_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| backdoor_4sigma | hybrid_catq | detection_f1 | -0.4444 | [-0.6667, +0.0000] | 1.0000e+00 | 9.0184e-01 |
| alie_cohort | fedavg | macro_f1 | -0.2014 | [-0.2520, -0.1528] | 1.0000e+00 | 9.8798e-01 |
| alie_cohort | fedavg | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | fedavg | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | fedavg | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | fedavg | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | multikrum | macro_f1 | -0.1419 | [-0.2071, -0.0589] | 1.0000e+00 | 9.4601e-01 |
| alie_cohort | multikrum | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | multikrum | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | multikrum | atypical_acceptance_rate | +0.0667 | [+0.0000, +0.2000] | 1.0000e+00 | 7.2180e-01 |
| alie_cohort | multikrum | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | class_aware_trust | macro_f1 | +0.0845 | [+0.0706, +0.1012] | 1.0000e+00 | 9.9065e-01 |
| alie_cohort | class_aware_trust | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | class_aware_trust | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | class_aware_trust | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | class_aware_trust | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | adaptive_catq | macro_f1 | -0.1568 | [-0.2129, -0.0905] | 1.0000e+00 | 9.6909e-01 |
| alie_cohort | adaptive_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | adaptive_catq | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | adaptive_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | adaptive_catq | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | hybrid_catq | macro_f1 | +0.0084 | [-0.0150, +0.0233] | 1.0000e+00 | 2.1599e-01 |
| alie_cohort | hybrid_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | hybrid_catq | backdoor_asr | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | hybrid_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| alie_cohort | hybrid_catq | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | fedavg | macro_f1 | -0.0891 | [-0.2652, +0.2033] | 1.0000e+00 | 6.5755e-01 |
| dba_backdoor | fedavg | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | fedavg | backdoor_asr | +0.0323 | [-0.0707, +0.0900] | 1.0000e+00 | 5.8318e-01 |
| dba_backdoor | fedavg | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | fedavg | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | multikrum | macro_f1 | -0.2727 | [-0.3232, -0.2090] | 1.0000e+00 | 9.9138e-01 |
| dba_backdoor | multikrum | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | multikrum | backdoor_asr | +0.1601 | [+0.0777, +0.2727] | 1.0000e+00 | 9.3096e-01 |
| dba_backdoor | multikrum | atypical_acceptance_rate | +0.2167 | [+0.0000, +0.4000] | 1.0000e+00 | 8.8305e-01 |
| dba_backdoor | multikrum | detection_f1 | -1.0000 | [-1.0000, -1.0000] | 1.0000e+00 | 1.0000e+00 |
| dba_backdoor | class_aware_trust | macro_f1 | +0.0164 | [-0.0490, +0.0560] | 1.0000e+00 | 4.6119e-01 |
| dba_backdoor | class_aware_trust | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | class_aware_trust | backdoor_asr | -0.0112 | [-0.1515, +0.0680] | 1.0000e+00 | 4.5587e-01 |
| dba_backdoor | class_aware_trust | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | class_aware_trust | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | adaptive_catq | macro_f1 | -0.1748 | [-0.3254, -0.0515] | 1.0000e+00 | 9.0327e-01 |
| dba_backdoor | adaptive_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | adaptive_catq | backdoor_asr | -0.2324 | [-0.3333, -0.1600] | 1.0000e+00 | 9.7245e-01 |
| dba_backdoor | adaptive_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | adaptive_catq | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | hybrid_catq | macro_f1 | -0.0407 | [-0.0958, -0.0078] | 1.0000e+00 | 7.3290e-01 |
| dba_backdoor | hybrid_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | hybrid_catq | backdoor_asr | +0.0056 | [-0.1313, +0.0900] | 1.0000e+00 | 4.2733e-01 |
| dba_backdoor | hybrid_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| dba_backdoor | hybrid_catq | detection_f1 | -0.2222 | [-0.6667, +0.0000] | 1.0000e+00 | 7.7056e-01 |
| 6g_slice_flooding_backdoor | fedavg | macro_f1 | -0.1763 | [-0.2420, -0.0750] | 1.0000e+00 | 9.5339e-01 |
| 6g_slice_flooding_backdoor | fedavg | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | fedavg | backdoor_asr | -0.1325 | [-0.4466, +0.1500] | 1.0000e+00 | 7.0900e-01 |
| 6g_slice_flooding_backdoor | fedavg | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | fedavg | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | multikrum | macro_f1 | -0.2103 | [-0.3681, -0.0615] | 1.0000e+00 | 9.1760e-01 |
| 6g_slice_flooding_backdoor | multikrum | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | multikrum | backdoor_asr | +0.1667 | [+0.0200, +0.3636] | 1.0000e+00 | 8.5597e-01 |
| 6g_slice_flooding_backdoor | multikrum | atypical_acceptance_rate | +0.1500 | [+0.0000, +0.2500] | 1.0000e+00 | 8.8458e-01 |
| 6g_slice_flooding_backdoor | multikrum | detection_f1 | -0.6667 | [-1.0000, +0.0000] | 1.0000e+00 | 9.0404e-01 |
| 6g_slice_flooding_backdoor | class_aware_trust | macro_f1 | +0.0208 | [-0.1012, +0.1138] | 1.0000e+00 | 5.0431e-01 |
| 6g_slice_flooding_backdoor | class_aware_trust | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | class_aware_trust | backdoor_asr | +0.0253 | [-0.0707, +0.1165] | 1.0000e+00 | 5.3434e-01 |
| 6g_slice_flooding_backdoor | class_aware_trust | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | class_aware_trust | detection_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | adaptive_catq | macro_f1 | -0.1564 | [-0.4396, +0.0000] | 1.0000e+00 | 7.8108e-01 |
| 6g_slice_flooding_backdoor | adaptive_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | adaptive_catq | backdoor_asr | -0.4392 | [-0.5455, -0.2621] | 1.0000e+00 | 9.7883e-01 |
| 6g_slice_flooding_backdoor | adaptive_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | adaptive_catq | detection_f1 | -0.2222 | [-0.6667, +0.0000] | 1.0000e+00 | 7.7056e-01 |
| 6g_slice_flooding_backdoor | hybrid_catq | macro_f1 | -0.0326 | [-0.1381, +0.0470] | 1.0000e+00 | 5.8007e-01 |
| 6g_slice_flooding_backdoor | hybrid_catq | rare_class_mean_recall | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | hybrid_catq | backdoor_asr | +0.0286 | [-0.0707, +0.1165] | 1.0000e+00 | 5.5560e-01 |
| 6g_slice_flooding_backdoor | hybrid_catq | atypical_acceptance_rate | +0.0000 | [+0.0000, +0.0000] | 1.0000e+00 | 0.0000e+00 |
| 6g_slice_flooding_backdoor | hybrid_catq | detection_f1 | -0.2222 | [-0.6667, +0.0000] | 1.0000e+00 | 7.7056e-01 |
