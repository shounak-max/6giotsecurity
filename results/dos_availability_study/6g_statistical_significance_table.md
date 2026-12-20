# 6G Comprehensive Benchmark Statistical Significance (fedavg)

DoS availability runs withhold selected synthetic client updates in-process; no network traffic, MQTT broker, or external target is used. Energy values are profiler estimates, not hardware measurements.

## Aggregated Defense Summary by Attack

| Attack | Defense | Availability | Macro-F1 | Rare Recall | Backdoor ASR | Atypical Acc | Det F1 | Inference+tx (mJ) | Est. client-round energy (mJ) | Est. system energy (mJ) | Round energy efficiency (bits/J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| dos_availability | fedavg | 0.833 | 0.0524 +/- 0.0033 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.8333 | 0.0000 | 0.1322 | 0.1666 | 0.8331 | 3038840536.54 |

## Pairwise Wilcoxon, TOST, and Bootstrap CI (fedavg vs Baselines)

| Attack | Baseline | Metric | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | TOST p |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
