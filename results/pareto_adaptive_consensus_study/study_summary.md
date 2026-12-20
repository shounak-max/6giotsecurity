# Adaptive-Consensus Defense Study

## Outcome

The adaptive-consensus method was implemented and evaluated, but it did **not** beat the existing defenses in this holdout run. It is not presented as the best method or as a validated novel contribution.

The tuned candidate was `adaptive_consensus_clip20_trust0.5` with parameters `{"client_clip_norm": 20.0, "cusum_drift": 0.15, "ewma_alpha": 0.6, "server_clip_norm": 10.0, "trust_sensitivity": 0.5}`. It was chosen using 3 training seeds (5201-5203), 5 attack scenarios, 3 rounds, and a 24-candidate grid. The independent holdout used seeds 6201, 6202, 6203, 6204, 6205.

Holdout matrix: 19 attack scenarios x 12 defenses x 5 seeds = 1,140 trial runs, each with 3 FL rounds (900 synthetic samples, 6 clients, 1 malicious/unavailable client, one local epoch, MLP, no compression).

Equal-weight mean Macro-F1 across attack scenarios: **0.1125** for the candidate versus **0.2408** for `multikrum`; the candidate led on **0/19** attacks. Paired by seed after averaging each seed across the attack set: mean difference -0.1283, 95% bootstrap CI [-0.1521, -0.1029], Wilcoxon p=0.0625 (n=5 seeds).

## Pooled holdout metrics

Means below give each attack scenario equal weight. Energy is the model-based estimate; aggregation CPU is measured process CPU time summed over the three rounds, not physical energy.

| Defense | Macro-F1 | Synthetic MQTT recall | Rare-class recall | Malicious detection F1 | Backdoor ASR (all scenarios) | Estimated system energy (mJ) | Aggregation CPU (s/3 rounds) | Macro-F1 attack wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| multikrum | 0.2408 | 0.1346 | 0.0000 | 0.3684 | 0.1799 | 3.2176 | 0.002632 | 18 |
| fedavg | 0.1703 | 0.0509 | 0.0000 | 0.0000 | 0.3232 | 3.2176 | 0.001151 | 1 |
| spectral_temporal_catq | 0.1570 | 0.0423 | 0.0000 | 0.4579 | 0.3086 | 3.2176 | 0.069737 | 0 |
| coordinate_median | 0.1486 | 0.0364 | 0.0000 | 0.0000 | 0.3364 | 3.2176 | 0.007730 | 0 |
| foolsgold | 0.1327 | 0.0574 | 0.0000 | 0.0000 | 0.3555 | 3.2176 | 0.003454 | 0 |
| trimmed_mean | 0.1303 | 0.0083 | 0.0000 | 0.0000 | 0.3458 | 3.2176 | 0.003947 | 0 |
| adaptive_catq | 0.1283 | 0.0114 | 0.0000 | 0.2772 | 0.3548 | 3.2176 | 0.049342 | 0 |
| fltrust | 0.1212 | 0.0211 | 0.0000 | 0.2632 | 0.3362 | 3.2176 | 0.006579 | 0 |
| repguard | 0.1143 | 0.0096 | 0.0000 | 0.0842 | 0.3463 | 3.2176 | 0.001974 | 0 |
| pareto_adaptive_consensus | 0.1125 | 0.0061 | 0.0000 | 0.1579 | 0.3549 | 3.2176 | 0.034375 | 0 |
| hybrid_catq | 0.0800 | 0.0005 | 0.0000 | 0.2421 | 0.3684 | 3.2176 | 0.048026 | 0 |
| class_aware_trust | 0.0741 | 0.0000 | 0.0000 | 0.0000 | 0.3653 | 3.2176 | 0.034211 | 0 |

Selected scenario checks:

| Scenario | Top Macro-F1 defense | Top Macro-F1 | Candidate Macro-F1 | Candidate detection F1 | Candidate ASR | Candidate availability |
|---|---|---:|---:|---:|---:|---:|
| none | fedavg | 0.2236 | 0.1704 | 0.0000 | 0.0000 | 1.000 |
| dos_availability | multikrum | 0.2657 | 0.1803 | 0.0000 | 0.0000 | 0.833 |
| backdoor_2sigma | multikrum | 0.2529 | 0.0866 | 0.2000 | 0.9585 | 1.000 |
| dba_backdoor | multikrum | 0.2410 | 0.0994 | 0.8000 | 0.9580 | 1.000 |
| slow_drift | multikrum | 0.2545 | 0.1623 | 0.0000 | 0.0000 | 1.000 |

For the two tested backdoor cases, candidate ASR was 0.9585 (backdoor_2sigma) and 0.9580 (dba_backdoor). The candidate did not demonstrate effective backdoor suppression in this holdout.

Candidate approximate aggregation operation count averaged 3939678 over the 95 trial runs where reported; this is an operation-count estimate only, not energy.

## Interpretation and limitations

- No single defense won every scenario. MultiKrum had the highest equal-weight pooled Macro-F1 in this refined holdout, but that is not a universal recommendation.
- Rare-class mean recall was zero across the pooled defenses in this small synthetic run. This signals a dataset/partition/holdout limitation; it is not evidence that rare-class defenses are equivalent.
- The energy estimator ties defenses under matched model/client settings because it excludes defense aggregation power. Aggregation CPU timing is provided separately; no hardware power or joule measurements were taken.
- DoS is simulated by withholding one client update in-process. It creates no DDoS packets and does not model a detector for absent clients; observed availability was 5/6. MQTT_Flood/MQTT_Malformed are synthetic labels/features only; there is no live MQTT broker/client.
- The project has no real NF-ToN-IoT traffic in the checked data folder (`schema_only`); these findings are from synthetic 6G data only.
- A bounded prior-art check found strong neighboring work in root-trust aggregation (FLTrust), Byzantine robust coordinate aggregation, temporal poisoning detection (FLDetector), and multi-objective federated optimization. No exact combined disclosure was identified in that limited search, which does not establish novelty or patentability.

## Reproducible outputs

- `tuning_refined/pareto_optimization_results.json` - candidates, Pareto fronts, selected candidate, objectives, seed/attack settings, and baseline comparisons.
- `holdout_refined/6g_comprehensive_benchmark.json` - all per-seed records and summaries for the 19 x 12 x 5 holdout matrix.
- `holdout_refined/6g_statistical_significance_table.md` - paired per-attack comparisons of the tuned candidate against all other defenses.

Prior-art references: [FLTrust](https://doi.org/10.14722/ndss.2021.24434), [Byzantine-robust aggregation](https://doi.org/10.48550/arXiv.1803.01498), [FLDetector](https://doi.org/10.1145/3534678.3539231), and [Multi-Objective Evolutionary Federated Learning](https://doi.org/10.1109/TNNLS.2019.2919699).
