# Deep-RL Federated Aggregator Selector: Pilot Results

## Study design

- Dataset: real NF-ToN-IoT-V2 records; 5000 sampled records, 41 features.
- Disjoint split: {'client_pool': 3200, 'root': 400, 'reward': 400, 'test': 1000}. Preprocessing was fitted only on federated-client training rows.
- Training episodes: 12 seeds; held-out evaluation seeds: [7101, 7102, 7103]; 3 rounds each.
- DoS condition: two of eight simulated clients withhold their model updates. This is not a packet flood or live network DDoS.
- Primary selector: Double DQN over six stateless aggregation methods. A CPU-cost reward ablation and a random selector are included.

## Held-out evaluation

| Condition | Method | Macro-F1 (mean ± SD) | Rare recall (mean ± SD) | Accuracy (mean ± SD) | Aggregation CPU s/round (mean ± SD) | Estimated edge mJ/client-round | Modeled URLLC latency ms |
|---|---|---:|---:|---:|---:|---:|---:|
| clean | dqn_quality | 0.4191 ± 0.1082 | 0.2292 ± 0.1987 | 0.6620 ± 0.0132 | 0.0260 ± 0.0090 | 0.6727 | 1.0792 |
| clean | dqn_cpu_aware | 0.3522 ± 0.0859 | 0.1111 ± 0.1925 | 0.5937 ± 0.0335 | 0.0208 ± 0.0090 | 0.6727 | 1.0792 |
| clean | random_selector | 0.3483 ± 0.0718 | 0.1111 ± 0.1925 | 0.6047 ± 0.0431 | 0.0208 ± 0.0090 | 0.6727 | 1.0792 |
| clean | fedavg | 0.4191 ± 0.1082 | 0.2292 ± 0.1987 | 0.6620 ± 0.0132 | 0.0000 ± 0.0000 | 0.6727 | 1.0792 |
| clean | trimmed_mean | 0.3644 ± 0.0784 | 0.1111 ± 0.1925 | 0.6217 ± 0.0273 | 0.0000 ± 0.0000 | 0.6727 | 1.0792 |
| clean | coordinate_median | 0.3367 ± 0.0365 | 0.1111 ± 0.1925 | 0.5720 ± 0.0502 | 0.0052 ± 0.0090 | 0.6727 | 1.0792 |
| clean | multikrum | 0.3190 ± 0.0540 | 0.1667 ± 0.1667 | 0.5590 ± 0.0560 | 0.0000 ± 0.0000 | 0.6727 | 1.0792 |
| clean | foolsgold | 0.4147 ± 0.0895 | 0.2222 ± 0.1925 | 0.6477 ± 0.0140 | 0.0000 ± 0.0000 | 0.6727 | 1.0792 |
| clean | fltrust | 0.3103 ± 0.0229 | 0.1111 ± 0.1925 | 0.5860 ± 0.0537 | 0.0000 ± 0.0000 | 0.6727 | 1.0792 |
| clean | repguard | 0.3929 ± 0.0840 | 0.1597 ± 0.1671 | 0.6393 ± 0.0280 | 0.0052 ± 0.0090 | 0.6727 | 1.0792 |
| clean | cr_sac | 0.3155 ± 0.0407 | 0.1111 ± 0.1925 | 0.5730 ± 0.0704 | 0.0417 ± 0.0090 | 0.6727 | 1.0792 |
| clean | cr_sac_no_momentum | 0.3331 ± 0.0260 | 0.1111 ± 0.1925 | 0.5967 ± 0.0659 | 0.0312 ± 0.0156 | 0.6727 | 1.0792 |
| clean | cag | 0.4114 ± 0.1014 | 0.2222 ± 0.1925 | 0.6577 ± 0.0138 | 44.4062 ± 6.8600 | 0.6727 | 1.0792 |
| clean | facs_fl | 0.3233 ± 0.0559 | 0.0486 ± 0.0842 | 0.5700 ± 0.0436 | 0.0052 ± 0.0090 | 0.6727 | 1.0792 |
| clean | classwise_risk_guard | 0.0633 ± 0.0281 | 0.1250 ± 0.1816 | 0.1190 ± 0.0656 | 0.0312 ± 0.0000 | 0.6727 | 1.0792 |
| simulated_update_withholding | dqn_quality | 0.4010 ± 0.0622 | 0.3264 ± 0.0120 | 0.5813 ± 0.0926 | 0.0156 ± 0.0000 | 0.6088 | 1.0792 |
| simulated_update_withholding | dqn_cpu_aware | 0.3945 ± 0.0116 | 0.2778 ± 0.0962 | 0.5880 ± 0.0507 | 0.0208 ± 0.0090 | 0.6088 | 1.0792 |
| simulated_update_withholding | random_selector | 0.3668 ± 0.0359 | 0.2361 ± 0.2055 | 0.5667 ± 0.0464 | 0.0156 ± 0.0000 | 0.6088 | 1.0792 |
| simulated_update_withholding | fedavg | 0.4010 ± 0.0622 | 0.3264 ± 0.0120 | 0.5813 ± 0.0926 | 0.0000 ± 0.0000 | 0.6088 | 1.0792 |
| simulated_update_withholding | trimmed_mean | 0.3572 ± 0.0177 | 0.1597 ± 0.1671 | 0.5770 ± 0.0634 | 0.0000 ± 0.0000 | 0.6088 | 1.0792 |
| simulated_update_withholding | coordinate_median | 0.3207 ± 0.0365 | 0.1111 ± 0.1925 | 0.5490 ± 0.0346 | 0.0052 ± 0.0090 | 0.6088 | 1.0792 |
| simulated_update_withholding | multikrum | 0.3888 ± 0.0961 | 0.3472 ± 0.0120 | 0.5390 ± 0.0860 | 0.0000 ± 0.0000 | 0.6088 | 1.0792 |
| simulated_update_withholding | foolsgold | 0.3847 ± 0.0731 | 0.2708 ± 0.1083 | 0.5587 ± 0.0766 | 0.0000 ± 0.0000 | 0.6088 | 1.0792 |
| simulated_update_withholding | fltrust | 0.3410 ± 0.0331 | 0.1597 ± 0.1671 | 0.5743 ± 0.0421 | 0.0000 ± 0.0000 | 0.6088 | 1.0792 |
| simulated_update_withholding | repguard | 0.3924 ± 0.0304 | 0.2778 ± 0.0962 | 0.5737 ± 0.0545 | 0.0052 ± 0.0090 | 0.6088 | 1.0792 |
| simulated_update_withholding | cr_sac | 0.3367 ± 0.0657 | 0.1111 ± 0.1925 | 0.5723 ± 0.0821 | 0.0312 ± 0.0000 | 0.6088 | 1.0792 |
| simulated_update_withholding | cr_sac_no_momentum | 0.3251 ± 0.0467 | 0.1111 ± 0.1925 | 0.5693 ± 0.0670 | 0.0365 ± 0.0090 | 0.6088 | 1.0792 |
| simulated_update_withholding | cag | 0.3699 ± 0.0574 | 0.2778 ± 0.0962 | 0.5550 ± 0.0773 | 45.0312 ± 6.1656 | 0.6088 | 1.0792 |
| simulated_update_withholding | facs_fl | 0.3876 ± 0.0442 | 0.2778 ± 0.2107 | 0.5313 ± 0.0919 | 0.0104 ± 0.0090 | 0.6088 | 1.0792 |
| simulated_update_withholding | classwise_risk_guard | 0.0633 ± 0.0281 | 0.1250 ± 0.1816 | 0.1190 ± 0.0656 | 0.0260 ± 0.0090 | 0.6088 | 1.0792 |

### Observed leaders (descriptive, not statistically selected)

- clean: Macro-F1 leader **dqn_quality** (0.4191); rare-recall leader **dqn_quality** (0.2292); lowest aggregator CPU **fedavg** (0.000000 s/round).
- simulated_update_withholding: Macro-F1 leader **dqn_quality** (0.4010); rare-recall leader **multikrum** (0.3472); lowest aggregator CPU **fedavg** (0.000000 s/round).

### Adaptive-controller overhead

- clean, dqn_quality: policy inference CPU 0.0000 ms/episode and wall 1.8118 ms/episode over three rounds.
- clean, dqn_cpu_aware: policy inference CPU 5.2083 ms/episode and wall 2.3018 ms/episode over three rounds.
- clean, random_selector: policy inference CPU 0.0000 ms/episode and wall 0.1625 ms/episode over three rounds.
- simulated_update_withholding, dqn_quality: policy inference CPU 0.0000 ms/episode and wall 4.2983 ms/episode over three rounds.
- simulated_update_withholding, dqn_cpu_aware: policy inference CPU 0.0000 ms/episode and wall 2.3879 ms/episode over three rounds.
- simulated_update_withholding, random_selector: policy inference CPU 0.0000 ms/episode and wall 0.4694 ms/episode over three rounds.

## Controller and ablations

- The learned component is an aggregation controller, not an IDS classifier: its 16-dimensional state summarizes update-norm dispersion, pairwise update cosine similarities, root-gradient alignment, client availability, round progress, and the previous action.
- Double DQN uses two 64-unit ReLU hidden layers and selects among FedAvg, Trimmed Mean, Coordinate Median, MultiKrum, FLTrust, and RepGuard. Stateful defenses are evaluated as fixed baselines rather than switched dynamically.
- Ablations compare quality-only reward, the same reward with a measured host-CPU penalty, and a random selector. All 12 registered defenses are included as fixed baselines.
- Claude's earlier design feedback favored a contextual bandit as the primary method for this short-horizon/low-episode setup, with a small DQN as a secondary pilot; it discouraged hierarchical skill/options learning at this scale. This is design advice, not experimental evidence.

## Attack and protocol audit

| Name in repository | What is implemented | Evidence limitation |
|---|---|---|
| `dos_availability` | Withholds selected clients' model updates inside the simulator. | No packets, sockets, traffic flood, or service outage are generated. |
| `ddos` | Synthetic 6G feature/label poisoning and update boosting using 6G DDoS feature indices/classes. | Not a live DDoS flood; the synthetic class ID must not be reused for NF-ToN-IoT-V2 labels. |
| `mqtt` | Synthetic MQTT-feature poisoning/evasion using generated MQTT feature names and class IDs. | No MQTT broker, packet capture, or MQTT client protocol exchange is present. |
| `DUSDOS` / `DUS-DOS` | No matching registered attack identifier was found. | Do not treat it as an implemented experiment. |

The NF-ToN-IoT-V2 loader removes identity columns by default and maps observed attack names to sorted integer IDs with Benign at zero. The benchmark uses its real records; attack labels in the synthetic 6G generator are not transferred to this data.

## Architecture and related-work positioning

- The current dataset input is tabular flow data; the model registry supports MLP and residual MLP. LSTM/GRU/TCN/Transformer sequence models are not justified unless a temporal window or sequence is constructed from timestamped flows; the current loaded schema has no usable sequence ordering.
- A tree ensemble (e.g. gradient-boosted trees) is a useful tabular IDS comparator, but it is not integrated into federated aggregation in this study. A small decision tree could be tested later to distill controller decisions for edge deployment.
- Relevant prior work includes [FedDRL (arXiv:2208.02442)](https://arxiv.org/abs/2208.02442), [DearFSAC (arXiv:2201.12701)](https://arxiv.org/abs/2201.12701), and the distinct ranking-FL attack study [The Puppeteer's Attack (arXiv:2601.14687)](https://arxiv.org/abs/2601.14687). The latter is not a direct benchmark of this model-update IDS setup.
- These adjacent papers do not establish novelty. The present code is an exploratory combination of a learned selector and existing aggregators; no prior-art superiority claim is made.


## Energy and timing

- Per-round model-reported edge energy is an estimate, not a hardware measurement. It assumes 5 pJ/FLOP, the repository's URLLC radio model, SNR 20 dB, and no RIS hardware.
- The reported edge estimate covers average-client training compute and uplink transmission; it omits server aggregation energy and power-state/idle energy. The fleet estimate multiplies the per-client estimate by participating clients.
- Aggregation CPU/wall time and policy inference CPU/wall time are measured on this host. They are reported separately from estimated joules; no conversion from host CPU time to physical energy is claimed.
- Traffic generation, MQTT broker behavior, protocol-level DDoS, and packet-level latency are not measured in this simulator study.

## Interpretation

On this pilot split, the highest held-out Macro-F1 was dqn_quality (0.4191) in clean operation and dqn_quality (0.4010) with simulated update withholding. The CPU-aware DQN selector achieved Macro-F1 0.3945 under update withholding. These are observed means across three seeds, not a claim that the learned selector beats prior art.

The best observed fixed defense is descriptive on this held-out pilot split; it is not a universal winner. With only three evaluation seeds and one dataset sample/split, results are exploratory and do not establish statistical superiority or novelty.

The repository's DDoS and MQTT classes are synthetic feature/update poisoning scenarios, not live protocol floods. The NF-ToN-IoT-V2 multiclass label mapping is generated from sorted labels and must not be assumed to match the synthetic 6G attack class IDs.
