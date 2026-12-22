# Fixed-Holder-Mass Rare-Class Defense Findings

## Executive summary

This follow-up addresses the holder-weight confound and compares several existing
aggregators on all three locally identified NF-ToN-IoT-V2 rare classes. It does
not complete the broader attack-by-defense study.

At `f=2, k=3`, FLTrust had the highest measured rare-class recall for each of
the three classes in this experiment. That is a scoped result, not a general
recommendation: FLTrust uses a trusted server root set, and these trials did not
include malicious clients or client outages. The energy model estimates the
same cost for every defense, so it cannot identify an energy winner.

The fixed-holder-mass `k` sweep found a nonzero FedAvg-versus-Multi-Krum
difference only at `k=1`. For `k=2..5`, both methods had zero rare-class recall
in every seed. Those floor results are inconclusive; they are not evidence of
equivalence or restored availability.

## Experiment scope

- Dataset: NF-ToN-IoT-V2, sampled using the existing stratified-reservoir
  sampler; 2,500 sampled rows, a disjoint 120-row server root set, then a
  75/25 train/test split.
- Federated setup: 10 clients, 5 communication rounds, `f=2`, paired seeds
  3001-3020.
- Rare IDs used in the repository's mapping: 1 (backdoor traffic), 5 (mitm),
  and 7 (ransomware). “Backdoor traffic” here is a dataset class label, not a
  trigger-poisoning attack.
- Holder-mass control: each non-concentrated class contributes approximately
  one client’s baseline share (1/10) to the holder group, regardless of `k`;
  all examples of the selected class are partitioned among the holders. The
  real-data `k` sweep verified identical holder/background fractions across
  `k` within every seed. Across seeds, the holder group's background share was
  9.95%-10.14%, and its total sample share was 12.10%-12.77%.
- Aggregators at `k=3`: FedAvg, Multi-Krum, Coordinate Median, Trimmed Mean,
  and FLTrust. Each class was concentrated separately; the comparison is
  availability-only.
- Support: per-seed test support was 8-21 positives for IDs 1 and 5, and
  11-20 positives for ID 7.

## Fixed-mass `k` sweep: class ID 1, FedAvg vs Multi-Krum

Recall intervals below are paired Student-t 95% intervals. The single nonzero
comparison is Holm-adjusted across the five tested `k` cells.

| `k` | FedAvg recall (95% CI) | Multi-Krum recall | Difference (MK - FedAvg) | Holm-adjusted p | MK holder acceptance |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.181 [0.047, 0.315] | 0.000 | -0.181 | 0.0535 | 0.000 |
| 2 | 0.000 | 0.000 | 0.000 | 1.000 | 0.990 |
| 3 | 0.000 | 0.000 | 0.000 | 1.000 | 0.997 |
| 4 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 5 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |

At `k=1`, Multi-Krum accepted no designated holder updates and its recall was
zero, while FedAvg recall averaged 0.181. The difference did not meet the
0.05 threshold after Holm correction. At `k=2..5`, acceptance telemetry rises
but both methods remain at zero recall. This means acceptance alone is not a
measure of rare-class service, and these cells cannot establish that the
methods are equivalent.

## Defense comparison at `f=2, k=3`

Recall intervals are 95% percentile-bootstrap intervals over the 20 seed-level
values. Macro-F1 is the mean over seeds. The adjusted p-values use one Holm
family containing the 12 paired comparisons of each non-FedAvg method against
FedAvg across the three classes.

| Class ID | Aggregator | Rare recall (95% bootstrap CI) | Mean macro-F1 | Holm p vs FedAvg |
|---:|---|---:|---:|---:|
| 1 | FedAvg | 0.000 [0.000, 0.000] | 0.455 | — |
| 1 | Multi-Krum | 0.000 [0.000, 0.000] | 0.450 | 1.000 |
| 1 | Coordinate Median | 0.047 [0.000, 0.142] | 0.438 | 1.000 |
| 1 | Trimmed Mean | 0.433 [0.265, 0.603] | 0.479 | 0.0011 |
| 1 | FLTrust | 0.974 [0.947, 0.994] | 0.519 | <0.0001 |
| 5 | FedAvg | 0.000 [0.000, 0.000] | 0.544 | — |
| 5 | Multi-Krum | 0.000 [0.000, 0.000] | 0.539 | 1.000 |
| 5 | Coordinate Median | 0.000 [0.000, 0.000] | 0.540 | 1.000 |
| 5 | Trimmed Mean | 0.000 [0.000, 0.000] | 0.536 | 1.000 |
| 5 | FLTrust | 0.358 [0.205, 0.526] | 0.516 | 0.0037 |
| 7 | FedAvg | 0.000 [0.000, 0.000] | 0.492 | — |
| 7 | Multi-Krum | 0.000 [0.000, 0.000] | 0.489 | 1.000 |
| 7 | Coordinate Median | 0.000 [0.000, 0.000] | 0.491 | 1.000 |
| 7 | Trimmed Mean | 0.000 [0.000, 0.000] | 0.492 | 1.000 |
| 7 | FLTrust | 0.603 [0.426, 0.766] | 0.497 | <0.0001 |

The leading method varies in effect size by class. FLTrust's server-root-data
assumption is part of this comparison and should be stated in any interpretation.
The low per-seed positive support and five-round training limit generalization.

## Energy and runtime

The benchmark now records the repository's modeled 6G energy telemetry. For
these five-round, 10-client trials, the estimate was **9.8774 mJ total system
energy** and **2.376 x 10^9 uplink bits/J** under the configured URLLC profile
(20 dB SNR, 64 RIS elements). The estimated uplink component was 6.1180 mJ.
These estimates were identical across aggregators in this setup.

These are assumption-based estimates, not power-meter measurements. The model
uses an assumed compute energy per FLOP and uplink transmit-power assumptions;
it does not account for defense-specific aggregation CPU energy. Runtime is
recorded separately in each raw trial and is machine-dependent. Consequently,
the energy results do not support ranking the defenses by energy efficiency.

## Limitations and remaining work

1. These runs are not an attack matrix: no Byzantine poisoning or unavailable
   clients were enabled. No packets were sent; this is not a live DoS/DDoS test.
2. No bucketed aggregator was included. The comparison covers four existing
   defenses plus FedAvg, not every defense in the repository.
3. Only one real dataset was available for this run. No second dataset is
   claimed, and synthetic data would not substitute for it.
4. Training is five rounds. Longer training, attack-conditioned defense
   comparisons, and broader `f` values remain to be run.
5. The 20-seed class-ID comparisons are at `k=3`; only class ID 1 has the
   fixed-mass `k=1..5` sweep.
6. Results and manuscript text were not merged into `paper/main.tex`. The
   experiment-runner changes were uncommitted when these runs were performed;
   the recorded Git commit is the repository `HEAD`, not a clean snapshot of
   those working-tree changes.

## Reproducible artifacts

- Fixed-mass class-1 `k` sweep:
  [raw results](../results/review_fixed_holder_mass_class1_f2_k1_5_20260719.json),
  [analysis](./analysis_out_fixed_holder_mass_class1_f2_k1_5_20260719.json).
- Class ID 1 defense comparison:
  [raw results](../results/review_energy_fixed_mass_defenses_class1_f2_k3_20260719.json),
  [analysis](./analysis_out_energy_fixed_mass_defenses_class1_f2_k3_20260719.json).
- Class ID 5 defense comparison:
  [raw results](../results/review_energy_fixed_mass_defenses_class5_f2_k3_20260719.json),
  [analysis](./analysis_out_energy_fixed_mass_defenses_class5_f2_k3_20260719.json).
- Class ID 7 defense comparison:
  [raw results](../results/review_energy_fixed_mass_defenses_class7_f2_k3_20260719.json),
  [analysis](./analysis_out_energy_fixed_mass_defenses_class7_f2_k3_20260719.json).
- Run commands and protocol notes: [scripts/README.md](../scripts/README.md).

Dataset SHA-256: `4e8c9ac5cfda1ba1b3f1dbe450feed0dde48b809425bf65eabcd23086afb6624`.
The final repository test run passed **122 tests**.
