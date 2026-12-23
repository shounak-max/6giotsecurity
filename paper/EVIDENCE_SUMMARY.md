# Evidence Summary and Reviewer-Style Scorecard

This is an evidence-based internal assessment, not an external peer review or an Agent Council verdict. Scores rate how well each reported measure supports the paper's claims, not the numerical performance itself.

## Evidence anchor

- Current result: [`results/review_experiments_all.json`](../results/review_experiments_all.json)
- Re-analysis: [`analysis_out_all.json`](./analysis_out_all.json), generated from the result file by [`analysis.py`](./analysis.py)
- Experiment commit: `5305fda9774782af7bcd7a89ef05955ad2e1972b`
- Dataset SHA-256: `4e8c9ac5cfda1ba1b3f1dbe450feed0dde48b809425bf65eabcd23086afb6624`
- Seeds: 3001--3020 (20 paired runs)
- Primary f=2 sweep: 2,500 sampled flows, disjoint 120-flow root set, 75/25 train/test split, five rounds, class ID 1 concentrated among k holders
- The source dataset is not included in the repository. The saved hash and sampler version improve provenance but do not remove the need to obtain the same source file for an independent rerun.
- The primary test splits contain only 8--21 class-1 positives per seed (median 16). Thus each seed's recall is a coarse estimate.
- Direct prior-art checks: Yahya's 2026 journal article studies rare classes held by all, two, or one honest client and reports 0% recall for some one-holder Multi-Krum cases ([DOI](https://doi.org/10.31185/wjes.v14.i4.1055)); Noura and Salman report under-represented testbed exclusion in cross-testbed FL-IDS ([arXiv](https://arxiv.org/abs/2612.13972)); and Aljumaily et al. report 40.7% acceptance for atypical versus 93.5% for typical sites ([arXiv](https://arxiv.org/abs/2610.12704)). The official PMLR abstract for [BOBA](https://proceedings.mlr.press/v238/bao24a.html) addresses label skew and reports selection bias in standard robust aggregators. The manuscript now describes its contribution as a bounded replication/extension, not the discovery of holder-count sensitivity.

## Primary f=2 evidence

| k | FedAvg class-1 recall | Multi-Krum class-1 recall | Paired difference (95% t CI) | Holder acceptance | Worst-case lower bound |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1589 | 0.0000 | -0.1589 [-0.2918, -0.0260] | 0.0% | 0.0% |
| 2 | 0.8634 | 0.0000 | -0.8634 [-0.9850, -0.7417] | 1.0% | 0.0% |
| 3 | 0.9267 | 0.5236 | -0.4031 [-0.6591, -0.1472] | 57.7% | 33.3% |
| 4 | 0.9743 | 0.9743 | 0.0000 | 82.0% | 50.0% |
| 6 | 0.9743 | 0.9743 | 0.0000 | 88.2% | 66.7% |

Complementary per-arm means (three-class mean recall, Macro-F1, accuracy) are reported in [`main.tex`](./main.tex) and `analysis_out_all.json`. The all-mode result also contains f=1 and f=3 sweep/control cells; those are not summarized as primary paper claims.

## Other current results

- **Controls (f=2, k=1,2,3):** dropping two typical clients from FedAvg gave concentrated recall 0.5113, 0.9267, and 0.9743; forcing holders into Multi-Krum gave 0.4119, 0.9743, and 0.9743; dropping the first min(k,f) holders from FedAvg gave 0.0 in each cell. The placebo is not neutral, and the controls do not establish a general causal mechanism.
- **Longer training:** with 10,000 flows and 30 rounds, both methods had zero class-1 recall at k=1,2; at k=3 FedAvg was 0.0495 versus 0 for Multi-Krum; at k=5 both were 0.9905. This weakens a simple claim that the short-run result generalizes.
- **Layout:** the paired Dirichlet-minus-IID class-1 recall difference was +0.2531 (95% paired-t CI [-0.0589, +0.5652], paired sign-flip p=0.1006). Concentrating all three rare classes reduced class-1 recall from 0.5236 to 0.0333 (95% paired-t CI for the difference [-0.7024, -0.2782], paired sign-flip p=0.0007).
- **Simulated poisoning:** FedAvg vs Multi-Krum ASR was 0.9066 vs 0.3533; class-1 recall was 0.9743 under both. The poisoners are simulated, and all ten clients are class-1 holders in this comparison. It is not evidence of a generally superior defense.
- **Energy and latency:** repository profiler outputs are model-based estimates, not device measurements. They are excluded from the paper's empirical claims.

## Metric-by-metric score

Scoring guide: 0 = invalid or unavailable; 5 = useful but materially limited; 10 = strong, well-powered, independently replicated measurement.

| Measure | Score / 10 | Reviewer rationale |
|---|---:|---|
| Concentrated-class recall | 5 | Directly answers the narrow question and uses paired seeds, but only 8--21 positive examples per test seed and one primary traffic class. |
| Three-class mean recall | 5 | Provides broader class coverage, but averaging can conceal the behavior of individual classes; per-class uncertainty should be reported. |
| Holder acceptance | 6 | Directly measures the proposed mechanism and is summarized per seed, but acceptance alone is not causal evidence and is sensitive to this partition/selection rule. |
| Macro-F1 | 5 | Captures global class balance, but remains modest (roughly 0.42--0.52) and the main effect may be diluted by the common classes. |
| Accuracy | 4 | Available in per-seed outcomes, but less informative under enriched/imbalanced class support and not the primary endpoint. |
| Backdoor ASR | 4 | Operationally measurable in the simulator, but covers one trigger and one poisoning configuration on one dataset. |
| Energy / latency estimates | 1 | Formula-based estimates are not hardware observations; they should not support deployment claims. |
| Seed-level uncertainty and tests | 6 | Paired seed-level intervals and a stated Holm family improve inference; small test support and limited independent datasets remain major constraints. |

## Overall reviewer-style verdict

**4.5/10 — weak reject.** Dimension scores: novelty 3, technical soundness 5, experimental rigor 5, reproducibility 6, external validity 3 (weights 20%, 25%, 25%, 15%, 15%; weighted score 4.45, rounded to 4.5). Reproducibility scores higher than the earlier assessment because the complete result now has a code commit, sampler identity, dataset hash, environment, seed list, and regenerated analysis output. Novelty scores lower after verifying direct prior work on rare classes held by one, two, and all honest clients. These offsetting review changes do not constitute new scientific evidence.

## Highest-value next work

1. Increase class-1 test support substantially and report per-class counts and uncertainty; repeat on additional intrusion datasets and rare classes.
2. Freeze the primary endpoint and planned contrasts before running, then report all f/k cells and multiplicity-adjusted inference.
3. Randomize placebo client identities across seeds; the current placebo removes the first typical IDs.
4. Expand non-IID and longer-training studies without pooling them with the current short IID sweep.
5. Add a clean, cross-platform dataset/setup path and verify a fresh independent rerun against the recorded source hash.
6. Keep energy/latency claims explicitly modeled unless measured on specified hardware; complete the prior-art search and, if broadening the experiment, compare against heterogeneity-aware BOBA/bucketing and Bulyan under a frozen protocol.
