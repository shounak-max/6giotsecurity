# Evidence Work Changelog

## Code changes

- Added `fl_ids/utils/provenance.py` with git hash, sampler version, runtime versions, CPU, core count, RAM, OS, dataset SHA-256 and seeds.
- Added `fl_ids/utils/metrics.py::compute_concentrated_class_recall`.
- Tightened `MultiKrum` in `fl_ids/defense/distance_filters.py`: rejects `n < 2f+3`, validates `f >= 0`, and defaults to exactly `n-f` kept updates.
- Added per-round accepted atypical-holder IDs/counts to simulator telemetry.
- Corrected forced inclusion to pin all available holders while keeping exactly `n-f` accepted updates.
- Added resumable experiment modes: sweep, controls, layout, longer, and poisoning.
- Added holder-dropped-from-FedAvg and random-typical placebo arms.
- Added per-seed test-positive/support counts, per-round kept-holder lower-bound telemetry, and class-ID-selectable concentrated recall.
- Added paired sign-flip randomization and explicit zero-variance ceiling flags to analysis.
- Added `scripts/run_review_experiments.py` for the f/k sweep, placebo and forced-inclusion controls, paired layout variants, longer training, and tightened poisoning.
- Replaced the paper analysis script with per-seed t intervals, paired bootstrap intervals, Holm correction, and 0.05 TOST.
- Replaced the paper figure script with color-blind-safe evidence figures.
- Added `Makefile` and `scripts/README.md` reproduction commands.

## Cleanup findings

- The existing test suite passed 111 tests before changes.
- The old availability-MultiKrum rows were identical to FedAvg because `dos_availability` has no attack object, so the runner passed `malicious_ids=[]` and therefore `f=0` to Multi-Krum. This is a protocol bug in the old runner configuration, not evidence of a changed update-selection algorithm.
- The old result files were not modified.
- No repository file named `paper/` existed before the uploaded archive; the archive was extracted to `paper/`.
- `main.tex` was not edited.

## Still open

- The complete 20-seed matrix was stopped after 68 minutes before final JSON output. It remains blocked by runtime; no partial or fabricated evidence was produced.
- A 2-seed sweep smoke completed and saved `results/review_experiment_smoke_20261221.json`; it is pipeline validation only, not a reviewer result.
- Paper reference verification is in progress; 2026 entries found by arXiv or Crossref were updated with full authors and/or DOI where available.
