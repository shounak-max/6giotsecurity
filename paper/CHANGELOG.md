# Evidence Work Changelog

## Current evidence and paper alignment

- Completed the 20-seed all-mode real-data run in `results/review_experiments_all.json` (seeds 3001--3020; source commit `5305fda`).
- Recorded sampler version, dataset SHA-256, software versions, operating system, CPU model, logical cores, RAM, and seed list with the result.
- Regenerated `paper/analysis_out_all.json` and the evidence figures from the saved result file.
- Corrected the holder-acceptance expression: `(k-f)/k` is a worst-case lower bound, not an upper bound.
- Aligned the manuscript's methods and tables with the current 2,500-flow/5-round, 10,000-flow/30-round, layout, and simulated-poisoning configurations.
- Distinguished concentrated class-1 recall from three-class mean recall, reported the class-1 test-support range, and added complementary Macro-F1 and accuracy results.
- Removed an unsupported parity-check result from the current-results section and clarified that the deterministic placebo removes the first typical client IDs.
- Updated the poisoning figure to show individual seed values and mean +/- standard deviation without overlapping arm annotations.

## Earlier engineering changes

- Added provenance utilities and per-round accepted-holder telemetry.
- Added seed-level concentrated-class recall, paired inference, bootstrap intervals, Holm correction, and zero-variance handling to the paper analysis workflow.
- Added holder-dropped-from-FedAvg, forced-inclusion, placebo, layout, longer-training, and simulated-poisoning experiment arms.
- Made the Makefile interpreter configurable and documented cross-platform dataset/setup/analysis commands in `scripts/README.md`.
- Updated the CR-SAC behavior and dataset cache identity; focused tests cover the changed behavior.

## Remaining limitations

- The NF-ToN-IoT-V2 source dataset is not bundled. Independent reruns require obtaining the matching file and checking its recorded SHA-256.
- Each primary test split has only 8--21 positives for the focused class; broader test support and additional datasets/classes are needed.
- The main research claim remains narrow: one dataset, a short IID primary sweep, a limited layout boundary, and one simulated trigger setup.
- Energy/latency values from the repository's profiler are modeled estimates, not device measurements.
- The related-work comparison is selective; a source-verified comprehensive prior-art search is still needed before making a strong novelty claim.
