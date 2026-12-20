# 6G Defense Multi-Objective Pareto Frontier Summary

Selected Knee Point: `adaptive_consensus_clip10_trust3`
Dataset Status: nftoniotv2/ is schema-only: found NetFlow v2 Features.csv (44 lines, 43 feature definitions), 0 traffic rows, and no NF-ToN-IoT-V2.parquet.
Run Config: samples=900, rounds=3, local_epochs=1, attacks=5

Energy is model-estimated and excludes server aggregation power. Aggregation CPU time is measured separately; it is not physical energy.

| Candidate | Compression | Pareto | Macro-F1 | Rare Recall | Backdoor ASR | Det F1 | ECE | Energy (est. mJ) | Aggregation CPU (s) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| st_catq_lam0.1_ewma0.5_none | none | NO | 0.5129 | 0.0000 | 0.0406 | 0.3778 | 0.1530 | 0.6277 | 0.593750 | 0.1700 |
| st_catq_lam0.1_ewma0.7_none | none | YES | 0.5129 | 0.0000 | 0.0406 | 0.3778 | 0.1530 | 0.6277 | 0.514583 | 0.1666 |
| st_catq_lam0.25_ewma0.5_none | none | NO | 0.5761 | 0.0000 | 0.0110 | 0.3556 | 0.1435 | 0.6277 | 0.607292 | 0.1777 |
| st_catq_lam0.25_ewma0.7_none | none | YES | 0.5761 | 0.0000 | 0.0110 | 0.3556 | 0.1435 | 0.6277 | 0.571875 | 0.1631 |
| st_catq_lam0.35_ewma0.5_none | none | YES | 0.6103 | 0.0000 | 0.0088 | 0.3333 | 0.1340 | 0.6277 | 0.535417 | 0.1769 |
| st_catq_lam0.35_ewma0.7_none | none | NO | 0.6103 | 0.0000 | 0.0088 | 0.3333 | 0.1340 | 0.6277 | 0.544792 | 0.1796 |
| hybrid_catq_lam0.1_mlp_none | none | YES | 0.0981 | 0.0000 | 0.1756 | 0.0000 | 0.1718 | 0.1322 | 0.051042 | 0.0631 |
| hybrid_catq_lam0.25_mlp_none | none | YES | 0.1044 | 0.0000 | 0.1769 | 0.0000 | 0.1854 | 0.1322 | 0.046875 | 0.0564 |
| adaptive_consensus_clip5_trust1.5 | none | NO | 0.1442 | 0.0000 | 0.1814 | 0.3556 | 0.2011 | 0.1322 | 0.031250 | 0.0604 |
| adaptive_consensus_clip5_trust3 | none | YES | 0.1492 | 0.0000 | 0.1795 | 0.3556 | 0.1960 | 0.1322 | 0.031250 | 0.0597 |
| adaptive_consensus_clip10_trust1.5 | none | YES | 0.1433 | 0.0000 | 0.1801 | 0.3556 | 0.2025 | 0.1322 | 0.035417 | 0.0587 |
| adaptive_consensus_clip10_trust3 | none | YES | 0.1465 | 0.0000 | 0.1795 | 0.3556 | 0.1948 | 0.1322 | 0.037500 | 0.0614 |
