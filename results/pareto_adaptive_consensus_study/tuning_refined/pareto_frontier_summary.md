# 6G Defense Multi-Objective Pareto Frontier Summary

Selected Knee Point: `st_catq_lam0.25_ewma0.5_none`
Selected adaptive-consensus candidate: `adaptive_consensus_clip20_trust0.5`
Dataset Status: nftoniotv2/ is schema-only: found NetFlow v2 Features.csv (44 lines, 43 feature definitions), 0 traffic rows, and no NF-ToN-IoT-V2.parquet.
Run Config: samples=900, rounds=3, local_epochs=1, attacks=5

Energy is model-estimated and excludes server aggregation power. Aggregation CPU time is measured separately; it is not physical energy.

| Candidate | Compression | Pareto | Macro-F1 | MQTT Recall | Rare Recall | Backdoor ASR | Det F1 | Det FPR | ECE | Energy (est. mJ) | Aggregation CPU (s) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| st_catq_lam0.1_ewma0.5_none | none | YES | 0.4926 | 0.5806 | 0.1000 | 0.0247 | 0.2444 | 0.0244 | 0.1214 | 0.6277 | 0.503125 | 0.1632 |
| st_catq_lam0.1_ewma0.7_none | none | NO | 0.4926 | 0.5806 | 0.1000 | 0.0247 | 0.2444 | 0.0244 | 0.1214 | 0.6277 | 0.547917 | 0.1762 |
| st_catq_lam0.25_ewma0.5_none | none | YES | 0.5502 | 0.6167 | 0.1000 | 0.0266 | 0.2444 | 0.0133 | 0.0905 | 0.6277 | 0.505208 | 0.1557 |
| st_catq_lam0.25_ewma0.7_none | none | YES | 0.5502 | 0.6167 | 0.1000 | 0.0266 | 0.2444 | 0.0133 | 0.0905 | 0.6277 | 0.498958 | 0.1746 |
| st_catq_lam0.35_ewma0.5_none | none | YES | 0.5551 | 0.6028 | 0.0667 | 0.0274 | 0.2222 | 0.0378 | 0.0918 | 0.6277 | 0.497917 | 0.1792 |
| st_catq_lam0.35_ewma0.7_none | none | YES | 0.5551 | 0.6028 | 0.0667 | 0.0274 | 0.2222 | 0.0378 | 0.0918 | 0.6277 | 0.488542 | 0.1815 |
| hybrid_catq_lam0.1_mlp_none | none | YES | 0.1684 | 0.0611 | 0.0000 | 0.1363 | 0.1333 | 0.0000 | 0.1639 | 0.1322 | 0.042708 | 0.0493 |
| hybrid_catq_lam0.25_mlp_none | none | YES | 0.1774 | 0.0611 | 0.0000 | 0.1336 | 0.1333 | 0.0000 | 0.1695 | 0.1322 | 0.046875 | 0.0539 |
| adaptive_consensus_clip5_trust0.5 | none | NO | 0.2454 | 0.1122 | 0.0000 | 0.1259 | 0.1333 | 0.0111 | 0.2122 | 0.1322 | 0.036458 | 0.0567 |
| adaptive_consensus_clip5_trust1.5 | none | NO | 0.2492 | 0.1067 | 0.0000 | 0.1272 | 0.1333 | 0.0111 | 0.2302 | 0.1322 | 0.031250 | 0.0614 |
| adaptive_consensus_clip5_trust3 | none | YES | 0.2540 | 0.1122 | 0.0000 | 0.1279 | 0.1333 | 0.0244 | 0.2502 | 0.1322 | 0.037500 | 0.0585 |
| adaptive_consensus_clip5_trust6 | none | YES | 0.2532 | 0.1122 | 0.0000 | 0.1271 | 0.1333 | 0.0244 | 0.2609 | 0.1322 | 0.034375 | 0.0587 |
| adaptive_consensus_clip10_trust0.5 | none | NO | 0.2501 | 0.1122 | 0.0000 | 0.1207 | 0.1333 | 0.0111 | 0.2089 | 0.1322 | 0.033333 | 0.0548 |
| adaptive_consensus_clip10_trust1.5 | none | YES | 0.2524 | 0.1067 | 0.0000 | 0.1257 | 0.1333 | 0.0111 | 0.2270 | 0.1322 | 0.032292 | 0.0583 |
| adaptive_consensus_clip10_trust3 | none | YES | 0.2540 | 0.1122 | 0.0000 | 0.1279 | 0.1333 | 0.0244 | 0.2500 | 0.1322 | 0.038542 | 0.0565 |
| adaptive_consensus_clip10_trust6 | none | YES | 0.2532 | 0.1122 | 0.0000 | 0.1271 | 0.1333 | 0.0244 | 0.2601 | 0.1322 | 0.030208 | 0.0560 |
| adaptive_consensus_clip20_trust0.5 | none | YES | 0.2506 | 0.1122 | 0.0000 | 0.1199 | 0.1333 | 0.0111 | 0.2069 | 0.1322 | 0.029167 | 0.0547 |
| adaptive_consensus_clip20_trust1.5 | none | YES | 0.2524 | 0.1067 | 0.0000 | 0.1250 | 0.1333 | 0.0111 | 0.2272 | 0.1322 | 0.035417 | 0.0518 |
| adaptive_consensus_clip20_trust3 | none | YES | 0.2540 | 0.1122 | 0.0000 | 0.1279 | 0.1333 | 0.0244 | 0.2505 | 0.1322 | 0.033333 | 0.0584 |
| adaptive_consensus_clip20_trust6 | none | YES | 0.2532 | 0.1122 | 0.0000 | 0.1271 | 0.1333 | 0.0244 | 0.2602 | 0.1322 | 0.032292 | 0.0574 |
| adaptive_consensus_clip50_trust0.5 | none | NO | 0.2506 | 0.1122 | 0.0000 | 0.1199 | 0.1333 | 0.0111 | 0.2069 | 0.1322 | 0.032292 | 0.0616 |
| adaptive_consensus_clip50_trust1.5 | none | YES | 0.2524 | 0.1067 | 0.0000 | 0.1250 | 0.1333 | 0.0111 | 0.2272 | 0.1322 | 0.034375 | 0.0562 |
| adaptive_consensus_clip50_trust3 | none | YES | 0.2540 | 0.1122 | 0.0000 | 0.1279 | 0.1333 | 0.0244 | 0.2505 | 0.1322 | 0.036458 | 0.0563 |
| adaptive_consensus_clip50_trust6 | none | YES | 0.2532 | 0.1122 | 0.0000 | 0.1271 | 0.1333 | 0.0244 | 0.2602 | 0.1322 | 0.034375 | 0.0540 |
