# Exact and LSH matching (full run)

| name | rank1_accuracy | exact_neighbor_agreement | candidate_pairs | mean_candidates | total_seconds | speedup_vs_exact |
| --- | --- | --- | --- | --- | --- | --- |
| Exact 1-NN | 2.94% | 100.0% | 137,569,441 | 11,729 | 39.1 | 1.00 |
| LSH (bucket 0.5, 3 tables) | 2.40% | 63.0% | 50,106,192 | 4,272 | 42.8 | 0.91 |
| LSH (bucket 1, 5 tables) | 2.91% | 96.5% | 108,243,138 | 9,229 | 81.9 | 0.48 |
