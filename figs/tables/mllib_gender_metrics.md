# Gender prediction on held-out participants (full run)

| model | train_participants | test_participants | accuracy | precision_weighted | recall_weighted | f1_weighted | auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Majority baseline | 9,383 | 2,346 | 0.513 | 0.263 | 0.513 | 0.348 | 0.500 |
| Logistic regression | 9,383 | 2,346 | 0.595 | 0.596 | 0.595 | 0.590 | 0.637 |
| Random forest | 9,383 | 2,346 | 0.606 | 0.608 | 0.606 | 0.602 | 0.647 |
