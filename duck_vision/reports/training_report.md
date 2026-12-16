# Gesture classifier - training report (2026-12-16 04:52)

- data: D:\Theo\Uni\ISR\CV\DUCK\duck_vision\data\gestures.csv
- samples: 1498  per class: {'OPEN_PALM': 371, 'FIST': 425, 'V_SIGN': 447, 'NONE': 255}
- split: random, test part = 300 samples (never seen during training or model choice)
- saved model: **MLP** -> `gesture_model.joblib` (best cross-validation accuracy; within 0.5% of the best, the fastest model is chosen because it runs on the Pi)

| model | 5-fold CV accuracy (train) | test accuracy | ms per prediction | best parameters |
|---|---|---|---|---|
| kNN | 97.1% | 99.3% | 0.45 | {'kneighborsclassifier__n_neighbors': 1, 'kneighborsclassifier__weights': 'uniform'} |
| MLP | 97.7% | 99.3% | 0.21 | {'mlpclassifier__alpha': 0.0001} |
| SVM | 98.0% | 99.3% | 0.90 | {'calibratedclassifiercv__estimator__C': 100, 'calibratedclassifiercv__estimator__gamma': 'scale'} |
| rules | - | 94.7% | - | - |

## Test accuracy by distance

| model | distance | samples | accuracy |
|---|---|---|---|
| MLP | 1.0 m | 202 | 99.0% |
| MLP | 2.0 m | 98 | 100.0% |
| SVM | 1.0 m | 202 | 99.0% |
| SVM | 2.0 m | 98 | 100.0% |
| kNN | 1.0 m | 202 | 99.0% |
| kNN | 2.0 m | 98 | 100.0% |
| rules | 1.0 m | 202 | 92.1% |
| rules | 2.0 m | 98 | 100.0% |

Files: `confusion_matrix.png`, `confusion_matrix_rules.png`, `accuracy_by_distance.png`, `classification_report.txt`, `model_comparison.csv`, `accuracy_by_distance.csv`.
