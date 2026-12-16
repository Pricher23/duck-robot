# Gesture classifier - training report (2026-12-16 04:52)

- data: D:\Theo\Uni\ISR\CV\DUCK\duck_vision\data\gestures.csv
- samples: 1498  per class: {'OPEN_PALM': 371, 'FIST': 425, 'V_SIGN': 447, 'NONE': 255}
- split: distance, test part = 476 samples (never seen during training or model choice)
- evaluation only (trained on 1 m, tested on 2 m) - the robot keeps `gesture_model.joblib`; best here = **SVM** (best cross-validation accuracy; within 0.5% of the best, the fastest model is chosen because it runs on the Pi)

| model | 5-fold CV accuracy (train) | test accuracy | ms per prediction | best parameters |
|---|---|---|---|---|
| kNN | 96.6% | 100.0% | 0.49 | {'kneighborsclassifier__n_neighbors': 1, 'kneighborsclassifier__weights': 'uniform'} |
| MLP | 97.2% | 98.9% | 0.19 | {'mlpclassifier__alpha': 0.0001} |
| SVM | 97.7% | 100.0% | 0.81 | {'calibratedclassifiercv__estimator__C': 10, 'calibratedclassifiercv__estimator__gamma': 'scale'} |
| rules | - | 100.0% | - | - |

## Test accuracy by distance

| model | distance | samples | accuracy |
|---|---|---|---|
| MLP | 2.0 m | 476 | 98.9% |
| SVM | 2.0 m | 476 | 100.0% |
| kNN | 2.0 m | 476 | 100.0% |
| rules | 2.0 m | 476 | 100.0% |

Files: `confusion_matrix.png`, `confusion_matrix_rules.png`, `accuracy_by_distance.png`, `classification_report.txt`, `model_comparison.csv`, `accuracy_by_distance.csv`.
