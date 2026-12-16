import argparse
import csv
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gesture_features import (CSV_COLUMNS, FEATURE_VERSION, GESTURE_CLASSES, classify_with_rules,
                              hand_features, make_synthetic_hand)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RANDOM_SEED = 42


LEARNED_MODELS = ["kNN", "MLP", "SVM"]
CV_TIE_MARGIN = 0.005


def main():
    args = parse_arguments()
    if args.synthetic_demo:
        data_paths = [make_synthetic_dataset(HERE / "data" / "synthetic" / "gestures_synthetic.csv")]
        model_path = HERE / "models" / "gesture_model_synthetic.joblib"
        reports_dir = HERE / "reports" / "synthetic"
    else:
        data_paths = [Path(path) for path in args.data] if args.data else [HERE / "data" / "gestures.csv"]
        model_path = Path(args.output) if args.output else HERE / "models" / "gesture_model.joblib"
        reports_dir = Path(args.reports) if args.reports else HERE / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(data_paths)
    features = np.array([hand_features(row_landmarks(row), row["hand_side"]) for row in rows])
    labels = np.array([str(row["label"]) for row in rows])
    distances = np.array([float(row["distance_m"]) for row in rows])
    sessions = np.array([row["session"] for row in rows])
    landmarks = [row_landmarks(row) for row in rows]
    hand_sides = [row["hand_side"] for row in rows]
    print(f"[train] {len(rows)} samples: {dict(Counter(labels.tolist()))}")

    train_index, test_index = split_indices(labels, sessions, args.split, args.test_size, distances)
    print(f"[train] train {len(train_index)} / test {len(test_index)} samples ({args.split} split)")

    candidates = {
        "kNN": GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                            {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9],
                             "kneighborsclassifier__weights": ["uniform", "distance"]},
                            cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)),
        "MLP": GridSearchCV(make_pipeline(StandardScaler(),
                                          MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1500,
                                                        random_state=RANDOM_SEED)),
                            {"mlpclassifier__alpha": [1e-4, 1e-3, 1e-2]},
                            cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)),
        "SVM": GridSearchCV(make_pipeline(StandardScaler(),
                                          CalibratedClassifierCV(SVC(random_state=RANDOM_SEED), ensemble=False)),
                            {"calibratedclassifiercv__estimator__C": [1, 10, 100],
                             "calibratedclassifiercv__estimator__gamma": ["scale", 0.01]},
                            cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)),
    }
    LEARNED_MODELS[:] = list(candidates)
    results = {}
    for name, search in candidates.items():
        started = time.perf_counter()
        search.fit(features[train_index], labels[train_index])
        fit_seconds = time.perf_counter() - started
        test_predictions = search.predict(features[test_index])
        results[name] = {
            "model": search.best_estimator_,
            "best_params": search.best_params_,
            "cv_accuracy": search.best_score_,
            "test_accuracy": accuracy_score(labels[test_index], test_predictions),
            "test_predictions": test_predictions,
            "fit_seconds": fit_seconds,
            "ms_per_prediction": time_one_prediction(search.best_estimator_, features[test_index][0]),
        }
        print(f"[train] {name}: CV {search.best_score_:.3f}  test {results[name]['test_accuracy']:.3f}  "
              f"{search.best_params_}")

    rule_predictions = np.array([classify_with_rules(landmarks[i], hand_sides[i])[0] for i in test_index])
    results["rules"] = {"model": None, "best_params": {}, "cv_accuracy": float("nan"),
                        "test_accuracy": accuracy_score(labels[test_index], rule_predictions),
                        "test_predictions": rule_predictions, "fit_seconds": 0.0,
                        "ms_per_prediction": float("nan")}
    print(f"[train] rules baseline: test {results['rules']['test_accuracy']:.3f}")

    best_cv = max(results[name]["cv_accuracy"] for name in LEARNED_MODELS)
    near_best = [name for name in LEARNED_MODELS if results[name]["cv_accuracy"] >= best_cv - CV_TIE_MARGIN]
    best_name = min(near_best, key=lambda name: results[name]["ms_per_prediction"])
    best = results[best_name]
    joblib.dump({"model": best["model"], "model_name": best_name, "feature_version": FEATURE_VERSION,
                 "classes": list(best["model"].classes_), "trained_at": datetime.now().isoformat(timespec="seconds"),
                 "samples": len(rows), "cv_accuracy": best["cv_accuracy"], "test_accuracy": best["test_accuracy"]},
                model_path)
    print(f"[train] best = {best_name} -> saved {model_path}")

    recorded = set(labels.tolist())
    class_order = [name for name in GESTURE_CLASSES if name in recorded] + sorted(recorded - set(GESTURE_CLASSES))
    write_reports(reports_dir, results, best_name, labels[test_index], distances[test_index], class_order,
                  data_paths, len(rows), Counter(labels.tolist()), args.split, model_path)
    print(f"[train] reports written to {reports_dir}")


def load_rows(paths):
    rows = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"No dataset at {path}. Record one first: python collect_gestures.py --distance 1")
        with open(path, newline="", encoding="utf-8") as csv_file:
            rows += list(csv.DictReader(csv_file))
    if len(rows) < 20:
        raise SystemExit(f"Only {len(rows)} samples - record more (aim for ~200 per class).")
    return rows


def row_landmarks(row):
    return np.array([[float(row[f"x{i}"]), float(row[f"y{i}"]), float(row[f"z{i}"])] for i in range(21)])


def split_indices(labels, sessions, split_mode, test_size, distances=None):
    all_indices = np.arange(len(labels))
    if split_mode == "distance":
        farthest = distances.max()
        if len(set(distances.tolist())) < 2:
            raise SystemExit("--split distance needs recordings at 2 or more distances")
        return all_indices[distances < farthest], all_indices[distances == farthest]
    if split_mode == "session":
        if len(set(sessions)) < 3:
            raise SystemExit("--split session needs at least 3 recording sessions")
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_SEED)
        train_index, test_index = next(splitter.split(all_indices, labels, groups=sessions))
        return train_index, test_index
    return train_test_split(all_indices, test_size=test_size, stratify=labels, random_state=RANDOM_SEED)


def time_one_prediction(model, feature_vector, repeats=200):
    sample = feature_vector.reshape(1, -1)
    model.predict_proba(sample)
    started = time.perf_counter()
    for _ in range(repeats):
        model.predict_proba(sample)
    return (time.perf_counter() - started) * 1000 / repeats


def write_reports(folder, results, best_name, true_labels, test_distances, class_order, data_paths,
                  total_samples, class_counts, split_mode, model_path):
    best = results[best_name]

    with open(folder / "classification_report.txt", "w", encoding="utf-8") as report_file:
        for name in LEARNED_MODELS + ["rules"]:
            report_file.write(f"===== {name}{'  (SAVED MODEL)' if name == best_name else ''} =====\n")
            report_file.write(classification_report(true_labels, results[name]["test_predictions"],
                                                    labels=class_order, zero_division=0))
            report_file.write("\n")

    plot_confusion_matrix(folder / "confusion_matrix.png", true_labels, best["test_predictions"], class_order,
                          f"{best_name} - test accuracy {best['test_accuracy']:.1%}")
    plot_confusion_matrix(folder / "confusion_matrix_rules.png", true_labels, results["rules"]["test_predictions"],
                          class_order, f"rules baseline - test accuracy {results['rules']['test_accuracy']:.1%}")

    with open(folder / "model_comparison.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["model", "cv_accuracy", "test_accuracy", "ms_per_prediction", "fit_seconds", "best_params"])
        for name, result in results.items():
            writer.writerow([name, f"{result['cv_accuracy']:.4f}", f"{result['test_accuracy']:.4f}",
                             f"{result['ms_per_prediction']:.3f}", f"{result['fit_seconds']:.1f}", result["best_params"]])

    by_distance = accuracy_by_distance(results, true_labels, test_distances)
    with open(folder / "accuracy_by_distance.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["model", "distance_m", "test_samples", "accuracy"])
        for (name, distance), (count, accuracy) in sorted(by_distance.items()):
            writer.writerow([name, distance, count, f"{accuracy:.4f}"])
    plot_accuracy_by_distance(folder / "accuracy_by_distance.png", by_distance)

    lines = [
        f"# Gesture classifier - training report ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        f"- data: {', '.join(str(path) for path in data_paths)}",
        f"- samples: {total_samples}  per class: {dict(class_counts)}",
        f"- split: {split_mode}, test part = {len(true_labels)} samples (never seen during training or model choice)",
        f"- saved model: **{best_name}** -> `{model_path.name}` (best cross-validation accuracy; within "
        f"{CV_TIE_MARGIN:.1%} of the best, the fastest model is chosen because it runs on the Pi)",
        "",
        "| model | 5-fold CV accuracy (train) | test accuracy | ms per prediction | best parameters |",
        "|---|---|---|---|---|",
    ]
    for name, result in results.items():
        cv_text = "-" if np.isnan(result["cv_accuracy"]) else f"{result['cv_accuracy']:.1%}"
        ms_text = "-" if np.isnan(result["ms_per_prediction"]) else f"{result['ms_per_prediction']:.2f}"
        lines.append(f"| {name} | {cv_text} | {result['test_accuracy']:.1%} | {ms_text} | {result['best_params'] or '-'} |")
    lines += ["", "## Test accuracy by distance", "", "| model | distance | samples | accuracy |", "|---|---|---|---|"]
    for (name, distance), (count, accuracy) in sorted(by_distance.items()):
        lines.append(f"| {name} | {distance} m | {count} | {accuracy:.1%} |")
    lines += ["", "Files: `confusion_matrix.png`, `confusion_matrix_rules.png`, `accuracy_by_distance.png`, "
              "`classification_report.txt`, `model_comparison.csv`, `accuracy_by_distance.csv`."]
    (folder / "training_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def accuracy_by_distance(results, true_labels, test_distances):
    table = {}
    for name, result in results.items():
        groups = defaultdict(list)
        for truth, prediction, distance in zip(true_labels, result["test_predictions"], test_distances):
            groups[distance].append(truth == prediction)
        for distance, hits in groups.items():
            table[(name, distance)] = (len(hits), float(np.mean(hits)))
    return table


def plot_confusion_matrix(path, true_labels, predictions, class_order, title):
    matrix = confusion_matrix(true_labels, predictions, labels=class_order)
    figure, axes = plt.subplots(figsize=(5.5, 4.8))
    image = axes.imshow(matrix, cmap="Blues")
    axes.set_xticks(range(len(class_order)), class_order, rotation=30)
    axes.set_yticks(range(len(class_order)), class_order)
    axes.set_xlabel("predicted")
    axes.set_ylabel("true")
    axes.set_title(title)
    for row in range(len(class_order)):
        for column in range(len(class_order)):
            value = matrix[row, column]
            axes.text(column, row, str(value), ha="center", va="center",
                      color="white" if value > matrix.max() / 2 else "black")
    figure.colorbar(image, ax=axes, fraction=0.046)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_accuracy_by_distance(path, by_distance):
    figure, axes = plt.subplots(figsize=(5.5, 3.8))
    for name in LEARNED_MODELS + ["rules"]:
        points = sorted((distance, accuracy) for (model, distance), (_count, accuracy) in by_distance.items() if model == name)
        if points:
            axes.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=name)
    axes.set_xlabel("distance to camera (m)")
    axes.set_ylabel("test accuracy")
    axes.set_ylim(0, 1.05)
    axes.grid(alpha=0.3)
    axes.legend()
    axes.set_title("Gesture accuracy vs distance (held-out test set)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def make_synthetic_dataset(path, samples_per_class_and_distance=70):
    rng = np.random.default_rng(RANDOM_SEED)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for distance in (1.0, 2.0, 3.0):
            for label in GESTURE_CLASSES:
                for sample in range(samples_per_class_and_distance):
                    side = "left" if sample % 2 else "right"
                    hand = make_synthetic_hand(label, rng, hand_side=side, scale_px=90 / distance,
                                               noise=0.03 + 0.04 * (distance - 1))
                    row = {"label": label, "distance_m": distance, "hand_side": side,
                           "session": f"synthetic_{sample % 4}", "timestamp": "0"}
                    for index, (x, y, z) in enumerate(hand):
                        row[f"x{index}"], row[f"y{index}"], row[f"z{index}"] = f"{x:.2f}", f"{y:.2f}", f"{z:.2f}"
                    writer.writerow(row)
    print(f"[train] wrote synthetic dataset {path}")
    return path


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the gesture classifier (kNN vs MLP vs SVM)")
    parser.add_argument("--data", nargs="+", help="dataset CSV file(s) (default: data/gestures.csv)")
    parser.add_argument("--output", help="model file (default: models/gesture_model.joblib)")
    parser.add_argument("--reports", help="reports folder (default: reports/)")
    parser.add_argument("--split", choices=["random", "session", "distance"], default="random",
                        help="random = stratified 80/20; session = whole recording sessions held out")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--synthetic-demo", action="store_true",
                        help="generate FAKE data and train on it (tests the script; never overwrites the real model)")
    return parser.parse_args()


if __name__ == "__main__":
    main()
