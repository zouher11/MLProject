"""Benchmark étendu des deux tâches de Road ai.

Pour chaque tâche, comparer les 3 modèles existants et 5 modèles ajoutés,
avec 3 sélections de variables × 2 stratégies d'équilibrage, soit
48 configurations. Le test n'intervient
jamais dans la sélection.

Exécution complète : python -m backend.expanded_benchmark
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectFromModel, SelectPercentile, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from backend.ml_pipeline import load_data

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "backend" / "models" / "expanded_benchmark"
SEED = 42
SELECTIONS = ("Toutes", "ANOVA_50pct", "Importance_RF_50pct")
BALANCING = ("Sans_correction", "Correction_train")
# Modèles existants : SVM, RandomForest et kNN.
# Ajouts : LogisticRegression, ExtraTrees, DecisionTree, GaussianNB et MLP.
MODELS = ("SVM", "RandomForest", "kNN", "LogisticRegression", "ExtraTrees",
          "DecisionTree", "GaussianNB", "MLP")
RESAMPLED_MODELS = {"kNN", "GaussianNB", "MLP"}
WEIGHTED_MODELS = set(MODELS) - RESAMPLED_MODELS
TASKS = ("binary", "obstacle_type")


def half_features(values):
    """Nombre de variables conservées, sous une forme sérialisable par joblib."""
    return max(1, values.shape[1] // 2)


def configurations():
    return [(model, selection, balancing)
            for model in MODELS for selection in SELECTIONS for balancing in BALANCING]


def estimator(name, balancing, seed=SEED):
    weight = "balanced" if balancing == "Correction_train" and name in WEIGHTED_MODELS else None
    models = {
        "SVM": SVC(C=10, kernel="rbf", class_weight=weight, probability=True,
                   cache_size=512, random_state=seed),
        "LogisticRegression": LogisticRegression(C=1, class_weight=weight, max_iter=1500,
                                                  random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                               class_weight=weight, n_jobs=1, random_state=seed),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2,
                                           class_weight=weight, n_jobs=1, random_state=seed),
        "kNN": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=1),
        "DecisionTree": DecisionTreeClassifier(max_depth=15, min_samples_leaf=3,
                                               class_weight=weight, random_state=seed),
        "GaussianNB": GaussianNB(var_smoothing=1e-9),
        "MLP": MLPClassifier(hidden_layer_sizes=(96,), alpha=0.001, batch_size=128,
                             max_iter=180, tol=1e-3, n_iter_no_change=15,
                             early_stopping=False, random_state=seed),
    }
    return models[name]


def selector(name, seed=SEED):
    if name == "Toutes":
        return "passthrough"
    if name == "ANOVA_50pct":
        return SelectPercentile(f_classif, percentile=50)
    return SelectFromModel(
        RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=1,
                               random_state=seed),
        threshold=-np.inf, max_features=half_features,
    )


def make_pipeline(model, selection, balancing, seed=SEED):
    if (model, selection, balancing) not in configurations():
        raise ValueError("Configuration inconnue.")
    return Pipeline([
        ("variance", VarianceThreshold()),
        ("scaler", StandardScaler()),
        ("selection", selector(selection, seed)),
        ("model", estimator(model, balancing, seed)),
    ])


def balanced_sample(x, y, model, balancing, seed=SEED):
    """Suréchantillonner uniquement les estimateurs sans poids de classes."""
    if balancing != "Correction_train" or model not in RESAMPLED_MODELS:
        return x, y
    rng = np.random.default_rng(seed)
    counts = Counter(y)
    target = max(counts.values())
    indices = []
    for label in sorted(counts):
        available = np.flatnonzero(y == label)
        indices.extend(available)
        indices.extend(rng.choice(available, target - len(available), replace=True))
    indices = np.asarray(indices)
    rng.shuffle(indices)
    return x[indices], y[indices]


def metrics(model, x, y, labels):
    predicted = model.predict(x)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "f1_macro": float(f1_score(y, predicted, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=labels).tolist(),
        "report": classification_report(y, predicted, labels=labels, output_dict=True, zero_division=0),
    }


def task_arrays(rows, x, task):
    types = np.array([row["class"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    if task == "binary":
        eligible = np.ones(len(rows), dtype=bool)
        y = np.where(types == "no_obstacle", "no_obstacle", "obstacle")
    elif task == "obstacle_type":
        eligible = types != "no_obstacle"
        y = types
    else:
        raise ValueError(f"Tâche inconnue : {task}")
    masks = {split: eligible & (splits == split) for split in ("train", "validation", "test")}
    labels = sorted(set(y[eligible]))
    return x, y, masks, labels


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_screening(path):
    """Relire un point de reprise sans modifier les types des métriques."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("validation_accuracy", "validation_f1_macro", "fit_seconds"):
            row[key] = float(row[key])
        row["fit_samples"] = int(row["fit_samples"])
        row["convergence_warning"] = row["convergence_warning"].lower() == "true"
    return rows


def screen_task(rows, x, task, output):
    x, y, masks, labels = task_arrays(rows, x, task)
    checkpoint = output / "screening_results.csv"
    allowed = set(configurations())
    results = [row for row in read_screening(checkpoint)
               if (row["model"], row["selection"], row["balancing"]) in allowed]
    write_csv(checkpoint, results)
    completed = {(row["model"], row["selection"], row["balancing"]) for row in results}
    for index, (model_name, selection, balancing) in enumerate(configurations(), 1):
        if (model_name, selection, balancing) in completed:
            continue
        print(f"[{task} {index:02d}/{len(configurations())}] "
              f"{model_name} / {selection} / {balancing}", flush=True)
        train_x, train_y = balanced_sample(x[masks["train"]], y[masks["train"]],
                                           model_name, balancing)
        pipeline = make_pipeline(model_name, selection, balancing)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter("always", ConvergenceWarning)
            pipeline.fit(train_x, train_y)
        validation = metrics(pipeline, x[masks["validation"]], y[masks["validation"]], labels)
        results.append({
            "task": task, "model": model_name, "selection": selection,
            "balancing": balancing, "validation_accuracy": validation["accuracy"],
            "validation_f1_macro": validation["f1_macro"],
            "fit_seconds": round(time.perf_counter() - started, 3),
            "fit_samples": len(train_y),
            "convergence_warning": any(issubclass(item.category, ConvergenceWarning) for item in caught),
        })
        write_csv(checkpoint, results)
    return results, (x, y, masks, labels)


def finalists(screening, arrays, task, output):
    x, y, masks, labels = arrays
    family_winners = []
    for name in MODELS:
        candidates = [row for row in screening if row["model"] == name]
        family_winners.append(max(candidates,
                                  key=lambda row: (row["validation_f1_macro"],
                                                   row["validation_accuracy"])))
    winner = max(family_winners,
                 key=lambda row: (row["validation_f1_macro"], row["validation_accuracy"]))
    development = masks["train"] | masks["validation"]
    final_results = []
    selected_pipeline = None
    for row in family_winners:
        model_name, selection, balancing = row["model"], row["selection"], row["balancing"]
        train_x, train_y = balanced_sample(x[development], y[development], model_name, balancing)
        pipeline = make_pipeline(model_name, selection, balancing)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter("always", ConvergenceWarning)
            pipeline.fit(train_x, train_y)
        test = metrics(pipeline, x[masks["test"]], y[masks["test"]], labels)
        final_results.append({
            **row, "test_accuracy": test["accuracy"], "test_f1_macro": test["f1_macro"],
            "test_confusion_matrix": json.dumps(test["confusion_matrix"]),
            "final_fit_seconds": round(time.perf_counter() - started, 3),
            "final_fit_samples": len(train_y),
            "final_convergence_warning": any(issubclass(item.category, ConvergenceWarning)
                                             for item in caught),
        })
        if model_name == winner["model"]:
            selected_pipeline = pipeline
            winner_test = test
    write_csv(output / "finalists.csv", final_results)
    joblib.dump({"task": task, "model": winner["model"], "labels": labels,
                 "selection": winner["selection"], "balancing": winner["balancing"],
                 "pipeline": selected_pipeline}, output / "selected_pipeline.joblib", compress=3)
    summary = {"task": task, "configuration_count": len(screening), "labels": labels,
               "selection_criterion": "validation_f1_macro puis validation_accuracy",
               "winner": winner, "winner_test": winner_test,
               "family_winners": family_winners}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    return summary


def run(tasks=TASKS):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    (OUTPUT / "run_status.json").write_text(
        json.dumps({"status": "running", "tasks": list(tasks)}, indent=2), encoding="utf-8")
    print("Audit et extraction des caractéristiques HOG + HSV...", flush=True)
    rows, x, audit = load_data()
    summaries = {}
    for task in tasks:
        task_output = OUTPUT / task
        task_output.mkdir(parents=True, exist_ok=True)
        screening, arrays = screen_task(rows, x, task, task_output)
        summaries[task] = finalists(screening, arrays, task, task_output)
    configuration_count = len(configurations())
    result = {"status": "complete", "configuration_count_per_task": configuration_count,
              "total_configuration_count": configuration_count * len(tasks), "tasks": summaries,
              "dataset_counts": audit["counts"],
              "elapsed_seconds": round(time.perf_counter() - started, 1)}
    (OUTPUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    (OUTPUT / "run_status.json").write_text(
        json.dumps({"status": "complete", "elapsed_seconds": result["elapsed_seconds"]}, indent=2),
        encoding="utf-8")
    print(f"Benchmark terminé en {result['elapsed_seconds']} s.", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("both", *TASKS), default="both")
    args = parser.parse_args()
    run(TASKS if args.task == "both" else (args.task,))


if __name__ == "__main__":
    main()
