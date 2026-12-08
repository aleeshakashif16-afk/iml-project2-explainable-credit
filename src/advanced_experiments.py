"""Run expanded model and explanation experiments without changing app artifacts."""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import SEED
from explain import ARTIFACTS, explain_lime, feature_names, load_model, top_features


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "UCI_Credit_Card.csv"
EXPERIMENTS = ROOT / "experiments"
TARGET = "default.payment.next.month"
N_ITER = 50
N_SPLITS = 5
STABILITY_SEEDS = list(range(10))


def append_csv(path, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def prepare_data():
    data = pd.read_csv(DATA_PATH).drop(columns=["ID"])
    data["EDUCATION"] = data["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    data["MARRIAGE"] = data["MARRIAGE"].replace({0: 3})
    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )


def model_searches():
    models = [
        (
            "LogisticRegression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(max_iter=2000, random_state=SEED),
                    ),
                ]
            ),
            {
                "classifier__C": loguniform(1e-4, 1e3),
                "classifier__class_weight": [None, "balanced"],
                "classifier__solver": ["lbfgs", "liblinear"],
            },
        ),
        (
            "RandomForest",
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {
                "n_estimators": [200, 300, 500, 700, 1000],
                "max_depth": [None, 10, 20, 30, 40],
                "min_samples_split": [2, 5, 10, 20],
                "min_samples_leaf": [1, 2, 4, 8],
                "max_features": ["sqrt", "log2", 0.5],
            },
        ),
        (
            "XGBoost",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=1,
            ),
            {
                "n_estimators": [200, 300, 400, 600, 800],
                "max_depth": [3, 4, 5, 6, 8],
                "learning_rate": loguniform(0.005, 0.1),
                "subsample": uniform(0.65, 0.35),
                "colsample_bytree": uniform(0.65, 0.35),
                "min_child_weight": [1, 3, 5, 7],
                "reg_lambda": loguniform(0.1, 10),
            },
        ),
        (
            "LightGBM",
            LGBMClassifier(random_state=SEED, n_jobs=1, verbosity=-1),
            {
                "n_estimators": [200, 300, 500, 700, 1000],
                "learning_rate": loguniform(0.005, 0.1),
                "num_leaves": [15, 31, 63, 127],
                "max_depth": [-1, 5, 10, 15, 20],
                "min_child_samples": [10, 20, 30, 50, 80],
                "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "reg_lambda": loguniform(1e-3, 10),
            },
        ),
    ]
    return models


def json_parameters(parameters):
    return json.dumps(
        parameters,
        sort_keys=True,
        default=lambda value: value.item() if hasattr(value, "item") else str(value),
    )


def save_search_results(run_id, model_name, search, X_test, y_test):
    cv = search.cv_results_
    trial_rows = []
    for i, parameters in enumerate(cv["params"]):
        row = {
            "run_id": run_id,
            "model": model_name,
            "trial": i + 1,
            "params_json": json_parameters(parameters),
            "mean_train_auc": cv["mean_train_score"][i],
            "std_train_auc": cv["std_train_score"][i],
            "mean_cv_auc": cv["mean_test_score"][i],
            "std_cv_auc": cv["std_test_score"][i],
            "rank_cv_auc": int(cv["rank_test_score"][i]),
            "mean_fit_seconds": cv["mean_fit_time"][i],
        }
        for fold in range(N_SPLITS):
            row[f"fold_{fold + 1}_train_auc"] = cv[f"split{fold}_train_score"][i]
            row[f"fold_{fold + 1}_cv_auc"] = cv[f"split{fold}_test_score"][i]
        trial_rows.append(row)

    append_csv(EXPERIMENTS / "all_trials.csv", trial_rows)
    best = search.best_index_
    test_probability = search.best_estimator_.predict_proba(X_test)[:, 1]
    summary = {
        "run_id": run_id,
        "model": model_name,
        "trials": len(cv["params"]),
        "best_params_json": json_parameters(cv["params"][best]),
        "rank_cv_auc": int(cv["rank_test_score"][best]),
        "mean_cv_auc": cv["mean_test_score"][best],
        "std_cv_auc": cv["std_test_score"][best],
        "mean_train_auc": cv["mean_train_score"][best],
        "train_cv_auc_gap": cv["mean_train_score"][best]
        - cv["mean_test_score"][best],
        "test_auc": roc_auc_score(y_test, test_probability),
    }
    append_csv(EXPERIMENTS / "advanced_model_summary.csv", [summary])
    print(
        f"{model_name}: CV AUC {summary['mean_cv_auc']:.4f} "
        f"+/- {summary['std_cv_auc']:.4f}; "
        f"train-CV gap {summary['train_cv_auc_gap']:.4f}; "
        f"test AUC {summary['test_auc']:.4f}"
    )


def run_model_searches(run_id, X_train, X_test, y_train, y_test):
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for model_name, estimator, distributions in model_searches():
        print(f"Searching {model_name}: {N_ITER} trials, {N_SPLITS}-fold CV...")
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=distributions,
            n_iter=N_ITER,
            scoring="roc_auc",
            cv=cv,
            random_state=SEED,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
            verbose=0,
        )
        search.fit(X_train, y_train)
        save_search_results(run_id, model_name, search, X_test, y_test)


def classification_metrics(y_true, probability, threshold):
    prediction = probability >= threshold
    return {
        "threshold": float(threshold),
        "precision": precision_score(y_true, prediction, zero_division=0),
        "recall": recall_score(y_true, prediction, zero_division=0),
        "f1": f1_score(y_true, prediction, zero_division=0),
    }


def run_oof_threshold_analysis(run_id, X_train, X_test, y_train, y_test):
    model = clone(load_model())
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_probability = cross_val_predict(
        model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_train, oof_probability)
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], np.finfo(float).eps)
    )
    selected_threshold = float(thresholds[int(np.argmax(f1_values))])

    test_probability = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    rows = []
    for policy, threshold in (
        ("fixed_0.5", 0.5),
        ("max_f1_selected_on_oof", selected_threshold),
    ):
        oof_metrics = classification_metrics(y_train, oof_probability, threshold)
        test_metrics = classification_metrics(y_test, test_probability, threshold)
        rows.append(
            {
                "run_id": run_id,
                "threshold_policy": policy,
                "threshold": threshold,
                "oof_precision": oof_metrics["precision"],
                "oof_recall": oof_metrics["recall"],
                "oof_f1": oof_metrics["f1"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": roc_auc_score(y_test, test_probability),
            }
        )
    append_csv(EXPERIMENTS / "advanced_threshold_analysis.csv", rows)
    print(
        f"OOF max-F1 threshold: {selected_threshold:.4f}; "
        f"OOF F1 {rows[1]['oof_f1']:.4f}, "
        f"holdout recall {rows[1]['test_recall']:.4f}"
    )


def run_agreement_baseline(run_id):
    n_features = len(feature_names())
    k = 3
    observed = pd.read_csv(EXPERIMENTS / "explanation_eval.csv")["top3_agreement"]
    expected_overlap = k * k / n_features
    expected_fraction = k / n_features
    append_csv(
        EXPERIMENTS / "agreement_chance_baseline.csv",
        [
            {
                "run_id": run_id,
                "feature_count": n_features,
                "top_k": k,
                "expected_random_overlap_count": expected_overlap,
                "expected_random_top_k_agreement": expected_fraction,
                "observed_mean_top_k_agreement": observed.mean(),
                "observed_to_chance_ratio": observed.mean() / expected_fraction,
                "assumption": "independent uniformly random top-k feature subsets",
            }
        ],
    )


def run_multirow_lime_stability(run_id):
    X_test = pd.read_csv(ARTIFACTS / "X_test.csv")
    y_test = pd.read_csv(ARTIFACTS / "y_test.csv").iloc[:, 0].to_numpy()
    rng = np.random.default_rng(SEED)
    selected = []
    for label in (0, 1):
        candidates = np.flatnonzero(y_test == label)
        if len(candidates) < 5:
            raise ValueError(f"Need at least five test rows with label {label}.")
        selected.extend(rng.choice(candidates, size=5, replace=False).tolist())

    summary_rows = []
    trial_rows = []
    for row_index in selected:
        row = X_test.iloc[[row_index]]
        set_keys = []
        for seed in STABILITY_SEEDS:
            result = explain_lime(row, seed=seed)
            ordered_top3 = top_features(result, 3)
            set_key = tuple(sorted(ordered_top3))
            set_keys.append(set_key)
            trial_rows.append(
                {
                    "run_id": run_id,
                    "test_row": int(row_index),
                    "true_label": int(y_test[row_index]),
                    "seed": seed,
                    "lime_top3_ordered": "|".join(ordered_top3),
                    "lime_top3_set": "|".join(set_key),
                }
            )
        reference = set_keys[0]
        counts = pd.Series(["|".join(key) for key in set_keys]).value_counts()
        summary_rows.append(
            {
                "run_id": run_id,
                "test_row": int(row_index),
                "true_label": int(y_test[row_index]),
                "seed_count": len(STABILITY_SEEDS),
                "unique_top3_sets": len(counts),
                "all_seeds_same_top3_set": len(counts) == 1,
                "fraction_matching_seed_0": np.mean(
                    [key == reference for key in set_keys]
                ),
                "most_common_set_fraction": counts.iloc[0] / len(set_keys),
                "most_common_top3_set": counts.index[0],
            }
        )

    append_csv(EXPERIMENTS / "lime_multirow_stability_trials.csv", trial_rows)
    append_csv(EXPERIMENTS / "lime_multirow_stability.csv", summary_rows)
    frame = pd.DataFrame(summary_rows)
    print(
        "LIME top-3 sets identical across all 10 seeds for "
        f"{frame['all_seeds_same_top3_set'].sum()}/{len(frame)} rows "
        f"({(frame['true_label'] == 1).sum()} defaults)."
    )


def main():
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    X_train, X_test, y_train, y_test = prepare_data()
    print(
        f"Run {run_id}; seed={SEED}; search trials per model={N_ITER}; "
        f"CV folds={N_SPLITS}. Existing model artifacts will not be changed."
    )
    run_model_searches(run_id, X_train, X_test, y_train, y_test)
    run_oof_threshold_analysis(run_id, X_train, X_test, y_train, y_test)
    run_agreement_baseline(run_id)
    run_multirow_lime_stability(run_id)
    print("Advanced experiments complete; outputs were written under experiments/.")


if __name__ == "__main__":
    main()
