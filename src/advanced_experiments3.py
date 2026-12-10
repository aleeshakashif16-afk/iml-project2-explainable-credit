"""Run isolated uncertainty, feature-engineering, MLP, and learning-curve checks."""

import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import SEED
from explain import ARTIFACTS, load_model


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "UCI_Credit_Card.csv"
EXPERIMENTS = ROOT / "experiments"
RESULTS_PATH = EXPERIMENTS / "results.csv"
TARGET = "default.payment.next.month"
N_SPLITS = 5
N_BOOTSTRAP = 5000
TRAIN_SIZES = [0.25, 0.50, 0.75, 1.0]
PAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]


def append_csv(filename, records):
    path = EXPERIMENTS / filename
    frame = pd.DataFrame(records)
    if path.exists():
        existing_columns = pd.read_csv(path, nrows=0).columns.tolist()
        if existing_columns != frame.columns.tolist():
            raise ValueError(
                f"Existing output schema does not match {path}; refusing to append."
            )
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def clean_categories(frame):
    clean = frame.copy()
    clean["EDUCATION"] = clean["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    clean["MARRIAGE"] = clean["MARRIAGE"].replace({0: 3})
    return clean


def assert_saved_split_matches(X_train, X_test, y_test):
    feature_names = json.loads((ARTIFACTS / "features.json").read_text())[
        "feature_names"
    ]
    if list(X_train.columns) != feature_names:
        raise ValueError("Recreated feature columns differ from the saved model schema.")

    for name, recreated in (("X_train.csv", X_train), ("X_test.csv", X_test)):
        saved = pd.read_csv(ARTIFACTS / name)
        if list(saved.columns) != list(recreated.columns) or not np.array_equal(
            saved.to_numpy(dtype=float), recreated.to_numpy(dtype=float)
        ):
            raise ValueError(
                f"The seed-42 split does not match artifacts/{name}; "
                "refusing to evaluate against a different split."
            )

    saved_y = pd.read_csv(ARTIFACTS / "y_test.csv")
    if TARGET not in saved_y or not np.array_equal(
        saved_y[TARGET].to_numpy(), y_test.to_numpy()
    ):
        raise ValueError(
            "The recreated test labels do not match artifacts/y_test.csv."
        )


def prepare_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    raw = pd.read_csv(DATA_PATH)
    if "ID" not in raw or TARGET not in raw:
        raise ValueError("Dataset must include ID and the target column.")

    data = raw.drop(columns="ID")
    X = data.drop(columns=TARGET)
    y = data[TARGET]
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=SEED,
    )
    X_train = clean_categories(X_train_raw)
    X_test = clean_categories(X_test_raw)
    assert_saved_split_matches(X_train, X_test, y_test)
    return X_train, X_test, y_train, y_test


def read_best_params(model_name):
    if not RESULTS_PATH.is_file():
        raise FileNotFoundError(f"Original best-parameter file not found: {RESULTS_PATH}")
    results = pd.read_csv(RESULTS_PATH)
    matches = results[results["model"] == model_name]
    if matches.empty:
        raise ValueError(f"No recorded original parameters for {model_name}.")
    row = matches.loc[matches["cv_roc_auc"].idxmax()]
    return json.loads(row["best_params"])


def fixed_models():
    logistic_params = {
        key.removeprefix("classifier__"): value
        for key, value in read_best_params("LogisticRegression").items()
    }
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=SEED,
                        **logistic_params,
                    ),
                ),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            random_state=SEED,
            n_jobs=1,
            **read_best_params("RandomForest"),
        ),
        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=1,
            **read_best_params("XGBoost"),
        ),
    }


def group_auc_inputs(y_true, probabilities):
    order = np.argsort(probabilities, kind="mergesort")
    sorted_scores = probabilities[order]
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    positive = (y_true == 1).astype(np.int64)
    negative = (y_true == 0).astype(np.int64)
    return order, starts, positive, negative


def weighted_auc(pos_frequency, neg_frequency, order, starts):
    pos_by_score = np.add.reduceat(pos_frequency[order], starts)
    neg_by_score = np.add.reduceat(neg_frequency[order], starts)
    negatives_below = np.cumsum(neg_by_score) - neg_by_score
    numerator = np.sum(pos_by_score * (negatives_below + 0.5 * neg_by_score))
    denominator = pos_by_score.sum() * neg_by_score.sum()
    return float(numerator / denominator)


def bootstrap_test_auc(run_id, y_test, probabilities):
    y = y_test.to_numpy()
    positive_indices = np.flatnonzero(y == 1)
    negative_indices = np.flatnonzero(y == 0)
    if not len(positive_indices) or not len(negative_indices):
        raise ValueError("The test set must contain both target classes.")

    auc_inputs = {
        model: group_auc_inputs(y, values)
        for model, values in probabilities.items()
    }
    original_pos = (y == 1).astype(np.int64)
    original_neg = (y == 0).astype(np.int64)
    bootstrap_aucs = {
        model: np.empty(N_BOOTSTRAP, dtype=float) for model in probabilities
    }
    observed_aucs = {}
    for model, values in probabilities.items():
        observed_aucs[model] = float(roc_auc_score(y, values))
        order, starts, _, _ = auc_inputs[model]
        check_auc = weighted_auc(original_pos, original_neg, order, starts)
        if not np.isclose(check_auc, observed_aucs[model], atol=1e-12):
            raise ArithmeticError(
                f"Bootstrap rank calculation failed its AUC check for {model}."
            )

    rng = np.random.default_rng(SEED + 1)
    for replicate in range(N_BOOTSTRAP):
        sampled_positive = rng.choice(
            positive_indices, size=len(positive_indices), replace=True
        )
        sampled_negative = rng.choice(
            negative_indices, size=len(negative_indices), replace=True
        )
        pos_frequency = np.bincount(sampled_positive, minlength=len(y))
        neg_frequency = np.bincount(sampled_negative, minlength=len(y))
        for model in probabilities:
            order, starts, _, _ = auc_inputs[model]
            bootstrap_aucs[model][replicate] = weighted_auc(
                pos_frequency, neg_frequency, order, starts
            )
        if (replicate + 1) % 1000 == 0:
            print(f"  Bootstrap replicates: {replicate + 1}/{N_BOOTSTRAP}", flush=True)

    interval_rows = []
    for model, values in probabilities.items():
        interval_rows.append(
            {
                "run_id": run_id,
                "model": model,
                "n_test": len(y),
                "n_positive": len(positive_indices),
                "n_negative": len(negative_indices),
                "observed_test_auc": observed_aucs[model],
                "bootstrap_replicates": N_BOOTSTRAP,
                "ci95_low": float(np.quantile(bootstrap_aucs[model], 0.025)),
                "ci95_high": float(np.quantile(bootstrap_aucs[model], 0.975)),
                "bootstrap_method": "paired, class-stratified percentile bootstrap",
                "seed": SEED + 1,
            }
        )
    append_csv("adv3_test_auc_bootstrap.csv", interval_rows)

    difference_rows = []
    for model_a, model_b in combinations(probabilities, 2):
        differences = bootstrap_aucs[model_a] - bootstrap_aucs[model_b]
        lower = float(np.quantile(differences, 0.025))
        upper = float(np.quantile(differences, 0.975))
        difference_rows.append(
            {
                "run_id": run_id,
                "model_a": model_a,
                "model_b": model_b,
                "observed_auc_difference_a_minus_b": (
                    observed_aucs[model_a] - observed_aucs[model_b]
                ),
                "paired_bootstrap_ci95_low": lower,
                "paired_bootstrap_ci95_high": upper,
                "ci_includes_zero": lower <= 0 <= upper,
                "bootstrap_replicates": N_BOOTSTRAP,
                "bootstrap_method": "paired, class-stratified percentile bootstrap",
                "seed": SEED + 1,
            }
        )
    append_csv("adv3_auc_pairwise_bootstrap.csv", difference_rows)

    prediction_rows = []
    for model, values in probabilities.items():
        prediction_rows.extend(
            {
                "run_id": run_id,
                "test_position": position,
                "model": model,
                "actual": int(y[position]),
                "probability_default": float(values[position]),
            }
            for position in range(len(y))
        )
    append_csv("adv3_test_predictions.csv", prediction_rows)

    print("Held-out test AUCs and 95% bootstrap intervals:")
    for row in interval_rows:
        print(
            "  {}: {:.4f} [{:.4f}, {:.4f}]".format(
                row["model"], row["observed_test_auc"], row["ci95_low"], row["ci95_high"]
            ),
            flush=True,
        )
    print("Paired AUC difference intervals:")
    for row in difference_rows:
        print(
            "  {} - {}: {:.4f} [{:.4f}, {:.4f}]{}".format(
                row["model_a"],
                row["model_b"],
                row["observed_auc_difference_a_minus_b"],
                row["paired_bootstrap_ci95_low"],
                row["paired_bootstrap_ci95_high"],
                " (includes zero)" if row["ci_includes_zero"] else "",
            ),
            flush=True,
        )


def engineer_feature_variants(X):
    if (X["LIMIT_BAL"] <= 0).any():
        raise ValueError("LIMIT_BAL must be positive to calculate utilization.")

    utilization = X[BILL_COLUMNS].div(X["LIMIT_BAL"], axis=0)
    utilization.columns = [f"BILL_UTILIZATION_{i}" for i in range(1, 7)]

    payment_to_bill = pd.DataFrame(index=X.index)
    for month in range(1, 7):
        payment_to_bill[f"PAY_TO_BILL_RATIO_{month}"] = X[f"PAY_AMT{month}"] / (
            X[f"BILL_AMT{month}"].abs() + 1.0
        )

    late_summary = pd.DataFrame(
        {
            "LATE_MONTH_COUNT": X[PAY_COLUMNS].gt(0).sum(axis=1),
            "MAX_POSITIVE_DELAY_CODE": X[PAY_COLUMNS].clip(lower=0).max(axis=1),
        },
        index=X.index,
    )

    return {
        "bill_utilization": pd.concat([X, utilization], axis=1),
        "payment_to_bill_ratio": pd.concat([X, payment_to_bill], axis=1),
        "late_payment_summary": pd.concat([X, late_summary], axis=1),
        "all_engineered": pd.concat([X, utilization, payment_to_bill, late_summary], axis=1),
    }


def cv_scores(estimator, X, y, cv):
    return cross_validate(
        estimator,
        X,
        y,
        scoring={
            "roc_auc": "roc_auc",
            "average_precision": "average_precision",
        },
        cv=cv,
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )


def run_feature_engineering(run_id, X_train, y_train, lightgbm, cv):
    variants = {"baseline": X_train, **engineer_feature_variants(X_train)}
    rows = []
    baseline_auc = None
    for variant, X_variant in variants.items():
        print(f"Evaluating engineered features: {variant}", flush=True)
        scores = cv_scores(clone(lightgbm), X_variant, y_train, cv)
        aucs = scores["test_roc_auc"]
        if variant == "baseline":
            baseline_auc = float(np.mean(aucs))
        row = {
            "run_id": run_id,
            "variant": variant,
            "train_rows": len(X_variant),
            "feature_count": X_variant.shape[1],
            "mean_cv_auc": float(np.mean(aucs)),
            "std_cv_auc": float(np.std(aucs, ddof=1)),
            "mean_train_auc": float(np.mean(scores["train_roc_auc"])),
            "train_cv_gap": float(np.mean(scores["train_roc_auc"]) - np.mean(aucs)),
            "mean_cv_average_precision": float(np.mean(scores["test_average_precision"])),
            "added_features": "|".join(
                column for column in X_variant.columns if column not in X_train.columns
            ),
        }
        for fold, auc in enumerate(aucs, start=1):
            row[f"fold_{fold}_cv_auc"] = float(auc)
        rows.append(row)

    for row in rows:
        row["delta_auc_vs_baseline"] = row["mean_cv_auc"] - baseline_auc
    append_csv("adv3_feature_engineering.csv", rows)
    print("Feature-engineering CV results:")
    for row in rows:
        print(
            "  {}: {:.4f} +/- {:.4f}; delta {:.4f}".format(
                row["variant"],
                row["mean_cv_auc"],
                row["std_cv_auc"],
                row["delta_auc_vs_baseline"],
            ),
            flush=True,
        )


def run_mlp(run_id, X_train, y_train, cv):
    categorical = ["SEX", "EDUCATION", "MARRIAGE", *PAY_COLUMNS]
    continuous = [column for column in X_train.columns if column not in categorical]
    preprocessing = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("continuous", StandardScaler(), continuous),
        ]
    )
    estimator = Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    alpha=0.001,
                    learning_rate_init=0.001,
                    max_iter=300,
                    early_stopping=True,
                    n_iter_no_change=20,
                    random_state=SEED,
                ),
            ),
        ]
    )
    print("Evaluating the fixed exploratory MLP with five-fold CV...", flush=True)
    scores = cv_scores(estimator, X_train, y_train, cv)
    aucs = scores["test_roc_auc"]
    row = {
        "run_id": run_id,
        "model": "MLPClassifier",
        "configuration": "one-hot discrete codes; standardized continuous; hidden layers 64,32; early stopping",
        "max_iter": 300,
        "mean_cv_auc": float(np.mean(aucs)),
        "std_cv_auc": float(np.std(aucs, ddof=1)),
        "mean_train_auc": float(np.mean(scores["train_roc_auc"])),
        "train_cv_gap": float(np.mean(scores["train_roc_auc"]) - np.mean(aucs)),
        "mean_cv_average_precision": float(np.mean(scores["test_average_precision"])),
    }
    for fold, auc in enumerate(aucs, start=1):
        row[f"fold_{fold}_cv_auc"] = float(auc)
    append_csv("adv3_mlp_cv.csv", [row])
    print(
        "MLP CV AUC: {:.4f} +/- {:.4f}; train-CV gap {:.4f}".format(
            row["mean_cv_auc"], row["std_cv_auc"], row["train_cv_gap"]
        ),
        flush=True,
    )


def run_learning_curve(run_id, X_train, y_train, lightgbm, cv):
    print("Calculating the fixed-LightGBM learning curve...", flush=True)
    sizes, train_scores, validation_scores = learning_curve(
        clone(lightgbm),
        X_train,
        y_train,
        train_sizes=TRAIN_SIZES,
        cv=cv,
        scoring="roc_auc",
        shuffle=True,
        random_state=SEED,
        n_jobs=1,
        error_score="raise",
    )
    rows = []
    for index, size in enumerate(sizes):
        row = {
            "run_id": run_id,
            "model": "LightGBM_fixed_production_parameters",
            "fraction_of_fold_training_data": TRAIN_SIZES[index],
            "fit_rows_per_fold": int(size),
            "mean_train_auc": float(np.mean(train_scores[index])),
            "std_train_auc": float(np.std(train_scores[index], ddof=1)),
            "mean_cv_auc": float(np.mean(validation_scores[index])),
            "std_cv_auc": float(np.std(validation_scores[index], ddof=1)),
        }
        for fold in range(N_SPLITS):
            row[f"fold_{fold + 1}_train_auc"] = float(train_scores[index, fold])
            row[f"fold_{fold + 1}_cv_auc"] = float(validation_scores[index, fold])
        rows.append(row)
    append_csv("adv3_learning_curve.csv", rows)
    for row in rows:
        print(
            "  {:>6,} rows/fold ({:.0%}): train AUC {:.4f}, CV AUC {:.4f} +/- {:.4f}".format(
                row["fit_rows_per_fold"],
                row["fraction_of_fold_training_data"],
                row["mean_train_auc"],
                row["mean_cv_auc"],
                row["std_cv_auc"],
            ),
            flush=True,
        )


def main():
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    X_train, X_test, y_train, y_test = prepare_data()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    print(f"Run ID: {run_id}", flush=True)
    print("The original split and saved artifact schema have been verified.", flush=True)
    models = fixed_models()
    lightgbm = load_model()
    if not isinstance(lightgbm, LGBMClassifier):
        raise TypeError("The saved production model is not a LightGBM classifier.")
    models["LightGBM"] = lightgbm

    probabilities = {}
    test_metric_rows = []
    for name, estimator in models.items():
        print(f"Preparing held-out predictions: {name}", flush=True)
        if name != "LightGBM":
            estimator.fit(X_train, y_train)
        probability = estimator.predict_proba(X_test)[:, 1]
        probabilities[name] = probability
        test_metric_rows.append(
            {
                "run_id": run_id,
                "model": name,
                "model_source": (
                    "saved production artifact"
                    if name == "LightGBM"
                    else "original best parameters refit once on training split"
                ),
                "test_auc": float(roc_auc_score(y_test, probability)),
                "test_average_precision": float(average_precision_score(y_test, probability)),
                "test_precision_at_0.5": float(
                    precision_score(y_test, probability >= 0.5, zero_division=0)
                ),
                "test_recall_at_0.5": float(
                    recall_score(y_test, probability >= 0.5, zero_division=0)
                ),
            }
        )
    append_csv("adv3_test_model_metrics.csv", test_metric_rows)
    bootstrap_test_auc(run_id, y_test, probabilities)

    run_feature_engineering(run_id, X_train, y_train, lightgbm, cv)
    run_mlp(run_id, X_train, y_train, cv)
    run_learning_curve(run_id, X_train, y_train, lightgbm, cv)
    print(
        "Finished. Results are in new experiments/adv3_*.csv files; "
        "existing records and model artifacts were left untouched.",
        flush=True,
    )


if __name__ == "__main__":
    main()
