import csv
import json
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

if __package__:
    from .config import SEED
else:
    from config import SEED


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "UCI_Credit_Card.csv"
RESULTS_PATH = ROOT / "experiments" / "results.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
TARGET = "default.payment.next.month"


def main():
    print("Loading and preparing credit-card data...")
    data = pd.read_csv(DATA_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"Dataset is missing target column: {TARGET}")

    data = data.drop(columns=["ID"])
    data["EDUCATION"] = data["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    data["MARRIAGE"] = data["MARRIAGE"].replace({0: 3})

    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All model features must be numeric.")

    feature_names = X.columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=SEED,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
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
                "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "classifier__class_weight": [None, "balanced"],
                "classifier__solver": ["lbfgs", "liblinear"],
            },
        ),
        (
            "RandomForest",
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {
                "n_estimators": [200, 300, 500],
                "max_depth": [None, 10, 20, 30],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2"],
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
                "n_estimators": [150, 250, 400, 600],
                "max_depth": [3, 4, 5, 6],
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "min_child_weight": [1, 3, 5],
                "reg_lambda": [0.5, 1, 5],
            },
        ),
        (
            "LightGBM",
            LGBMClassifier(random_state=SEED, n_jobs=1, verbosity=-1),
            {
                "n_estimators": [100, 200, 300, 500],
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "num_leaves": [15, 31, 63],
                "max_depth": [-1, 5, 10, 15],
                "min_child_samples": [10, 20, 30, 50],
                "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "reg_lambda": [0, 0.5, 1, 5],
            },
        ),
    ]

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not RESULTS_PATH.exists() or RESULTS_PATH.stat().st_size == 0
    result_fields = ["model", "best_params", "cv_roc_auc"]
    if not write_header:
        with RESULTS_PATH.open("r", newline="", encoding="utf-8") as existing_file:
            existing_header = next(csv.reader(existing_file), None)
        if existing_header != result_fields:
            raise ValueError(f"Results file has an invalid header: {RESULTS_PATH}")

    results_file = RESULTS_PATH.open("a", newline="", encoding="utf-8")
    try:
        results_writer = csv.DictWriter(
            results_file,
            fieldnames=result_fields,
        )
        if write_header:
            results_writer.writeheader()

        best_score = float("-inf")
        best_model_name = None
        best_model = None
        tuned_models = {}

        for model_name, estimator, param_distributions in models:
            print(f"Tuning {model_name} (20 candidates, 5-fold CV)...")
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=param_distributions,
                n_iter=20,
                scoring="roc_auc",
                cv=cv,
                random_state=SEED,
                n_jobs=-1,
                refit=True,
                verbose=0,
            )
            search.fit(X_train, y_train)

            results_writer.writerow(
                {
                    "model": model_name,
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                    "cv_roc_auc": search.best_score_,
                }
            )
            results_file.flush()
            print(f"{model_name} best CV ROC-AUC: {search.best_score_:.4f}")
            tuned_models[model_name] = search.best_estimator_

            if search.best_score_ > best_score:
                best_score = search.best_score_
                best_model_name = model_name
                best_model = search.best_estimator_
    finally:
        results_file.close()

    print(f"Selected {best_model_name} using training CV ROC-AUC: {best_score:.4f}")
    test_metrics_all = {}
    metrics = None
    for model_name, tuned_model in tuned_models.items():
        print(f"Evaluating {model_name} once on the test set...")
        y_probability = tuned_model.predict_proba(X_test)[:, 1]
        y_prediction = tuned_model.predict(X_test)
        model_metrics = {
            "roc_auc": roc_auc_score(y_test, y_probability),
            "pr_auc": average_precision_score(y_test, y_probability),
            "f1": f1_score(y_test, y_prediction, zero_division=0),
            "precision": precision_score(y_test, y_prediction, zero_division=0),
            "recall": recall_score(y_test, y_prediction, zero_division=0),
        }
        test_metrics_all[model_name] = model_metrics

        if model_name == best_model_name:
            metrics = {
                "model": best_model_name,
                "cv_roc_auc": best_score,
                **model_metrics,
                "confusion_matrix": confusion_matrix(
                    y_test, y_prediction, labels=[0, 1]
                ).tolist(),
            }

    if metrics is None:
        raise RuntimeError("The selected model was not evaluated.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train.sample(n=150, random_state=SEED).to_csv(
        ARTIFACTS_DIR / "X_train_bg.csv", index=False
    )
    X_train.to_csv(ARTIFACTS_DIR / "X_train.csv", index=False)
    X_test.to_csv(ARTIFACTS_DIR / "X_test.csv", index=False)
    y_test.to_frame(name=TARGET).to_csv(
        ARTIFACTS_DIR / "y_test.csv", index=False
    )
    with (ARTIFACTS_DIR / "features.json").open("w", encoding="utf-8") as file:
        json.dump({"feature_names": feature_names}, file, indent=2)
    joblib.dump(best_model, ARTIFACTS_DIR / "model.joblib")
    with (ROOT / "experiments" / "test_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2)
    with (ROOT / "experiments" / "test_metrics_all.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(test_metrics_all, file, indent=2)

    print("Test metrics:")
    print(json.dumps(metrics, indent=2))
    print("Saved model, data artifacts, and test metrics.")


if __name__ == "__main__":
    main()