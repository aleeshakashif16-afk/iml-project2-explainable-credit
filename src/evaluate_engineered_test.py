"""Evaluate the CV-selected engineered LightGBM variant on the saved test split."""

from datetime import datetime, timezone

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from advanced_experiments3 import (
    EXPERIMENTS,
    N_BOOTSTRAP,
    SEED,
    append_csv,
    engineer_feature_variants,
    prepare_data,
)
from explain import load_model


def paired_auc_interval(y_true, baseline, candidate):
    y = y_true.to_numpy()
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    if not len(positive) or not len(negative):
        raise ValueError("The test set must contain both target classes.")

    rng = np.random.default_rng(SEED + 1)
    differences = np.empty(N_BOOTSTRAP, dtype=float)
    for replicate in range(N_BOOTSTRAP):
        indices = np.concatenate(
            [
                rng.choice(positive, size=len(positive), replace=True),
                rng.choice(negative, size=len(negative), replace=True),
            ]
        )
        differences[replicate] = roc_auc_score(
            y[indices], candidate[indices]
        ) - roc_auc_score(y[indices], baseline[indices])

    return {
        "paired_auc_difference_candidate_minus_baseline": float(
            roc_auc_score(y, candidate) - roc_auc_score(y, baseline)
        ),
        "ci95_low": float(np.quantile(differences, 0.025)),
        "ci95_high": float(np.quantile(differences, 0.975)),
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_method": "paired, class-stratified percentile bootstrap",
        "seed": SEED + 1,
    }


def main():
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    X_train, X_test, y_train, y_test = prepare_data()

    production_model = load_model()
    if not isinstance(production_model, LGBMClassifier):
        raise TypeError("The saved production model is not a LightGBM classifier.")

    baseline_refit = clone(production_model)
    baseline_refit.fit(X_train, y_train)
    baseline_probabilities = production_model.predict_proba(X_test)[:, 1]
    refit_probabilities = baseline_refit.predict_proba(X_test)[:, 1]
    if not np.allclose(baseline_probabilities, refit_probabilities, atol=1e-12):
        raise RuntimeError(
            "Refitting the saved LightGBM parameters did not reproduce the "
            "production model predictions; refusing an unmatched comparison."
        )

    train_variants = engineer_feature_variants(X_train)
    test_variants = engineer_feature_variants(X_test)
    X_train_engineered = train_variants["all_engineered"]
    X_test_engineered = test_variants["all_engineered"]
    if list(X_train_engineered.columns) != list(X_test_engineered.columns):
        raise ValueError("Engineered train and test feature schemas do not match.")

    engineered_model = clone(production_model)
    engineered_model.fit(X_train_engineered, y_train)
    engineered_probabilities = engineered_model.predict_proba(X_test_engineered)[:, 1]

    predictions = {
        "LightGBM_original_saved": (
            "saved production artifact",
            X_test.shape[1],
            baseline_probabilities,
        ),
        "LightGBM_original_refit": (
            "saved production parameters refit on the saved training split",
            X_test.shape[1],
            refit_probabilities,
        ),
        "LightGBM_all_engineered": (
            "same parameters refit on training data with all engineered features",
            X_test_engineered.shape[1],
            engineered_probabilities,
        ),
    }
    metric_rows = []
    for name, (source, feature_count, probabilities) in predictions.items():
        metric_rows.append(
            {
                "run_id": run_id,
                "model": name,
                "model_source": source,
                "test_rows": len(y_test),
                "test_positive_rows": int(y_test.sum()),
                "feature_count": feature_count,
                "test_auc": float(roc_auc_score(y_test, probabilities)),
                "test_average_precision": float(
                    average_precision_score(y_test, probabilities)
                ),
                "test_brier_score": float(brier_score_loss(y_test, probabilities)),
                "test_log_loss": float(log_loss(y_test, probabilities)),
            }
        )
    append_csv("adv3_engineered_test_metrics.csv", metric_rows)

    comparison = paired_auc_interval(
        y_test, baseline_probabilities, engineered_probabilities
    )
    comparison["run_id"] = run_id
    comparison["baseline_model"] = "LightGBM_original_saved"
    comparison["candidate_model"] = "LightGBM_all_engineered"
    comparison["test_rows"] = len(y_test)
    comparison["test_positive_rows"] = int(y_test.sum())
    append_csv("adv3_engineered_test_auc_delta.csv", [comparison])

    print("Test metrics (exploratory; same saved holdout):")
    for row in metric_rows:
        print(
            "  {}: AUC {:.4f}; AP {:.4f}; Brier {:.4f}; log loss {:.4f}".format(
                row["model"],
                row["test_auc"],
                row["test_average_precision"],
                row["test_brier_score"],
                row["test_log_loss"],
            ),
            flush=True,
        )
    print(
        "Engineered minus original saved-model AUC: {:.4f}, paired 95% CI "
        "[{:.4f}, {:.4f}]".format(
            comparison["paired_auc_difference_candidate_minus_baseline"],
            comparison["ci95_low"],
            comparison["ci95_high"],
        ),
        flush=True,
    )
    print(f"Results appended with run_id={run_id}.", flush=True)


if __name__ == "__main__":
    main()
