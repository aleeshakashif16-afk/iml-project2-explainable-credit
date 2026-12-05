"""Evaluate LIME and SHAP on random test rows: python src/evaluate.py

The assignment says 30 observations in one place and 50 in another, so 50 are
drawn with a fixed seed and the first 30 of them are also summarised.
"""
import numpy as np
import pandas as pd

from config import SEED
from explain import ARTIFACTS, agreement, explain_lime, explain_shap, top_features

OUT = ARTIFACTS.parent / "experiments"
N_MAX, STABILITY_SEEDS = 50, [0, 1, 2, 3, 4]


def evaluate_row(row):
    lime, shap_ = explain_lime(row), explain_shap(row)
    a = agreement(lime, shap_)
    d_l, d_s = lime["diagnostics"], shap_["diagnostics"]
    return {
        "model_probability": lime["model_probability"],
        "lime_r2": d_l["r2"],
        "lime_surrogate_prediction": d_l["surrogate_prediction"],
        "lime_abs_gap": abs(d_l["surrogate_prediction"] - lime["model_probability"]),
        "shap_baseline": d_s["baseline"],
        "shap_reconstruction_error": d_s["reconstruction_error"],
        "top3_agreement": a["top_k_agreement"],
        "directional_agreement": a["directional_agreement"],
        "lime_top3": "|".join(a["lime_top"]),
        "shap_top3": "|".join(a["shap_top"]),
    }


def main():
    X = pd.read_csv(ARTIFACTS / "X_test.csv")
    y = pd.read_csv(ARTIFACTS / "y_test.csv").iloc[:, 0]
    picks = np.random.default_rng(SEED).choice(len(X), size=N_MAX, replace=False)
    results = pd.DataFrame(
        [{"test_row": int(i), "true_label": int(y.iloc[i]), **evaluate_row(X.iloc[[i]])}
         for i in picks]
    )
    results["directional_agreement"] = results["directional_agreement"].astype(float)
    results.to_csv(OUT / "explanation_eval.csv", index=False)

    metrics = ["lime_r2", "lime_abs_gap", "shap_reconstruction_error",
               "top3_agreement", "directional_agreement"]
    summary = pd.concat(
        {n: results.head(n)[metrics].agg(["mean", "median", "min", "max", "count"]).T
         for n in (30, N_MAX)},
        names=["n_observations", "metric"],
    )
    summary.to_csv(OUT / "explanation_summary.csv")
    print(summary.to_string())

    # Case selection by fixed rules, within the first 30 so it holds for either n.
    first = results.head(30)
    cases = {
        "high_fidelity_strong_agreement": first.sort_values(
            ["top3_agreement", "directional_agreement", "lime_r2"], ascending=False).iloc[0],
        "low_fidelity": first.sort_values("lime_r2").iloc[0],
        "disagreement": first.sort_values(
            ["top3_agreement", "lime_r2"], ascending=[True, False]).iloc[0],
    }
    rows = []
    for case, info in cases.items():
        i = int(info["test_row"])
        lime, shap_ = explain_lime(X.iloc[[i]]), explain_shap(X.iloc[[i]])
        for j, name in enumerate(lime["feature_names"]):
            rows.append({
                "case": case, "test_row": i, "feature": name,
                "value": lime["feature_values"][j],
                "lime_condition": lime["diagnostics"]["conditions"][j],
                "lime": lime["contributions"][j], "shap": shap_["contributions"][j],
            })
        print(f"\n{case}\n{info.to_string()}")
    pd.DataFrame(rows).to_csv(OUT / "case_analysis.csv", index=False)

    # Seed stability on the first randomly drawn row (not hand-picked).
    i = int(picks[0])
    runs = []
    for seed in STABILITY_SEEDS:
        r = explain_lime(X.iloc[[i]], seed=seed)
        order = top_features(r, 5)
        runs.append({
            "test_row": i, "seed": seed, "r2": r["diagnostics"]["r2"],
            "surrogate_prediction": r["diagnostics"]["surrogate_prediction"],
            "top3": "|".join(order[:3]), "top5": "|".join(order),
            **{f"w_{f}": r["contributions"][r["feature_names"].index(f)]
               for f in r["feature_names"]},
        })
    stability = pd.DataFrame(runs)
    stability.to_csv(OUT / "lime_seed_stability.csv", index=False)
    print("\nSeed stability\n", stability[["seed", "r2", "surrogate_prediction", "top5"]].to_string(index=False))
    weights = stability.filter(like="w_")
    top = weights.mean().abs().sort_values(ascending=False).head(6).index
    print(weights[top].agg(["mean", "std"]).T.to_string())


if __name__ == "__main__":
    main()
