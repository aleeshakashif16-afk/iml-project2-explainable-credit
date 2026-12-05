"""LIME and SHAP explanations for the saved model. Nothing here trains a model."""
import json
from functools import lru_cache
from pathlib import Path

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

if __package__:
    from .config import SEED
    from .explain_interface import OUTPUT_SCALE
else:
    from config import SEED
    from explain_interface import OUTPUT_SCALE

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
LIME_SAMPLES = 5000


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(ARTIFACTS / "model.joblib")


@lru_cache(maxsize=1)
def feature_names():
    return json.loads((ARTIFACTS / "features.json").read_text())["feature_names"]


def predict_proba(array):
    """Class probabilities for a plain array (LIME passes arrays, not DataFrames)."""
    return load_model().predict_proba(pd.DataFrame(array, columns=feature_names()))


def build_lime_explainer():
    train = pd.read_csv(ARTIFACTS / "X_train.csv")[feature_names()]
    return LimeTabularExplainer(
        train.to_numpy(dtype=float),
        feature_names=feature_names(),
        class_names=["no default", "default"],
        categorical_features=[feature_names().index(c) for c in CATEGORICAL],
        mode="classification",
        discretize_continuous=True,
        random_state=SEED,
    )


def build_shap_explainer():
    background = pd.read_csv(ARTIFACTS / "X_train_bg.csv")[feature_names()]
    # Without an explicit masker SHAP keeps only 100 of the background rows.
    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.TreeExplainer(
        load_model(),
        data=masker,
        model_output="probability",
        feature_perturbation="interventional",
    )


@lru_cache(maxsize=1)
def _lime_bytes():
    return (ARTIFACTS / "lime_explainer.pkl").read_bytes()


@lru_cache(maxsize=1)
def _shap_explainer():
    return cloudpickle.loads((ARTIFACTS / "shap_explainer.pkl").read_bytes())


def _as_frame(row):
    """Accept a dict, Series or one-row DataFrame; return columns in model order."""
    if isinstance(row, pd.DataFrame):
        if len(row) != 1:
            raise ValueError("Expected exactly one row.")
        frame = row
    else:
        frame = pd.DataFrame([dict(row)])
    frame = frame[feature_names()].astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("All features must be finite numbers.")
    return frame


def _result(method, frame, contributions, diagnostics):
    return {
        "method": method,
        "output_scale": OUTPUT_SCALE,
        "feature_names": list(feature_names()),
        "feature_values": frame.iloc[0].tolist(),
        "contributions": [float(c) for c in contributions],
        "model_probability": float(load_model().predict_proba(frame)[0, 1]),
        "diagnostics": diagnostics,
    }


def explain_lime(row, seed=SEED):
    frame = _as_frame(row)
    # A fresh copy plus a reset generator: same row and seed give the same answer.
    explainer = cloudpickle.loads(_lime_bytes())
    state = np.random.RandomState(seed)
    explainer.random_state = state
    explainer.base.random_state = state
    explainer.discretizer.random_state = state

    exp = explainer.explain_instance(
        frame.to_numpy()[0],
        predict_proba,
        labels=(1,),
        num_features=len(feature_names()),
        num_samples=LIME_SAMPLES,
    )
    # local_exp is keyed by feature index, so no parsing of condition strings.
    weights = dict(exp.local_exp[1])
    conditions = dict(zip((i for i, _ in exp.local_exp[1]),
                          (text for text, _ in exp.as_list(label=1))))
    n = len(feature_names())
    return _result("LIME", frame, [weights[i] for i in range(n)], {
        "r2": float(exp.score),
        "surrogate_prediction": float(np.ravel(exp.local_pred)[0]),
        "intercept": float(exp.intercept[1]),
        "conditions": [conditions[i] for i in range(n)],
        "seed": int(seed),
    })


def explain_shap(row):
    frame = _as_frame(row)
    explainer = _shap_explainer()
    values = np.asarray(explainer.shap_values(frame))
    if values.shape != (1, len(feature_names())):
        raise RuntimeError(f"Unexpected SHAP output shape: {values.shape}")
    baseline = float(np.ravel(explainer.expected_value)[0])
    result = _result("SHAP", frame, values[0], {})
    reconstructed = baseline + float(values[0].sum())
    result["diagnostics"] = {
        "baseline": baseline,
        "reconstructed_output": reconstructed,
        "reconstruction_error": abs(reconstructed - result["model_probability"]),
    }
    return result


def top_features(result, k=3):
    order = np.argsort(-np.abs(result["contributions"]), kind="stable")[:k]
    return [result["feature_names"][i] for i in order]


def agreement(lime_result, shap_result, k=3):
    """Top-k overlap, and the share of overlapping features with matching sign."""
    lime_top, shap_top = top_features(lime_result, k), top_features(shap_result, k)
    shared = [f for f in lime_top if f in shap_top]
    index = {f: i for i, f in enumerate(lime_result["feature_names"])}
    same = [
        f for f in shared
        if np.sign(lime_result["contributions"][index[f]])
        == np.sign(shap_result["contributions"][index[f]])
    ]
    return {
        "lime_top": lime_top,
        "shap_top": shap_top,
        "shared": shared,
        "top_k_agreement": len(shared) / k,
        # undefined (None) when the two lists share nothing
        "directional_agreement": len(same) / len(shared) if shared else None,
    }
