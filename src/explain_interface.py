"""Shared contract between the explanation code and the Streamlit app.

explain_lime(row) and explain_shap(row) both return a dict with RESULT_KEYS.
`diagnostics` holds the method-specific keys listed below.
All values are on the probability-of-default scale.
"""

OUTPUT_SCALE = "probability of default"

RESULT_KEYS = (
    "method",              # "LIME" or "SHAP"
    "output_scale",        # OUTPUT_SCALE
    "feature_names",       # original column names, in model order
    "feature_values",      # the row's values, same order
    "contributions",       # signed; positive pushes towards default, same order
    "model_probability",   # model.predict_proba(row)[:, 1]
    "diagnostics",
)

LIME_DIAGNOSTIC_KEYS = (
    "r2",                    # local weighted fidelity of the surrogate
    "surrogate_prediction",  # surrogate's output at the row (not clipped to 0..1)
    "intercept",
    "conditions",            # e.g. "PAY_0 > 0.00", one per feature, model order
    "seed",
)

SHAP_DIAGNOSTIC_KEYS = (
    "baseline",              # expected value over the background sample
    "reconstructed_output",  # baseline + sum(contributions)
    "reconstruction_error",  # abs(reconstructed_output - model_probability)
)
