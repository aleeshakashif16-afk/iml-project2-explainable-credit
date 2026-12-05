"""Run once to save the explainer artifacts the app loads: python src/build_explainers.py"""
import cloudpickle

from explain import ARTIFACTS, build_lime_explainer, build_shap_explainer

for name, builder in (("lime_explainer.pkl", build_lime_explainer),
                      ("shap_explainer.pkl", build_shap_explainer)):
    path = ARTIFACTS / name
    path.write_bytes(cloudpickle.dumps(builder()))
    print(f"{name}: {path.stat().st_size / 1e6:.1f} MB")
