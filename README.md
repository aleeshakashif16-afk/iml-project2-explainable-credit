# Explainable Credit-Default Prediction

This project trains and deploys an explainable binary classifier for the UCI
`Default of Credit Card Clients` dataset. The app predicts whether a customer
is likely to default on the following month's credit-card payment and displays
local LIME and SHAP explanations.

- Live app: https://iml-credit-default-aleesha.streamlit.app
- GitHub repository: https://github.com/aleeshakashif16-afk/iml-project2-explainable-credit
- Dataset: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

## Project summary

| Item | Value |
|---|---|
| Observations | 30,000 |
| Input features | 23 after removing `ID` |
| Target | `default.payment.next.month` (`1 = default`, `0 = no default`) |
| Split | 80% training / 20% test, stratified, seed `42` |
| Training set | 24,000 observations |
| Test set | 6,000 observations |
| Positive rate | About 22% |
| Final model | LightGBM |
| Selection criterion | Highest five-fold training cross-validation ROC-AUC |
| App decision threshold | 0.5 |

The primary model pipeline compares a standardised logistic-regression baseline
with Random Forest, XGBoost, and LightGBM. All candidate models are tuned using
five-fold stratified cross-validation on the training partition. The test
partition is used only for the final held-out evaluation.

## Results

### Candidate-model results

| Model | Training CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.7264 | 0.7084 | 0.4908 | 0.3671 | 0.6202 | 0.4612 |
| Random Forest | 0.7820 | 0.7754 | 0.5545 | 0.6567 | 0.3459 | 0.4531 |
| XGBoost | 0.7854 | 0.7807 | 0.5620 | 0.6704 | 0.3602 | 0.4686 |
| LightGBM | 0.7856 | 0.7799 | 0.5550 | 0.6681 | 0.3610 | 0.4687 |

LightGBM has the highest CV ROC-AUC and is therefore the deployed model.
Although XGBoost has a slightly higher test ROC-AUC, the held-out test set is
used for reporting rather than model selection.

The deployed LightGBM confusion matrix at the 0.5 threshold is:

|  | Predicted no default | Predicted default |
|---|---:|---:|
| Actual no default | 4435 | 238 |
| Actual default | 848 | 479 |

This gives 81.9% accuracy, but accuracy is not the primary selection metric
because the classes are imbalanced. The 0.5 threshold finds only about 36% of
actual defaults.

### Additional experiments

The repository contains separate, exploratory follow-up experiments. These
experiments do not change the deployed model.

- The numeric repayment codes for logistic regression are not a linear scale.
  One-hot encoding `PAY_0` and `PAY_2` through `PAY_6` improves the fixed
  one-hot logistic experiment to 0.7676 CV ROC-AUC, versus 0.7264 for the
  numeric-code baseline.
- A class-weighted LightGBM reaches 0.7864 CV ROC-AUC and changes recall at
  0.5 substantially, but it is not promoted because the production model and
  threshold remain unchanged in the application.
- A separate threshold analysis selects thresholds using out-of-fold training
  predictions. A maximum-F1 threshold of about 0.272 gives 0.545 F1 on the
  held-out test set, compared with 0.469 at 0.5.
- Feature-ablation, cleaning, duplicate, engineered-feature, MLP, bootstrap,
  and learning-curve experiments are recorded in `experiments/`.

## Data and preprocessing

The original data is cleaned before the split:

1. Drop `ID` because it is only a row identifier.
2. Map undocumented `EDUCATION` codes `0`, `5`, and `6` to `4` (`other`).
3. Map undocumented `MARRIAGE` code `0` to `3` (`other`).
4. Keep the remaining 23 features as numeric columns.
5. Preserve the original feature order for LIME and SHAP.

The original dataset contains no missing values. The split is created before
model tuning, and the test set is not used for preprocessing choices or model
selection.

## Explainability

Both LIME and SHAP explain the final LightGBM model's probability of default.

### LIME

- Uses the full 24,000-row training set as the tabular reference.
- Treats `SEX`, `EDUCATION`, and `MARRIAGE` as categorical features.
- Uses 5,000 perturbed samples per explanation.
- Uses quartile discretisation for continuous features.
- Reports local weighted R-squared and surrogate-versus-model probability.

### SHAP

- Uses a `TreeExplainer` with `model_output="probability"`.
- Uses interventional feature perturbation.
- Uses a 150-row background sample stored in
  `artifacts/X_train_bg.csv`.
- Reports the probability baseline, reconstructed output, and absolute
  reconstruction error.

### Evaluation

The fixed-seed explanation sample contains 50 held-out test rows. The first
30 rows are the primary sample, and all 50 rows are reported as supplementary
results.

| Metric | Mean over 30 rows | Median over 30 rows | Mean over 50 rows | Median over 50 rows |
|---|---:|---:|---:|---:|
| LIME R-squared | 0.2401 | 0.1601 | 0.2185 | 0.1598 |
| LIME absolute surrogate gap | 0.0966 | 0.0672 | 0.0828 | 0.0476 |
| SHAP reconstruction error | 3.74e-9 | 2.38e-9 | 4.22e-9 | 3.74e-9 |
| Top-3 feature agreement | 0.6111 | 0.6667 | 0.6533 | 0.6667 |
| Directional agreement | 0.9885 | 1.0000 | 0.9864 | 1.0000 |

Top-3 agreement ranks features by absolute contribution, counts the shared
features in the two top-three lists, and divides by three. Directional
agreement compares signs only among shared features.

The implementation also selects three representative cases:

1. High LIME fidelity and strong top-3 agreement
2. Low LIME fidelity
3. Substantial LIME/SHAP disagreement

A seed-stability test generates explanations for test row `2405` with seeds
`0` through `4`. `PAY_0` remains the dominant feature across all five runs,
while some lower-ranked repayment-status features change rank.

## Web application

The Streamlit application in `app/streamlit_app.py`:

- accepts a single customer profile;
- validates coded and numeric inputs;
- warns if input values are outside the training ranges;
- displays predicted class and both class probabilities;
- displays probability-scale LIME and SHAP charts;
- reports all required explanation diagnostics;
- reports top-3 and directional agreement;
- provides a plain-language interpretation and limitations.

The app loads the model and explainers from `artifacts/`. It does not retrain
or tune a model when a customer submits a prediction.

## Repository structure

```text
app/                 Streamlit application
artifacts/           Saved model, test/train data, and explainers
data/                UCI CSV dataset
experiments/         Model and explanation experiment records
notebooks/           EDA notebook and generated figure
src/                 Training, explanation, evaluation, and experiment scripts
packages.txt         Linux system package for LightGBM deployment
requirements.txt     Python dependencies with pinned versions
README.md
```

## Setup

Python 3.11 is required.

### Windows

```powershell
py -3.11 -m venv .venv
.\\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduce the project

Run commands from the repository root.

### 1. EDA

Open `notebooks/eda.ipynb` in Jupyter or VS Code and run all cells. The notebook
writes `notebooks/figures/eda_overview.png`.

### 2. Train and evaluate

```bash
python src/train.py
```

This creates a stratified seed-42 split, tunes the candidate models with
five-fold CV, evaluates them on the test set, and writes the production model
and data artifacts.

The script appends to `experiments/results.csv`. Delete that file before a
clean rerun if needed.

### 3. Build explanation artifacts

```bash
python src/build_explainers.py
```

This writes:

- `artifacts/lime_explainer.pkl`
- `artifacts/shap_explainer.pkl`

### 4. Evaluate explanations

```bash
python src/evaluate.py
```

This writes the 50-row explanation evaluation, 30-row and 50-row summaries,
representative-case analysis, and five-seed LIME stability results.

Optional isolated experiments:

```bash
python src/sensitivity.py
python src/advanced_experiments.py
python src/adv_experiments2.py
python src/advanced_experiments3.py
python src/evaluate_engineered_test.py
```

These scripts write to `experiments/` and are separate from the production
model.

### 5. Run the app

```bash
streamlit run app/streamlit_app.py
```

## Saved artifacts

| File | Purpose |
|---|---|
| `artifacts/model.joblib` | Deployed LightGBM classifier |
| `artifacts/features.json` | Ordered model feature names |
| `artifacts/X_train.csv` | Training features for LIME and reproducible evaluation |
| `artifacts/X_train_bg.csv` | 150-row SHAP background sample |
| `artifacts/X_test.csv` | Held-out test features |
| `artifacts/y_test.csv` | Held-out test labels |
| `artifacts/lime_explainer.pkl` | Saved LIME explainer |
| `artifacts/shap_explainer.pkl` | Saved SHAP explainer |

The files in `artifacts/` are version-sensitive. Use the pinned Python and
package versions in `requirements.txt` to reproduce the serialized artifacts.

## Deployment

The app is configured for Streamlit Community Cloud with:

- `app/streamlit_app.py` as the main file;
- Python 3.11;
- `requirements.txt` for pinned Python dependencies;
- `packages.txt` containing `libgomp1`, required by LightGBM on Linux.

## Experiment records

| File | Contents |
|---|---|
| `experiments/results.csv` | Original 20-trial search winner and CV AUC for each model |
| `experiments/test_metrics.json` | Selected LightGBM test metrics |
| `experiments/test_metrics_all.json` | Held-out metrics for all original candidates |
| `experiments/explanation_eval.csv` | Per-row explanation diagnostics for 50 test rows |
| `experiments/explanation_summary.csv` | 30-row and 50-row metric summaries |
| `experiments/case_analysis.csv` | Feature values and contributions for the three cases |
| `experiments/lime_seed_stability.csv` | Five-seed LIME stability for test row 2405 |
| `experiments/lime_sensitivity.csv` | LIME setting sensitivity comparisons |
| `experiments/all_trials.csv` | Expanded hyperparameter-search trials |
| `experiments/adv2_*.csv` | Ablation, class-weight, threshold, duplicate, and LIME-sample experiments |
| `experiments/adv3_*.csv` | Bootstrap, engineered-feature, MLP, and learning-curve experiments |

## Limitations

- The 2005 Taiwanese data may not represent other populations or time periods.
- LIME is approximate and its fidelity is weak for many observations.
- LIME rankings can change under different random seeds.
- SHAP depends on the selected background sample and may split importance
  among correlated features.
- Explanations describe model behaviour and do not establish causality.
- The deployed 0.5 threshold misses many actual defaults.
- The model uses demographic attributes and may raise fairness concerns.
- The project is educational and is not suitable for real lending decisions.

## Team

- Aleesha Kashif
- Younus Javed
- Maria Adnan

## AI-tool declaration

Aleesha Kashif used GitHub Copilot and Claude for code, project planning, code
and result review, troubleshooting, and drafting.

Younus Javed used Claude for the explainer, evaluation, application, and EDA
work.

Maria Adnan used Claude and GitHub Copilot for README and report drafting,
testing, report assembly, and deployment.

All team members reviewed the implementation and results and are responsible
for explaining their work and decisions in the final report.

## Reference

Yeh, I.-C., and Lien, C.-H. (2009). The comparisons of data mining techniques
for the predictive accuracy of probability of default of credit card clients.
*Expert Systems with Applications*, 36(2), 2473-2480.
