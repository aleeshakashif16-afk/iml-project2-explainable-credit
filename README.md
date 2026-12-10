# Explainable Credit Default Prediction

This project predicts credit-card default using the UCI Taiwan Credit Card Default dataset, which contains 30,000 clients and 23 input features. A LightGBM model is explained with LIME and SHAP in a Streamlit app, so users can inspect both the predicted probability of default and the factors influencing an individual prediction.

## Live app and repository

- **Live app:** [iml-credit-default-aleesha.streamlit.app](https://iml-credit-default-aleesha.streamlit.app) (the hosted app may take about a minute to wake up).
- **Repository:** [aleeshakashif16-afk/iml-project2-explainable-credit](https://github.com/aleeshakashif16-afk/iml-project2-explainable-credit)

## Dataset

The project uses the [Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) from the UCI Machine Learning Repository. The original study is:

> Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473-2480. https://doi.org/10.1016/j.eswa.2007.12.020

The dataset file is `data/UCI_Credit_Card.csv`. Its target column is `default.payment.next.month` (1 = default, 0 = no default); about 22% of records are positive. Before training, the project:

- Drops `ID`.
- Replaces `EDUCATION` values 0, 5, and 6 with 4.
- Replaces `MARRIAGE` value 0 with 3.
- Does not one-hot encode the features.

## Folder structure

```text
.
|-- app/
|   `-- streamlit_app.py
|-- artifacts/                  # Saved model, data splits, and explainers
|-- data/
|   `-- UCI_Credit_Card.csv
|-- experiments/                # Model and explanation evaluation outputs
|-- notebooks/
|   |-- eda.ipynb               # Reproducible exploratory data analysis
|   `-- figures/
|       `-- eda_overview.png    # Generated report figure
|-- src/
|   |-- build_explainers.py
|   |-- adv_experiments2.py
|   |-- config.py
|   |-- evaluate.py
|   |-- explain.py
|   |-- explain_interface.py
|   |-- advanced_experiments.py
|   |-- advanced_experiments3.py
|   |-- save_train.py
|   |-- sensitivity.py
|   `-- train.py
|-- packages.txt
|-- requirements.txt
`-- README.md
```

## Setup

Python 3.11 is required. The saved explainers use Python serialization and are expected to load reliably with the matching Python version.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the commands below from the repository root with this environment activated.

## Run the EDA notebook

The notebook uses the installed project packages and writes `notebooks/figures/eda_overview.png`. For interactive execution in VS Code, install the Jupyter kernel into the project environment (this is a local notebook tool, not an app/deployment dependency):

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install ipykernel
```

Open `notebooks/eda.ipynb` in VS Code, choose the project `.venv` Python 3.11 kernel, then select **Run All**. The notebook locates the dataset relative to the repository, uses the stratified seed-42 split, and saves the figure. The report's LaTeX source and its figure copy are kept outside the repository.

## Reproduce the project

Run these scripts in order:

### 1. Train and evaluate candidate models

```bash
python src/train.py
```

Reads `data/UCI_Credit_Card.csv`, cleans the columns described above, makes a stratified train/test split, and tunes four model types using five-fold cross-validation. Each model gets 20 randomized hyperparameter trials (`n_iter=20`). This step takes several minutes.

Writes the selected model and training/test data to `artifacts/`: `model.joblib`, `features.json`, `X_train.csv`, `X_train_bg.csv`, `X_test.csv`, and `y_test.csv`. It also writes `experiments/test_metrics.json` and `experiments/test_metrics_all.json`. The script appends model/tuning records to `experiments/results.csv`; delete that file before rerunning training if you want a clean results file.

### 2. Build the saved explainers

```bash
python src/build_explainers.py
```

Reads the saved model, feature list, and training data from `artifacts/`. Writes `artifacts/lime_explainer.pkl` and `artifacts/shap_explainer.pkl`.

### 3. Evaluate explanations

```bash
python src/evaluate.py
```

Reads the test split and saved explainers/model. Writes `experiments/explanation_eval.csv`, `experiments/explanation_summary.csv`, `experiments/case_analysis.csv`, and `experiments/lime_seed_stability.csv`.

The project's main reproducibility seed is 42 (model search, split, and the 30-row explanation sample). The seed-stability analysis intentionally compares LIME seeds 0 through 4. The optional `python src/sensitivity.py` command runs additional LIME setting comparisons and writes `experiments/lime_sensitivity.csv`.

## Isolated extended experiments

The expanded experiments are separate from the production pipeline. Run them from the repository root:

```bash
python src/advanced_experiments.py
```

The script runs 50 randomized trials per model with five-fold CV, records training and validation AUCs for every fold, and summarizes the fold standard deviation and train-validation gap. The expanded tree grids include more estimators and lower learning rates. It also selects a probability threshold by maximum F1 on out-of-fold training predictions (never the test set), calculates the random top-3 agreement baseline, and measures LIME top-3 set stability across 10 seeds on 10 stratified test rows (5 defaults and 5 non-defaults).

This is a longer-running experiment. It appends results with a `run_id` to new CSVs in `experiments/` and does not change `artifacts/model.joblib`, saved explainers, the app, or existing experiment files. The new CV-selected candidates and thresholds are for comparison only; the app continues using the existing saved LightGBM model and 0.5 threshold.

## Fixed-parameter follow-up experiments

Run the smaller follow-up suite from the repository root:

```bash
python src/adv_experiments2.py
```

It checks duplicates and runs five-fold CV on the training split for feature ablations, category-cleaning alternatives, PAY-code one-hot encoding for logistic regression, and tree-model class weighting, using the existing best parameters. It also compares threshold rules chosen from out-of-fold training probabilities, then reports their holdout metrics, plus LIME stability and sample-count sensitivity on the existing stratified 10-row sample. CV models are temporary; the script never overwrites the app model or saved explainers.

Outputs are appended to `experiments/adv2_*.csv` with a `run_id`; filter to one run when comparing results. The script selects the most recent `run_id` in `lime_multirow_stability_trials.csv` as its LIME sample source.

## Additional uncertainty and model experiments

Run the isolated follow-up suite from the repository root:

```bash
python src/advanced_experiments3.py
```

It verifies that the reconstructed seed-42 split matches the saved artifacts, then computes 5,000 paired, class-stratified bootstrap intervals for held-out test AUCs using fixed model settings. It also checks engineered feature groups with fixed-LightGBM five-fold CV, one exploratory MLP configuration, and a fixed-LightGBM learning curve. It does not rerun hyperparameter searches, alter the deployed model or explainers, or require deleting existing CSVs. New files are appended with a `run_id`; filter to one run when reviewing results.

To make a separate, exploratory holdout comparison of the CV-best engineered LightGBM variant against the original model, run:

```bash
python src/evaluate_engineered_test.py
```

This verifies the saved split, refits the same LightGBM parameters on the training rows, and compares test metrics plus a paired, class-stratified AUC interval. The test split has already been used for earlier model evaluation, so treat this as exploratory evidence, not an independent confirmation. The script writes only `adv3_engineered_test_metrics.csv` and `adv3_engineered_test_auc_delta.csv`; it does not replace model or explainer artifacts.

## Run the app locally

From the repository root, run:

```bash
streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>). The app only loads the saved model and explanation artifacts; it never trains or refits a model.

## Saved artifacts

| File | Purpose |
|---|---|
| `artifacts/model.joblib` | Selected LightGBM classifier used for predictions and explanations. |
| `artifacts/features.json` | Model feature names and order. |
| `artifacts/X_train.csv` | Full training feature set used to create the LIME explainer. |
| `artifacts/X_train_bg.csv` | 150-row training background sample used by SHAP. |
| `artifacts/X_test.csv` | Test features used by the app's example customer and explanation evaluation. |
| `artifacts/y_test.csv` | Test labels corresponding to `X_test.csv`. |
| `artifacts/lime_explainer.pkl` | Prebuilt LIME tabular explainer loaded by the app. |
| `artifacts/shap_explainer.pkl` | Prebuilt SHAP explainer loaded by the app. |
| `artifacts/.gitkeep` | Directory placeholder; not used by the application. |

## Experiment records

| File | Contents |
|---|---|
| `experiments/results.csv` | Per-model best hyperparameters and five-fold cross-validation ROC-AUC; appended to by training. |
| `experiments/test_metrics.json` | Test metrics and confusion matrix for the CV-selected model. |
| `experiments/test_metrics_all.json` | Test metrics for all four candidate models. |
| `experiments/explanation_eval.csv` | Per-row LIME/SHAP diagnostics for 50 sampled test rows. |
| `experiments/explanation_summary.csv` | Mean, median, min, max, and count of explanation metrics for the first 30 and all 50 rows. |
| `experiments/case_analysis.csv` | Feature-level LIME and SHAP values for selected representative cases. |
| `experiments/lime_sensitivity.csv` | Results from optional comparisons of LIME settings on 30 rows. |
| `experiments/lime_seed_stability.csv` | LIME results for one test row across seeds 0-4. |
| `experiments/all_trials.csv` | Every trial from the isolated expanded search, including parameters, fold train/validation AUCs, and CV rank. |
| `experiments/advanced_model_summary.csv` | Best expanded-search trial per model, CV mean/std, train-CV gap, and holdout test AUC. |
| `experiments/advanced_threshold_analysis.csv` | OOF-selected threshold and 0.5-threshold precision/recall/F1 on OOF and holdout data. |
| `experiments/agreement_chance_baseline.csv` | Expected overlap and top-3 agreement for independent random feature sets, alongside observed agreement. |
| `experiments/lime_multirow_stability.csv` | Per-row top-3 set stability across 10 LIME seeds for 10 stratified test rows. |
| `experiments/lime_multirow_stability_trials.csv` | Ordered LIME top-3 features for each selected row and seed. |
| `experiments/adv2_data_checks.csv` | Duplicate, train/test feature overlap, and invalid-category row counts. |
| `experiments/adv2_cv_comparisons.csv` | Fixed-parameter five-fold AUC, recall, and average precision for ablations and alternatives. |
| `experiments/adv2_oof_predictions.csv` | Out-of-fold training probabilities used to choose threshold policies. |
| `experiments/adv2_threshold_rules.csv` | OOF-selected threshold policies and their OOF/holdout metrics. |
| `experiments/adv2_lime_stability_metrics.csv` | Pairwise top-3 overlap and top-1 stability for the prior 10-row LIME seed run. |
| `experiments/adv2_lime_num_samples.csv` | Per-row, per-seed LIME results at 1,000, 5,000, and 20,000 samples. |
| `experiments/adv2_lime_num_samples_summary.csv` | Mean fidelity and feature stability by LIME sample count. |
| `experiments/adv3_test_auc_bootstrap.csv` | Test AUC and 95% class-stratified bootstrap intervals per fixed model. |
| `experiments/adv3_auc_pairwise_bootstrap.csv` | Paired bootstrap confidence intervals for test AUC differences. |
| `experiments/adv3_test_model_metrics.csv` | Fixed-model held-out metrics used alongside the bootstrap. |
| `experiments/adv3_test_predictions.csv` | Held-out probabilities used to reproduce the bootstrap calculations. |
| `experiments/adv3_feature_engineering.csv` | Five-fold CV results for fixed-parameter engineered feature variants. |
| `experiments/adv3_mlp_cv.csv` | Five-fold CV results for the exploratory MLP configuration. |
| `experiments/adv3_learning_curve.csv` | Fixed-LightGBM train and validation AUC at four training sizes. |
| `experiments/adv3_engineered_test_metrics.csv` | Exploratory holdout metrics for the original saved model and the CV-best engineered variant. |
| `experiments/adv3_engineered_test_auc_delta.csv` | Paired, class-stratified bootstrap interval for engineered-candidate minus original test AUC. |
| `experiments/explainability_notes.md` | Interpretation of explanation results, selected cases, sensitivity checks, and limitations. |
| `experiments/.gitkeep` | Directory placeholder; not an experiment result. |

## Results summary

The final model is LightGBM, selected by its highest five-fold cross-validation ROC-AUC. The table shows ROC-AUC for each candidate:

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.7264 | 0.7084 |
| Random Forest | 0.7820 | 0.7754 |
| XGBoost | 0.7854 | 0.7807 |
| LightGBM (selected) | 0.7856 | 0.7799 |

The numeric-PAY logistic baseline treats repayment codes as ordered numeric values, which is an imperfect comparison. A one-hot PAY variant narrows the gap: after selecting `C=0.01` using five-fold CV on training data only, it scored 0.7684 CV ROC-AUC and 0.7571 on the held-out test set, versus 0.7856 and 0.7799 for LightGBM. The test set was not used to select `C`. The fixed-parameter follow-up in `adv2_cv_comparisons.csv` used the original logistic `C=100` and scored 0.7676 CV AUC; that value was not retuned for one-hot encoding.

| Candidate | CV ROC-AUC | Test ROC-AUC | Test precision @ 0.5 | Test recall @ 0.5 | Test F1 @ 0.5 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression, numeric PAY codes | 0.7264 | 0.7084 | 0.3671 | 0.6202 | 0.4612 |
| Logistic Regression, one-hot PAY codes (`C=0.01`) | 0.7684 | 0.7571 | 0.4924 | 0.5607 | 0.5243 |
| LightGBM, current model | 0.7856 | 0.7799 | 0.6681 | 0.3610 | 0.4687 |
| LightGBM, class-weighted candidate | 0.7864 | 0.7773 | 0.4638 | 0.6172 | 0.5296 |

The one-hot logistic model's `C` was selected by five-fold CV on the training split; `class_weight="balanced"` was retained from the original logistic baseline. The class-weighted LightGBM uses the training-set negative/positive ratio (about 3.52) as `scale_pos_weight`. Its holdout AUC is slightly below the current model, so these results do not establish a ranking improvement. The deployed model and 0.5 decision threshold remain unchanged.

Threshold changes affect the operating point, not ROC-AUC. The max-F1 threshold was selected on out-of-fold training predictions; on the holdout set it raises F1 from 0.469 to 0.545 and recall from 0.361 to 0.576, while lowering precision from 0.668 to 0.517. The separate cost rule assumes a false negative costs five times a false positive; that ratio is illustrative, not an observed lending cost.

| Assumed false-negative:false-positive cost | OOF-selected threshold | Holdout recall | Holdout cost |
|---:|---:|---:|---:|
| 1:1 | 0.5045 | 0.359 | 1,084 |
| 2:1 | 0.3430 | 0.497 | 1,814 |
| 5:1 | 0.1516 | 0.779 | 3,331 |
| 10:1 | 0.0990 | 0.915 | 4,189 |

Each threshold is selected using training out-of-fold probabilities, then evaluated on the held-out test set. The costs are calculated as `ratio × false negatives + false positives`; the lower thresholds flag more customers and trade precision for recall.

On 50 sampled test rows (seed 42), explanation metrics were:

| Metric | Mean | Median |
|---|---:|---:|
| LIME local weighted R-squared | 0.218 | 0.160 |
| Absolute LIME surrogate-to-model probability gap | 0.083 | 0.048 |
| SHAP reconstruction error | 4.22e-9 | 3.74e-9 |
| LIME/SHAP top-3 feature agreement | 0.653 | 0.667 |
| Directional agreement for shared top-3 features | 0.986 | 1.000 |

Directional agreement is calculated only for rows with at least one feature in common between the two methods' top threes (49 of 50 rows).

## Explanation design

Both LIME and SHAP explain the model's **probability of default**, not a separate class score. SHAP uses probability-scale output and a 150-row background sample. LIME is built from the full training set and treats `SEX`, `EDUCATION`, and `MARRIAGE` as categorical features.

LIME's sample-count check suggests top-feature ranking is sensitive to sampling while average local fit changes little: mean top-3 overlap across seeds was 0.567 at 1,000 samples, 0.800 at the app's current 5,000, and 0.922 at 20,000; mean R-squared stayed near 0.24. Top-1 stability was 1.0 across the 10-row check (with `PAY_0` first in each row). Increasing `num_samples` may stabilize lower-ranked features, at the cost of slower explanations; the app remains at 5,000.

## Deployment notes

The hosted app uses [Streamlit Community Cloud](https://share.streamlit.io/), with `app/streamlit_app.py` as the main file. Set Python 3.11 in the deployment's Advanced settings so the saved explainers use the expected runtime. `packages.txt` contains `libgomp1`, the Linux OpenMP runtime needed by LightGBM on the hosting platform. `requirements.txt` is ASCII-encoded and pins package versions.

## Limitations

- The data describes credit-card clients in Taiwan in 2005 and may not represent other populations, periods, or lending contexts.
- After dropping `ID`, 15 of 6,000 test rows (0.25%) have feature vectors also present in training. There are 21 feature groups with conflicting target labels, indicating ambiguity in the dataset; this is a caveat, not proof of a performance ceiling.
- `SEX`, `EDUCATION`, and `MARRIAGE` raise fairness concerns; their presence and the model's behavior require careful scrutiny.
- At the deployed 0.5 classification threshold, test-set recall is about 0.36, so many actual defaults are missed. Lower thresholds improve recall at the cost of precision and remain experimental.
- LIME fidelity is often low: its local surrogate may not closely approximate the model near a particular customer.
- LIME and SHAP describe how this model behaves; they do not establish causal explanations.
- This project is for educational purposes and should not be used to make real lending decisions.

## Team and AI use

Aleesha Kashif- Team Member
Maria Adnan- Team Member
Younus Javed- Team Member
- **AI-use declaration:**

We used AI tools during this project, and we state what they did and what we did ourselves.

Tools used:

GitHub Copilot (in VS Code): generated most of the code for the training pipeline (src/train.py) and related scripts.
Claude (Anthropic): used for planning the project, reviewing code, explaining results, troubleshooting errors (such as the requirements.txt encoding problem and the Streamlit Cloud Python version crash), and drafting text.

What we did ourselves:

We ran all training, evaluation and deployment steps on our own machines and on Streamlit Community Cloud.
We checked the outputs against the saved result files, for example the leakage checks, the test metrics and the diagnostics shown in the app.
We chose the dataset, the final model (by cross-validation) and the evaluation sample, and we made the deployment decisions.
