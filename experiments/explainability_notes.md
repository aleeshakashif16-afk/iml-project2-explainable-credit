# Explainability results (tasks 11-16)

Output scale for both methods: probability of default. Observations: random test rows, seed 42.

## Summary
| Metric | n=30 mean / median | n=50 mean / median |
|---|---|---|
| LIME local weighted R2 | 0.240 / 0.160 | 0.218 / 0.160 |
| abs(LIME surrogate - model) | 0.097 / 0.067 | 0.083 / 0.048 |
| SHAP reconstruction error | 3.7e-9 / 2.4e-9 | 4.2e-9 / 3.7e-9 |
| Top-3 agreement | 0.611 / 0.667 | 0.653 / 0.667 |
| Directional agreement (rows with a shared feature) | 0.989 / 1.000 (29 rows) | 0.986 / 1.000 (49 rows) |

## Cases (picked by rule from the first 30; see src/evaluate.py)
1. High fidelity, strong agreement: test row 5314. p=0.756, R2=0.50, top-3 agreement 1.0, direction 1.0.
   PAY_0, PAY_2 and PAY_3 are all 2. Caveat: the surrogate predicts 0.531, 0.226 below the model,
   so a comparatively high R2 does not mean the surrogate matches at this point.
2. Low fidelity: test row 5012. p=0.106, R2=0.086, yet agreement 0.667 and the surrogate is only 0.023 off.
   Across five seeds PAY_0 and LIMIT_BAL stay first and second; the third feature changes.
3. Disagreement: test row 2688. p=0.304, R2=0.46, top-3 agreement 0.
   LIME gives PAY_0 +0.223, SHAP gives +0.022. LIME's bins for PAY_0 are <=-1, (-1, 0] and >0, so this
   row's value of 1 is lumped with 2 and higher. Changing only PAY_0 on this row, the model gives
   0.235 (0), 0.304 (1), 0.385 (2). LIME describes the whole ">0" group; SHAP describes the value 1.

## Why fidelity is low (likely causes)
- The surrogate is a weighted linear model on "same bin or not" indicators; the model is a boosted
  tree ensemble with steps and interactions.
- R2 is related to the predicted probability across the 50 rows (correlation 0.71).
- Sensitivity on the first 30 rows (experiments/lime_sensitivity.csv):
  - Treating PAY_* as categorical: median R2 0.168 -> 0.142 (no improvement).
  - Kernel width 1.0: median R2 0.203, median gap 0.011 (from 0.071).
  - No discretization: median R2 0.498, but gap 0.153 and agreement 0.456. This R2 is measured on a
    different representation, so it is not a like-for-like improvement.
- The main results keep LIME's default kernel width and discretization; settings were not tuned
  after seeing the results. (The sensitivity baseline differs slightly from the main run, median R2
  0.168 vs 0.160, because it shares one random generator across rows.)

## Seed stability (test row = first random draw, seeds 0-4)
PAY_0 is first in every run (weight 0.232 +/- 0.003). R2 stays between 0.528 and 0.538.
Ranks 2-5 swap among PAY_2, PAY_3, PAY_4, PAY_5 and PAY_6, whose weights are close (0.04-0.06).
This row has higher fidelity than typical, so it may look more stable than an average row.

## Other limitations
- SHAP uses a 150-row background; its baseline is 0.212. A different background changes the values.
- LIME samples non-integer values for the PAY_* fields, which never occur in the data.
- SHAP's near-zero reconstruction error shows the values add up; it does not show they are causal.
