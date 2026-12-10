"""Streamlit app. Loads saved artifacts only; it never trains or refits anything.

Run from the repository root: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.explain import agreement, explain_lime, explain_shap, top_features

THRESHOLD = 0.5
MONTHS = ["September", "August", "July", "June", "May", "April"]  # 2005
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

LABELS = {"LIMIT_BAL": "Credit limit", "SEX": "Sex", "EDUCATION": "Education",
          "MARRIAGE": "Marital status", "AGE": "Age"}
for i, month in enumerate(MONTHS):
    LABELS[PAY_STATUS[i]] = f"Repayment status, {month}"
    LABELS[f"BILL_AMT{i + 1}"] = f"Bill amount, {month}"
    LABELS[f"PAY_AMT{i + 1}"] = f"Amount paid, {month}"

CHOICES = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}
STATUS = {-2: "-2: not defined in the dataset", -1: "-1 (paid in full)",
          0: "0: not defined in the dataset", 1: "1 month late"}
STATUS.update({n: f"{n} months late" for n in range(2, 9)})
for column in PAY_STATUS:
    CHOICES[column] = STATUS


@st.cache_data
def training_ranges():
    train = pd.read_csv(ROOT / "artifacts" / "X_train.csv")
    return train.min().to_dict(), train.max().to_dict(), train.median().to_dict()


@st.cache_data
def test_rows():
    return pd.read_csv(ROOT / "artifacts" / "X_test.csv")


LOW, HIGH, MEDIAN = training_ranges()


def load_example():
    row = test_rows().sample(1).iloc[0]
    for name, value in row.items():
        st.session_state[name] = int(value)
    st.session_state.pop("results", None)


def field(name):
    """One input. Codes use dropdowns; amounts accept values and warn if unusual."""
    st.session_state.setdefault(name, int(MEDIAN[name]))
    label = f"{LABELS[name]} ({name})"
    if name in CHOICES:
        options = CHOICES[name]
        return st.selectbox(label, list(options), format_func=options.get, key=name)
    if name == "AGE":
        return st.number_input(label, int(LOW[name]), int(HIGH[name]), step=1, key=name)
    minimum = 1 if name == "LIMIT_BAL" else 0 if name.startswith("PAY_AMT") else None
    return st.number_input(label, min_value=minimum, step=1000, key=name)


def range_warnings(row):
    amounts = [n for n in row if n == "LIMIT_BAL" or n.startswith(("BILL_AMT", "PAY_AMT"))]
    return [
        f"{LABELS[n]}: {row[n]:,.0f} is outside the range the model was trained on "
        f"({LOW[n]:,.0f} to {HIGH[n]:,.0f}), so the prediction may be unreliable."
        for n in amounts if row[n] is not None and not LOW[n] <= row[n] <= HIGH[n]
    ]


def contribution_chart(result, title):
    names = top_features(result, 10)[::-1]
    values = [100 * result["contributions"][result["feature_names"].index(n)] for n in names]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.set_facecolor("#ffffff")
    ax.barh(
        [f"{LABELS[n]}" for n in names],
        values,
        color=["#d95d5d" if value > 0 else "#3183a5" for value in values],
        height=0.68,
        zorder=3,
    )
    ax.axvline(0, color="#68778a", linewidth=0.9, zorder=2)
    ax.grid(axis="x", color="#e8edf3", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Effect on default probability (percentage points)", color="#526174")
    ax.set_title(title)
    ax.tick_params(axis="both", colors="#526174", labelsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#dce3eb")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def describe(name, row):
    value = row[name]
    shown = CHOICES[name][int(value)] if name in CHOICES else f"{value:,.0f}"
    return f"{LABELS[name]}: {shown}"


def plain_language(row, lime, shap_, agree):
    p = shap_["model_probability"]
    base = shap_["diagnostics"]["baseline"]
    lines = [
        f"The model estimates a **{p:.0%} chance** that this customer misses next month's "
        f"payment. The average over its comparison sample is {base:.0%}.",
        "The details that moved this estimate most, according to SHAP:",
    ]
    for name in agree["shap_top"]:
        value = shap_["contributions"][shap_["feature_names"].index(name)]
        direction = "raised" if value > 0 else "lowered"
        lines.append(f"- {describe(name, row)}. This **{direction}** the estimate by about "
                     f"{abs(value) * 100:.1f} percentage points.")
    count = len(agree["shared"])
    lines.append(f"The second method, LIME, picked **{count} of these 3** among its own top three.")

    cautions = []
    if count <= 1:
        cautions.append("the two methods mostly disagree about the main reasons")
    if agree["directional_agreement"] is not None and agree["directional_agreement"] < 1:
        cautions.append("they disagree on whether a shared detail raised or lowered the risk")
    if lime["diagnostics"]["r2"] < 0.3:
        cautions.append("LIME's simplified copy of the model fits poorly here")
    if abs(lime["diagnostics"]["surrogate_prediction"] - p) > 0.1:
        cautions.append("LIME's simplified copy gives a noticeably different probability")
    if cautions:
        lines.append("**Be careful with this explanation:** " + "; ".join(cautions) + ".")
    return "\n\n".join(lines[:2]) + "\n\n" + "\n".join(lines[2:5]) + "\n\n" + "\n\n".join(lines[5:])


st.set_page_config(
    page_title="Explainable credit default",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #17283f;
        --muted: #62738a;
        --line: #e4eaf1;
        --accent: #287c91;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 92% 0%, rgba(77, 157, 168, .10), transparent 34rem),
            #f5f7fb;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    .hero-card {
        position: relative;
        overflow: hidden;
        margin: 0 0 1.5rem;
        padding: 2rem 2.2rem;
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 22px;
        background: linear-gradient(118deg, #142b46 0%, #1c5368 65%, #287c91 100%);
        box-shadow: 0 18px 42px rgba(27, 57, 82, .15);
        color: #fff;
    }
    .hero-card::after {
        position: absolute;
        right: -3rem;
        bottom: -7rem;
        width: 18rem;
        height: 18rem;
        border: 1px solid rgba(255,255,255,.15);
        border-radius: 50%;
        box-shadow: 0 0 0 2.4rem rgba(255,255,255,.035), 0 0 0 5rem rgba(255,255,255,.025);
        content: "";
        pointer-events: none;
    }
    .hero-kicker {
        margin-bottom: .65rem;
        color: #b9e2e8;
        font-size: .75rem;
        font-weight: 750;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .hero-title {
        margin: 0;
        color: #fff;
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 750;
        letter-spacing: -.035em;
        line-height: 1.08;
    }
    .hero-copy {
        max-width: 54rem;
        margin: .8rem 0 0;
        color: #e0edf3;
        font-size: 1rem;
        line-height: 1.65;
    }
    h2, h3 { color: var(--ink); letter-spacing: -.02em; }
    h2 { margin-top: 1.7rem; }
    [data-testid="stMetric"] {
        height: 100%;
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 15px;
        background: #fff;
        box-shadow: 0 5px 16px rgba(29, 52, 78, .045);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); }
    [data-testid="stTabs"] button[role="tab"] {
        font-weight: 650;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: var(--accent);
    }
    [data-testid="stBaseButton-primary"] {
        border: 0;
        border-radius: 11px;
        background: linear-gradient(100deg, #236c82, #2c8a93);
        box-shadow: 0 7px 16px rgba(35, 108, 130, .18);
        font-weight: 700;
    }
    [data-testid="stBaseButton-primary"]:hover {
        border: 0;
        background: linear-gradient(100deg, #1d5e73, #267b85);
    }
    [data-testid="stBaseButton-secondary"] {
        border-radius: 10px;
        border-color: #cbd6e2;
        color: #24425c;
        font-weight: 650;
    }
    [data-testid="stExpander"] {
        border-color: var(--line);
        border-radius: 12px;
        background: rgba(255,255,255,.8);
    }
    [data-testid="stDataFrame"] { border-radius: 10px; }
    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 3rem; }
        .hero-card { padding: 1.5rem; border-radius: 17px; }
    }
    </style>
    <section class="hero-card">
      <div class="hero-kicker">Model insights · Taiwan, 2005</div>
      <h1 class="hero-title">Credit default, explained.</h1>
      <p class="hero-copy">
        Explore a saved credit-default prediction and compare what LIME and SHAP
        reveal about it. This course project is educational and is not for real lending decisions.
      </p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.button("Fill the form with a random test-set customer", on_click=load_example)

with st.container(border=True):
    st.subheader("Customer details")
    st.caption("Amounts are in New Taiwan dollars. Months refer to 2005.")
    row = {}
    columns = st.columns(5)
    for column, name in zip(columns, ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]):
        with column:
            row[name] = field(name)
    for tab, names in zip(
        st.tabs(["Repayment status", "Bill amounts", "Amounts paid"]),
        [PAY_STATUS, [f"BILL_AMT{i}" for i in range(1, 7)], [f"PAY_AMT{i}" for i in range(1, 7)]],
    ):
        with tab:
            columns = st.columns(3)
            for i, name in enumerate(names):
                with columns[i % 3]:
                    row[name] = field(name)

missing = [LABELS[n] for n, v in row.items() if v is None]
if missing:
    st.error("Please fill in: " + ", ".join(missing))
for message in range_warnings(row):
    st.warning(message)

if st.button("Predict and explain", type="primary", disabled=bool(missing)):
    with st.spinner("Explaining the prediction..."):
        lime, shap_ = explain_lime(row), explain_shap(row)
    st.session_state["results"] = (dict(row), lime, shap_)

stored = st.session_state.get("results")
if stored and stored[0] != row:
    st.info("The inputs have changed. Press **Predict and explain** to update the results.")
elif stored:
    _, lime, shap_ = stored
    agree = agreement(lime, shap_)
    p = shap_["model_probability"]

    st.header("Prediction")
    a, b, c = st.columns(3)
    a.metric("Predicted class", "Default" if p >= THRESHOLD else "No default")
    b.metric("Probability of default", f"{p:.1%}")
    c.metric("Probability of no default", f"{1 - p:.1%}")
    st.caption("The class uses a 0.5 threshold. On the test set this catches only about "
               "36% of actual defaults, so 'No default' does not mean safe.")

    st.header("In plain language")
    st.markdown(plain_language(row, lime, shap_, agree))

    st.header("Local explanations")
    st.caption("Both methods explain the same output: probability of default. "
               "Red raises it, blue lowers it. The 10 largest effects are shown.")
    left, right = st.columns(2)
    d_l, d_s = lime["diagnostics"], shap_["diagnostics"]
    with left:
        contribution_chart(lime, "LIME")
        st.subheader("LIME diagnostics")
        st.metric("Local weighted fidelity (R²)", f"{d_l['r2']:.3f}")
        st.metric("Black-box model prediction", f"{p:.4f}")
        st.metric("Local surrogate prediction", f"{d_l['surrogate_prediction']:.4f}")
    with right:
        contribution_chart(shap_, "SHAP")
        st.subheader("SHAP diagnostics")
        st.markdown("Output scale: **probability**")
        st.metric("Baseline (expected value)", f"{d_s['baseline']:.4f}")
        st.metric("Reconstructed output", f"{d_s['reconstructed_output']:.4f}")
        st.metric("Absolute reconstruction error", f"{d_s['reconstruction_error']:.2e}")

    st.header("Agreement between LIME and SHAP")
    a, b = st.columns(2)
    a.metric("Top-3 feature agreement", f"{len(agree['shared'])}/3 = {agree['top_k_agreement']:.2f}")
    direction = agree["directional_agreement"]
    b.metric("Directional agreement (shared features)",
             "Not applicable" if direction is None else f"{direction:.2f}")
    st.table(pd.DataFrame({"Rank": [1, 2, 3], "LIME": agree["lime_top"],
                           "SHAP": agree["shap_top"]}).set_index("Rank"))

    with st.expander("All 23 features"):
        st.dataframe(pd.DataFrame({
            "feature": shap_["feature_names"], "value": shap_["feature_values"],
            "LIME condition": d_l["conditions"], "LIME": lime["contributions"],
            "SHAP": shap_["contributions"],
        }), hide_index=True)

st.header("Limitations")
st.markdown("""
- These explanations describe **how the model behaves**, not what causes a customer to default.
- LIME imitates the model with a much simpler one, and the fit is often weak. It also groups values
  into ranges; for repayment status, every value above 0 falls in one group.
- LIME uses random sampling, so another random seed can change the less important features.
- SHAP values depend on the 150 customers used for comparison.
- The data is from Taiwan in 2005 and may not apply to other places or times.
- The model uses sex, education and marital status, which raises fairness concerns.
""")
