"""
Adult Income — Interactive Machine Learning Studio
==================================================
A production-ready Streamlit application that turns the "AutoML Survey Analysis"
notebook (Demo Project.ipynb) into an interactive web app.

Users can, with a few clicks:
  • Explore the Adult Income (US Census) survey data — distributions, correlations,
    descriptive statistics, target/class-imbalance analysis and the impact of SMOTE.
  • Train any of several classifiers with fully tunable hyperparameters.
  • Evaluate models with confusion matrix, ROC, precision-recall, feature importance.
  • Run a scikit-learn "AutoML" leaderboard that trains and ranks many models.
  • Make live predictions on a single survey respondent.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import io
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandas.api.types as pdt
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Constants & theme
# --------------------------------------------------------------------------- #
APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "cleaned_data.csv"
COMPARISON_PATH = APP_DIR / "model_comparison.csv"

# Flat palette (no gradients)
TEAL = "#0E7C7B"
TEAL_DARK = "#0A5C5B"
SAND = "#E8C39E"
CORAL = "#D9694C"
INK = "#1B2A2A"
SLATE = "#5B7373"
GOLD = "#C99A3B"
GREEN = "#4C956C"
PALETTE = [TEAL, CORAL, GOLD, "#4C6E81", GREEN, "#8E5572", SLATE, SAND]

st.set_page_config(
    page_title="Adult Income — ML Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Custom CSS — flat, premium, accessible
# --------------------------------------------------------------------------- #
st.markdown(
    f"""
    <style>
    .stApp {{ background-color: #F6F5EF; }}
    /* Headings */
    h1, h2, h3, h4 {{ color: {INK}; font-weight: 700; letter-spacing: -0.01em; }}
    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background-color: #11302F;
        border-right: 3px solid {TEAL};
    }}
    section[data-testid="stSidebar"] * {{ color: #EAF2F1 !important; }}
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stMultiSelect label {{
        color: #BFE3E0 !important; font-weight: 600;
    }}
    /* Metric cards */
    div[data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid #E3E0D5;
        border-left: 5px solid {TEAL};
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(27,42,42,0.06);
    }}
    div[data-testid="stMetricValue"] {{ color: {TEAL_DARK}; font-weight: 700; }}
    /* Buttons */
    .stButton > button {{
        background-color: {TEAL};
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.1rem;
        transition: background-color 0.15s ease;
    }}
    .stButton > button:hover {{ background-color: {TEAL_DARK}; color: #FFFFFF; }}
    /* Tabs */
    button[data-baseweb="tab"] {{ font-weight: 600; font-size: 0.95rem; }}
    div[data-baseweb="tab-highlight"] {{ background-color: {TEAL}; }}
    /* Pills / badges */
    .pill {{
        display: inline-block; padding: 3px 12px; border-radius: 999px;
        background: {TEAL}; color: #fff; font-size: 0.78rem; font-weight: 600;
        margin-right: 6px;
    }}
    .pill-amber {{ background: {GOLD}; }}
    .pill-coral {{ background: {CORAL}; }}
    /* Hero banner */
    .hero {{
        background-color: {INK};
        color: #F6F5EF; border-radius: 14px;
        padding: 26px 32px; margin-bottom: 8px;
        border-left: 8px solid {TEAL};
    }}
    .hero h1 {{ color: #FFFFFF !important; margin: 0 0 6px 0; font-size: 2.0rem; }}
    .hero p {{ color: #C9D6D5; margin: 0; font-size: 1.02rem; }}
    /* Section card */
    .card {{
        background:#FFFFFF; border:1px solid #E3E0D5; border-radius:12px;
        padding:18px 22px; margin-bottom:14px;
    }}
    /* Footer note */
    .smallnote {{ color:{SLATE}; font-size:0.82rem; }}

    /* ---- Selects / inputs visibility fixes ---- */
    /* Sidebar select & multiselect CLOSED control: dark fill, light text
       (the global white-text rule made these white-on-white before). */
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
        background-color: #0E2B2A !important;
        border: 1px solid #2C6E6B !important;
        color: #EAF2F1 !important;
    }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] svg {{ fill: #BFE3E0 !important; }}
    /* Sidebar number / text inputs */
    section[data-testid="stSidebar"] input {{
        background-color: #0E2B2A !important;
        color: #EAF2F1 !important;
    }}
    /* Dropdown popover MENU (renders at page root for both sidebar & main) */
    div[data-baseweb="popover"] ul,
    ul[role="listbox"], div[data-baseweb="menu"] {{
        background-color: #FFFFFF !important;
        border: 1px solid #CFE3E0 !important;
    }}
    li[role="option"], div[data-baseweb="menu"] li {{
        color: {INK} !important; background-color: #FFFFFF !important;
    }}
    li[role="option"]:hover, li[aria-selected="true"],
    div[data-baseweb="menu"] li:hover {{
        background-color: #CDEAE7 !important; color: {TEAL_DARK} !important;
    }}
    /* Multiselect chips (sidebar + main) */
    span[data-baseweb="tag"] {{
        background-color: {TEAL} !important; color: #FFFFFF !important;
    }}
    span[data-baseweb="tag"] svg {{ fill: #FFFFFF !important; }}
    /* Main-area select control: ensure dark, readable text on white */
    .block-container div[data-baseweb="select"] > div {{ color: {INK} !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Data loading & schema detection
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_data(path: str | None = None, uploaded: bytes | None = None) -> pd.DataFrame:
    """Load the cleaned Adult Income data from disk or an uploaded file."""
    if uploaded is not None:
        df = pd.read_csv(io.BytesIO(uploaded))
    else:
        df = pd.read_csv(path)
    # Normalise: strip whitespace in string/object columns, replace '?' with NaN
    # (handles object *and* Arrow-backed `str` dtypes)
    for col in df.columns:
        if pdt.is_string_dtype(df[col]) and not pdt.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("object").str.strip().replace(
                {"?": np.nan, "nan": np.nan, "None": np.nan}
            )
    return df


def detect_schema(df: pd.DataFrame) -> dict:
    """Identify the target column and numeric / categorical feature lists."""
    cols = list(df.columns)
    # Target detection: prefer an explicit binary income column, else 'class'
    target = None
    for cand in ["income_binary", "class", "income", "target", "label"]:
        if cand in cols:
            target = cand
            break
    if target is None:
        target = cols[-1]

    # Helper columns we never treat as features
    helper = {"income_binary", "class", "income", "target", "label"}

    numeric, categorical = [], []
    for c in cols:
        if c in helper:
            continue
        if pdt.is_numeric_dtype(df[c]) and not pdt.is_bool_dtype(df[c]):
            numeric.append(c)
        else:  # object, category, or Arrow-backed string
            categorical.append(c)
    return {"target": target, "numeric": numeric, "categorical": categorical}


@st.cache_data(show_spinner=False)
def build_xy(df: pd.DataFrame, schema_key: str):
    """Return X (features), y (0/1), and a human-readable positive-class label."""
    schema = detect_schema(df)
    num, cat = schema["numeric"], schema["categorical"]

    # Build a clean binary target
    if "income_binary" in df.columns and df["income_binary"].dropna().isin([0, 1]).all():
        y = df["income_binary"].astype(int)
        pos_label = ">50K"
    else:
        raw = df[schema["target"]].astype(str)
        # Positive class = the ">50K"-like value
        uniques = sorted(raw.dropna().unique())
        pos = next((u for u in uniques if ">" in u or "50K" in u or u in ("1", ">50K")), uniques[-1])
        y = (raw == pos).astype(int)
        pos_label = pos

    X = df[num + cat].copy()
    mask = y.notna()
    return X[mask].reset_index(drop=True), y[mask].reset_index(drop=True), pos_label


def make_preprocessor(numeric, categorical, scale=True):
    """ColumnTransformer mirroring the notebook's preprocessing."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", num_pipe, numeric), ("cat", cat_pipe, categorical)],
        remainder="drop",
    )


# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #
MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting",
    "Decision Tree",
    "K-Nearest Neighbors (KNN)",
    "Linear SVM (SGD)",
    "AdaBoost",
    "Naive Bayes",
]


def build_estimator(name: str, params: dict, seed: int):
    """Instantiate a scikit-learn estimator from a name + params dict."""
    if name == "Logistic Regression":
        return LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=params.get("max_iter", 1000),
            class_weight="balanced" if params.get("balanced") else None,
            random_state=seed,
            n_jobs=None,
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", None),
            min_samples_split=params.get("min_samples_split", 2),
            max_features=params.get("max_features", "sqrt"),
            class_weight="balanced" if params.get("balanced") else None,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "Extra Trees":
        return ExtraTreesClassifier(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", None),
            min_samples_split=params.get("min_samples_split", 2),
            class_weight="balanced" if params.get("balanced") else None,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=params.get("n_estimators", 150),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 3),
            random_state=seed,
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=params.get("max_depth", None),
            min_samples_split=params.get("min_samples_split", 2),
            criterion=params.get("criterion", "gini"),
            class_weight="balanced" if params.get("balanced") else None,
            random_state=seed,
        )
    if name == "K-Nearest Neighbors (KNN)":
        return KNeighborsClassifier(
            n_neighbors=params.get("n_neighbors", 15),
            p=params.get("p", 2),
            weights=params.get("weights", "uniform"),
            algorithm=params.get("algorithm", "auto"),
            n_jobs=-1,
        )
    if name == "Linear SVM (SGD)":
        return SGDClassifier(
            loss="log_loss",  # enables predict_proba
            alpha=params.get("alpha", 1e-4),
            max_iter=params.get("max_iter", 1000),
            class_weight="balanced" if params.get("balanced") else None,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "AdaBoost":
        return AdaBoostClassifier(
            n_estimators=params.get("n_estimators", 150),
            learning_rate=params.get("learning_rate", 1.0),
            random_state=seed,
        )
    if name == "Naive Bayes":
        return GaussianNB()
    raise ValueError(f"Unknown model: {name}")


def default_params(name: str) -> dict:
    """Sensible defaults so the AutoML leaderboard can train without UI input."""
    return {
        "Logistic Regression": {"C": 1.0, "max_iter": 1000, "balanced": True},
        "Random Forest": {"n_estimators": 200, "max_depth": 16, "balanced": True},
        "Extra Trees": {"n_estimators": 200, "max_depth": 16, "balanced": True},
        "Gradient Boosting": {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 3},
        "Decision Tree": {"max_depth": 10, "balanced": True},
        "K-Nearest Neighbors (KNN)": {"n_neighbors": 15, "p": 2},
        "Linear SVM (SGD)": {"alpha": 1e-4, "balanced": True},
        "AdaBoost": {"n_estimators": 150, "learning_rate": 1.0},
        "Naive Bayes": {},
    }[name]


@st.cache_resource(show_spinner=False)
def train_model(
    name: str,
    params_key: str,
    use_smote: bool,
    scale: bool,
    test_size: float,
    seed: int,
    n_features: int,
    schema_sig: str,
):
    """Train a single model and return a bundle of fitted objects + metrics.

    Cached on the *string* signature of all inputs so identical configs are
    instant on re-run. The heavy data objects are pulled from session_state.
    """
    import json

    params = json.loads(params_key)
    X = st.session_state["X"]
    y = st.session_state["y"]
    numeric = st.session_state["numeric"]
    categorical = st.session_state["categorical"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    pre = make_preprocessor(numeric, categorical, scale=scale)
    est = build_estimator(name, params, seed)

    steps = [("pre", pre)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("clf", est))
    pipe = ImbPipeline(steps) if use_smote else Pipeline(steps)

    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    train_time = time.time() - t0

    y_pred = pipe.predict(X_te)
    # Probabilities for ROC / PR
    if hasattr(pipe, "predict_proba"):
        y_proba = pipe.predict_proba(X_te)[:, 1]
    elif hasattr(pipe.named_steps["clf"], "decision_function"):
        scores = pipe.decision_function(X_te)
        y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    else:
        y_proba = y_pred.astype(float)

    metrics = {
        "accuracy": accuracy_score(y_te, y_pred),
        "precision": precision_score(y_te, y_pred, zero_division=0),
        "recall": recall_score(y_te, y_pred, zero_division=0),
        "f1": f1_score(y_te, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_te, y_proba),
        "train_time": train_time,
    }
    return {
        "pipe": pipe,
        "metrics": metrics,
        "y_te": y_te.to_numpy(),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "X_te": X_te,
        "X_tr": X_tr,
    }


# --------------------------------------------------------------------------- #
# Plot helpers (Plotly, flat colors)
# --------------------------------------------------------------------------- #
def fig_confusion(y_true, y_pred, pos_label):
    cm = confusion_matrix(y_true, y_pred)
    labels = [f"≤50K (0)", f">50K (1)"]
    fig = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale=[[0, "#EAF2F1"], [1, TEAL]],
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=labels,
        y=labels,
        aspect="auto",
    )
    fig.update_layout(
        title="Confusion Matrix", height=420, coloraxis_showscale=False,
        plot_bgcolor="white", paper_bgcolor="white", font_color=INK,
    )
    fig.update_traces(textfont_size=18)
    return fig


def fig_roc(y_true, y_proba):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                             line=dict(color=TEAL, width=3),
                             name=f"ROC (AUC = {roc_auc:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(color=SLATE, width=1, dash="dash"),
                             name="Random"))
    fig.update_layout(
        title="ROC Curve", xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate", height=420,
        plot_bgcolor="white", paper_bgcolor="white", font_color=INK,
        legend=dict(x=0.55, y=0.08),
    )
    return fig


def fig_pr(y_true, y_proba):
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
                             line=dict(color=CORAL, width=3), name="PR curve"))
    fig.update_layout(
        title="Precision-Recall Curve", xaxis_title="Recall",
        yaxis_title="Precision", height=420,
        plot_bgcolor="white", paper_bgcolor="white", font_color=INK,
    )
    return fig


def get_feature_names(pipe, numeric, categorical):
    """Recover post-preprocessing feature names."""
    pre = pipe.named_steps["pre"]
    names = list(numeric)
    try:
        ohe = pre.named_transformers_["cat"].named_steps["encoder"]
        names += list(ohe.get_feature_names_out(categorical))
    except Exception:
        pass
    return names


def fig_importance(pipe, numeric, categorical, top_n=15):
    clf = pipe.named_steps["clf"]
    names = get_feature_names(pipe, numeric, categorical)
    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_
        title = "Feature Importances"
    elif hasattr(clf, "coef_"):
        vals = np.abs(clf.coef_).ravel()
        title = "Feature Coefficients (|weight|)"
    else:
        return None
    if len(vals) != len(names):
        names = [f"f{i}" for i in range(len(vals))]
    imp = pd.DataFrame({"feature": names, "value": vals})
    imp = imp.sort_values("value", ascending=False).head(top_n).iloc[::-1]
    fig = px.bar(imp, x="value", y="feature", orientation="h",
                 color_discrete_sequence=[TEAL])
    fig.update_layout(title=title, height=480, plot_bgcolor="white",
                      paper_bgcolor="white", font_color=INK,
                      xaxis_title="", yaxis_title="")
    return fig


# --------------------------------------------------------------------------- #
# Sidebar — controls
# --------------------------------------------------------------------------- #
st.sidebar.markdown("## 💼 Adult Income — ML Studio")
st.sidebar.caption("Interactive companion to the AutoML Survey Analysis notebook")

with st.sidebar.expander("📁 Data source", expanded=False):
    src = st.radio("Choose data", ["Bundled cleaned data", "Upload CSV"], index=0)
    uploaded_bytes = None
    if src == "Upload CSV":
        up = st.file_uploader("Upload a CSV", type=["csv"])
        if up is not None:
            uploaded_bytes = up.getvalue()

# Load
if uploaded_bytes is not None:
    df = load_data(uploaded=uploaded_bytes)
elif DATA_PATH.exists():
    df = load_data(path=str(DATA_PATH))
else:
    st.error(
        f"Could not find `cleaned_data.csv` next to app.py ({DATA_PATH}). "
        "Upload a CSV from the sidebar to continue."
    )
    st.stop()

schema = detect_schema(df)
X, y, pos_label = build_xy(df, schema_key="v1")
numeric, categorical = schema["numeric"], schema["categorical"]

# Stash for cached training
st.session_state["X"] = X
st.session_state["y"] = y
st.session_state["numeric"] = numeric
st.session_state["categorical"] = categorical

# EDA checkboxes
st.sidebar.markdown("### 🔎 Data Understanding & EDA")
eda_opts = {
    "preview": st.sidebar.checkbox("Dataset preview", value=True),
    "describe": st.sidebar.checkbox("Descriptive statistics", value=True),
    "missing": st.sidebar.checkbox("Missing values & cleaning", value=False),
    "target": st.sidebar.checkbox("Target / class-imbalance analysis", value=True),
    "numdist": st.sidebar.checkbox("Numerical distributions", value=False),
    "catdist": st.sidebar.checkbox("Categorical breakdown", value=False),
    "corr": st.sidebar.checkbox("Correlation matrix", value=False),
    "smote": st.sidebar.checkbox("Impact of applying SMOTE", value=False),
}

# Preprocessing
st.sidebar.markdown("### ⚙️ Preprocessing")
test_size = st.sidebar.slider("Test set size", 0.10, 0.40, 0.20, 0.05)
seed = st.sidebar.number_input("Random seed", 0, 9999, 42, 1)
scale = st.sidebar.checkbox("Standard-scale numeric features", value=True)
use_smote = st.sidebar.checkbox("Apply SMOTE (balance training data)", value=False)

# Classifier choice + hyperparameters
st.sidebar.markdown("### 🤖 Choose Classifier")
model_name = st.sidebar.selectbox("Classifier", MODEL_NAMES, index=1)


def hyperparam_ui(name: str) -> dict:
    """Render hyperparameter widgets for the chosen model."""
    p = {}
    st.sidebar.markdown("**Model Hyperparameters**")
    if name == "Logistic Regression":
        p["C"] = st.sidebar.slider("C (inverse regularisation)", 0.01, 10.0, 1.0, 0.01)
        p["max_iter"] = st.sidebar.slider("Max iterations", 100, 3000, 1000, 100)
        p["balanced"] = st.sidebar.checkbox("class_weight = balanced", True)
    elif name in ("Random Forest", "Extra Trees"):
        p["n_estimators"] = st.sidebar.slider("Number of trees", 50, 1000, 200, 50)
        p["max_depth"] = st.sidebar.slider("Max depth of tree", 2, 50, 16, 1)
        p["min_samples_split"] = st.sidebar.slider("Min samples split", 2, 20, 2, 1)
        p["max_features"] = st.sidebar.selectbox("Max features", ["sqrt", "log2", None])
        p["balanced"] = st.sidebar.checkbox("class_weight = balanced", True)
    elif name == "Gradient Boosting":
        p["n_estimators"] = st.sidebar.slider("Number of boosting stages", 50, 500, 150, 25)
        p["learning_rate"] = st.sidebar.slider("Learning rate", 0.01, 0.5, 0.1, 0.01)
        p["max_depth"] = st.sidebar.slider("Max depth", 1, 10, 3, 1)
    elif name == "Decision Tree":
        p["max_depth"] = st.sidebar.slider("Max depth", 1, 50, 10, 1)
        p["min_samples_split"] = st.sidebar.slider("Min samples split", 2, 20, 2, 1)
        p["criterion"] = st.sidebar.selectbox("Criterion", ["gini", "entropy", "log_loss"])
        p["balanced"] = st.sidebar.checkbox("class_weight = balanced", True)
    elif name == "K-Nearest Neighbors (KNN)":
        p["n_neighbors"] = st.sidebar.slider("k (number of neighbors)", 1, 50, 15, 1)
        p["p"] = st.sidebar.radio("p (power / distance)", [1, 2], index=1,
                                  help="1 = Manhattan, 2 = Euclidean")
        p["weights"] = st.sidebar.radio("Weights", ["uniform", "distance"], index=0)
        p["algorithm"] = st.sidebar.selectbox("Algorithm", ["auto", "ball_tree", "kd_tree", "brute"])
    elif name == "Linear SVM (SGD)":
        p["alpha"] = st.sidebar.select_slider(
            "alpha (regularisation)",
            options=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1], value=1e-4)
        p["max_iter"] = st.sidebar.slider("Max iterations", 500, 3000, 1000, 100)
        p["balanced"] = st.sidebar.checkbox("class_weight = balanced", True)
    elif name == "AdaBoost":
        p["n_estimators"] = st.sidebar.slider("Number of estimators", 50, 500, 150, 25)
        p["learning_rate"] = st.sidebar.slider("Learning rate", 0.01, 2.0, 1.0, 0.01)
    elif name == "Naive Bayes":
        st.sidebar.caption("GaussianNB has no tunable hyperparameters here.")
    return p


params = hyperparam_ui(model_name)

metrics_to_plot = st.sidebar.multiselect(
    "Metrics / plots to show",
    ["Confusion Matrix", "ROC Curve", "Precision-Recall", "Feature Importance",
     "Classification Report"],
    default=["Confusion Matrix", "ROC Curve", "Feature Importance"],
)

classify_clicked = st.sidebar.button("🚀 Classify", use_container_width=True)

# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #
st.markdown(
    f"""
    <div class="hero">
      <h1>📊 Adult Income — Interactive ML Studio</h1>
      <p>Predict whether a US Census respondent earns <b>&gt;$50K/year</b>.
      Explore the survey, train &amp; tune classifiers, and run an AutoML
      leaderboard — all interactively.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Samples", f"{len(X):,}")
k2.metric("Features", f"{len(numeric) + len(categorical)}")
k3.metric("Numeric", len(numeric))
k4.metric("Categorical", len(categorical))
minority = y.mean()
k5.metric("Minority class (>50K)", f"{minority:.1%}")

tab_eda, tab_train, tab_board, tab_predict, tab_about = st.tabs(
    ["🔎 Data & EDA", "🎯 Train & Evaluate", "🏆 AutoML Leaderboard",
     "🔮 Predict", "📄 About / Report"]
)

# ============================ TAB 1 — EDA ================================== #
with tab_eda:
    st.subheader("Exploratory Data Analysis")
    st.caption("Toggle sections from the sidebar under **Data Understanding & EDA**.")

    if not any(eda_opts.values()):
        st.info("Select one or more EDA options in the sidebar to display analyses.")

    if eda_opts["preview"]:
        st.markdown("#### 🗂 Dataset preview")
        st.write(f"The dataframe has **{df.shape[0]:,} rows** and **{df.shape[1]} columns**.")
        st.dataframe(df.head(20), use_container_width=True)

    if eda_opts["describe"]:
        st.markdown("#### 📐 Descriptive statistics")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

    if eda_opts["missing"]:
        st.markdown("#### 🧹 Missing values & cleaning")
        miss = df.isna().sum()
        miss = miss[miss > 0].sort_values(ascending=False)
        if len(miss):
            mfig = px.bar(miss, color_discrete_sequence=[CORAL])
            mfig.update_layout(showlegend=False, height=350, plot_bgcolor="white",
                               paper_bgcolor="white", font_color=INK,
                               xaxis_title="", yaxis_title="missing count")
            st.plotly_chart(mfig, use_container_width=True)
        else:
            st.success("No missing values remain in the loaded dataset (already cleaned).")

    if eda_opts["target"]:
        st.markdown("#### 🎯 Target / class-imbalance analysis")
        c1, c2 = st.columns(2)
        counts = y.map({0: "≤50K", 1: ">50K"}).value_counts()
        bar = px.bar(counts, color=counts.index,
                     color_discrete_sequence=[TEAL, CORAL])
        bar.update_layout(showlegend=False, height=360, title="Class counts",
                          plot_bgcolor="white", paper_bgcolor="white",
                          font_color=INK, xaxis_title="", yaxis_title="count")
        c1.plotly_chart(bar, use_container_width=True)
        pie = px.pie(values=counts.values, names=counts.index, hole=0.45,
                     color_discrete_sequence=[TEAL, CORAL])
        pie.update_layout(height=360, title="Class proportion",
                          paper_bgcolor="white", font_color=INK)
        c2.plotly_chart(pie, use_container_width=True)
        st.info(
            f"The positive class (**>50K**) makes up **{minority:.1%}** of records — "
            "a clear class imbalance. Try **SMOTE** or `class_weight=balanced`."
        )

    if eda_opts["numdist"]:
        st.markdown("#### 📊 Numerical feature distributions")
        sel = st.multiselect("Numeric features", numeric, default=numeric[:4])
        for i in range(0, len(sel), 2):
            cols = st.columns(2)
            for j, feat in enumerate(sel[i:i + 2]):
                h = px.histogram(df, x=feat, nbins=40, color_discrete_sequence=[TEAL])
                h.update_layout(height=320, plot_bgcolor="white",
                                paper_bgcolor="white", font_color=INK,
                                title=feat, bargap=0.05)
                cols[j].plotly_chart(h, use_container_width=True)

    if eda_opts["catdist"]:
        st.markdown("#### 🏷 Categorical breakdown")
        if categorical:
            feat = st.selectbox("Categorical feature", categorical)
            vc = df[feat].value_counts().head(20)
            cfig = px.bar(vc, color_discrete_sequence=[GOLD])
            cfig.update_layout(showlegend=False, height=400, title=feat,
                               plot_bgcolor="white", paper_bgcolor="white",
                               font_color=INK, xaxis_title="", yaxis_title="count")
            st.plotly_chart(cfig, use_container_width=True)

    if eda_opts["corr"]:
        st.markdown("#### 🔗 Correlation matrix (numeric features)")
        if len(numeric) > 1:
            corr = df[numeric].corr()
            cm = px.imshow(corr, text_auto=".2f", aspect="auto",
                           color_continuous_scale=[[0, CORAL], [0.5, "#FFFFFF"], [1, TEAL]],
                           zmin=-1, zmax=1)
            cm.update_layout(height=520, title="Pearson correlation",
                             paper_bgcolor="white", font_color=INK)
            st.plotly_chart(cm, use_container_width=True)

    if eda_opts["smote"]:
        st.markdown("#### ⚖️ Impact of applying SMOTE")
        st.caption("SMOTE synthesises new minority-class samples to balance the training set.")
        try:
            pre = make_preprocessor(numeric, categorical, scale=scale)
            Xs = pre.fit_transform(X)
            before = pd.Series(y).map({0: "≤50K", 1: ">50K"}).value_counts()
            sm = SMOTE(random_state=int(seed))
            _, y_res = sm.fit_resample(Xs, y)
            after = pd.Series(y_res).map({0: "≤50K", 1: ">50K"}).value_counts()
            comp = pd.DataFrame({"Before SMOTE": before, "After SMOTE": after}).fillna(0)
            sfig = px.bar(comp, barmode="group",
                          color_discrete_sequence=[SLATE, TEAL])
            sfig.update_layout(height=380, title="Class counts before vs after SMOTE",
                               plot_bgcolor="white", paper_bgcolor="white",
                               font_color=INK, xaxis_title="", yaxis_title="count")
            st.plotly_chart(sfig, use_container_width=True)
            st.dataframe(comp, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not compute SMOTE preview: {e}")

# ===================== TAB 2 — Train & Evaluate ============================ #
with tab_train:
    st.subheader(f"Train & evaluate — {model_name}")
    cfg_cols = st.columns(4)
    cfg_cols[0].markdown(f"<span class='pill'>{model_name}</span>", unsafe_allow_html=True)
    cfg_cols[1].markdown(
        f"<span class='pill-amber pill'>{'SMOTE on' if use_smote else 'SMOTE off'}</span>",
        unsafe_allow_html=True)
    cfg_cols[2].markdown(
        f"<span class='pill-coral pill'>test={test_size:.0%}</span>", unsafe_allow_html=True)
    cfg_cols[3].markdown(
        f"<span class='pill'>seed={seed}</span>", unsafe_allow_html=True)

    st.caption("Results update **automatically** for the selected classifier, "
               "hyperparameters and options — no need to wait for the button. "
               "Training is cached, so revisiting a configuration is instant.")

    # Reactive: always (re)train for the CURRENT sidebar selection. Previously this
    # only ran on the 🚀 Classify click, so changing the model without clicking left
    # the old metrics on screen — looking like "same results every time".
    _ = classify_clicked  # the button simply forces a rerun; training is reactive
    run = True

    if run:
        import json
        params_key = json.dumps(params, sort_keys=True, default=str)
        schema_sig = f"{numeric}|{categorical}|{pos_label}"
        with st.spinner(f"Training {model_name}…"):
            bundle = train_model(
                model_name, params_key, use_smote, scale, float(test_size),
                int(seed), len(numeric) + len(categorical), schema_sig,
            )
        st.session_state["last_bundle"] = bundle
        st.session_state["last_model_name"] = model_name

    bundle = st.session_state.get("last_bundle")
    if bundle is None:
        st.info("Press **🚀 Classify** in the sidebar to train the selected model.")
    else:
        m = bundle["metrics"]
        mc = st.columns(6)
        mc[0].metric("Accuracy", f"{m['accuracy']:.4f}")
        mc[1].metric("Precision", f"{m['precision']:.4f}")
        mc[2].metric("Recall", f"{m['recall']:.4f}")
        mc[3].metric("F1-Score", f"{m['f1']:.4f}")
        mc[4].metric("ROC-AUC", f"{m['roc_auc']:.4f}")
        mc[5].metric("Train time", f"{m['train_time']:.2f}s")

        with st.expander("ℹ️ Why do different models give similar accuracy?"):
            st.markdown(
                f"""
This dataset is **imbalanced** — only **{minority:.1%}** of respondents earn >\\$50K.
A model that simply predicts *everyone* ≤\\$50K would already score **~{1 - minority:.0%}
accuracy**. So **accuracy alone barely separates models** and they cluster around
0.81–0.85. Judge models on the metrics that actually move:

- **F1-Score** — balances precision & recall on the minority (>\\$50K) class.
- **ROC-AUC** — ranking quality, independent of the decision threshold.
- **Recall** — of all true high-earners, how many we caught (rises with
  `class_weight=balanced` / SMOTE).

That is exactly why the **AutoML Leaderboard ranks by F1**, not accuracy.
                """
            )

        # Plots
        plot_cols = st.columns(2)
        slot = 0
        if "Confusion Matrix" in metrics_to_plot:
            plot_cols[slot % 2].plotly_chart(
                fig_confusion(bundle["y_te"], bundle["y_pred"], pos_label),
                use_container_width=True); slot += 1
        if "ROC Curve" in metrics_to_plot:
            plot_cols[slot % 2].plotly_chart(
                fig_roc(bundle["y_te"], bundle["y_proba"]), use_container_width=True); slot += 1
        if "Precision-Recall" in metrics_to_plot:
            plot_cols[slot % 2].plotly_chart(
                fig_pr(bundle["y_te"], bundle["y_proba"]), use_container_width=True); slot += 1
        if "Feature Importance" in metrics_to_plot:
            fimp = fig_importance(bundle["pipe"], numeric, categorical)
            if fimp is not None:
                plot_cols[slot % 2].plotly_chart(fimp, use_container_width=True); slot += 1
            else:
                plot_cols[slot % 2].info("This model exposes no feature importances."); slot += 1
        if "Classification Report" in metrics_to_plot:
            rep = classification_report(
                bundle["y_te"], bundle["y_pred"],
                target_names=["≤50K", ">50K"], output_dict=True, zero_division=0)
            st.markdown("#### Classification report")
            st.dataframe(pd.DataFrame(rep).T, use_container_width=True)

# ===================== TAB 3 — AutoML Leaderboard ========================== #
with tab_board:
    st.subheader("🏆 AutoML Leaderboard")
    st.caption(
        "A scikit-learn stand-in for H2O AutoML: train several models with sensible "
        "defaults and rank them by F1 (the notebook's chosen metric)."
    )
    colA, colB = st.columns([3, 1])
    chosen = colA.multiselect(
        "Models to include", MODEL_NAMES,
        default=["Logistic Regression", "Random Forest", "Gradient Boosting",
                 "Extra Trees", "K-Nearest Neighbors (KNN)"],
    )
    sort_metric = colB.selectbox("Sort by", ["f1", "roc_auc", "accuracy", "recall"], index=0)
    run_board = st.button("▶️ Run leaderboard", use_container_width=False)

    if run_board and chosen:
        import json
        rows = []
        prog = st.progress(0.0, text="Starting…")
        for i, nm in enumerate(chosen):
            prog.progress(i / len(chosen), text=f"Training {nm}…")
            pk = json.dumps(default_params(nm), sort_keys=True, default=str)
            schema_sig = f"{numeric}|{categorical}|{pos_label}"
            b = train_model(nm, pk, use_smote, scale, float(test_size),
                            int(seed), len(numeric) + len(categorical), schema_sig)
            r = {"Model": nm, **{k.capitalize(): v for k, v in b["metrics"].items()}}
            rows.append(r)
        prog.progress(1.0, text="Done")
        board = pd.DataFrame(rows).sort_values(sort_metric.capitalize(), ascending=False)
        board = board.reset_index(drop=True)
        st.session_state["leaderboard"] = board

    board = st.session_state.get("leaderboard")
    if board is not None:
        st.markdown("#### Leaderboard")
        styled = board.style.background_gradient(
            subset=["F1", "Roc_auc", "Accuracy"], cmap="BuGn"
        ).format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall",
                                         "F1", "Roc_auc", "Train_time"]})
        st.dataframe(styled, use_container_width=True)

        best = board.iloc[0]
        st.success(f"🥇 Best model by {sort_metric.upper()}: **{best['Model']}** "
                   f"(F1 = {best['F1']:.4f}, ROC-AUC = {best['Roc_auc']:.4f})")

        mfig = px.bar(board, x="Model", y=["F1", "Roc_auc", "Accuracy"],
                      barmode="group", color_discrete_sequence=[TEAL, CORAL, GOLD])
        mfig.update_layout(height=420, title="Model performance comparison",
                           plot_bgcolor="white", paper_bgcolor="white",
                           font_color=INK, xaxis_title="", yaxis_title="score")
        st.plotly_chart(mfig, use_container_width=True)

        tfig = px.bar(board, x="Model", y="Train_time",
                      color_discrete_sequence=[SLATE], log_y=True)
        tfig.update_layout(height=340, title="Training time (log scale)",
                           plot_bgcolor="white", paper_bgcolor="white",
                           font_color=INK, xaxis_title="", yaxis_title="seconds")
        st.plotly_chart(tfig, use_container_width=True)

        st.download_button("⬇️ Download leaderboard CSV",
                           board.to_csv(index=False).encode(),
                           "leaderboard.csv", "text/csv")
    else:
        st.info("Pick models and press **▶️ Run leaderboard**.")

    # Show the notebook's original H2O comparison for reference
    if COMPARISON_PATH.exists():
        with st.expander("📓 Original notebook results (LogReg / RF / H2O AutoML)"):
            st.dataframe(pd.read_csv(COMPARISON_PATH), use_container_width=True)

# ===================== TAB 4 — Predict ===================================== #
def _num_meta(feat):
    s = pd.to_numeric(df[feat], errors="coerce")
    return float(s.min()), float(s.max()), float(s.median())


def _cat_opts(feat):
    return sorted([str(v) for v in df[feat].dropna().unique()])


def _apply_profile(profile: dict, true_label=None):
    """on_click callback: push a profile into the form's widget state."""
    for f, v in profile.items():
        st.session_state[f"pin_{f}"] = v
    st.session_state["predict_true_label"] = true_label


def _typical_profile():
    p = {f: _num_meta(f)[2] for f in numeric}
    for f in categorical:
        p[f] = str(df[f].mode().iloc[0])
    return p


def _low_income_profile():
    p = _typical_profile()
    wishes = {
        "age": 21, "education-num": 7, "capital-gain": 0,
        "capital-loss": 0, "hours-per-week": 20,
        "education": ["11th", "10th", "HS-grad"],
        "marital-status": ["Never-married"],
        "occupation": ["Other-service", "Handlers-cleaners", "Machine-op-inspct"],
        "relationship": ["Own-child", "Not-in-family"],
        "workclass": ["Private"],
    }
    for f, want in wishes.items():
        if f in numeric:
            lo, hi, _ = _num_meta(f)
            p[f] = float(min(max(want, lo), hi))
        elif f in categorical:
            opts = _cat_opts(f)
            for cand in (want if isinstance(want, list) else [want]):
                if cand in opts:
                    p[f] = cand
                    break
    return p


def _high_income_profile():
    p = _typical_profile()
    wishes = {
        "age": 45, "education-num": 15, "capital-gain": 15000,
        "capital-loss": 0, "hours-per-week": 55,
        "education": ["Doctorate", "Prof-school", "Masters", "Bachelors"],
        "marital-status": ["Married-civ-spouse"],
        "occupation": ["Exec-managerial", "Prof-specialty"],
        "relationship": ["Husband", "Wife"],
        "workclass": ["Private", "Self-emp-inc"],
        "sex": ["Male"],
    }
    for f, want in wishes.items():
        if f in numeric:
            lo, hi, _ = _num_meta(f)
            p[f] = float(min(max(want, lo), hi))
        elif f in categorical:
            opts = _cat_opts(f)
            for cand in (want if isinstance(want, list) else [want]):
                if cand in opts:
                    p[f] = cand
                    break
    return p


def _random_real_profile():
    idx = int(np.random.randint(0, len(df)))
    row = df.iloc[idx]
    p = {}
    for f in numeric:
        p[f] = float(pd.to_numeric(pd.Series([row[f]]))[0])
    for f in categorical:
        val = str(row[f])
        p[f] = val if val in _cat_opts(f) else _cat_opts(f)[0]
    true = int(y.iloc[idx]) if idx < len(y) else None
    return p, (">50K" if true == 1 else "≤50K")


with tab_predict:
    st.subheader("🔮 Predict a single respondent")

    # Seed widget defaults once (typical respondent)
    if "pin_seeded" not in st.session_state:
        for f, v in _typical_profile().items():
            st.session_state[f"pin_{f}"] = v
        st.session_state["pin_seeded"] = True
        st.session_state["predict_true_label"] = None

    st.info(
        "💡 **How to read this.** The probability reflects **the values in the form** — not the "
        "chosen algorithm. Use the presets to see it move sharply: the **Low-income** example "
        "lands near the bottom, the **High-income** example near 90–100%. Education, "
        "capital-gain, hours-per-week and marital status move it the most.\n\n"
        "**On the absolute number:** with **`class_weight=balanced` or SMOTE on** (the default), "
        "the model is re-weighted away from the 75% majority class, so probabilities are pulled "
        "*upward, toward/above 50%*. Turn both **off** in the sidebar for probabilities "
        "calibrated to the true ~25% base rate (typical respondents then read much lower). "
        "Either way the value tracks the inputs — that is the model working, not a bug."
    )

    # This tab has its OWN model picker and trains on demand, so switching the
    # model here ALWAYS changes the prediction. (The sidebar 🚀 Classify only drives
    # the Train tab. Previously this tab reused the *last-trained* model, which is
    # why every model looked identical — you were never actually re-scoring.)
    import json as _json
    _last = st.session_state.get("last_model_name", "Random Forest")
    _idx = MODEL_NAMES.index(_last) if _last in MODEL_NAMES else 1
    pred_model = st.selectbox(
        "Model to predict with", MODEL_NAMES, index=_idx,
        help="Switch this to see how different algorithms score the SAME person. "
             "If it matches the sidebar classifier, your tuned hyperparameters are "
             "used; otherwise sensible defaults are applied.")
    if pred_model == model_name:
        _pk = _json.dumps(params, sort_keys=True, default=str)
        _cfg = "tuned hyperparameters"
    else:
        _pk = _json.dumps(default_params(pred_model), sort_keys=True, default=str)
        _cfg = "default hyperparameters"
    _sig = f"{numeric}|{categorical}|{pos_label}"
    with st.spinner(f"Preparing {pred_model}…"):
        bundle = train_model(pred_model, _pk, use_smote, scale, float(test_size),
                             int(seed), len(numeric) + len(categorical), _sig)
    st.markdown(
        f"<span class='pill'>Predicting with: {pred_model}</span> "
        f"<span class='pill pill-amber'>{_cfg}</span> "
        f"<span class='pill pill-coral'>{'SMOTE on' if use_smote else 'SMOTE off'}</span>",
        unsafe_allow_html=True)

    st.markdown("**Quick presets**")
    bcols = st.columns(4)
    bcols[0].button("📉 Low-income example", use_container_width=True,
                    on_click=_apply_profile, args=(_low_income_profile(), None))
    bcols[1].button("👤 Typical respondent", use_container_width=True,
                    on_click=_apply_profile, args=(_typical_profile(), None))
    bcols[2].button("💰 High-income example", use_container_width=True,
                    on_click=_apply_profile, args=(_high_income_profile(), None))
    rp, rt = _random_real_profile()
    bcols[3].button("🎲 Random real respondent", use_container_width=True,
                    on_click=_apply_profile, args=(rp, rt))

    with st.form("predict_form"):
        inputs = {}
        ncols = st.columns(3)
        for i, feat in enumerate(numeric):
            col = ncols[i % 3]
            lo, hi, _ = _num_meta(feat)
            step = 1.0 if hi - lo > 10 else 0.1
            inputs[feat] = col.number_input(
                feat, min_value=lo, max_value=hi, step=step, key=f"pin_{feat}")
        ccols = st.columns(3)
        for i, feat in enumerate(categorical):
            col = ccols[i % 3]
            opts = _cat_opts(feat)
            inputs[feat] = col.selectbox(feat, opts, key=f"pin_{feat}")
        submitted = st.form_submit_button("🔮 Predict income", use_container_width=True)

    if submitted:
        row = pd.DataFrame([inputs])[numeric + categorical]
        pipe = bundle["pipe"]
        pred = int(pipe.predict(row)[0])
        proba = float(pipe.predict_proba(row)[0, 1]) if hasattr(pipe, "predict_proba") else None

        res_l, res_r = st.columns([1, 1])
        with res_l:
            if pred == 1:
                st.success("### Prediction: income **> $50K** 💰")
            else:
                st.info("### Prediction: income **≤ $50K**")
            if proba is not None:
                st.metric(f"Probability of >$50K · {pred_model}", f"{proba:.1%}")
            true_label = st.session_state.get("predict_true_label")
            if true_label is not None:
                match = (true_label == (">50K" if pred == 1 else "≤50K"))
                st.caption(
                    f"Actual label for this real respondent: **{true_label}** — "
                    + ("✅ model was correct." if match else "❌ model missed this one.")
                )
        with res_r:
            if proba is not None:
                gfig = go.Figure(go.Indicator(
                    mode="gauge+number", value=proba * 100,
                    number={"suffix": "%"},
                    gauge={"axis": {"range": [0, 100]},
                           "bar": {"color": TEAL},
                           "threshold": {"line": {"color": CORAL, "width": 3},
                                         "thickness": 0.8, "value": 50},
                           "steps": [{"range": [0, 50], "color": "#EAF2F1"},
                                     {"range": [50, 100], "color": "#CDEAE7"}]},
                    title={"text": "Likelihood of >$50K"}))
                gfig.update_layout(height=280, paper_bgcolor="white", font_color=INK,
                                   margin=dict(t=50, b=10))
                st.plotly_chart(gfig, use_container_width=True)
        st.caption("Tip: switch **Model to predict with** above and predict again — "
                   "algorithms differ most on borderline profiles. With "
                   "`class_weight=balanced`/SMOTE on, probabilities shift toward 50%.")

# ===================== TAB 5 — About / Report ============================== #
with tab_about:
    st.subheader("📄 About this project")
    st.markdown(
        f"""
**Adult Income — Interactive ML Studio** turns the *AutoML Survey Analysis*
notebook into a self-service web app.

- **Dataset:** Adult Income (US Census Bureau, 1994) — predict whether a respondent
  earns **>$50K/year**. {len(X):,} cleaned records, {len(numeric)} numeric +
  {len(categorical)} categorical features. Positive class = **{minority:.1%}** (imbalanced).
- **Preprocessing:** median imputation + standard scaling for numerics; constant
  imputation + one-hot encoding for categoricals — mirroring the notebook. Optional
  **SMOTE** to balance the training data.
- **Models:** {", ".join(MODEL_NAMES)} — each with tunable hyperparameters.
- **AutoML leaderboard:** a scikit-learn replacement for the notebook's H2O AutoML
  step; trains several models and ranks them by F1.
- **Evaluation:** confusion matrix, ROC, precision-recall, feature importance,
  classification report — plus a live single-respondent prediction tool.

**Why scikit-learn instead of H2O?** H2O AutoML needs a Java runtime and minutes per
run, which is brittle inside a web app. The sklearn leaderboard keeps the notebook's
*intent* (compare baselines vs. an automated search) while staying fast, reproducible
and dependency-light.
        """
    )
    st.markdown("#### Notebook reference figures")
    imgs = ["01_target_distribution.png", "03_correlation_matrix.png",
            "05_model_comparison.png", "06_roc_curves.png"]
    cols = st.columns(2)
    for i, im in enumerate(imgs):
        p = APP_DIR / im
        if p.exists():
            cols[i % 2].image(str(p), caption=im, use_container_width=True)

    st.markdown("<p class='smallnote'>Built with Streamlit · scikit-learn · "
                "imbalanced-learn · Plotly</p>", unsafe_allow_html=True)
