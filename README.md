# Adult Income — Interactive ML Studio

A production-ready **Streamlit** web app that turns the *AutoML Survey Analysis*
notebook (`Demo Project.ipynb`) into an interactive dashboard. Users explore the
**Adult Income (US Census, 1994)** survey, train and tune classifiers, run an
AutoML-style leaderboard, and make live predictions — all by clicking.

The goal: predict whether a respondent earns **more than \$50K/year**.

🔗 **Live app:** _add your Streamlit Cloud URL here after deploying_

---

## Features

| Tab | What you can do |
|-----|-----------------|
| **🔎 Data & EDA** | Toggle dataset preview, descriptive statistics, missing-value report, target / class-imbalance analysis, numeric distributions, categorical breakdowns, correlation matrix, and a **SMOTE before/after** comparison. |
| **🎯 Train & Evaluate** | Pick a classifier, tune its hyperparameters, and watch metrics + plots update **automatically**. Choose which plots to render: confusion matrix, ROC curve, precision-recall, feature importance, classification report. |
| **🏆 AutoML Leaderboard** | Train several models with sensible defaults and rank them by F1 / ROC-AUC / accuracy / recall — a fast, reproducible, Java-free stand-in for the notebook's H2O AutoML step. Downloadable as CSV. |
| **🔮 Predict** | Score a single respondent. Has its **own model picker** so you can compare how different algorithms score the *same* person, plus one-click presets (Low-income / Typical / High-income / Random real respondent) and a probability gauge. |
| **📄 About / Report** | Project summary plus the original notebook figures. |

---

## The data

By default the app loads the **bundled `cleaned_data.csv`** (the notebook's cleaned
Adult Income dataset, ~32K rows). This means the deployed app works out of the box —
no upload required.

You can also **upload your own CSV** from the sidebar (*📁 Data source → Upload CSV*).
The app auto-detects numeric vs. categorical features and a binary target.

**Preprocessing** (mirrors the notebook, applied inside a single scikit-learn
`Pipeline` so there is no train/test leakage):

- **Numeric features** → median imputation → optional standard scaling.
- **Categorical features** → most-frequent imputation → one-hot encoding.
- Optional **SMOTE** applied to the *training fold only*.

---

## Every control, explained

Everything below lives in the **left sidebar**. Changes apply automatically; trained
models are cached, so revisiting a configuration is instant.

### 📁 Data source
- **Bundled cleaned data** *(default)* — uses the shipped `cleaned_data.csv`.
- **Upload CSV** — score/train on your own file instead.

### ⚙️ Preprocessing
| Control | What it does | Why it matters |
|---------|--------------|----------------|
| **Test set size** (0.10–0.40, default 0.20) | Fraction of rows held out for evaluation; the rest trains the model. | Bigger test set → more reliable metrics but less training data. |
| **Random seed** (default 42) | Fixes the random number generator for the train/test split, SMOTE and any randomised model. | Guarantees **reproducibility** — the same seed always gives the same split and the same numbers. Change it to check your results aren't a lucky split. |
| **Standard-scale numeric features** (default on) | Centres each numeric column to mean 0, variance 1. | Essential for distance/gradient models (KNN, SVM, Logistic Regression); harmless for trees. |
| **Apply SMOTE** (default off) | Synthesises minority-class (>\$50K) examples to balance the training data. | Boosts **recall** on high earners, but inflates predicted probabilities (see *Reading the probability* below). |

### 🤖 Classifier + hyperparameters

Choose one of nine models. Each exposes the knobs that matter for it:

**Logistic Regression**
- **C** (0.01–10) — inverse regularisation strength. Lower = simpler/stronger regularisation; higher = fits the data more closely.
- **Max iterations** — solver iteration cap before it stops.
- **class_weight = balanced** — up-weights the rare >\$50K class so it isn't ignored.

**Random Forest / Extra Trees**
- **Number of trees** (50–1000) — more trees = steadier predictions, slower training.
- **Max depth of tree** (2–50) — how deep each tree may grow; deeper = more complex, risk of overfitting.
- **Min samples split** (2–20) — minimum samples needed to split a node; higher = simpler trees.
- **Max features** (`sqrt` / `log2` / `None`) — how many features each split may consider; adds randomness/diversity between trees.
- **class_weight = balanced** — re-weights for class imbalance.

**Gradient Boosting**
- **Number of boosting stages** — how many trees are added sequentially.
- **Learning rate** (0.01–0.5) — shrinks each stage's contribution; lower = slower but often more accurate (pair with more stages).
- **Max depth** (1–10) — depth of each weak-learner tree.

**Decision Tree**
- **Max depth**, **Min samples split** — same meaning as in Random Forest.
- **Criterion** (`gini` / `entropy` / `log_loss`) — the split-quality measure.
- **class_weight = balanced**.

**K-Nearest Neighbors (KNN)**
- **k (number of neighbors)** (1–50) — how many nearest points vote on the label. Small k = noisy/flexible; large k = smoother.
- **p (power / distance)** — the Minkowski distance power: **p=1 → Manhattan** distance, **p=2 → Euclidean** distance.
- **Weights** (`uniform` / `distance`) — `uniform` = all neighbours vote equally; `distance` = closer neighbours count more.
- **Algorithm** (`auto` / `ball_tree` / `kd_tree` / `brute`) — the data structure used to find neighbours; `auto` picks the best for your data. Affects speed only, not the result.

**Linear SVM (SGD)**
- **alpha** (1e-5 … 1e-1) — regularisation strength (higher = simpler model).
- **Max iterations** — training passes over the data.
- **class_weight = balanced**.

**AdaBoost**
- **Number of estimators** — how many weak learners are combined.
- **Learning rate** (0.01–2.0) — contribution of each weak learner.

**Naive Bayes** — GaussianNB, no tunable hyperparameters here.

### Plots to show
Multiselect controlling which evaluation plots render in **Train & Evaluate**:
Confusion Matrix, ROC Curve, Precision-Recall, Feature Importance, Classification Report.

---

## Reading the results (two things that surprise people)

**1. Why do different models give similar *accuracy*?**
The data is imbalanced — only ~24% of people earn >\$50K — so a model that predicts
"≤\$50K for everyone" already scores ~76% accuracy. Accuracy therefore barely
separates models; they cluster around 0.81–0.85. **Judge models by F1 and ROC-AUC**,
which is exactly why the leaderboard ranks by F1, not accuracy.

**2. Why is the predicted probability low for a "typical" person, and why does it
change with the model / settings?**
- The probability reflects the **input values**, not just the algorithm — a typical
  respondent is statistically likely to earn ≤\$50K, so it reads low; a
  highly-educated, married, high-capital-gain profile reads 90–100%.
- The **Predict** tab trains the *selected* model on demand, so switching models there
  genuinely re-scores the person (e.g. Logistic Regression vs. Gradient Boosting give
  different numbers for the same input).
- With **`class_weight=balanced` or SMOTE on**, the model is re-weighted away from the
  76% majority class, so probabilities are pulled **upward, toward/above 50%**. Turn
  both **off** for probabilities calibrated to the true ~24% base rate.

---

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

---

## Deploy on Streamlit Community Cloud (free)

1. Push this folder to a **public GitHub repo** (see the project hand-off notes for the
   exact `git` commands — `app.py`, `cleaned_data.csv`, `requirements.txt`, the
   `.streamlit/` theme and the reference PNGs must all be committed).
2. Go to **<https://share.streamlit.io>** and sign in with GitHub.
3. **Create app → From existing repo**, then set:
   - **Repository:** `your-username/streamlit-learning-project`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**. The first build installs `requirements.txt` (1–2 min).
5. Share the resulting `https://<app-name>.streamlit.app` link — anyone can use it,
   the bundled data loads automatically, and visitors can still upload their own CSV.

---

## Notes

- The notebook's H2O AutoML step is intentionally replaced by a scikit-learn
  leaderboard: no Java runtime, runs in seconds, fully reproducible.
- Trained models are cached (`@st.cache_resource`), so re-running an identical
  configuration is instant.
- Theme colours live in `.streamlit/config.toml` (flat "Deep Teal & Sand" palette,
  no gradients).

**Stack:** Streamlit · scikit-learn · imbalanced-learn · pandas · NumPy · Plotly
