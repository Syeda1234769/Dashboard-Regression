from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_loan_data.csv"
MODEL_PATH = BASE_DIR / "random_forest_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "preprocessor.pkl"
TARGET = "loan_status"
CATEGORICAL_FEATURES = [
    "gender", "married", "dependents", "education", "self_employed",
    "credit_history", "property_area",
]
NUMERIC_FEATURES = [
    "applicant_income", "coapplicant_income", "loan_amount", "loan_amount_term",
    "total_income", "income_log", "loan_amount_log", "loan_to_income_ratio", "emi",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
PALETTE = {
    "ink": "#172321", "panel": "#202d2a", "green": "#a7c4a0",
    "lime": "#d1df9c", "cream": "#f2eee2", "muted": "#a9b4ac",
    "red": "#e58b82", "blue": "#89b9c4",
}


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    required = [TARGET, *FEATURES]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Cleaned loan data is missing columns: " + ", ".join(missing))
    df = df[required].copy()
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)
    df[TARGET] = df[TARGET].astype("string").str.strip().str.upper()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET])
    df = df[df[TARGET].isin(["Y", "N"])].reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid Y/N loan_status rows were found in the cleaned dataset.")
    return df


@st.cache_resource(show_spinner="Loading saved Random Forest and preprocessor…")
def load_artifacts() -> tuple[Any, Any]:
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError("Place random_forest_model.pkl and preprocessor.pkl beside Classification/app.py.")
    return joblib.load(MODEL_PATH), joblib.load(PREPROCESSOR_PATH)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Recreate the engineered inputs used by the saved preprocessor."""
    x = frame.copy()
    x["total_income"] = x["applicant_income"] + x["coapplicant_income"]
    x["income_log"] = np.log1p(x["total_income"].clip(lower=0))
    x["loan_amount_log"] = np.log1p(x["loan_amount"].clip(lower=0))
    x["loan_to_income_ratio"] = x["loan_amount"] / (x["total_income"] + 1)
    term = x["loan_amount_term"].replace(0, np.nan)
    x["emi"] = x["loan_amount"] / term
    return x[FEATURES]


@st.cache_data(show_spinner="Evaluating the saved model on the held-out split…")
def evaluate(_model: Any, _preprocessor: Any, data: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, float]:
    x = build_features(data)
    y = data[TARGET].map({"N": 0, "Y": 1}).astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y,
    )
    # Artifacts were fit on this same training split in the accompanying notebook.
    transformed = _preprocessor.transform(x_test)
    predictions = _model.predict(transformed)
    probabilities = _model.predict_proba(transformed)[:, 1]
    metrics = pd.DataFrame([{
        "Model": "Tuned Random Forest",
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, probabilities),
    }])
    return metrics, y_test.to_numpy(), np.asarray(predictions), probabilities, len(y_test)


def chart_style(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font={"color": PALETTE["cream"]},
        margin={"l": 25, "r": 20, "t": 55, "b": 25},
        title_font={"size": 17, "color": PALETTE["cream"]}, legend_title_text="",
    )
    fig.update_xaxes(gridcolor="rgba(242,238,226,.10)")
    fig.update_yaxes(gridcolor="rgba(242,238,226,.10)")
    return fig


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def render_overview(data: pd.DataFrame, metrics: pd.DataFrame, test_count: int) -> None:
    st.title("Loan Eligibility Dashboard")
    st.caption("Classification overview · loan application dataset")
    approved = int((data[TARGET] == "Y").sum())
    cols = st.columns(4)
    cards = [
        ("Applications", f"{len(data):,}", "valid records"),
        ("Approval rate", f"{approved / len(data):.1%}", f"{approved:,} approved"),
        ("Input features", str(len(FEATURES)), "7 categorical · 9 numeric"),
        ("Test accuracy", f"{metrics.iloc[0]['Accuracy']:.1%}", f"{test_count:,} held-out records"),
    ]
    for col, (label, value, note) in zip(cols, cards):
        with col:
            metric_card(label, value, note)
    st.subheader("Application outcomes")
    left, right = st.columns([1.15, 1])
    with left:
        counts = data[TARGET].map({"Y": "Approved", "N": "Not approved"}).value_counts().rename_axis("Outcome").reset_index(name="Applications")
        fig = px.pie(counts, names="Outcome", values="Applications", hole=.62,
                     color="Outcome", color_discrete_map={"Approved": PALETTE["green"], "Not approved": PALETTE["red"]},
                     title="Loan status distribution")
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(chart_style(fig), width="stretch")
    with right:
        st.markdown("### Project summary")
        st.write("This dashboard explores loan application records and uses the saved tuned Random Forest classifier to estimate whether an application is likely to be approved.")
        st.write("**Target:** `loan_status` (Y = approved, N = not approved).")
        st.write("**Model:** saved Random Forest with the saved one-hot encoding and scaling preprocessor.")
        st.info("The prediction is a model estimate based on this dataset. It is not a lending decision or financial advice.")


def render_eda(data: pd.DataFrame) -> None:
    st.title("Exploratory Data Analysis")
    st.caption("Explore class balance, applicant profiles, and numeric relationships")
    left, right = st.columns(2)
    with left:
        fig = px.histogram(data, x="applicant_income", color=TARGET, nbins=35,
                           barmode="overlay", opacity=.78,
                           color_discrete_map={"Y": PALETTE["green"], "N": PALETTE["red"]},
                           title="Applicant income distribution")
        fig.update_xaxes(title="Applicant income"); fig.update_yaxes(title="Applications")
        st.plotly_chart(chart_style(fig), width="stretch")
    with right:
        corr = data[NUMERIC_FEATURES].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                        color_continuous_scale=[[0, "#a65c5c"], [.5, PALETTE["ink"]], [1, PALETTE["green"]]],
                        title="Numeric feature correlations")
        st.plotly_chart(chart_style(fig), width="stretch")
    left, right = st.columns(2)
    with left:
        feature = st.selectbox("Categorical feature", CATEGORICAL_FEATURES, index=CATEGORICAL_FEATURES.index("property_area"))
        grouped = data.groupby([feature, TARGET], dropna=False).size().reset_index(name="Applications")
        fig = px.bar(grouped, x=feature, y="Applications", color=TARGET, barmode="group",
                     color_discrete_map={"Y": PALETTE["green"], "N": PALETTE["red"]},
                     title=f"Loan status by {feature.replace('_', ' ').title()}")
        st.plotly_chart(chart_style(fig), width="stretch")
    with right:
        clean = data.copy()
        clean["Outcome"] = clean[TARGET].map({"Y": "Approved", "N": "Not approved"})
        fig = px.box(clean, x="Outcome", y="total_income", color="Outcome", points="outliers",
                     color_discrete_map={"Approved": PALETTE["green"], "Not approved": PALETTE["red"]},
                     title="Total income by loan status")
        fig.update_yaxes(title="Total applicant + co-applicant income")
        st.plotly_chart(chart_style(fig), width="stretch")
    st.subheader("Numeric summary")
    st.dataframe(data[NUMERIC_FEATURES].describe().T.style.format("{:.2f}"), width="stretch")


def render_prediction(model: Any, preprocessor: Any, data: pd.DataFrame) -> None:
    st.title("Check a Loan Application")
    st.caption("Enter applicant details to get the saved model's classification estimate")
    st.info("Use the values from an application. The form computes total income, log features, loan-to-income ratio, and EMI automatically.")
    with st.form("loan_prediction_form"):
        st.subheader("Applicant profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        with c2:
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self employed", ["No", "Yes"])
            credit_history = st.selectbox("Credit history", [1, 0], format_func=lambda x: "Meets credit history criteria" if x == 1 else "Does not meet criteria")
        with c3:
            property_area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
            applicant_income = st.number_input("Applicant income", min_value=0.0, value=float(data["applicant_income"].median()), step=100.0)
            coapplicant_income = st.number_input("Co-applicant income", min_value=0.0, value=float(data["coapplicant_income"].median()), step=100.0)
        c4, c5 = st.columns(2)
        with c4:
            loan_amount = st.number_input("Loan amount (dataset units)", min_value=0.0, value=float(data["loan_amount"].median()), step=1.0)
        with c5:
            terms = sorted(int(v) for v in data["loan_amount_term"].dropna().unique() if v > 0)
            term_options = terms or [360]
            loan_amount_term = st.selectbox("Loan term (months)", term_options, index=term_options.index(360) if 360 in term_options else 0)
        submitted = st.form_submit_button("Estimate loan status", type="primary", width="stretch")
    if submitted:
        row = pd.DataFrame([{
            "gender": gender, "married": married, "dependents": dependents,
            "education": education, "self_employed": self_employed,
            "credit_history": credit_history, "property_area": property_area,
            "applicant_income": applicant_income, "coapplicant_income": coapplicant_income,
            "loan_amount": loan_amount, "loan_amount_term": loan_amount_term,
        }])
        try:
            transformed = preprocessor.transform(build_features(row))
            predicted = int(model.predict(transformed)[0])
            probability = float(model.predict_proba(transformed)[0, 1])
            label = "Likely approved" if predicted == 1 else "Likely not approved"
            color = PALETTE["green"] if predicted == 1 else PALETTE["red"]
            st.markdown(f'<div class="prediction-card"><div class="prediction-label">Model estimate</div><div class="prediction-value" style="color:{color}">{label}</div><div class="prediction-note">Estimated approval probability: {probability:.1%}</div></div>', unsafe_allow_html=True)
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Could not generate the estimate: {exc}")


def render_performance(metrics: pd.DataFrame, y_test: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray, test_count: int) -> None:
    st.title("Model Performance")
    st.caption(f"Saved tuned Random Forest · stratified held-out test set · {test_count:,} records")
    row = metrics.iloc[0]
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Accuracy", "Accuracy"), ("Precision", "Precision"), ("Recall", "Recall"), ("F1 score", "F1 Score"), ("ROC AUC", "ROC AUC")]):
        with col:
            metric_card(label, f"{row[key]:.3f}", "held-out test set")
    left, right = st.columns(2)
    with left:
        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        fig = px.imshow(cm, text_auto=True, x=["Predicted N", "Predicted Y"], y=["Actual N", "Actual Y"],
                        color_continuous_scale=[[0, PALETTE["ink"]], [1, PALETTE["green"]]],
                        title="Confusion matrix")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(chart_style(fig), width="stretch")
    with right:
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Tuned Random Forest (AUC {row['ROC AUC']:.3f})", line={"color": PALETTE["green"], "width": 3}))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline", line={"color": PALETTE["muted"], "dash": "dash"}))
        fig.update_xaxes(title="False positive rate", range=[0, 1]); fig.update_yaxes(title="True positive rate", range=[0, 1])
        fig.update_layout(title="ROC curve")
        st.plotly_chart(chart_style(fig), width="stretch")
    st.subheader("Classification report")
    report = classification_report(y_test, predictions, labels=[0, 1], target_names=["Not approved (N)", "Approved (Y)"], output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).T.style.format("{:.3f}"), width="stretch")
    st.caption("Precision, recall, and F1 are reported for each class. A high score summarizes performance on this split; it does not guarantee an individual outcome.")


def render_data(data: pd.DataFrame) -> None:
    st.title("Application Data")
    st.caption("Filter and inspect the cleaned loan eligibility dataset")
    c1, c2 = st.columns([1, 2])
    with c1:
        status = st.multiselect("Loan status", ["Y", "N"], default=["Y", "N"], format_func=lambda x: "Approved (Y)" if x == "Y" else "Not approved (N)")
    with c2:
        search = st.text_input("Search categorical fields", placeholder="e.g. Semiurban, Graduate")
    filtered = data[data[TARGET].isin(status)]
    if search.strip():
        mask = filtered[CATEGORICAL_FEATURES].astype("string").apply(lambda col: col.str.contains(search.strip(), case=False, na=False)).any(axis=1)
        filtered = filtered[mask]
    st.caption(f"Showing {len(filtered):,} of {len(data):,} records")
    st.dataframe(filtered, width="stretch", hide_index=True)
    st.download_button("Download filtered CSV", filtered.to_csv(index=False).encode("utf-8"), "loan_applications_filtered.csv", "text/csv")


def main() -> None:
    st.set_page_config(page_title="Loan Eligibility Dashboard", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
    st.markdown(f"""
    <style>
      .stApp {{ background: radial-gradient(ellipse at 80% 0%, #2d4139 0%, {PALETTE['ink']} 55%, #121a19 120%); color: {PALETTE['cream']}; }}
      [data-testid="stSidebar"] {{ background: #121d1b; border-right: 1px solid rgba(209,223,156,.16); }}
      h1,h2,h3 {{ color: {PALETTE['cream']} !important; letter-spacing: -.025em; }}
      [data-testid="stCaptionContainer"] {{ color: {PALETTE['muted']}; }}
      .metric-card {{ background: linear-gradient(145deg, rgba(32,45,42,.96), rgba(23,35,33,.96)); border: 1px solid rgba(167,196,160,.20); border-radius: 15px; padding: 18px 19px; min-height: 116px; box-shadow: 0 10px 25px rgba(0,0,0,.14); }}
      .metric-label {{ color: {PALETTE['green']}; font-size: .82rem; font-weight: 650; }} .metric-value {{ color: {PALETTE['cream']}; font-size: 1.55rem; font-weight: 750; margin-top: 8px; overflow-wrap: anywhere; }} .metric-note {{ color: {PALETTE['muted']}; font-size: .76rem; margin-top: 5px; }}
      .prediction-card {{ background: rgba(32,45,42,.9); border: 1px solid rgba(167,196,160,.25); border-radius: 18px; padding: 24px; margin-top: 22px; }} .prediction-label {{ color: {PALETTE['green']}; }} .prediction-value {{ font-size: clamp(2rem, 6vw, 3.4rem); font-weight: 800; margin-top: 6px; }} .prediction-note {{ color: {PALETTE['muted']}; margin-top: 8px; }}
      div[data-testid="stForm"] {{ background: rgba(32,45,42,.55); border: 1px solid rgba(167,196,160,.16); border-radius: 16px; padding: 20px; }}
      .stButton button[kind="primaryFormSubmit"] {{ background: {PALETTE['lime']}; color: {PALETTE['ink']}; border: 0; font-weight: 750; }}
    </style>
    """, unsafe_allow_html=True)
    try:
        data = load_data()
        model, preprocessor = load_artifacts()
        metrics, y_test, predictions, probabilities, test_count = evaluate(model, preprocessor, data)
    except Exception as exc:
        st.error(f"Dashboard could not load its data or saved model. Details: {exc}")
        st.stop()
    pages = ["Overview", "Exploratory analysis", "Check an application", "Model performance", "Application data", "About"]
    st.sidebar.title("Loan Eligibility")
    st.sidebar.caption("Classification dashboard")
    page = st.sidebar.radio("Dashboard pages", pages, label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.markdown(f"**Dataset**  \n{len(data):,} applications · {len(FEATURES)} features")
    if page == pages[0]:
        render_overview(data, metrics, test_count)
    elif page == pages[1]:
        render_eda(data)
    elif page == pages[2]:
        render_prediction(model, preprocessor, data)
    elif page == pages[3]:
        render_performance(metrics, y_test, predictions, probabilities, test_count)
    elif page == pages[4]:
        render_data(data)
    else:
        st.title("About this project")
        st.caption("Dataset, preprocessing, model, and metrics")
        sections = [
            ("Objective", "Explore loan application patterns and estimate the binary loan status from applicant, loan, credit history, and property area fields."),
            ("Data", f"`{DATA_PATH.name}` contains {len(data):,} valid rows. The target is `loan_status`: Y for approved and N for not approved."),
            ("Feature engineering", "The dashboard derives total income, log income, log loan amount, loan-to-income ratio, and EMI using the same formulas used in the notebook."),
            ("Preprocessing and model", "The saved preprocessor one-hot encodes categorical inputs and scales numeric inputs. The saved tuned Random Forest classifier predicts the class and approval probability."),
            ("Evaluation", "Metrics use the notebook's stratified 80/20 split with random_state=42. Accuracy, precision, recall, F1, ROC AUC, confusion matrix, and class report are shown."),
        ]
        for heading, body in sections:
            with st.container(border=True):
                st.subheader(heading)
                st.write(body)
        st.caption("Built with Streamlit, pandas, scikit-learn, joblib, and Plotly.")


if __name__ == "__main__":
    main()
