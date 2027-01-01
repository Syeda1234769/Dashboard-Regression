"""Luxury themed Streamlit dashboard for loan eligibility classification."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "cleaned_loan_data.csv"
MODEL_FILE = ROOT / "random_forest_model.pkl"
PREPROCESSOR_FILE = ROOT / "preprocessor.pkl"

CATEGORICAL = [
    "gender", "married", "dependents", "education", "self_employed",
    "credit_history", "property_area",
]
NUMERIC = [
    "applicant_income", "coapplicant_income", "loan_amount", "loan_amount_term",
    "total_income", "income_log", "loan_amount_log", "loan_to_income_ratio", "emi",
]
FEATURES = CATEGORICAL + NUMERIC
GOLD = "#c9a86a"
PALETTE = {"Y": "#c9a86a", "N": "#8792a8", "Approved": "#c9a86a", "Declined": "#8792a8"}

st.set_page_config(page_title="Loan Eligibility Prediction", page_icon="◈", layout="wide")
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
      :root { --ink:#f3f0e9; --muted:#a9adba; --gold:#c9a86a; --panel:#171d29; }
      .stApp { background: radial-gradient(ellipse at 80% 0%, #252b38 0%, #111722 48%, #0d121b 100%); color:var(--ink); }
      h1,h2,h3 { font-family:'Playfair Display', Georgia, serif !important; color:var(--ink) !important; }
      p, label, span, div { font-family:'DM Sans', Arial, sans-serif; }
      [data-testid="stSidebar"] { background:linear-gradient(180deg,#151b27,#10151e); border-right:1px solid #333744; }
      [data-testid="stMetric"] { background:linear-gradient(145deg,#1b2330,#151b25); border:1px solid #343744; padding:1rem 1.1rem; border-radius:12px; }
      [data-testid="stMetricLabel"] { color:#a9adba !important; }
      [data-testid="stMetricValue"] { color:#f3f0e9 !important; }
      [data-testid="stForm"] { border:1px solid #3a3a3b; background:#151b25; border-radius:14px; padding:1.15rem; }
      .eyebrow { color:#c9a86a; letter-spacing:.19em; font-size:.74rem; text-transform:uppercase; font-weight:700; }
      .brand { font-family:'Playfair Display',Georgia,serif; font-size:1.7rem; color:#f3f0e9; margin:.2rem 0 0; }
      .subtle { color:#a9adba; }
      div.stButton > button[kind="primary"], div.stFormSubmitButton > button { background:#c9a86a; color:#111722; border:0; font-weight:700; }
      div.stButton > button:hover, div.stFormSubmitButton > button:hover { background:#dfc58f; color:#111722; }
      hr { border-color:#343744 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_FILE)
    data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    if "customer_id" in data.columns:
        data = data.drop(columns="customer_id")
    return data


@st.cache_resource(show_spinner="Loading the trained model…")
def load_saved_artifacts():
    return joblib.load(MODEL_FILE), joblib.load(PREPROCESSOR_FILE)


@st.cache_data(show_spinner="Training comparison models on the project dataset…")
def evaluate_models(data: pd.DataFrame):
    x = data[FEATURES].copy()
    y = data["loan_status"].map({"N": 0, "Y": 1})
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    transformer = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    x_train = transformer.fit_transform(x_train)
    x_test = transformer.transform(x_test)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Tuned Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=5, min_samples_split=10, random_state=42
        ),
    }
    rows, details = [], {}
    for name, estimator in candidates.items():
        estimator.fit(x_train, y_train)
        predicted = estimator.predict(x_test)
        probabilities = estimator.predict_proba(x_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predicted),
            "Precision": precision_score(y_test, predicted, zero_division=0),
            "Recall": recall_score(y_test, predicted, zero_division=0),
            "F1 score": f1_score(y_test, predicted, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probabilities),
        })
        details[name] = {
            "predicted": predicted,
            "probabilities": probabilities,
            "confusion": confusion_matrix(y_test, predicted, labels=[0, 1]),
            "report": classification_report(y_test, predicted, labels=[0, 1],
                                            target_names=["Declined", "Approved"],
                                            output_dict=True, zero_division=0),
        }
    return pd.DataFrame(rows), details, y_test.to_numpy()


def section_heading(kicker: str, title: str, description: str):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.subheader(title)
    st.markdown(f'<div class="subtle">{description}</div>', unsafe_allow_html=True)
    st.write("")


def style_plot(fig, height=390):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e5df", family="DM Sans, Arial"),
        title_font=dict(color="#f3f0e9", family="Playfair Display, Georgia"),
        margin=dict(t=45, b=35, l=35, r=20),
        legend_title_text="",
        xaxis=dict(gridcolor="#343a46", zerolinecolor="#343a46"),
        yaxis=dict(gridcolor="#343a46", zerolinecolor="#343a46"),
    )
    return fig


def page_overview(data):
    section_heading("Loan classification · dashboard", "A considered view of lending", "A clear snapshot of the applications in the project dataset.")
    total = len(data)
    approved = int((data.loan_status == "Y").sum())
    declined = int((data.loan_status == "N").sum())
    approval_rate = approved / total if total else 0
    cards = st.columns(4)
    cards[0].metric("Applications", f"{total:,}")
    cards[1].metric("Approved", f"{approved:,}")
    cards[2].metric("Declined", f"{declined:,}")
    cards[3].metric("Approval rate", f"{approval_rate:.1%}")

    left, right = st.columns([1, 1.35])
    with left:
        st.subheader("Portfolio outcome")
        counts = data.loan_status.map({"Y": "Approved", "N": "Declined"}).value_counts().rename_axis("Outcome").reset_index(name="Applications")
        fig = px.pie(counts, names="Outcome", values="Applications", hole=.65,
                     color="Outcome", color_discrete_map=PALETTE)
        fig.update_traces(textposition="outside", textinfo="label+percent")
        st.plotly_chart(style_plot(fig, 340), use_container_width=True)
    with right:
        st.subheader("Applications by property area")
        grouped = data.groupby(["property_area", "loan_status"]).size().reset_index(name="Applications")
        fig = px.bar(grouped, x="property_area", y="Applications", color="loan_status", barmode="group",
                     color_discrete_map=PALETTE, labels={"property_area": "Property area", "loan_status": "Outcome"})
        st.plotly_chart(style_plot(fig, 340), use_container_width=True)
    st.markdown("#### Dataset at a glance")
    st.dataframe(data.head(8), use_container_width=True, hide_index=True)


def page_eda(data):
    section_heading("Explore · explain · understand", "Exploratory data analysis", "Univariate and bivariate views, numeric summaries, and feature correlations.")
    tab_uni, tab_bi, tab_corr, tab_summary = st.tabs(["Univariate", "Bivariate", "Correlation", "Numerical summaries"])

    with tab_uni:
        kind = st.radio("Feature type", ["Numerical", "Categorical"], horizontal=True, key="uni_type")
        if kind == "Numerical":
            columns = [c for c in NUMERIC if c in data]
            feature = st.selectbox("Choose a numerical feature", columns)
            fig = px.histogram(data, x=feature, nbins=32, marginal="box", color_discrete_sequence=[GOLD])
            st.plotly_chart(style_plot(fig, 430), use_container_width=True)
            st.dataframe(data[feature].describe().to_frame("Summary").round(3), use_container_width=True)
        else:
            columns = [c for c in CATEGORICAL if c in data]
            feature = st.selectbox("Choose a categorical feature", columns)
            counts = data[feature].astype(str).value_counts().rename_axis(feature).reset_index(name="Applications")
            fig = px.bar(
                counts,
                x=feature,
                y="Applications",
                color="Applications",
                color_continuous_scale=[[0, "#4c566b"], [1, GOLD]],
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_plot(fig, 430), use_container_width=True)
            st.dataframe(counts, use_container_width=True, hide_index=True)

    with tab_bi:
        left, right = st.columns(2)
        feature = left.selectbox("Compare outcome with", [c for c in CATEGORICAL if c in data], key="bi_cat")
        numeric = right.selectbox("Numeric measure", ["total_income", "loan_amount", "applicant_income", "coapplicant_income", "emi"], key="bi_num")
        first, second = st.columns(2)
        grouped = data.groupby([feature, "loan_status"]).size().reset_index(name="Applications")
        fig = px.bar(grouped, x=feature, y="Applications", color="loan_status", barmode="group", color_discrete_map=PALETTE)
        first.markdown("**Category vs. loan outcome**")
        first.plotly_chart(style_plot(fig, 390), use_container_width=True)
        fig = px.box(data, x="loan_status", y=numeric, color="loan_status", color_discrete_map=PALETTE,
                     labels={"loan_status": "Outcome", numeric: numeric.replace("_", " ").title()})
        second.markdown("**Numeric distribution by outcome**")
        second.plotly_chart(style_plot(fig, 390), use_container_width=True)
        fig = px.scatter(data, x="total_income", y="loan_amount", color="loan_status", opacity=.65,
                         color_discrete_map=PALETTE, hover_data=["property_area", "credit_history"])
        st.markdown("**Combined income vs. loan amount**")
        st.plotly_chart(style_plot(fig, 410), use_container_width=True)

    with tab_corr:
        numeric_data = data.select_dtypes(include="number")
        corr = numeric_data.corr(numeric_only=True)
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                                   colorscale=[[0, "#58647c"], [.5, "#171d29"], [1, GOLD]],
                                   zmin=-1, zmax=1, text=np.round(corr.values, 2), texttemplate="%{text}",
                                   colorbar=dict(title="Correlation")))
        st.plotly_chart(style_plot(fig, max(460, 38 * len(corr))), use_container_width=True)
        st.caption("Correlation ranges from −1 to +1. A strong association does not by itself show that one feature causes another.")

    with tab_summary:
        st.markdown("**Numerical descriptive statistics**")
        st.dataframe(data.select_dtypes(include="number").describe().T.round(3), use_container_width=True)
        st.markdown("**Missing values by field**")
        missing = data.isna().sum().rename("Missing values").to_frame()
        missing["Missing rate"] = (missing["Missing values"] / len(data)).map(lambda value: f"{value:.1%}")
        st.dataframe(missing, use_container_width=True)


def page_prediction():
    section_heading("Decision support", "Loan eligibility prediction", "Enter an application profile to see the saved Random Forest model estimate.")
    try:
        model, preprocessor = load_saved_artifacts()
    except Exception as exc:
        st.error(f"Could not load model files: {exc}")
        st.info(
            "Keep random_forest_model.pkl and preprocessor.pkl beside app.py. "
            "The saved model needs scikit-learn 1.6.1; install requirements.txt and restart Streamlit."
        )
        return
    with st.form("loan_form"):
        st.markdown("#### Applicant profile")
        a, b, c = st.columns(3)
        gender = a.selectbox("Gender", ["Male", "Female"])
        married = b.selectbox("Married", ["Yes", "No"])
        dependents_label = c.selectbox("Dependents", ["0", "1", "2", "3+"])
        d, e, f = st.columns(3)
        education = d.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = e.selectbox("Self-employed", ["No", "Yes"])
        credit_history = f.selectbox("Credit history", [1, 0], format_func=lambda value: "Meets requirements" if value else "Does not meet requirements")
        g, h, i = st.columns(3)
        property_area = g.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
        applicant_income = h.number_input("Applicant income / month", min_value=0.0, value=5000.0, step=250.0)
        coapplicant_income = i.number_input("Co-applicant income / month", min_value=0.0, value=0.0, step=250.0)
        j, k = st.columns(2)
        loan_amount = j.number_input("Loan amount (dataset units)", min_value=0.1, value=150.0, step=10.0)
        loan_term = k.number_input("Loan term (months)", min_value=1.0, value=360.0, step=12.0)
        submit = st.form_submit_button("Estimate eligibility", type="primary", use_container_width=True)
    if submit:
        dep = 4 if dependents_label == "3+" else int(dependents_label)
        total_income = applicant_income + coapplicant_income
        row = pd.DataFrame([{
            "gender": gender, "married": married, "dependents": dep, "education": education,
            "self_employed": self_employed, "credit_history": credit_history, "property_area": property_area,
            "applicant_income": applicant_income, "coapplicant_income": coapplicant_income,
            "loan_amount": loan_amount, "loan_amount_term": loan_term,
            "total_income": total_income, "income_log": np.log1p(total_income),
            "loan_amount_log": np.log1p(loan_amount),
            "loan_to_income_ratio": loan_amount / (total_income + 1), "emi": loan_amount / loan_term,
        }])[FEATURES]
        try:
            transformed = preprocessor.transform(row)
            prediction = int(model.predict(transformed)[0])
            classes = list(model.classes_)
            probability = float(model.predict_proba(transformed)[0][classes.index(1)])
            st.divider()
            left, right = st.columns([1, 2])
            if prediction == 1:
                left.success("Model estimate: likely eligible")
            else:
                left.warning("Model estimate: likely not eligible")
            right.metric("Estimated approval probability", f"{probability:.1%}")
            right.progress(float(np.clip(probability, 0, 1)))
            st.caption("This is a model estimate based on historical data, not a financial decision or guarantee.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")


def page_performance(data):
    section_heading(
        "Evaluation / comparison / interpretation",
        "Classification model performance",
        "All models use the same stratified 20% test split (random state 42), so their scores can be compared fairly.",
    )
    try:
        metrics, details, y_test = evaluate_models(data)
    except Exception as exc:
        st.error(f"Could not calculate model performance: {exc}")
        return

    best = metrics.sort_values("F1 score", ascending=False).iloc[0]
    best_name = best["Model"]
    st.success(f"Best model by F1 score: **{best_name}**")
    st.markdown(
        f"**Why this model?** {best_name} has the highest F1 score (**{best['F1 score']:.3f}**) "
        f"on the held-out test rows. Its precision is **{best['Precision']:.3f}**, "
        f"recall is **{best['Recall']:.3f}**, and ROC AUC is **{best['ROC AUC']:.3f}**. "
        "F1 balances precision and recall. This dashboard selects the best model by F1; "
        "different costs for false approvals and missed approvals can lead to a different choice."
    )

    st.subheader("Model comparison")
    st.markdown(
        "Every model is scored on the same test applications. Larger values are generally better; "
        "precision and recall measure different kinds of correct predictions."
    )
    st.dataframe(
        metrics.style.format({column: "{:.3f}" for column in metrics.columns if column != "Model"}),
        use_container_width=True,
        hide_index=True,
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Metric comparison")
        long_metrics = metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig = px.bar(
            long_metrics,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_sequence=[GOLD, "#8c9bb5", "#b27e63", "#d7c9aa", "#64738c"],
        )
        fig.update_yaxes(range=[0, 1.05], title="Score (higher is better)")
        fig.update_xaxes(tickangle=-20)
        st.plotly_chart(style_plot(fig, 430), use_container_width=True)
        st.caption(
            "Accuracy: share of all predictions that are correct. Precision: share of predicted approvals that truly were approved. "
            "Recall: share of actual approvals the model found. F1: balance of precision and recall. ROC AUC: ranking quality across thresholds."
        )

    with right:
        st.subheader("ROC curve comparison")
        fig = go.Figure()
        for name, item in details.items():
            false_positive_rate, true_positive_rate, _ = roc_curve(y_test, item["probabilities"])
            auc = metrics.loc[metrics["Model"] == name, "ROC AUC"].iloc[0]
            fig.add_trace(go.Scatter(
                x=false_positive_rate,
                y=true_positive_rate,
                mode="lines",
                name=f"{name} (AUC {auc:.3f})",
            ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
            line=dict(dash="dash", color="#778096"),
        ))
        fig.update_layout(
            xaxis_title="False positive rate (declined applications incorrectly approved)",
            yaxis_title="True positive rate (actual approvals correctly found)",
        )
        st.plotly_chart(style_plot(fig, 430), use_container_width=True)
        st.caption(
            "Curves closer to the upper-left corner are better. AUC summarizes the curve: 1.0 means perfect ranking; "
            "0.5 is approximately random ranking."
        )

    st.subheader("Classification report and confusion matrix")
    selected = st.selectbox(
        "Choose a model to inspect",
        metrics["Model"].tolist(),
        index=metrics["Model"].tolist().index(best_name),
    )
    detail = details[selected]
    cm_col, report_col = st.columns([1, 1.4])

    with cm_col:
        st.markdown("#### Confusion matrix")
        st.caption("Rows show the actual outcome; columns show the model prediction.")
        matrix = detail["confusion"]
        fig = px.imshow(
            matrix,
            text_auto=True,
            x=["Predicted declined", "Predicted approved"],
            y=["Actual declined", "Actual approved"],
            color_continuous_scale=[[0, "#171d29"], [1, GOLD]],
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plot(fig, 350), use_container_width=True)
        true_declined, false_approval = int(matrix[0, 0]), int(matrix[0, 1])
        missed_approval, true_approval = int(matrix[1, 0]), int(matrix[1, 1])
        st.markdown(
            f"- **True negative ({true_declined}):** correctly predicted declined.\n"
            f"- **False positive ({false_approval}):** predicted approved, actually declined.\n"
            f"- **False negative ({missed_approval}):** predicted declined, actually approved.\n"
            f"- **True positive ({true_approval}):** correctly predicted approved."
        )

    with report_col:
        st.markdown("#### Classification report")
        st.caption("Metrics are shown per outcome. Support is the number of test examples in that class.")
        report_rows = {
            class_name: values
            for class_name, values in detail["report"].items()
            if isinstance(values, dict)
        }
        report = pd.DataFrame(report_rows).T.rename(columns={
            "precision": "Precision",
            "recall": "Recall",
            "f1-score": "F1 score",
            "support": "Support",
        })
        st.dataframe(report.round(3), use_container_width=True)
        st.markdown(
            "- **Precision:** among predictions of a class, the share that was correct.\n"
            "- **Recall:** among actual examples of a class, the share the model identified.\n"
            "- **F1 score:** a combined balance of precision and recall.\n"
            "- **Support:** the number of test examples in that class."
        )

    with st.expander("How to interpret these results"):
        st.markdown(
            "The positive class is **approved**. A false positive is a declined application predicted as approved; "
            "a false negative is an actual approval the model missed. Read the confusion matrix and per-class report "
            "alongside overall scores. These are results on this dataset's held-out test split, not a guarantee of future performance."
        )


def page_about():
    section_heading("Project notes", "About this project", "A compact classification project for exploring loan application eligibility patterns.")
    st.markdown(
        """
        ### Purpose
        This project uses applicant, household, income, credit history, and property area fields to estimate the loan status recorded in the historical dataset.

        ### Data and preparation
        The dashboard uses `cleaned_loan_data.csv` (614 application records). The classification notebook derives combined income, log income, log loan amount, loan-to-income ratio, and a simple EMI feature. Categorical fields are one-hot encoded; numeric fields are standardized.

        ### Model
        The saved prediction artifacts are a tuned Random Forest classifier and its fitted preprocessor. The performance page separately compares common classifiers on a reproducible stratified train/test split.

        ### Reading the estimate
        Results describe patterns in this dataset only. Historical correlations can reflect sampling and other limitations; a model score does not establish fairness, causality, or a person's actual ability to repay. Do not use this dashboard as a sole basis for a real lending decision.
        """
    )
    st.markdown("#### Input features")
    st.write(", ".join(FEATURES))


st.sidebar.markdown('<div class="brand">Loan Eligibility Prediction</div>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "Navigation",
    [
        "Classification Review",
        "EDA",
        "Loan Eligibility Prediction",
        "Classification Model Performance",
        "About Project",
    ],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")

try:
    dataset = load_data()
except Exception as exc:
    st.error(f"Could not load cleaned_loan_data.csv: {exc}")
    st.stop()

st.title("Loan Eligibility Prediction")

if page == "Classification Review":
    page_overview(dataset)
elif page == "EDA":
    page_eda(dataset)
elif page == "Loan Eligibility Prediction":
    page_prediction()
elif page == "Classification Model Performance":
    page_performance(dataset)
else:
    page_about()
