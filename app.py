from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor


DATA_PATH = "cleaned_house_prices.csv"
TARGET = "price"
NUMERIC_FEATURES = [
    "bedrooms", "bathrooms", "floors", "sqft_living", "sqft_lot",
    "waterfront", "view", "condition", "sqft_above", "sqft_basement",
    "yr_built", "yr_renovated",
]
CATEGORICAL_FEATURES = ["city", "statezip"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
PALETTE = {
    "charcoal": "#202A30", "forest": "#182522", "sage": "#9BAF9B",
    "gold": "#D6C7A2", "cream": "#E8DFC9", "muted": "#aab4af",
}
PLOT_TEMPLATE = "plotly_dark"


@st.cache_data(show_spinner=False)
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load and lightly normalize the cleaned source without changing it."""
    try:
        frame = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Could not find {path}. Place it beside app.py.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc
    missing = [col for col in [TARGET, *FEATURES] if col not in frame.columns]
    if missing:
        raise ValueError("The cleaned dataset is missing required columns: " + ", ".join(missing))
    frame = frame[[TARGET, *FEATURES]].copy()
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    for col in NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        frame[col] = frame[col].astype("string").str.strip().replace("", pd.NA)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET])
    if len(frame) < 10:
        raise ValueError("At least 10 rows with a valid price are required to train the models.")
    return frame


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


@st.cache_resource(show_spinner="Training and evaluating regression models…")
def train_models(data: pd.DataFrame) -> tuple[dict[str, Pipeline], pd.DataFrame, str, int]:
    """Fit all candidate pipelines on one split; preprocessing is fit on train only."""
    x = data[FEATURES]
    y = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    specs = {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree Regressor": (DecisionTreeRegressor(random_state=42, min_samples_leaf=2), False),
        "Random Forest Regressor": (RandomForestRegressor(n_estimators=160, min_samples_leaf=2, random_state=42, n_jobs=2), False),
        "KNN Regressor": (KNeighborsRegressor(n_neighbors=min(5, len(x_train))), True),
    }
    models: dict[str, Pipeline] = {}
    rows: list[dict[str, float | str]] = []
    for name, (estimator, scale) in specs.items():
        pipeline = Pipeline([("preprocess", make_preprocessor(scale)), ("model", estimator)])
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        mse = float(mean_squared_error(y_test, predictions))
        models[name] = pipeline
        rows.append({
            "Model": name,
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R² Score": float(r2_score(y_test, predictions)),
        })
    results = pd.DataFrame(rows).sort_values("R² Score", ascending=False).reset_index(drop=True)
    best = str(results.iloc[0]["Model"])
    return models, results, best, len(y_test)


def money(value: float) -> str:
    return f"${value:,.0f}"


def style_chart(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(
        template=PLOT_TEMPLATE, height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font={"color": PALETTE["cream"]},
        margin={"l": 24, "r": 18, "t": 48, "b": 24},
        title_font={"size": 17, "color": PALETTE["cream"]},
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="rgba(232,223,201,.10)", zerolinecolor="rgba(232,223,201,.15)")
    fig.update_yaxes(gridcolor="rgba(232,223,201,.10)", zerolinecolor="rgba(232,223,201,.15)")
    return fig


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def render_overview(data: pd.DataFrame) -> None:
    st.title("House Price Prediction")
    st.caption("Regression overview · cleaned dataset snapshot")
    avg, low, high = data[TARGET].mean(), data[TARGET].min(), data[TARGET].max()
    cols = st.columns(4)
    with cols[0]: metric_card("Total records", f"{len(data):,}", "usable price rows")
    with cols[1]: metric_card("Features", f"{len(FEATURES)}", "12 numeric · 2 categorical")
    with cols[2]: metric_card("Average house price", money(avg), "mean of observed prices")
    with cols[3]: metric_card("Target variable", "price", "regression target")
    st.subheader("Dataset overview")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("This project estimates a house’s sale price from its physical characteristics and location. A regression model learns patterns from previously observed homes, then predicts a continuous dollar value for a new set of inputs.")
        st.markdown(f"**Source:** `{DATA_PATH}`  \n**Modeling rows:** {len(data):,}  ·  **Columns used:** {len(FEATURES) + 1}")
    with right:
        a, b = st.columns(2)
        with a: metric_card("Minimum price", money(low))
        with b: metric_card("Maximum price", money(high))
    st.subheader("Important price statistics")
    stats = data[TARGET].describe().rename({"count": "Records", "mean": "Mean", "std": "Standard deviation", "min": "Minimum", "25%": "25th percentile", "50%": "Median", "75%": "75th percentile", "max": "Maximum"}).to_frame("Price (USD)")
    stats["Price (USD)"] = stats["Price (USD)"].map(lambda x: f"${x:,.2f}" if pd.notna(x) else "—")
    st.dataframe(stats, width="stretch")
    st.caption("Prices are shown as stored in the cleaned dataset. The source contains some extreme values, so the mean can be higher than the median.")


def render_eda(data: pd.DataFrame) -> None:
    st.title("House Price Exploratory Data Analysis")
    st.caption("Interactive views of price, property features, location, and correlations")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(data, x=TARGET, nbins=55, color_discrete_sequence=[PALETTE["sage"]], title="House Price Distribution")
        fig.update_xaxes(title="House price (USD)", tickformat="$,.0f"); fig.update_yaxes(title="Number of houses")
        st.plotly_chart(style_chart(fig), width="stretch")
    with c2:
        corr = data[NUMERIC_FEATURES + [TARGET]].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=[[0, PALETTE["forest"]], [.5, PALETTE["charcoal"]], [1, PALETTE["gold"]]], zmin=-1, zmax=1, title="Correlation Heatmap")
        st.plotly_chart(style_chart(fig), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(data, x="sqft_living", y=TARGET, color="bedrooms", color_continuous_scale=[PALETTE["sage"], PALETTE["gold"]], opacity=.62, title="Living Area vs House Price", hover_data=["city", "bathrooms"])
        fig.update_xaxes(title="Living area (sqft)"); fig.update_yaxes(title="House price (USD)", tickformat="$,.0f")
        st.plotly_chart(style_chart(fig), width="stretch")
    with c2:
        grouped = data.groupby("bedrooms", dropna=False).agg(median_price=(TARGET, "median"), homes=(TARGET, "size")).reset_index()
        fig = px.bar(grouped, x="bedrooms", y="median_price", color="homes", color_continuous_scale=[PALETTE["forest"], PALETTE["gold"]], title="House Prices by Bedrooms", hover_data={"homes": True, "median_price": ":$,.0f"})
        fig.update_xaxes(title="Bedrooms", dtick=1); fig.update_yaxes(title="Median house price (USD)", tickformat="$,.0f")
        st.plotly_chart(style_chart(fig), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        grouped = data.groupby("bathrooms", dropna=False).agg(median_price=(TARGET, "median"), homes=(TARGET, "size")).reset_index()
        fig = px.scatter(grouped, x="bathrooms", y="median_price", size="homes", color="homes", color_continuous_scale=[PALETTE["forest"], PALETTE["sage"]], title="House Prices by Bathrooms", hover_data={"homes": True, "median_price": ":$,.0f"})
        fig.update_xaxes(title="Bathrooms"); fig.update_yaxes(title="Median house price (USD)", tickformat="$,.0f")
        st.plotly_chart(style_chart(fig), width="stretch")
    with c2:
        city = data.groupby("city").agg(median_price=(TARGET, "median"), homes=(TARGET, "size")).nlargest(15, "homes").sort_values("median_price")
        fig = px.bar(city.reset_index(), x="median_price", y="city", orientation="h", color="homes", color_continuous_scale=[PALETTE["forest"], PALETTE["gold"]], title="House Prices by City · 15 Most Represented", hover_data={"homes": True, "median_price": ":$,.0f"})
        fig.update_xaxes(title="Median house price (USD)", tickformat="$,.0f"); fig.update_yaxes(title="City")
        st.plotly_chart(style_chart(fig, max(390, 26 * len(city) + 105)), width="stretch")
    st.subheader("Numerical summaries")
    summary = data[NUMERIC_FEATURES + [TARGET]].describe().T
    st.dataframe(summary.style.format("{:.2f}"), width="stretch")


def numeric_control(label: str, data: pd.DataFrame, col: str, step: float = 1.0, integer: bool = False) -> float | int:
    series = data[col].dropna()
    default = float(series.median()) if len(series) else 0.0
    min_val = float(series.min()) if len(series) else 0.0
    max_val = float(series.max()) if len(series) else max(default * 2, 1.0)
    if col in ("sqft_living", "sqft_lot", "sqft_above", "sqft_basement"):
        min_val = 0.0
        max_val = max(max_val, default * 2, 1000.0)
    elif col in ("bedrooms", "bathrooms", "floors", "waterfront", "view", "condition"):
        min_val = 0.0
        max_val = max(max_val, default * 2, min_val + 1.0)
    elif col in ("yr_built", "yr_renovated"):
        min_val = max(0.0, min_val)
        max_val = max(max_val, float(pd.Timestamp.now().year))
    kwargs: dict[str, Any] = {"label": label, "min_value": min_val, "max_value": max_val, "value": min(max(default, min_val), max_val), "step": step}
    return st.number_input(**kwargs)


def render_prediction(data: pd.DataFrame, models: dict[str, Pipeline], best: str) -> None:
    st.title("House Price Prediction")
    st.caption(f"Enter property details to estimate a price with the selected model: {best}.")
    st.info("The form starts with typical values from the cleaned dataset. Category values unseen during training are safely ignored by the trained encoder.")
    with st.form("prediction_form"):
        st.subheader("Property details")
        numeric_labels = {
            "bedrooms": "Bedrooms", "bathrooms": "Bathrooms", "floors": "Floors",
            "sqft_living": "Sqft Living", "sqft_lot": "Sqft Lot", "waterfront": "Waterfront (0 or 1)",
            "view": "View", "condition": "Condition", "sqft_above": "Sqft Above",
            "sqft_basement": "Sqft Basement", "yr_built": "Year Built", "yr_renovated": "Year Renovated (0 if never)",
        }
        values: dict[str, Any] = {}
        for start in range(0, len(NUMERIC_FEATURES), 3):
            cols = st.columns(3)
            for container, feature in zip(cols, NUMERIC_FEATURES[start:start + 3]):
                with container:
                    step = .25 if feature in ("bathrooms", "floors") else 1.0
                    values[feature] = numeric_control(numeric_labels[feature], data, feature, step, feature in ("bedrooms", "sqft_living", "sqft_lot", "waterfront", "view", "condition", "sqft_above", "sqft_basement", "yr_built", "yr_renovated"))
        cats = st.columns(2)
        for container, feature in zip(cats, CATEGORICAL_FEATURES):
            opts = sorted(data[feature].dropna().astype(str).unique().tolist())
            if not opts:
                opts = ["Unknown"]
            with container:
                values[feature] = st.selectbox("City" if feature == "city" else "Statezip", opts)
        submitted = st.form_submit_button("Predict House Price", type="primary", width="stretch")
    if submitted:
        try:
            if any(pd.isna(v) for v in values.values()):
                st.error("Every property field needs a valid value.")
                return
            if values["waterfront"] not in (0, 1):
                st.error("Waterfront must be 0 or 1.")
                return
            input_frame = pd.DataFrame([{col: values[col] for col in FEATURES}], columns=FEATURES)
            prediction = float(models[best].predict(input_frame)[0])
            st.markdown("### Estimated house price")
            st.markdown(f'<div class="prediction-value">{money(prediction)}</div>', unsafe_allow_html=True)
            st.caption("Estimate generated by the best-performing model trained on the 80% training split.")
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Prediction could not be generated. Check the entered values. Details: {exc}")


def render_performance(results: pd.DataFrame, best: str, test_count: int) -> None:
    st.title("Regression Model Performance")
    st.caption(f"Four models evaluated on the same held-out test set ({test_count:,} records). Lower MAE, MSE, and RMSE are better; higher R² is better.")
    best_row = results.loc[results["Model"] == best].iloc[0]
    st.markdown(f"### Best-performing model: {best}")
    cols = st.columns(4)
    for container, (label, key, fmt) in zip(cols, [("MAE", "MAE", money), ("MSE", "MSE", lambda x: f"{x:,.0f}"), ("RMSE", "RMSE", money), ("R² Score", "R² Score", lambda x: f"{x:.4f}")]):
        with container: metric_card(label, fmt(float(best_row[key])), "held-out test set")
    st.subheader("Model comparison")
    st.dataframe(results.style.format({"MAE": "${:,.2f}", "MSE": "{:,.2f}", "RMSE": "${:,.2f}", "R² Score": "{:.4f}"}).highlight_max(subset=["R² Score"], color="#345044").highlight_min(subset=["MAE", "MSE", "RMSE"], color="#345044"), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    for container, metric, title in [(c1, "RMSE", "Test RMSE by Model"), (c2, "R² Score", "Test R² Score by Model")]:
        with container:
            fig = px.bar(results.sort_values(metric, ascending=(metric != "R² Score")), x=metric, y="Model", orientation="h", color=metric, color_continuous_scale=[PALETTE["forest"], PALETTE["gold"]], title=title, text_auto=".3s")
            st.plotly_chart(style_chart(fig, 350), width="stretch")
    st.subheader("What the results mean")
    st.markdown(f"**{best}** ranked highest by test-set R² among the four candidates. It had the strongest fit on held-out examples under this split. R² compares the model with predicting the test-set mean: 1 is a perfect fit, 0 is equivalent to that mean baseline, and a negative value is worse than the baseline. R² is not accuracy. MAE and RMSE are in dollars; MSE is in squared dollars and penalizes large errors more strongly.")
    st.caption("All preprocessors are fit only on training rows. The same 80/20 split (random_state=42) is used for every model.")


def render_about(data: pd.DataFrame) -> None:
    st.title("About House Price Prediction")
    st.caption("Project scope, data, methods, and conclusion")
    sections = [
        ("Project objective", "Build an interactive regression dashboard that explores house sale data and estimates a continuous house price from property and location characteristics."),
        ("Dataset description", f"The dashboard uses `{DATA_PATH}` with {len(data):,} rows and {len(data.columns)} required columns. It contains numeric property measurements and the categorical location fields city and statezip."),
        ("Target variable", "`price` is the sale price in dollars. The model predicts a numeric value rather than a class label."),
        ("Preprocessing", "Missing numeric values are replaced with training-set medians. Missing categorical values use the most frequent training value. City and statezip are one-hot encoded with unknown categories ignored. Linear Regression and KNN also scale numeric features. All transformations are inside each model pipeline and are fit using training data only."),
        ("Models used", "Linear Regression, Decision Tree Regressor, Random Forest Regressor, and KNN Regressor. Each uses the same train/test split."),
        ("Evaluation methods", "MAE measures average absolute dollar error; MSE averages squared errors; RMSE is the square root of MSE and is in dollars. R² measures improvement over predicting the test-set mean and is not an accuracy percentage."),
        ("Project conclusion", "The highest test-set R² determines the selected model for the prediction form. The model comparison page reports the measured results so model selection is grounded in this dataset and split."),
    ]
    for heading, body in sections:
        with st.container(border=True):
            st.subheader(heading)
            st.write(body)
    st.markdown("**Libraries and technologies:** Python, Streamlit, pandas, NumPy, scikit-learn, and Plotly.")


def main() -> None:
    st.set_page_config(page_title="House Price Prediction Dashboard", page_icon="⌂", layout="wide", initial_sidebar_state="expanded")
    st.markdown(f"""
    <style>
    .stApp {{ background: radial-gradient(ellipse at 82% 0%, #293932 0%, {PALETTE['charcoal']} 48%, {PALETTE['forest']} 120%); color: {PALETTE['cream']}; }}
    [data-testid="stSidebar"] {{ background: {PALETTE['forest']}; border-right: 1px solid rgba(214,199,162,.15); }}
    h1,h2,h3 {{ color: {PALETTE['cream']} !important; letter-spacing: -.02em; }}
    .stCaption, [data-testid="stCaptionContainer"] {{ color: {PALETTE['muted']}; }}
    .metric-card {{ background: linear-gradient(145deg, rgba(32,42,48,.95), rgba(24,37,34,.95)); border: 1px solid rgba(214,199,162,.22); border-radius: 15px; padding: 19px 20px; min-height: 120px; box-shadow: 0 10px 25px rgba(0,0,0,.14); }}
    .metric-label {{ color: {PALETTE['sage']}; font-size: .84rem; font-weight: 600; }} .metric-value {{ color: {PALETTE['cream']}; font-size: 1.55rem; font-weight: 720; margin-top: 8px; overflow-wrap:anywhere; }} .metric-note {{ color: {PALETTE['muted']}; font-size: .76rem; margin-top: 5px; }}
    .prediction-value {{ color: {PALETTE['gold']}; font-size: clamp(2.5rem, 7vw, 4.3rem); font-weight: 800; padding: 12px 0 6px; }}
    div[data-testid="stForm"] {{ background: rgba(24,37,34,.55); border: 1px solid rgba(214,199,162,.16); border-radius: 16px; padding: 20px; }}
    .stButton button[kind="primaryFormSubmit"] {{ background: {PALETTE['gold']}; color: {PALETTE['charcoal']}; border: 0; font-weight: 700; }}
    </style>
    """, unsafe_allow_html=True)
    try:
        data = load_data()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    pages = ["Regression Overview", "Exploratory Data Analysis", "House Price Prediction", "Regression Model Performance", "About Project"]
    st.sidebar.title("House Price Prediction")
    st.sidebar.caption("Regression dashboard")
    page = st.sidebar.radio("Dashboard pages", pages, label_visibility="collapsed")
    try:
        models, results, best, test_count = train_models(data)
    except Exception as exc:
        st.error(f"Model training failed. Check the dataset values and required dependencies. Details: {exc}")
        st.stop()
    st.sidebar.divider()
    st.sidebar.markdown(f"**Dataset**  \n{len(data):,} records · {len(FEATURES)} features")
    if page == pages[0]: render_overview(data)
    elif page == pages[1]: render_eda(data)
    elif page == pages[2]: render_prediction(data, models, best)
    elif page == pages[3]: render_performance(results, best, test_count)
    else: render_about(data)


if __name__ == "__main__":
    main()
