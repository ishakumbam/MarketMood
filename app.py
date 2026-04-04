import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="FinHack P4 Dashboard", layout="wide")

REPO_ROOT = Path(__file__).resolve().parent
FINAL_DATA_PATH = REPO_ROOT / "data" / "final" / "master_features.csv"
MOCK_DATA_PATH = REPO_ROOT / "data" / "mock" / "mock_master_features.csv"
RESULTS_PATH = REPO_ROOT / "outputs" / "results_table.csv"
BASELINE_IMPORTANCE_PATH = REPO_ROOT / "outputs" / "baseline_feature_importance.csv"
SHAP_VALUES_PATH = REPO_ROOT / "outputs" / "shap_values.csv"
BASELINE_MODEL_PATH = REPO_ROOT / "models" / "model_baseline.pkl"
XGB_MODEL_PATH = REPO_ROOT / "models" / "model_xgb.pkl"
MODEL_FEATURE_COLUMNS = [
    "ai_hype_index",
    "sentiment_avg",
    "sentiment_momentum",
    "mention_volume",
    "peer_sentiment_avg",
    "prior_5d_return",
    "implied_vol_proxy",
    "sector_momentum",
]


@st.cache_data
def load_data():
    data_path = FINAL_DATA_PATH if FINAL_DATA_PATH.exists() else MOCK_DATA_PATH
    df = pd.read_csv(data_path)
    df["event_date"] = pd.to_datetime(df["event_date"])
    if "ai_hype_index" not in df.columns and "ai_hype" in df.columns:
        df["ai_hype_index"] = df["ai_hype"]
    if "ai_hype_index" not in df.columns:
        df["ai_hype_index"] = np.nan
    if "peer_sentiment_avg" not in df.columns and "peer_sentiment" in df.columns:
        df["peer_sentiment_avg"] = df["peer_sentiment"]
    if "peer_sentiment_avg" not in df.columns:
        df["peer_sentiment_avg"] = np.nan
    if "company_sentiment" not in df.columns and "transcript_sentiment" in df.columns:
        df["company_sentiment"] = df["transcript_sentiment"].fillna(df.get("sentiment_avg"))
    if "company_sentiment" not in df.columns and "sentiment_avg" in df.columns:
        df["company_sentiment"] = df["sentiment_avg"]
    if "implied_vol_proxy" not in df.columns and "volatility_proxy" in df.columns:
        df["implied_vol_proxy"] = df["volatility_proxy"]
    return df


@st.cache_data
def load_results():
    if RESULTS_PATH.exists():
        return pd.read_csv(RESULTS_PATH)

    return pd.DataFrame(columns=["Model", "Accuracy", "AUC", "F1"])


@st.cache_data
def load_baseline_importance():
    if BASELINE_IMPORTANCE_PATH.exists():
        return pd.read_csv(BASELINE_IMPORTANCE_PATH)
    return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient"])


@st.cache_data
def load_shap_values():
    if SHAP_VALUES_PATH.exists():
        return pd.read_csv(SHAP_VALUES_PATH)
    return pd.DataFrame(columns=["feature", "mean_abs_shap"])


@st.cache_resource
def load_model(path):
    if path.exists():
        with path.open("rb") as file:
            return pickle.load(file)
    return None


def get_feature_columns(df):
    excluded_columns = {"ticker", "event_date", "target"}
    return [column for column in df.columns if column not in excluded_columns]


def build_confusion_table(model, df):
    if model is None or "target" not in df.columns:
        return None

    predictions = model.predict(df[MODEL_FEATURE_COLUMNS])
    matrix = confusion_matrix(df["target"], predictions, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )


def has_non_null_values(df, columns):
    available_columns = [column for column in columns if column in df.columns]
    if not available_columns:
        return False
    return not df[available_columns].dropna(how="all").empty


def format_event_dates(df, column_name="event_date"):
    formatted = df.copy()
    if column_name in formatted.columns:
        formatted[column_name] = pd.to_datetime(formatted[column_name]).dt.strftime("%Y-%m-%d")
    return formatted


def add_row_validation(label, full_df, subset_df):
    full_row_count = len(full_df)
    subset_row_count = len(subset_df)
    unique_event_count = subset_df["event_date"].nunique() if "event_date" in subset_df.columns else subset_row_count
    st.caption(
        f"{label}: showing {subset_row_count} of {full_row_count} loaded rows "
        f"for ticker view, across {unique_event_count} event dates."
    )
    print(
        f"{label} | loaded_rows={full_row_count} | subset_rows={subset_row_count} | "
        f"unique_events={unique_event_count}"
    )


df = load_data()

if FINAL_DATA_PATH.exists():
    st.caption("Dataset source: data/final/master_features.csv")
else:
    st.warning("data/final/master_features.csv not found. Falling back to data/mock/mock_master_features.csv.")
    st.caption("Dataset source: data/mock/mock_master_features.csv")

st.title("2026 FinHack — P4 Dashboard")
st.subheader("ML + Visualization + Deck Lead")

st.sidebar.header("Controls")
ticker = st.sidebar.selectbox(
    "Choose a ticker",
    sorted(df["ticker"].unique())
)

ticker_df = df[df["ticker"] == ticker].copy().sort_values("event_date").reset_index(drop=True)

st.sidebar.caption(f"Loaded dataset rows: {len(df)}")
st.sidebar.caption(f"Selected ticker rows: {len(ticker_df)}")
st.sidebar.caption(f"Selected ticker event dates: {ticker_df['event_date'].nunique()}")

with st.sidebar.expander("Validation"):
    st.write(f"Loaded dataset rows: {len(df)}")
    st.write(f"Selected ticker rows: {len(ticker_df)}")
    st.write(f"Selected ticker event dates: {ticker_df['event_date'].nunique()}")

tab1, tab2, tab3, tab4 = st.tabs([
    "Sentiment Trends",
    "Sentiment vs Returns",
    "Spillover",
    "Model Comparison"
])

with tab1:
    st.header("Sentiment Trends")

    trend_df = ticker_df[["event_date", "ai_hype_index", "company_sentiment"]].copy()
    trend_display_df = format_event_dates(trend_df)
    add_row_validation("Sentiment Trends", df, trend_df)

    if has_non_null_values(trend_df, ["ai_hype_index", "company_sentiment"]):
        st.write("AI Hype Index and Company Sentiment over earnings events")
        trend_fig = go.Figure()
        trend_fig.add_trace(
            go.Scatter(
                x=trend_df["event_date"],
                y=trend_df["ai_hype_index"],
                mode="lines+markers",
                name="AI Hype Index",
            )
        )
        trend_fig.add_trace(
            go.Scatter(
                x=trend_df["event_date"],
                y=trend_df["company_sentiment"],
                mode="lines+markers",
                name="Company Sentiment",
            )
        )
        trend_fig.update_layout(xaxis_title="Event Date", yaxis_title="Value")
        st.plotly_chart(trend_fig, use_container_width=True)
    else:
        st.info("Trend chart is limited because the current dataset does not have usable sentiment trend values for this ticker yet.")

    st.dataframe(trend_display_df, use_container_width=True)

with tab2:
    st.header("Sentiment vs Returns")

    scatter_df = ticker_df[["event_date", "sentiment_avg", "prior_5d_return", "target"]].copy()
    scatter_plot_df = scatter_df.dropna(subset=["sentiment_avg", "prior_5d_return"]).copy()
    scatter_plot_df["target"] = scatter_plot_df["target"].astype(str)
    scatter_display_df = format_event_dates(scatter_df)
    add_row_validation("Sentiment vs Returns", df, scatter_df)

    st.write("Sentiment average vs prior 5-day return")
    if scatter_plot_df.empty:
        st.info("No usable sentiment/return points are available for this ticker.")
    else:
        scatter_fig = px.scatter(
            scatter_plot_df,
            x="sentiment_avg",
            y="prior_5d_return",
            color="target",
            hover_data=["event_date"],
            labels={
                "sentiment_avg": "Sentiment Average",
                "prior_5d_return": "Prior 5D Return",
                "target": "Target",
            },
        )
        st.plotly_chart(scatter_fig, use_container_width=True)

    st.dataframe(scatter_display_df, use_container_width=True)

with tab3:
    st.header("Spillover Panel")

    spillover_df = ticker_df[[
        "event_date",
        "ai_hype_index",
        "peer_sentiment_avg",
        "mention_volume"
    ]].copy().sort_values("event_date")
    spillover_display_df = format_event_dates(spillover_df)
    add_row_validation("Spillover Panel", df, spillover_df)

    st.write("Spillover-related features")
    st.dataframe(spillover_display_df, use_container_width=True)

    if has_non_null_values(spillover_df, ["ai_hype_index", "peer_sentiment_avg"]):
        st.write("Peer sentiment over earnings events")
        spillover_fig = go.Figure()
        spillover_fig.add_trace(
            go.Bar(
                x=spillover_df["event_date"],
                y=spillover_df["peer_sentiment_avg"],
                name="Peer Sentiment Avg",
            )
        )
        spillover_fig.add_trace(
            go.Scatter(
                x=spillover_df["event_date"],
                y=spillover_df["ai_hype_index"],
                mode="lines+markers",
                name="AI Hype Index",
                yaxis="y2",
            )
        )
        spillover_fig.update_layout(
            xaxis_title="Event Date",
            yaxis_title="Peer Sentiment Avg",
            yaxis2=dict(title="AI Hype Index", overlaying="y", side="right"),
        )
        st.plotly_chart(spillover_fig, use_container_width=True)
    else:
        st.warning("Spillover visuals are not populated yet because the current real spillover file does not align to earnings-event rows.")

    corr_cols = ["ai_hype_index", "company_sentiment", "peer_sentiment_avg", "mention_volume"]
    corr_df = ticker_df[corr_cols].corr()
    if corr_df.isna().all().all():
        st.info("Correlation heatmap is unavailable until spillover fields contain real values.")
    else:
        st.write("Correlation heatmap")
        st.dataframe(corr_df.style.background_gradient(cmap="Blues"), use_container_width=True)

with tab4:
    st.header("Model Comparison")

    metrics_df = load_results()
    baseline_model = load_model(BASELINE_MODEL_PATH)
    xgb_model = load_model(XGB_MODEL_PATH)

    if RESULTS_PATH.exists():
        st.write("Metrics loaded from outputs/results_table.csv")
    else:
        st.info("Run train_models.py to generate outputs/results_table.csv")

    if metrics_df.empty:
        st.warning("outputs/results_table.csv is missing, so there are no model metrics to display yet.")
    else:
        st.dataframe(metrics_df, use_container_width=True)
        st.bar_chart(metrics_df.set_index("Model")[["Accuracy", "AUC", "F1"]])

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Confusion Matrix")
        baseline_confusion = build_confusion_table(baseline_model, df)
        if baseline_confusion is not None:
            st.write("Baseline Logistic Regression")
            st.dataframe(baseline_confusion, use_container_width=True)

            xgb_confusion = build_confusion_table(xgb_model, df)
            if xgb_confusion is not None:
                st.write("XGBoost")
                st.dataframe(xgb_confusion, use_container_width=True)
        else:
            st.info("Run train_models.py to generate model comparison artifacts.")

    with right_col:
        st.subheader("SHAP")
        shap_df = load_shap_values()
        baseline_importance_df = load_baseline_importance()

        if shap_df.empty:
            st.info("Run train_models.py to generate outputs/shap_values.csv.")
        else:
            st.write("XGBoost mean absolute SHAP values")
            shap_fig = px.bar(
                shap_df.sort_values("mean_abs_shap", ascending=True),
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                labels={"mean_abs_shap": "Mean |SHAP|", "feature": "Feature"},
            )
            st.plotly_chart(shap_fig, use_container_width=True)
            st.dataframe(shap_df, use_container_width=True)

        if baseline_importance_df.empty:
            st.info("Run train_models.py to generate outputs/baseline_feature_importance.csv.")
        else:
            st.write("Baseline Logistic Regression coefficients")
            baseline_fig = px.bar(
                baseline_importance_df.sort_values("abs_coefficient", ascending=True),
                x="coefficient",
                y="feature",
                orientation="h",
                labels={"coefficient": "Coefficient", "feature": "Feature"},
            )
            st.plotly_chart(baseline_fig, use_container_width=True)
            st.dataframe(baseline_importance_df, use_container_width=True)

if FINAL_DATA_PATH.exists():
    st.success("P4 dashboard is reading from data/final/master_features.csv")
else:
    st.success("P4 dashboard is reading from data/mock/mock_master_features.csv")
