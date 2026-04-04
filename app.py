import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

st.set_page_config(page_title="FinHack P4 Dashboard", layout="wide")

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_PATH = REPO_ROOT / "outputs" / "results_table.csv"


@st.cache_data
def load_data():
    df = pd.read_csv(REPO_ROOT / "data" / "mock" / "mock_master_features.csv")
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df


@st.cache_data
def load_results():
    if RESULTS_PATH.exists():
        return pd.read_csv(RESULTS_PATH)

    return pd.DataFrame({
        "Model": ["Baseline Logistic Regression", "XGBoost"],
        "Accuracy": [np.nan, np.nan],
        "AUC": [np.nan, np.nan],
        "F1": [np.nan, np.nan]
    })


df = load_data()

st.title("2026 FinHack — P4 Dashboard")
st.subheader("ML + Visualization + Deck Lead")

st.sidebar.header("Controls")
ticker = st.sidebar.selectbox(
    "Choose a ticker",
    sorted(df["ticker"].unique())
)

ticker_df = df[df["ticker"] == ticker].copy()

tab1, tab2, tab3, tab4 = st.tabs([
    "Sentiment Trends",
    "Sentiment vs Returns",
    "Spillover",
    "Model Comparison"
])

with tab1:
    st.header("Sentiment Trends")

    trend_df = ticker_df[["event_date", "ai_hype_index", "company_sentiment"]].copy()
    trend_df = trend_df.sort_values("event_date")

    st.write("AI Hype Index and Company Sentiment over earnings events")
    st.line_chart(trend_df.set_index("event_date")[["ai_hype_index", "company_sentiment"]])

    st.dataframe(trend_df, use_container_width=True)

with tab2:
    st.header("Sentiment vs Returns")

    scatter_df = ticker_df[["sentiment_avg", "prior_5d_return", "target"]].copy()

    st.write("Sentiment average vs prior 5-day return")
    st.scatter_chart(scatter_df, x="sentiment_avg", y="prior_5d_return")

    st.dataframe(scatter_df, use_container_width=True)

with tab3:
    st.header("Spillover Panel")

    spillover_df = ticker_df[[
        "event_date",
        "ai_hype_index",
        "peer_sentiment_avg",
        "mention_volume"
    ]].copy().sort_values("event_date")

    st.write("Spillover-related features")
    st.dataframe(spillover_df, use_container_width=True)

    corr_cols = ["ai_hype_index", "company_sentiment", "peer_sentiment_avg", "mention_volume"]
    corr_df = ticker_df[corr_cols].corr()
    st.write("Correlation matrix")
    st.dataframe(corr_df, use_container_width=True)

with tab4:
    st.header("Model Comparison")

    metrics_df = load_results()

    if RESULTS_PATH.exists():
        st.write("Metrics loaded from outputs/results_table.csv")
    else:
        st.info("Run train_models.py to generate outputs/results_table.csv")

    st.dataframe(metrics_df, use_container_width=True)
    st.bar_chart(metrics_df.set_index("Model")[["Accuracy", "AUC", "F1"]])

st.success("P4 dashboard is reading from mock_master_features.csv")
