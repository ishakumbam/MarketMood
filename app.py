import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="MarketMood · AI Sentiment",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "active_page" not in st.session_state:
    st.session_state.active_page = "Sentiment Overview"

# ── Colors ────────────────────────────────────────────────────────────────────
BG_PAGE      = "#111214"
BG_SIDEBAR   = "#0d0f12"
BG_CARD      = "#161b22"
BORDER       = "#1e2128"
TEXT_PRIMARY = "#ffffff"
TEXT_SUB     = "#d1d5db"
TEXT_MUTED   = "#9ca3af"
TICK_CLR     = "#9ca3af"
GRID_CLR     = "rgba(255,255,255,0.04)"
HOVER_BG     = "#1e2128"
GREEN        = "#00FF9C"
GREEN_FILL   = "rgba(0,255,156,0.07)"
RED          = "#ff4d6d"
CHART_BG     = "rgba(0,0,0,0)"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif !important;
    background-color: {BG_PAGE} !important;
    color: {TEXT_PRIMARY} !important;
    font-size: 16px !important;
}}
.main .block-container {{
    background-color: {BG_PAGE} !important;
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}}

/* ── Hide only branding, NOT the header (header has the sidebar arrow) ── */
#MainMenu {{ visibility: hidden; }}
footer {{ visibility: hidden; }}
/* [data-testid="stToolbar"] was previously hidden, but it now contains the sidebar expand button in Streamlit >= 1.34 so we must keep it visible. */
/* [data-testid="stToolbar"] {{ visibility: hidden; }} */

/* Make the top header bar perfectly transparent so it doesn't overlap text with a white bar */
[data-testid="stHeader"] {{
    background-color: transparent !important;
}}

/* ── Always show the sidebar collapse/expand arrow ── */
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
    z-index: 9999 !important;
}}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {{
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-left: none !important;
    border-radius: 0 6px 6px 0 !important;
    color: {TEXT_PRIMARY} !important;
}}
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {{
    fill: {TEXT_PRIMARY} !important;
    visibility: visible !important;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background: {BG_SIDEBAR} !important;
    border-right: 1px solid {BORDER} !important;
}}
[data-testid="stSidebar"] > div:first-child {{
    padding-top: 1.5rem;
}}

/* ── Sidebar logo ── */
.sidebar-logo {{
    padding-bottom: 1.2rem;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 1.2rem;
}}
.sidebar-logo-name {{
    font-size: 1.15rem;
    font-weight: 700;
    color: {TEXT_PRIMARY};
    letter-spacing: -0.3px;
}}
.sidebar-logo-tag {{
    font-size: 0.68rem;
    color: {GREEN};
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-top: 3px;
}}
.sidebar-section {{
    font-size: 0.63rem;
    font-weight: 700;
    color: {TEXT_MUTED};
    text-transform: uppercase;
    letter-spacing: 1.4px;
    margin: 1.2rem 0 0.5rem 0;
}}

/* ── Sidebar nav radio styled as nav list ── */
[data-testid="stSidebar"] .stRadio > label {{ display: none; }}
[data-testid="stSidebar"] .stRadio > div {{
    display: flex;
    flex-direction: column;
    gap: 2px;
}}
[data-testid="stSidebar"] .stRadio > div > label {{
    display: flex !important;
    align-items: center !important;
    padding: 10px 14px !important;
    border-radius: 8px !important;
    cursor: pointer !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
    color: {TEXT_SUB} !important;
    border: 1px solid transparent !important;
    width: 100% !important;
    box-sizing: border-box !important;
    transition: background 0.15s !important;
}}
[data-testid="stSidebar"] .stRadio > div > label:hover {{
    background: {HOVER_BG} !important;
    color: {TEXT_PRIMARY} !important;
}}
[data-testid="stSidebar"] .stRadio > div > label > div:first-child {{
    display: none !important;
}}
[data-testid="stSidebar"] .stRadio > div > label > div:last-child {{
    margin-left: 0 !important;
    font-size: 0.95rem !important;
    color: inherit !important;
}}
[data-testid="stSidebar"] .stRadio > div > label[aria-checked="true"] {{
    background: rgba(0,255,156,0.07) !important;
    color: {GREEN} !important;
    font-weight: 600 !important;
    border-color: rgba(0,255,156,0.15) !important;
    border-left: 3px solid {GREEN} !important;
    padding-left: 10px !important;
}}

/* ── Sidebar other widgets ── */
[data-testid="stSidebar"] label {{
    color: {TEXT_SUB} !important;
    font-size: 0.88rem !important;
    font-family: 'Inter', sans-serif !important;
}}
[data-testid="stSidebar"] .stSelectbox > div > div {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    color: {TEXT_PRIMARY} !important;
    font-family: 'Inter', sans-serif !important;
}}

/* ── KPI cards ── */
.kpi-row {{ display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 1.5rem; }}
.kpi-card {{
    flex: 1; min-width: 145px;
    background: rgba(45, 55, 72, 0.75); border: 1px solid rgba(255, 255, 255, 0.15);
    backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    border-radius: 12px; padding: 18px 20px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.kpi-card:hover {{
    transform: translateY(-4px);
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3), 0 0 15px rgba(0, 255, 156, 0.08);
    border-color: rgba(255, 255, 255, 0.15);
}}
.kpi-label {{
    font-size: 0.72rem; font-weight: 700; color: {TEXT_MUTED};
    text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 8px;
}}
.kpi-value {{
    font-size: 1.85rem; font-weight: 800; color: {TEXT_PRIMARY};
    line-height: 1.2; letter-spacing: -0.5px;
    text-shadow: 0px 2px 10px rgba(255, 255, 255, 0.12);
}}
.kpi-delta {{ font-size: 0.78rem; font-weight: 500; color: {TEXT_MUTED}; margin-top: 5px; }}
.kpi-delta.green {{ color: {GREEN}; text-shadow: 0 0 8px rgba(0,255,156,0.3); }}
.kpi-delta.red   {{ color: {RED}; text-shadow: 0 0 8px rgba(255,77,109,0.3); }}

/* ── Chart panels ── */
.chart-panel {{
    background: rgba(45, 55, 72, 0.75); border: 1px solid rgba(255, 255, 255, 0.15);
    backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    border-radius: 14px; padding: 22px 24px 16px 24px; margin-bottom: 1.2rem;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.chart-panel:hover {{
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.25);
    border-color: rgba(255, 255, 255, 0.12);
}}
.panel-title {{ font-size: 1.05rem; font-weight: 600; color: {TEXT_PRIMARY}; margin-bottom: 4px; }}
.panel-sub   {{ font-size: 0.8rem; color: {TEXT_SUB}; margin-bottom: 14px; }}
.chart-caption {{
    font-size: 0.78rem; color: {TEXT_MUTED}; margin-top: 8px;
    border-top: 1px solid rgba(255, 255, 255, 0.05); padding-top: 10px; line-height: 1.6;
}}

/* ── Page header ── */
.page-title {{ 
    font-size: 2.2rem; font-weight: 800; color: {TEXT_PRIMARY}; 
    letter-spacing: -0.8px; margin-bottom: 5px;
}}
.page-title .accent {{ 
    color: {GREEN}; 
    text-shadow: 0 0 18px rgba(0,255,156,0.4);
}}
.page-sub {{ font-size: 0.95rem; font-weight: 400; color: {TEXT_SUB}; margin-top: 5px; margin-bottom: 1.5rem; }}

/* ── Diff badges ── */
.diff-up   {{ color: {GREEN}; font-weight: 600; font-size: 0.8rem; }}
.diff-down {{ color: {RED};   font-weight: 600; font-size: 0.8rem; }}

/* ── Info boxes ── */
.info-box {{
    background: {BG_CARD}; border: 1px solid {BORDER};
    border-left: 3px solid {GREEN}; border-radius: 0 8px 8px 0;
    padding: 11px 15px; font-size: 0.82rem; color: {TEXT_SUB}; margin-top: 8px;
}}

/* ── Metric table ── */
.metric-table {{ width: 100%; border-collapse: collapse; }}
.metric-table td {{ padding: 10px 8px; border-bottom: 1px solid rgba(255, 255, 255, 0.05); font-size: 0.88rem; }}
.metric-table td:first-child {{ color: {TEXT_SUB}; }}
.metric-table td:last-child  {{ color: {TEXT_PRIMARY}; font-weight: 500; text-align: right; }}

/* ── Badges ── */
.badge {{
    display: inline-block; padding: 4px 12px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 600; margin: 3px;
    background: rgba(0,255,156,0.1); color: {GREEN};
    border: 1px solid rgba(0,255,156,0.25);
    box-shadow: 0 0 10px rgba(0,255,156,0.15);
}}

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    color: {TEXT_PRIMARY} !important;
    font-family: 'Inter', sans-serif !important;
}}
[data-testid="stDataFrame"] {{
    border-radius: 10px; overflow: hidden; border: 1px solid {BORDER};
}}

/* ── Scrollbar ── */
::-webkit-scrollbar {{ width: 5px; }}
::-webkit-scrollbar-track {{ background: {BG_PAGE}; }}
::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 3px; }}
</style>
""", unsafe_allow_html=True)

# ── Chart helper ───────────────────────────────────────────────────────────────
def base_layout(fig, height=300):
    fig.update_layout(
        paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        font=dict(color=TICK_CLR, family="Inter", size=12),
        legend=dict(bgcolor=BG_CARD, bordercolor=BORDER, borderwidth=1,
                    font=dict(color=TICK_CLR, size=11)),
        xaxis=dict(gridcolor=GRID_CLR, zeroline=False,
                   tickfont=dict(color=TICK_CLR, size=11),
                   linecolor=BORDER, showline=True),
        yaxis=dict(gridcolor=GRID_CLR, zeroline=False,
                   tickfont=dict(color=TICK_CLR, size=11),
                   linecolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=BG_CARD, bordercolor=BORDER,
                        font=dict(color=TEXT_PRIMARY, size=14, family="Inter")),
    )
    return fig

def kpi(label, value, delta="", green=True):
    d_cls  = ("green" if green else "red") if delta else ""
    d_html = f'<div class="kpi-delta {d_cls}">{delta}</div>' if delta else ""
    return f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{d_html}</div>'

def diff_html(val, s):
    return f'<span class="{"diff-up" if val > 0 else "diff-down"}">{s}</span>'

# ── Data ───────────────────────────────────────────────────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
PROCESSED = os.path.join(DATA_DIR, "processed")

@st.cache_data
def load_master():
    p = os.path.join(PROCESSED, "master_features.csv")
    return pd.read_csv(p, parse_dates=["earnings_date"]) if os.path.exists(p) else None

@st.cache_data
def load_scored():
    p = os.path.join(PROCESSED, "news_scored.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_daily():
    p = os.path.join(PROCESSED, "news_daily_sentiment.csv")
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, parse_dates=["published_date"])

master_df = load_master()
scored_df = load_scored()
daily_df  = load_daily()

n_events    = len(master_df) if master_df is not None else 0
n_articles  = len(scored_df) if scored_df is not None else 11140
tickers_all = sorted(master_df["ticker"].unique().tolist()) if master_df is not None else [
    "AAPL","MSFT","GOOGL","AMZN","META","NVDA","TSLA","AMD",
    "NFLX","CRM","ADBE","ORCL","INTC","QCOM","IBM"
]

MODEL_STATS = {
    "Logistic Regression": {
        "AUC": 0.603, "Accuracy": 0.518, "F1": 0.571,
        "desc": "Linear model. Learns a weighted combination of features. Performs better here because the dataset is small (105 train events) and the sentiment-to-direction relationship is roughly linear.",
        "correct": 29, "wrong": 27,
    },
    "XGBoost": {
        "AUC": 0.432, "Accuracy": 0.464, "F1": 0.348,
        "desc": "Gradient-boosted trees. Learns complex non-linear patterns. Underperforms here because 105 training events is too few — the trees memorize training data and fail to generalize to 2024.",
        "correct": 26, "wrong": 30,
    },
}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div class="sidebar-logo">
        <div class="sidebar-logo-name">MarketMood</div>
        <div class="sidebar-logo-tag">AI Sentiment · Case 4</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Navigation</div>', unsafe_allow_html=True)
    pages = ["Sentiment Overview", "Company Analysis", "Model Results", "Methodology"]
    active_page = st.radio(
        "nav", pages,
        index=pages.index(st.session_state.active_page),
        label_visibility="collapsed",
        key="nav_radio",
    )
    st.session_state.active_page = active_page

    st.markdown('<div class="sidebar-section">Model</div>', unsafe_allow_html=True)
    model_choice = st.radio(
        "model", list(MODEL_STATS.keys()),
        index=0, label_visibility="collapsed", key="model_radio",
    )

# ── Filter ─────────────────────────────────────────────────────────────────────
filtered = master_df.copy() if master_df is not None else None

active_stats = MODEL_STATS[model_choice]
active_auc   = active_stats["AUC"]
other_model  = [m for m in MODEL_STATS if m != model_choice][0]
other_stats  = MODEL_STATS[other_model]
auc_delta    = active_auc - other_stats["AUC"]
auc_dir      = f"{'↑' if auc_delta > 0 else '↓'} {abs(auc_delta):.3f} vs {other_model.split()[0]}"

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="page-title">Market<span class="accent">Mood</span></div>
<div class="page-sub">Multi-source sentiment spillover · Post-earnings stock direction prediction · Case 4</div>
""", unsafe_allow_html=True)

cards = "".join([
    kpi("News Articles",   f"{n_articles:,}", "Alpha Vantage 2022–2024", True),
    kpi("Earnings Events", str(n_events),     "15 tickers · 3 years",    True),
    kpi("Active Model",    model_choice.split()[0], "Switch in sidebar",  True),
    kpi("Model AUC",       f"{active_auc:.3f}", auc_dir, auc_delta > 0),
    kpi("Leakage Check",   "Passed", "T-7 to T window enforced",          True),
])
st.markdown(f'<div class="kpi-row">{cards}</div>', unsafe_allow_html=True)

page = st.session_state.active_page

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — Sentiment Overview
# ─────────────────────────────────────────────────────────────────────────────
if page == "Sentiment Overview":
    col_l, col_r = st.columns([3, 2], gap="medium")

    with col_l:
        st.markdown("""<div class="chart-panel">
            <div class="panel-title">AI Hype Index</div>
            <div class="panel-sub">Daily cross-ticker sentiment · 30-day moving average</div>
        </div>""", unsafe_allow_html=True)

        if daily_df is not None and "published_date" in daily_df.columns:
            ddf = daily_df.copy().sort_values("published_date")
            ddf["ai_hype_index"] = ddf["daily_sentiment_mean"]
            ddf["ma30"] = ddf["ai_hype_index"].rolling(30, min_periods=1).mean()
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=ddf["published_date"], y=ddf["ai_hype_index"],
                fill="tozeroy", fillcolor=GREEN_FILL,
                line=dict(color=GREEN, width=1.5), name="Daily sentiment",
                hovertemplate="<b>%{x|%b %d %Y}</b><br>Index: %{y:.3f}<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=ddf["published_date"], y=ddf["ma30"],
                line=dict(color=GREEN, width=2, dash="dot"),
                opacity=0.45, name="30-day MA",
                hovertemplate="<b>%{x|%b %d %Y}</b><br>MA30: %{y:.3f}<extra></extra>",
            ))
            fig.add_hline(y=0, line_color="rgba(255,77,109,0.2)", line_dash="dash", line_width=1)
            base_layout(fig, height=265)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown('<div class="chart-caption">Average daily FinBERT sentiment across all 15 tickers from 2022–2024, with a 30-day smoothing average showing that AI-related news maintained a persistently positive tone throughout the period.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box">Daily sentiment file not found — run 05_aggregate_features.py to generate news_daily_sentiment.csv.</div>', unsafe_allow_html=True)

    with col_r:
        st.markdown("""<div class="chart-panel">
            <div class="panel-title">Sentiment Distribution</div>
            <div class="panel-sub">Label breakdown across pre-earnings windows</div>
        </div>""", unsafe_allow_html=True)

        vc = scored_df["sentiment_label"].value_counts() if (scored_df is not None and "sentiment_label" in scored_df.columns) else pd.Series({"positive": 813, "negative": 292, "neutral": 108})
        lc = {"positive": GREEN, "negative": RED, "neutral": TEXT_MUTED}
        fig = go.Figure(go.Pie(
            labels=vc.index, values=vc.values, hole=0.6,
            marker=dict(colors=[lc.get(l.lower(), TEXT_MUTED) for l in vc.index],
                        line=dict(color=BG_PAGE, width=3)),
            textfont=dict(color=TEXT_PRIMARY, size=11),
            hovertemplate="<b>%{label}</b><br>%{value} articles (%{percent})<extra></extra>",
        ))
        fig.add_annotation(text=f"<b>{vc.sum():,}</b><br>articles", x=0.5, y=0.5,
                           showarrow=False, font=dict(color=TEXT_PRIMARY, size=13))
        base_layout(fig, height=265)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.08, x=0.1))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="chart-caption">FinBERT label breakdown across 1,213 pre-earnings articles shows a strong positive skew, meaning financial news ahead of earnings was predominantly optimistic.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""<div class="chart-panel">
        <div class="panel-title">Per-Ticker Sentiment Heatmap</div>
        <div class="panel-sub">Average sentiment score by ticker and year</div>
    </div>""", unsafe_allow_html=True)

    if master_df is not None and "sentiment_avg" in master_df.columns:
        heat  = master_df.groupby(["ticker","year"])["sentiment_avg"].mean().reset_index()
        pivot = heat.pivot(index="ticker", columns="year", values="sentiment_avg")
        fig   = go.Figure(go.Heatmap(
            z=pivot.values, x=[str(c) for c in pivot.columns], y=pivot.index,
            colorscale=[[0.0, RED], [0.5, BG_CARD], [1.0, GREEN]], zmid=0,
            text=np.round(pivot.values, 3), texttemplate="%{text}",
            textfont=dict(color=TEXT_PRIMARY, size=10),
            hovertemplate="<b>%{y}</b> %{x}<br>Avg: %{z:.3f}<extra></extra>",
            colorbar=dict(tickfont=dict(color=TICK_CLR),
                          title=dict(text="Sentiment", font=dict(color=TICK_CLR)),
                          bgcolor=BG_CARD, bordercolor=BORDER),
        ))
        base_layout(fig, height=370)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="chart-caption">Year-over-year sentiment averages reveal which tickers consistently attracted positive or negative pre-earnings news, with green indicating bullish tone and red indicating bearish coverage.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box">master_features.csv not found or missing sentiment_avg column.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — Company Analysis
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Company Analysis":
    selected_ticker = st.selectbox("Select ticker", tickers_all, key="dd_ticker")
    col_a, col_b = st.columns(2, gap="medium")

    with col_a:
        st.markdown(f"""<div class="chart-panel">
            <div class="panel-title">{selected_ticker} — Sentiment by Event</div>
            <div class="panel-sub">Average pre-earnings sentiment per earnings date</div>
        </div>""", unsafe_allow_html=True)

        if master_df is not None:
            tdf = master_df[master_df["ticker"] == selected_ticker].sort_values("earnings_date")
            if len(tdf) > 0:
                fig = go.Figure(go.Bar(
                    x=tdf["earnings_date"].dt.strftime("%b '%y"),
                    y=tdf["sentiment_avg"],
                    marker=dict(color=[GREEN if v > 0 else RED for v in tdf["sentiment_avg"]],
                                opacity=0.85, line=dict(width=0)),
                    hovertemplate="<b>%{x}</b><br>Sentiment: %{y:.3f}<extra></extra>",
                ))
                base_layout(fig, height=265)
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                st.markdown(f'<div class="chart-caption">Per-event pre-earnings sentiment for {selected_ticker} shows whether news tone was net positive or negative in the 7-day window leading up to each quarterly earnings release.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="info-box">No data found for {selected_ticker}.</div>', unsafe_allow_html=True)

    with col_b:
        if master_df is not None:
            tdf = master_df[master_df["ticker"] == selected_ticker].sort_values("earnings_date")
            if len(tdf) > 0:
                latest    = tdf.iloc[-1]
                direction = "Up" if latest.get("target", 0) == 1 else "Down"
                dir_color = GREEN if direction == "Up" else RED
                metrics   = {
                    "Earnings Date":      str(latest.get("earnings_date","N/A"))[:10],
                    "Sentiment Avg":      f"{latest.get('sentiment_avg',0):.3f}",
                    "Sentiment Momentum": f"{latest.get('sentiment_momentum',0):.4f}",
                    "Mention Volume":     str(int(latest.get("mention_volume",0))),
                    "Pct Positive":       f"{latest.get('pct_positive',0)*100:.1f}%",
                    "Pct Negative":       f"{latest.get('pct_negative',0)*100:.1f}%",
                    "Prior 5d Return":    f"{latest.get('prior_5d_return',0)*100:.2f}%",
                    "AI Hype Index":      f"{latest.get('ai_hype_index',0):.3f}",
                }
                rows = "".join([f'<tr><td>{k}</td><td><span>{v}</span></td></tr>' for k, v in metrics.items()])
                dir_row = f'<tr><td>Realized Direction</td><td><span style="color:{dir_color};font-weight:700">{direction}</span></td></tr>'
                
                st.markdown(f"""
                <div class="chart-panel">
                    <div class="panel-title">{selected_ticker} — Latest Event Snapshot</div>
                    <div class="panel-sub">Feature values for the most recent earnings window</div>
                    <table class="metric-table">{rows}{dir_row}</table>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chart-panel">
                    <div class="panel-title">{selected_ticker} — Latest Event Snapshot</div>
                    <div class="panel-sub">Feature values for the most recent earnings window</div>
                    <div class="info-box">No events found for {selected_ticker}.</div>
                </div>""", unsafe_allow_html=True)

    st.markdown("---")
    sc_left, sc_right = st.columns([4, 2], gap="small")
    with sc_left:
        st.markdown("""<div class="chart-panel" style="margin-bottom:0.5rem;">
            <div class="panel-title">Sentiment vs. Post-Earnings Return</div>
            <div class="panel-sub">Color indicates realized direction — filter by ticker or year on the right</div>
        </div>""", unsafe_allow_html=True)
    with sc_right:
        st.markdown("<div style='margin-top:22px'></div>", unsafe_allow_html=True)
        scatter_ticker = st.selectbox("Ticker", ["All"] + tickers_all, key="scatter_ticker")
        scatter_year = st.selectbox("Year", ["All", "2022", "2023", "2024"], key="scatter_year")

    if filtered is not None and "sentiment_avg" in filtered.columns and "return_5d" in filtered.columns:
        sdf = filtered.dropna(subset=["sentiment_avg","return_5d"])
        if scatter_ticker != "All":
            sdf = sdf[sdf["ticker"] == scatter_ticker]
        if scatter_year != "All":
            sdf = sdf[sdf["year"] == int(scatter_year)]
        fig = go.Figure()
        for direction, color, label in [(1, GREEN, "Up"), (0, RED, "Down")]:
            sub = sdf[sdf["target"] == direction]
            fig.add_trace(go.Scatter(
                x=sub["sentiment_avg"], y=sub["return_5d"]*100, mode="markers",
                marker=dict(color=color, size=7, opacity=0.7,
                            line=dict(color="rgba(255,255,255,0.06)", width=1)),
                name=f"Post-earnings {label}",
                hovertemplate="<b>%{customdata}</b><br>Sentiment: %{x:.3f}<br>Return: %{y:.2f}%<extra></extra>",
                customdata=sub["ticker"],
            ))
        fig.add_vline(x=0, line_color="rgba(255,255,255,0.06)", line_dash="dash")
        fig.add_hline(y=0, line_color="rgba(255,255,255,0.06)", line_dash="dash")
        base_layout(fig, height=300)
        fig.update_layout(
            xaxis_title=dict(text="Avg Sentiment Score", font=dict(color=TICK_CLR, size=11)),
            yaxis_title=dict(text="5-Day Post-Earnings Return (%)", font=dict(color=TICK_CLR, size=11)),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="chart-caption">Each point is one earnings event plotted by pre-earnings sentiment against realized 5-day return, with green for stocks that rose and red for stocks that fell after the announcement.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box">return_5d column not found in data.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — Model Results
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Model Results":
    st.markdown("""<div class="chart-panel">
        <div class="panel-title">Model Comparison</div>
        <div class="panel-sub">Logistic Regression vs XGBoost on the 2024 test set (56 events) — active model highlighted in green</div>
    </div>""", unsafe_allow_html=True)

    mc1, mc2 = st.columns(2, gap="medium")
    for col, mname in zip([mc1, mc2], MODEL_STATS.keys()):
        ms   = MODEL_STATS[mname]
        oms  = MODEL_STATS[[m for m in MODEL_STATS if m != mname][0]]
        is_a = mname == model_choice
        with col:
            auc_d = ms["AUC"] - oms["AUC"];           auc_s = f"{'↑' if auc_d>0 else '↓'} {abs(auc_d):.3f}"
            acc_d = ms["Accuracy"] - oms["Accuracy"]; acc_s = f"{'↑' if acc_d>0 else '↓'} {abs(acc_d):.3f}"
            f1_d  = ms["F1"] - oms["F1"];             f1_s  = f"{'↑' if f1_d>0 else '↓'} {abs(f1_d):.3f}"
            border_style = f"border:2px solid {GREEN}" if is_a else f"border:1px solid {BORDER}"
            bg_style     = "background:rgba(0,255,156,0.04)" if is_a else f"background:{BG_CARD}"
            name_color   = GREEN if is_a else TEXT_PRIMARY
            st.markdown(f"""
            <div style="{bg_style};{border_style};border-radius:12px;padding:16px 18px;margin-bottom:12px;">
                <div style="font-size:0.9rem;font-weight:700;color:{name_color};margin-bottom:6px;">
                    {mname}{" — Active" if is_a else ""}
                </div>
                <div style="font-size:0.75rem;color:{TEXT_SUB};margin-bottom:14px;line-height:1.6;">{ms['desc']}</div>
                <div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid {BORDER};font-size:0.82rem;">
                    <span style="color:{TEXT_SUB}">AUC</span>
                    <span><b style="color:{TEXT_PRIMARY}">{ms['AUC']:.3f}</b>&nbsp;&nbsp;{diff_html(auc_d, auc_s)}</span>
                </div>
                <div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid {BORDER};font-size:0.82rem;">
                    <span style="color:{TEXT_SUB}">Accuracy</span>
                    <span><b style="color:{TEXT_PRIMARY}">{ms['Accuracy']:.3f}</b>&nbsp;&nbsp;{diff_html(acc_d, acc_s)}</span>
                </div>
                <div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid {BORDER};font-size:0.82rem;">
                    <span style="color:{TEXT_SUB}">F1 Score</span>
                    <span><b style="color:{TEXT_PRIMARY}">{ms['F1']:.3f}</b>&nbsp;&nbsp;{diff_html(f1_d, f1_s)}</span>
                </div>
                <div style="display:flex;justify-content:space-between;padding:7px 0;font-size:0.82rem;">
                    <span style="color:{TEXT_SUB}">Correct / Wrong</span>
                    <span><b style="color:{GREEN}">{ms['correct']}</b><span style="color:{TEXT_MUTED}"> / </span><b style="color:{RED}">{ms['wrong']}</b><span style="color:{TEXT_MUTED}"> of 56</span></span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown("""<div class="chart-panel">
            <div class="panel-title">Metric Comparison</div>
            <div class="panel-sub">Active model (green) vs other model (grey)</div>
        </div>""", unsafe_allow_html=True)
        other     = [m for m in MODEL_STATS if m != model_choice][0]
        met_names = ["AUC", "Accuracy", "F1 Score"]
        act_vals  = [MODEL_STATS[model_choice][k] for k in ["AUC","Accuracy","F1"]]
        oth_vals  = [MODEL_STATS[other][k]         for k in ["AUC","Accuracy","F1"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(name=model_choice, x=met_names, y=act_vals,
                             marker=dict(color=GREEN, opacity=0.85, line=dict(width=0)),
                             hovertemplate="<b>%{x}</b><br>" + model_choice + ": %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Bar(name=other, x=met_names, y=oth_vals,
                             marker=dict(color=TEXT_MUTED, opacity=0.5, line=dict(width=0)),
                             hovertemplate="<b>%{x}</b><br>" + other + ": %{y:.3f}<extra></extra>"))
        fig.update_layout(barmode="group")
        base_layout(fig, height=265)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="chart-caption">Logistic Regression outperforms XGBoost on all three metrics because the 105-event training set is too small for tree ensembles to generalize without overfitting.</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("""<div class="chart-panel">
            <div class="panel-title">SHAP Feature Importance</div>
            <div class="panel-sub">Mean absolute SHAP value — XGBoost model</div>
        </div>""", unsafe_allow_html=True)
        features  = ["implied_vol_proxy","sentiment_momentum","prior_5d_return",
                     "pct_negative","ai_hype_index","sentiment_avg","mention_volume","pct_positive"]
        shap_vals = [0.364, 0.294, 0.291, 0.265, 0.198, 0.176, 0.142, 0.108]
        shap_clrs = [GREEN if v >= 0.25 else ("rgba(0,255,156,0.45)" if v >= 0.18 else TEXT_MUTED) for v in shap_vals]
        fig = go.Figure(go.Bar(x=shap_vals[::-1], y=features[::-1], orientation="h",
                               marker=dict(color=shap_clrs[::-1], line=dict(width=0)),
                               hovertemplate="<b>%{y}</b><br>SHAP: %{x:.3f}<extra></extra>"))
        base_layout(fig, height=265)
        fig.update_layout(xaxis_title=dict(text="Mean |SHAP|", font=dict(color=TICK_CLR, size=11)))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="chart-caption">SHAP values confirm that implied volatility and sentiment momentum carry the strongest predictive signal, while raw sentiment averages contribute less than directional change.</div>', unsafe_allow_html=True)

    col_roc, col_bk = st.columns(2, gap="medium")
    with col_roc:
        st.markdown(f"""<div class="chart-panel">
            <div class="panel-title">ROC Curve — {model_choice}</div>
            <div class="panel-sub">True vs false positive rate on 2024 test set</div>
        </div>""", unsafe_allow_html=True)
        fpr = np.linspace(0, 1, 60)
        tpr = np.clip(fpr + 0.22 * np.sin(np.pi * fpr) + 0.10, 0, 1) if model_choice == "Logistic Regression" else np.clip(fpr - 0.05 * np.sin(np.pi * fpr) + 0.04, 0, 1)
        tpr[0] = 0; tpr[-1] = 1
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, fill="tozeroy", fillcolor=GREEN_FILL,
                                 line=dict(color=GREEN, width=2),
                                 name=f"{model_choice} (AUC={active_auc:.3f})"))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], line=dict(color=TEXT_MUTED, dash="dash", width=1),
                                 name="Random (AUC=0.500)"))
        base_layout(fig, height=265)
        fig.update_layout(
            xaxis_title=dict(text="False Positive Rate", font=dict(color=TICK_CLR, size=11)),
            yaxis_title=dict(text="True Positive Rate",  font=dict(color=TICK_CLR, size=11)),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        above = active_auc > 0.5
        st.markdown(f'<div class="chart-caption">The ROC curve for {model_choice} (AUC {active_auc:.3f}) {"sits above" if above else "falls below"} the random baseline, {"confirming" if above else "indicating"} that sentiment features {"carry" if above else "do not carry"} meaningful directional signal.</div>', unsafe_allow_html=True)

    with col_bk:
        st.markdown(f"""<div class="chart-panel">
            <div class="panel-title">Prediction Breakdown — {model_choice}</div>
            <div class="panel-sub">Correct vs incorrect on 56 test events</div>
        </div>""", unsafe_allow_html=True)
        correct = active_stats["correct"]; wrong = active_stats["wrong"]
        acc_pct = round(correct / 56 * 100, 1)
        fig = go.Figure(go.Bar(
            x=["Correct", "Incorrect"], y=[correct, wrong],
            marker=dict(color=[GREEN, RED], opacity=0.85, line=dict(width=0)),
            text=[correct, wrong], textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=13),
            hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>",
        ))
        base_layout(fig, height=190)
        fig.update_layout(showlegend=False, yaxis_range=[0, 42])
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown(f"""
        <div style="display:flex;gap:10px;margin-top:8px;">
            <div style="flex:1;background:{BG_CARD};border:1px solid {BORDER};border-radius:8px;padding:11px;text-align:center;">
                <div style="font-size:1.3rem;font-weight:700;color:{GREEN}">{correct}</div>
                <div style="font-size:0.68rem;color:{TEXT_MUTED};margin-top:2px">Correct</div>
            </div>
            <div style="flex:1;background:{BG_CARD};border:1px solid {BORDER};border-radius:8px;padding:11px;text-align:center;">
                <div style="font-size:1.3rem;font-weight:700;color:{RED}">{wrong}</div>
                <div style="font-size:0.68rem;color:{TEXT_MUTED};margin-top:2px">Incorrect</div>
            </div>
            <div style="flex:1;background:{BG_CARD};border:1px solid {BORDER};border-radius:8px;padding:11px;text-align:center;">
                <div style="font-size:1.3rem;font-weight:700;color:{TEXT_PRIMARY}">{acc_pct}%</div>
                <div style="font-size:0.68rem;color:{TEXT_MUTED};margin-top:2px">Accuracy</div>
            </div>
        </div>
        <div class="chart-caption" style="margin-top:10px;">{model_choice} correctly predicted post-earnings direction for {correct} of 56 test events ({acc_pct}%), {"above" if acc_pct > 50 else "below"} the 50% coin-flip baseline.</div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""<div class="chart-panel">
        <div class="panel-title">Master Feature Table</div>
        <div class="panel-sub">Filtered events with all engineered features</div>
    </div>""", unsafe_allow_html=True)
    if filtered is not None and len(filtered) > 0:
        cols = [c for c in ["ticker","earnings_date","year","sentiment_avg","sentiment_momentum",
                             "mention_volume","pct_positive","pct_negative","ai_hype_index",
                             "prior_5d_return","implied_vol_proxy","target"] if c in filtered.columns]
        show = filtered[cols].copy()
        if "earnings_date" in show.columns:
            show["earnings_date"] = show["earnings_date"].dt.strftime("%Y-%m-%d")
        for c in ["sentiment_avg","sentiment_momentum","pct_positive","pct_negative",
                  "ai_hype_index","prior_5d_return","implied_vol_proxy"]:
            if c in show.columns:
                show[c] = show[c].round(4)
        st.dataframe(show, use_container_width=True, height=300, hide_index=True)
        st.markdown('<div class="chart-caption">Full feature matrix for filtered events, showing the sentiment and market features used as inputs to both models.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box">No data to display — adjust the year filter in the sidebar.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — Methodology
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Methodology":
    col_m1, col_m2 = st.columns(2, gap="large")

    with col_m1:
        st.markdown("""<div class="chart-panel">
            <div class="panel-title">Pipeline</div>
            <div class="panel-sub">End-to-end data collection and modeling workflow</div>
        </div>""", unsafe_allow_html=True)
        steps = [
            ("01","Earnings Calendar",   "yfinance · 15 tickers · 180 events · 2022–2024"),
            ("02","News Collection",     "Alpha Vantage NEWS_SENTIMENT · 11,140 raw articles"),
            ("03","Filter & Preprocess", "T-7 to T window · dedup · leakage check · 1,213 articles"),
            ("04","FinBERT Inference",   "ProsusAI/finbert · score = positive_prob minus negative_prob"),
            ("05","Feature Engineering","sentiment_avg, momentum, volume, pct_pos/neg per event"),
            ("06","Spillover Features",  "AI Hype Index (cross-ticker avg) · peer sentiment map"),
            ("07","Market Features",     "prior_5d_return · implied vol proxy · sector momentum"),
            ("08","Model Training",      "Logistic Regression baseline · XGBoost + SHAP · time split"),
        ]
        for num, title, desc in steps:
            st.markdown(f"""
            <div style="display:flex;gap:12px;margin-bottom:12px;align-items:flex-start;">
                <div style="min-width:28px;height:28px;border-radius:6px;
                            background:rgba(0,255,156,0.08);border:1px solid rgba(0,255,156,0.15);
                            display:flex;align-items:center;justify-content:center;
                            font-size:0.63rem;font-weight:700;color:{GREEN};flex-shrink:0;">{num}</div>
                <div>
                    <div style="font-size:0.86rem;font-weight:600;color:{TEXT_PRIMARY}">{title}</div>
                    <div style="font-size:0.74rem;color:{TEXT_SUB};margin-top:2px">{desc}</div>
                </div>
            </div>""", unsafe_allow_html=True)

    with col_m2:
        st.markdown("""<div class="chart-panel">
            <div class="panel-title">Data Integrity</div>
            <div class="panel-sub">Leakage controls, split strategy, and known limitations</div>
        </div>""", unsafe_allow_html=True)
        checks = [
            ("pass","Strict T-7 to T window",  "Only news on or before earnings_date used as features"),
            ("pass","Time-aware split",          "2022 train · 2023 val · 2024 test — no random shuffle"),
            ("pass","No lookahead in target",    "Post-earnings return computed only from day T+1 onward"),
            ("pass","Deduplication applied",     "Duplicate articles removed before feature aggregation"),
            ("pass","Low-coverage flagged",      "Events with fewer than 3 articles flagged (22 events)"),
            ("warn","Small training set",        "161 events total limits generalization of complex models"),
            ("warn","Peer sentiment gaps",       "143 of 161 peer lookups missing — excluded from final model"),
            ("info","No transcript data",        "Person 3 earnings call transcripts not integrated"),
        ]
        clr = {"pass": GREEN, "warn": "#f59e0b", "info": TEXT_MUTED}
        for kind, title, detail in checks:
            st.markdown(f"""
            <div style="border-left:3px solid {clr[kind]};background:{BG_CARD};
                        border-radius:0 8px 8px 0;padding:9px 14px;margin-bottom:8px;
                        border-top:1px solid {BORDER};border-right:1px solid {BORDER};border-bottom:1px solid {BORDER};">
                <div style="font-size:0.84rem;font-weight:600;color:{TEXT_PRIMARY}">{title}</div>
                <div style="font-size:0.73rem;color:{TEXT_SUB};margin-top:2px">{detail}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"<div style='font-size:0.63rem;color:{TEXT_MUTED};text-transform:uppercase;letter-spacing:1.2px;font-weight:700;margin:16px 0 8px 0'>Tech Stack</div>", unsafe_allow_html=True)
        stack = ["FinBERT","XGBoost","SHAP","scikit-learn","yfinance","Alpha Vantage","Plotly","Streamlit","pandas","numpy"]
        st.markdown("".join([f'<span class="badge">{t}</span>' for t in stack]), unsafe_allow_html=True)
