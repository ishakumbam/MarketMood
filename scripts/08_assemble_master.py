import pandas as pd
import numpy as np
import yfinance as yf

print("Loading all feature files...")
sentiment = pd.read_csv("data/processed/company_sentiment_features.csv", parse_dates=["earnings_date"])
market    = pd.read_csv("data/processed/market_features.csv", parse_dates=["earnings_date"])
daily_sent= pd.read_csv("data/processed/news_daily_sentiment.csv", parse_dates=["published_date"])

# ── TARGET VARIABLE: 5-day post-earnings return ────────────────────────────
print("\nComputing post-earnings returns (target variable)...")
TICKERS = market["ticker"].unique().tolist()
prices  = yf.download(TICKERS, start="2021-11-01", end="2025-01-01",
                      auto_adjust=True, progress=False)["Close"]

targets = []
for _, row in market.iterrows():
    ticker    = row["ticker"]
    earn_date = row["earnings_date"]
    try:
        stock      = prices[ticker].dropna()
        post       = stock[stock.index > earn_date].iloc[:5]
        pre_close  = stock[stock.index <= earn_date].iloc[-1]
        if len(post) < 5:
            targets.append({"ticker": ticker, "earnings_date": earn_date, "return_5d": np.nan, "target": np.nan})
        else:
            ret = (post.iloc[-1] / pre_close) - 1
            targets.append({"ticker": ticker, "earnings_date": earn_date,
                            "return_5d": round(float(ret), 4),
                            "target": 1 if ret > 0 else 0})
    except:
        targets.append({"ticker": ticker, "earnings_date": earn_date, "return_5d": np.nan, "target": np.nan})

target_df = pd.DataFrame(targets)
print(f"  Target distribution: {target_df['target'].value_counts().to_dict()}")
print(f"  Mean 5d return: {target_df['return_5d'].mean():.3f}")

# ── AI HYPE INDEX (spillover feature) ─────────────────────────────────────
print("\nBuilding AI Hype Index from daily sentiment...")
hype = (daily_sent.groupby("published_date")["daily_sentiment_mean"]
        .mean().reset_index()
        .rename(columns={"daily_sentiment_mean": "ai_hype_index"}))

# For each earnings event: avg hype index over T-7 to T
hype_per_event = []
for _, row in sentiment.iterrows():
    earn = row["earnings_date"]
    window = hype[(hype["published_date"] >= earn - pd.Timedelta(days=7)) &
                  (hype["published_date"] <= earn)]
    hype_per_event.append({
        "ticker":        row["ticker"],
        "earnings_date": earn,
        "ai_hype_index": round(window["ai_hype_index"].mean(), 4) if len(window) > 0 else np.nan
    })
hype_df = pd.DataFrame(hype_per_event)

# ── PEER SENTIMENT (spillover feature) ────────────────────────────────────
PEERS = {
    "NVDA": ["AMD","INTC","QCOM"], "MSFT": ["GOOGL","AMZN","CRM"],
    "GOOGL":["MSFT","META","AMZN"],"META": ["GOOGL","SNAP","AMZN"],
    "AMD":  ["NVDA","INTC","QCOM"],"AMZN": ["MSFT","GOOGL","CRM"],
    "ORCL": ["CRM","MSFT","IBM"],  "CRM":  ["ORCL","MSFT","ADBE"],
    "PLTR": ["IBM","CRM","SNOW"],  "IBM":  ["ORCL","MSFT","CRM"],
    "INTC": ["NVDA","AMD","QCOM"], "QCOM": ["NVDA","AMD","INTC"],
    "ADBE": ["CRM","MSFT","ORCL"],"SNOW": ["CRM","PLTR","ADBE"],
    "TSM":  ["NVDA","AMD","INTC"]
}
sent_lookup = sentiment.set_index(["ticker","earnings_date"])["sentiment_avg"]

peer_rows = []
for _, row in sentiment.iterrows():
    peers = PEERS.get(row["ticker"], [])
    peer_scores = []
    for p in peers:
        key = (p, row["earnings_date"])
        if key in sent_lookup.index:
            peer_scores.append(sent_lookup[key])
    peer_rows.append({
        "ticker":           row["ticker"],
        "earnings_date":    row["earnings_date"],
        "peer_sentiment_avg": round(np.mean(peer_scores), 4) if peer_scores else np.nan
    })
peer_df = pd.DataFrame(peer_rows)

# ── MERGE EVERYTHING ───────────────────────────────────────────────────────
print("\nMerging all features...")
master = (market
    .merge(target_df[["ticker","earnings_date","return_5d","target"]],
           on=["ticker","earnings_date"], how="left")
    .merge(sentiment[["ticker","earnings_date","sentiment_avg","sentiment_std",
                       "sentiment_momentum","mention_volume","pct_positive",
                       "pct_negative","low_coverage"]],
           on=["ticker","earnings_date"], how="left")
    .merge(hype_df,  on=["ticker","earnings_date"], how="left")
    .merge(peer_df,  on=["ticker","earnings_date"], how="left")
)

master["year"] = master["earnings_date"].dt.year
master["earnings_date"] = master["earnings_date"].dt.strftime("%Y-%m-%d")

# Drop events with no target or no sentiment
before = len(master)
master = master.dropna(subset=["target","sentiment_avg"])
print(f"  Dropped {before - len(master)} rows (no target or no sentiment)")
print(f"  Final master dataset: {len(master)} events")

master.to_csv("data/processed/master_features.csv", index=False)

print(f"\n✅ Saved → data/processed/master_features.csv")
print(f"\nColumns: {list(master.columns)}")
print(f"\nTarget split by year:")
print(master.groupby("year")["target"].value_counts().unstack().to_string())
print(f"\nMissing values per column:")
print(master.isnull().sum()[master.isnull().sum() > 0].to_string())
