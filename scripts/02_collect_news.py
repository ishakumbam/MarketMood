import requests
import pandas as pd
import time
import sys
sys.path.insert(0, ".")
from config import ALPHA_VANTAGE_KEY

TICKERS = [
    "NVDA", "MSFT", "GOOGL", "META", "AMD",
    "AMZN", "ORCL", "CRM", "PLTR", "IBM",
    "INTC", "QCOM", "ADBE", "SNOW", "TSM"
]

BASE_URL = "https://www.alphavantage.co/query"
all_articles = []

for i, ticker in enumerate(TICKERS):
    print(f"[{i+1}/{len(TICKERS)}] Fetching news for {ticker}...")
    params = {
        "function":  "NEWS_SENTIMENT",
        "tickers":   ticker,
        "time_from": "20220101T0000",
        "time_to":   "20241231T2359",
        "limit":     1000,
        "sort":      "RELEVANCE",
        "apikey":    ALPHA_VANTAGE_KEY
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=30)
        data = resp.json()
    except Exception as e:
        print(f"  ❌ Request failed: {e}")
        continue

    if "feed" not in data:
        print(f"  ⚠️  No articles — API response: {list(data.keys())}")
        continue

    articles = data["feed"]
    print(f"  ✅ {len(articles)} articles found")

    for art in articles:
        # Pull the ticker-specific sentiment score if available
        ticker_score = None
        for ts in art.get("ticker_sentiment", []):
            if ts.get("ticker") == ticker:
                ticker_score = float(ts.get("ticker_sentiment_score", 0))
                break

        # Parse date: Alpha Vantage format = "20220115T120000"
        raw_date = art.get("time_published", "")
        try:
            pub_date = pd.to_datetime(raw_date, format="%Y%m%dT%H%M%S").strftime("%Y-%m-%d")
        except:
            pub_date = None

        all_articles.append({
            "ticker":                  ticker,
            "published_date":          pub_date,
            "published_raw":           raw_date,
            "title":                   art.get("title", ""),
            "summary":                 art.get("summary", ""),
            "source":                  art.get("source", ""),
            "url":                     art.get("url", ""),
            "overall_sentiment_score": float(art.get("overall_sentiment_score", 0)),
            "overall_sentiment_label": art.get("overall_sentiment_label", ""),
            "ticker_sentiment_score":  ticker_score,
        })

    # Respect rate limit: 5 requests/min on free tier
    if i < len(TICKERS) - 1:
        print(f"  ⏳ Waiting 13 seconds (rate limit)...")
        time.sleep(13)

df = pd.DataFrame(all_articles)
df.to_csv("data/raw/news_raw.csv", index=False)

print(f"\n✅ Done! Saved {len(df)} articles to data/raw/news_raw.csv")
print(f"\nArticles per ticker:")
print(df.groupby("ticker").size().sort_values(ascending=False).to_string())
print(f"\nDate range: {df['published_date'].min()} → {df['published_date'].max()}")
