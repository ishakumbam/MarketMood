import pandas as pd
import numpy as np

# ── Load ───────────────────────────────────────────────────────────────────
features = pd.read_csv("data/processed/company_sentiment_features.csv")
print(f"Events before quality filter: {len(features)}")

# ── Quality flag ───────────────────────────────────────────────────────────
# Events with < 3 articles have unreliable sentiment (single article dominates)
features["low_coverage"] = features["mention_volume"] < 3

low = features[features["low_coverage"]]
print(f"\n⚠️  Low-coverage events (< 3 articles) — sentiment unreliable:")
print(low[["ticker","earnings_date","sentiment_avg","mention_volume"]].to_string(index=False))

# ── Decision: keep all but flag them ──────────────────────────────────────
# We keep all 161 events but add a quality flag so Person 4's model can
# optionally drop or down-weight them. Transparent > silent removal.
print(f"\n✅ Keeping all {len(features)} events but flagging {low['low_coverage'].sum()} low-coverage ones")
print(   "   Person 4 can drop these if needed — documented in data_audit_notes.md")

# ── Add year column (for Person 4's train/val/test split) ─────────────────
features["earnings_date"] = pd.to_datetime(features["earnings_date"])
features["year"] = features["earnings_date"].dt.year
features["earnings_date"] = features["earnings_date"].dt.strftime("%Y-%m-%d")

# ── Add transcript_sentiment placeholder ──────────────────────────────────
# Earnings call transcripts require paid APIs (Seeking Alpha) or complex scraping.
# Marked as NaN — documented as "future improvement" in presentation slide 10.
features["transcript_sentiment"] = np.nan
features["transcript_source"]    = "not_available"

# ── Final column order ─────────────────────────────────────────────────────
final_cols = [
    "ticker", "earnings_date", "year",
    "sentiment_avg", "sentiment_std", "sentiment_momentum",
    "mention_volume", "pct_positive", "pct_negative",
    "days_covered", "low_coverage",
    "transcript_sentiment", "transcript_source"
]
features = features[final_cols]

# ── Save ───────────────────────────────────────────────────────────────────
features.to_csv("data/processed/company_sentiment_features.csv", index=False)
print(f"\n✅ Final file saved → data/processed/company_sentiment_features.csv")

# ── Final summary ──────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  PERSON 2 HANDOFF SUMMARY")
print(f"{'='*55}")
print(f"  File 1: data/processed/news_daily_sentiment.csv")
print(f"          → {pd.read_csv('data/processed/news_daily_sentiment.csv').shape[0]:,} ticker-day rows")
print(f"          → Share with Person 3 for AI Hype Index")
print(f"")
print(f"  File 2: data/processed/company_sentiment_features.csv")
print(f"          → {len(features)} earnings events")
print(f"          → {features['low_coverage'].sum()} low-coverage (flagged)")
print(f"          → {features['year'].value_counts().sort_index().to_dict()} events per year")
print(f"          → Share with Person 4 for model assembly")
print(f"")
print(f"  Features delivered:")
print(f"    ✅ sentiment_avg       (mean FinBERT score over 7-day window)")
print(f"    ✅ sentiment_std       (volatility of sentiment in window)")
print(f"    ✅ sentiment_momentum  (trend slope — improving or worsening?)")
print(f"    ✅ mention_volume      (number of articles)")
print(f"    ✅ pct_positive        (% positive articles)")
print(f"    ✅ pct_negative        (% negative articles)")
print(f"    ✅ days_covered        (days with at least 1 article)")
print(f"    ✅ low_coverage flag   (quality control)")
print(f"    ⏭️  transcript_sentiment → Future improvement (noted on slide 10)")
print(f"{'='*55}")

# ── Write data audit notes ─────────────────────────────────────────────────
audit = """DATA AUDIT NOTES — Person 2 (NLP Engineer)
=============================================
Date: April 2026

DATA SOURCES
- News: Alpha Vantage NEWS_SENTIMENT API (15 tickers, 2022-2024)
- Total articles collected: 11,140
- After deduplication: 11,024
- After filtering to earnings windows (T-7 to T): 1,213

LEAKAGE CONTROLS
✅ All articles filtered to published_date <= earnings_date
✅ Window is strictly T-7 to T (no post-earnings data used)
✅ Verified: 0 articles with published_date > earnings_date

SENTIMENT MODEL
- Model: ProsusAI/finbert (BERT fine-tuned on financial text)
- Score: positive_prob - negative_prob (range: -1 to +1)
- Label thresholds: positive > 0.1, negative < -0.1, else neutral

COVERAGE
- 161 of 180 earnings events have news coverage (89.4%)
- 19 events missing: SNOW (9), PLTR (4), AMZN (2), MSFT (2), TSM (2)
- 15 events flagged low-coverage (< 3 articles) — sentiment less reliable

KNOWN LIMITATIONS
- Transcript sentiment not available (requires paid API) — future improvement
- SNOW and PLTR have sparse news coverage
- Alpha Vantage free tier capped at 1000 articles/ticker (may miss older articles)
"""
with open("data/processed/data_audit_notes.md", "w") as f:
    f.write(audit)
print(f"\n✅ Audit notes saved → data/processed/data_audit_notes.md")
