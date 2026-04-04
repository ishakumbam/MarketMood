import pandas as pd
import numpy as np
from scipy import stats

# ── Load data ──────────────────────────────────────────────────────────────
print("Loading scored articles...")
df = pd.read_csv("data/processed/news_scored.csv", parse_dates=["published_date", "earnings_date"])
print(f"  {len(df):,} scored articles\n")

# ══════════════════════════════════════════════════════════════════════════
# OUTPUT 1: Daily sentiment per ticker
# (shared with Person 3 for AI Hype Index construction)
# ══════════════════════════════════════════════════════════════════════════
print("Building daily sentiment table (for P3's AI Hype Index)...")
daily = (
    df.groupby(["ticker", "published_date"])
    .agg(
        daily_sentiment_mean = ("finbert_score", "mean"),
        daily_sentiment_std  = ("finbert_score", "std"),
        daily_article_count  = ("finbert_score", "count"),
    )
    .reset_index()
)
daily.to_csv("data/processed/news_daily_sentiment.csv", index=False)
print(f"  ✅ Saved {len(daily):,} ticker-day rows → data/processed/news_daily_sentiment.csv")

# ══════════════════════════════════════════════════════════════════════════
# OUTPUT 2: Per-earnings-event features
# ══════════════════════════════════════════════════════════════════════════
print("\nComputing per-earnings-event features...")

def compute_momentum(scores_series):
    """Linear slope of sentiment over the window (positive = improving trend)."""
    scores = scores_series.dropna().values
    if len(scores) < 2:
        return 0.0
    x = np.arange(len(scores))
    slope, _, _, _, _ = stats.linregress(x, scores)
    return round(slope, 4)

events = []
for (ticker, earn_date), group in df.groupby(["ticker", "earnings_date"]):

    # Daily means within the window (for momentum calc)
    daily_means = (
        group.groupby("published_date")["finbert_score"]
        .mean()
        .sort_index()
    )

    sentiment_avg      = round(group["finbert_score"].mean(), 4)
    sentiment_std      = round(group["finbert_score"].std(), 4)
    sentiment_momentum = compute_momentum(daily_means)
    mention_volume     = len(group)
    pct_positive       = round((group["finbert_label"] == "positive").mean(), 3)
    pct_negative       = round((group["finbert_label"] == "negative").mean(), 3)
    days_covered       = group["published_date"].nunique()

    events.append({
        "ticker":              ticker,
        "earnings_date":       earn_date.strftime("%Y-%m-%d"),
        "sentiment_avg":       sentiment_avg,
        "sentiment_std":       sentiment_std,
        "sentiment_momentum":  sentiment_momentum,
        "mention_volume":      mention_volume,
        "pct_positive":        pct_positive,
        "pct_negative":        pct_negative,
        "days_covered":        days_covered,
    })

features = pd.DataFrame(events).sort_values(["ticker", "earnings_date"]).reset_index(drop=True)
features.to_csv("data/processed/company_sentiment_features.csv", index=False)

# ── Summary ────────────────────────────────────────────────────────────────
print(f"\n✅ Saved {len(features)} earnings events → data/processed/company_sentiment_features.csv")
print(f"\nFeature summary:")
print(features[["sentiment_avg","sentiment_momentum","mention_volume","pct_positive","pct_negative"]].describe().round(3).to_string())

print(f"\nTop 5 most positive earnings windows:")
top5 = features.nlargest(5, "sentiment_avg")[["ticker","earnings_date","sentiment_avg","mention_volume","pct_positive"]]
print(top5.to_string(index=False))

print(f"\nTop 5 most negative earnings windows:")
bot5 = features.nsmallest(5, "sentiment_avg")[["ticker","earnings_date","sentiment_avg","mention_volume","pct_negative"]]
print(bot5.to_string(index=False))

print(f"\nEvents with NO news coverage (will need to be dropped or imputed):")
earnings_cal = pd.read_csv("data/raw/earnings_calendar.csv")
covered_pairs = set(zip(features["ticker"], features["earnings_date"]))
earnings_cal["pair"] = list(zip(earnings_cal["ticker"], earnings_cal["earnings_date"]))
missing = earnings_cal[~earnings_cal["pair"].isin(covered_pairs)][["ticker","earnings_date"]]
print(f"  {len(missing)} events missing news coverage")
if len(missing) > 0:
    print(missing.to_string(index=False))
