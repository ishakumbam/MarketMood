import pandas as pd
import re

# ── Load data ──────────────────────────────────────────────────────────────
print("Loading data...")
news = pd.read_csv("data/raw/news_raw.csv", parse_dates=["published_date"])
earnings = pd.read_csv("data/raw/earnings_calendar.csv", parse_dates=["earnings_date"])

print(f"  News articles loaded:    {len(news):,}")
print(f"  Earnings events loaded:  {len(earnings):,}")

# ── Text cleaning ──────────────────────────────────────────────────────────
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove URLs
    text = re.sub(r"\s+", " ", text).strip()        # collapse whitespace
    return text

print("\nCleaning text...")
news["title_clean"]   = news["title"].apply(clean_text)
news["summary_clean"] = news["summary"].apply(clean_text)
news["text"] = news["title_clean"] + ". " + news["summary_clean"]
news["text"] = news["text"].str.strip(". ")

# Drop rows with very short text (< 30 chars — useless for sentiment)
before = len(news)
news = news[news["text"].str.len() >= 30].copy()
print(f"  Removed {before - len(news):,} articles with too-short text")

# ── Deduplicate on title ───────────────────────────────────────────────────
before = len(news)
news = news.drop_duplicates(subset=["ticker", "title_clean"]).copy()
print(f"  Removed {before - len(news):,} duplicate articles")

# ── Filter to earnings windows (T-7 to T) ─────────────────────────────────
print("\nFiltering to earnings windows (T-7 to T)...")

records = []
for _, event in earnings.iterrows():
    ticker       = event["ticker"]
    earn_date    = event["earnings_date"]
    window_start = earn_date - pd.Timedelta(days=7)

    mask = (
        (news["ticker"] == ticker) &
        (news["published_date"] >= window_start) &
        (news["published_date"] <= earn_date)      # ← leakage control: never after T
    )
    window_articles = news[mask].copy()
    window_articles["earnings_date"]  = earn_date
    window_articles["window_start"]   = window_start
    window_articles["days_before"]    = (earn_date - window_articles["published_date"]).dt.days
    records.append(window_articles)

filtered = pd.concat(records, ignore_index=True)

# ── Summary ────────────────────────────────────────────────────────────────
print(f"\n✅ Articles in earnings windows: {len(filtered):,}")
print(f"   (from {len(news):,} total articles)\n")

coverage = filtered.groupby("ticker").agg(
    events_with_news=("earnings_date", "nunique"),
    total_articles=("title", "count")
).reset_index()
total_events = earnings.groupby("ticker").size().reset_index(name="total_events")
coverage = coverage.merge(total_events, on="ticker")
coverage["events_missing_news"] = coverage["total_events"] - coverage["events_with_news"]
print(coverage.to_string(index=False))

# ── Save ───────────────────────────────────────────────────────────────────
filtered.to_csv("data/processed/news_filtered.csv", index=False)
print(f"\n✅ Saved to data/processed/news_filtered.csv")

# ── Leakage check ──────────────────────────────────────────────────────────
violations = filtered[filtered["published_date"] > filtered["earnings_date"]]
if len(violations) == 0:
    print("✅ Leakage check PASSED — no articles dated after earnings date")
else:
    print(f"❌ LEAKAGE WARNING — {len(violations)} articles dated AFTER earnings date!")
    print(violations[["ticker","published_date","earnings_date"]].head())
