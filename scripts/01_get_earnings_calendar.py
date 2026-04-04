import yfinance as yf
import pandas as pd

TICKERS = [
    "NVDA", "MSFT", "GOOGL", "META", "AMD",
    "AMZN", "ORCL", "CRM", "PLTR", "IBM",
    "INTC", "QCOM", "ADBE", "SNOW", "TSM"
]

records = []

for ticker in TICKERS:
    print(f"Fetching earnings dates for {ticker}...")
    try:
        stock = yf.Ticker(ticker)

        # yfinance 1.2.0 — try earnings_dates first
        hist = stock.earnings_dates
        if hist is None or (hasattr(hist, 'empty') and hist.empty):
            print(f"  ⚠️  No earnings_dates for {ticker}, trying get_earnings_dates()...")
            hist = stock.get_earnings_dates(limit=20)

        if hist is None or (hasattr(hist, 'empty') and hist.empty):
            print(f"  ⚠️  No data found for {ticker}, skipping.")
            continue

        hist = hist.reset_index()
        # Normalize column name (first col is the date)
        date_col = hist.columns[0]
        hist[date_col] = pd.to_datetime(hist[date_col], utc=True).dt.tz_localize(None)

        # Filter 2022–2024
        mask = (hist[date_col] >= "2022-01-01") & (hist[date_col] <= "2024-12-31")
        hist = hist[mask]

        for _, row in hist.iterrows():
            records.append({
                "ticker": ticker,
                "earnings_date": pd.to_datetime(row[date_col]).strftime("%Y-%m-%d")
            })
        print(f"  ✅ Found {len(hist)} events")

    except Exception as e:
        print(f"  ❌ Error for {ticker}: {e}")

if not records:
    print("\n❌ No records collected — check errors above.")
else:
    df = pd.DataFrame(records).drop_duplicates()
    df = df.sort_values(["ticker", "earnings_date"]).reset_index(drop=True)
    df.to_csv("data/raw/earnings_calendar.csv", index=False)
    print(f"\n✅ Saved {len(df)} earnings events → data/raw/earnings_calendar.csv")
    print("\nEvents per ticker:")
    print(df.groupby("ticker").size().to_string())
