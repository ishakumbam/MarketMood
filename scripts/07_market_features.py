import yfinance as yf
import pandas as pd
import numpy as np

print("Loading earnings calendar...")
earnings = pd.read_csv("data/raw/earnings_calendar.csv", parse_dates=["earnings_date"])

SECTOR_ETF = "XLK"
print(f"Downloading sector ETF ({SECTOR_ETF}) prices...")
etf = yf.download(SECTOR_ETF, start="2021-11-01", end="2025-01-01", auto_adjust=True, progress=False)
etf_close = etf["Close"].squeeze()

print("Downloading stock prices for all tickers...")
TICKERS = earnings["ticker"].unique().tolist()
prices = yf.download(TICKERS, start="2021-11-01", end="2025-01-01", auto_adjust=True, progress=False)["Close"]

records = []
skipped = 0

for _, row in earnings.iterrows():
    ticker     = row["ticker"]
    earn_date  = row["earnings_date"]

    try:
        # Get stock price series up to earnings date
        stock = prices[ticker].dropna()
        stock = stock[stock.index <= earn_date]

        # prior_5d_return: cumulative return T-5 to T
        if len(stock) < 6:
            skipped += 1; continue
        ret_5d = (stock.iloc[-1] / stock.iloc[-6]) - 1

        # implied_vol_proxy: realized vol over T-10 to T
        if len(stock) < 11:
            skipped += 1; continue
        daily_rets = stock.iloc[-11:].pct_change().dropna()
        vol = daily_rets.std() * np.sqrt(252)

        # sector_momentum: XLK return T-5 to T
        etf_window = etf_close[etf_close.index <= earn_date].iloc[-6:]
        if len(etf_window) < 2:
            sector_mom = np.nan
        else:
            sector_mom = (etf_window.iloc[-1] / etf_window.iloc[0]) - 1

        records.append({
            "ticker":           ticker,
            "earnings_date":    earn_date.strftime("%Y-%m-%d"),
            "prior_5d_return":  round(float(ret_5d), 4),
            "implied_vol_proxy":round(float(vol), 4),
            "sector_momentum":  round(float(sector_mom), 4),
        })

    except Exception as e:
        skipped += 1

df = pd.DataFrame(records)
df.to_csv("data/processed/market_features.csv", index=False)

print(f"\n✅ Saved {len(df)} events → data/processed/market_features.csv")
print(f"   Skipped: {skipped} events (insufficient price history)")
print(f"\nMarket feature summary:")
print(df[["prior_5d_return","implied_vol_proxy","sector_momentum"]].describe().round(3).to_string())
