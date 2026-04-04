# Data Audit Notes — P1

## Coverage
- Total earnings events: 196
- Events with market features: 196
- Events with return targets: 196

## Feature Leakage Check
- prior_5d_return: uses T-5 to T close prices ✅
- implied_vol_proxy: uses T-10 to T daily returns ✅
- sector_momentum: uses XLK T-5 to T ✅
- target (5d_return): uses T+1 to T+5 — NOT used as feature ✅

## Train/Val/Test Split (time-aware, no shuffling)
- Train (2022): 64 events
- Val (2023): 65 events
- Test (2024): 67 events

## Missing Tickers
- IBM, ORCL, SNOW: timed out during earnings date pull — excluded
- 17 of 20 tickers successfully collected
