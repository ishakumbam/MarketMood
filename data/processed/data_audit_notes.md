DATA AUDIT NOTES — Person 2 (NLP Engineer)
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
