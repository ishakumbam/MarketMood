# MarketMood

MarketMood predicts how a stock will react to its next earnings call by combining financial news sentiment, social media chatter, and historical price behavior into a single machine learning pipeline. It's deployed as a live Streamlit dashboard.

**Live app:** [marketmood.streamlit.app](https://marketmood.streamlit.app/)

## What it does

Public companies move sharply after earnings, and a large part of that move is driven by sentiment rather than the numbers alone. MarketMood pulls together three signal sources for a set of large-cap tickers (NVDA, MSFT, GOOGL, META, AMD, and others) and trains models to classify the post-earnings price reaction:

- **News sentiment** — headlines around each earnings event are scored with FinBERT, a transformer model fine-tuned for financial text.
- **Social sentiment and spillover** — Reddit and Twitter discussion is scored with VADER and checked for cross-ticker spillover effects (does hype in one stock bleed into another).
- **Market features** — historical price action, sector performance, and volatility around each earnings date.

These three feature sets are assembled into one master dataset and fed into logistic regression and XGBoost classifiers, with SHAP used to explain which features actually drive each prediction.

## Dashboard

The Streamlit app has four views:

- **Sentiment Overview** — aggregate sentiment trends across tracked tickers
- **Company Analysis** — per-ticker drill-down of news and social sentiment leading into an earnings event
- **Model Results** — classifier performance, confusion matrices, and SHAP feature importance
- **Methodology** — how the pipeline and models work

## Pipeline

```
scripts/
├── 01_get_earnings_calendar.py     # pull upcoming/past earnings dates (yfinance)
├── 02_collect_news.py              # gather news articles per ticker
├── 03_filter_and_preprocess.py     # clean and filter article text
├── 04_finbert_inference.py         # score articles with FinBERT
├── 05_aggregate_features.py        # roll up sentiment into per-event features
├── 06_finalize_sentiment_features.py
├── 07_market_features.py           # price/volatility/sector features
├── 08_assemble_master.py           # join all feature sets into one dataset
├── 09_train_models.py              # baseline model training
├── 10_enhanced_lr.py                # tuned logistic regression
└── 11_final_models.py              # final model selection

p3_spillover.py                     # Reddit/Twitter sentiment + cross-ticker spillover (VADER)
app.py                               # Streamlit dashboard
```

## Tech stack

| Layer | Technology |
|---|---|
| Data collection | yfinance, NewsAPI, PRAW (Reddit) |
| NLP | FinBERT (transformers, torch), VADER |
| Modeling | scikit-learn, XGBoost, SHAP |
| Dashboard | Streamlit, Plotly |

## Running locally

```bash
pip install -r requirements.txt

# rebuild the feature pipeline (optional — processed data is already included)
python scripts/01_get_earnings_calendar.py
python scripts/02_collect_news.py
python scripts/03_filter_and_preprocess.py
python scripts/04_finbert_inference.py
python scripts/05_aggregate_features.py
python scripts/06_finalize_sentiment_features.py
python scripts/07_market_features.py
python scripts/08_assemble_master.py
python scripts/09_train_models.py

# launch the dashboard
streamlit run app.py
```

## Team

Built as a group project across four workstreams: data collection, NLP sentiment pipeline, spillover analysis, and modeling/dashboard.
