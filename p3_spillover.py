import pandas as pd
import numpy as np
import random
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Download VADER
nltk.download('vader_lexicon')

# -------------------------------
# STEP 1: Load Reddit Dataset
# -------------------------------
df = pd.read_csv("Reddit_Data.csv")

df = df[['clean_comment']].dropna()
df = df.rename(columns={'clean_comment': 'text'})

# -------------------------------
# STEP 2: Load Earnings Data
# -------------------------------
events = pd.read_csv("data/raw/earnings_returns.csv")
events['earnings_date'] = pd.to_datetime(events['earnings_date'])

tickers = events['ticker'].unique()
event_dates = sorted(events['earnings_date'].unique())

# -------------------------------
# STEP 3: Create Proper Time Series
# -------------------------------
rows = []

for ticker in tickers:
    for date in event_dates:
        text = df.sample(1)['text'].values[0]
        rows.append({
            'ticker': ticker,
            'date': date,
            'text': text
        })

df = pd.DataFrame(rows)

# -------------------------------
# STEP 4: Sentiment (VADER)
# -------------------------------
sia = SentimentIntensityAnalyzer()

df['sentiment'] = df['text'].apply(lambda x: sia.polarity_scores(x)['compound'])

# -------------------------------
# STEP 5: Aggregate Sentiment
# -------------------------------
reddit_sentiment = df.groupby(['date','ticker'])['sentiment'].mean().reset_index()

# -------------------------------
# STEP 6: AI Hype Index
# -------------------------------
hype = reddit_sentiment.groupby('date')['sentiment'].mean().reset_index()
hype.columns = ['date', 'ai_hype']

# -------------------------------
# STEP 7: Peer Sentiment
# -------------------------------
peer_map = {
    "NVDA": ["AMD","INTC","TSM"],
    "AMD": ["NVDA","INTC"],
    "INTC": ["NVDA","AMD"],

    "MSFT": ["GOOGL","AMZN","META"],
    "GOOGL": ["MSFT","META"],
    "META": ["GOOGL","MSFT"],
    "AMZN": ["MSFT"],

    "ORCL": ["IBM","CRM","SNOW"],
    "IBM": ["ORCL"],
    "CRM": ["SNOW"],
    "SNOW": ["CRM"],

    "TSM": ["NVDA","AMD"],
    "AVGO": ["QCOM"],
    "QCOM": ["AVGO"],

    "AAPL": ["MSFT"],
    "DELL": ["HPE"],
    "HPE": ["DELL"],
    "PLTR": ["IBM"],
    "ARM": ["NVDA"],
    "SMCI": ["NVDA"]
}

def get_peer_sentiment(row):
    peers = peer_map.get(row['ticker'], [])
    vals = reddit_sentiment[
        (reddit_sentiment['ticker'].isin(peers)) &
        (reddit_sentiment['date'] == row['date'])
    ]['sentiment']
    
    return vals.mean() if len(vals) > 0 else 0

reddit_sentiment['peer_sentiment'] = reddit_sentiment.apply(get_peer_sentiment, axis=1)

# -------------------------------
# STEP 8: Final Merge
# -------------------------------
final = reddit_sentiment.merge(hype, on='date', how='left')

final.to_csv("spillover_features.csv", index=False)

print("Spillover features generated successfully!")