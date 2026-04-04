import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ── Load filtered articles ─────────────────────────────────────────────────
print("Loading filtered articles...")
df = pd.read_csv("data/processed/news_filtered.csv")
print(f"  {len(df):,} articles to score\n")

# ── Load FinBERT directly (no pipeline) ───────────────────────────────────
print("Loading FinBERT model...")
MODEL_NAME = "ProsusAI/finbert"
tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)
model      = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

# Print the label mapping so we know which index = which sentiment
print(f"  Label mapping: {model.config.id2label}")
print("  ✅ FinBERT ready!\n")

# ── Score in batches ───────────────────────────────────────────────────────
BATCH_SIZE = 16
texts  = df["text"].fillna("").tolist()
results = []

print(f"Scoring {len(texts):,} articles in batches of {BATCH_SIZE}...")
for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="FinBERT"):
    batch = texts[i : i + BATCH_SIZE]
    try:
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        with torch.no_grad():
            logits = model(**encoded).logits
        probs = F.softmax(logits, dim=-1).numpy()

        for row in probs:
            # Build dict from model's own label mapping
            label_map = model.config.id2label
            score_dict = {label_map[j]: float(row[j]) for j in range(len(row))}
            pos = score_dict.get("positive", 0)
            neg = score_dict.get("negative", 0)
            neu = score_dict.get("neutral",  0)
            sentiment = pos - neg
            results.append({
                "finbert_positive": round(pos, 4),
                "finbert_negative": round(neg, 4),
                "finbert_neutral":  round(neu, 4),
                "finbert_score":    round(sentiment, 4),
                "finbert_label":    "positive" if sentiment > 0.1
                                    else "negative" if sentiment < -0.1
                                    else "neutral"
            })
    except Exception as e:
        print(f"\n  ❌ Batch {i} error: {e}")
        for _ in batch:
            results.append({
                "finbert_positive": 0.33, "finbert_negative": 0.33,
                "finbert_neutral": 0.34,  "finbert_score": 0.0,
                "finbert_label": "neutral"
            })

# ── Merge & save ───────────────────────────────────────────────────────────
scores_df = pd.DataFrame(results)
df = pd.concat([df.reset_index(drop=True), scores_df], axis=1)
df.to_csv("data/processed/news_scored.csv", index=False)

# ── Summary ────────────────────────────────────────────────────────────────
print(f"\n✅ Saved {len(df):,} scored articles → data/processed/news_scored.csv")
print(f"\nSentiment label distribution:")
print(df["finbert_label"].value_counts().to_string())
print(f"\nMean FinBERT score by ticker (higher = more positive):")
print(df.groupby("ticker")["finbert_score"].mean().round(3)
        .sort_values(ascending=False).to_string())
print(f"\nSample scores (first 5 rows):")
print(df[["ticker","published_date","finbert_score","finbert_label","text"]]
        .head().to_string(max_colwidth=60))
