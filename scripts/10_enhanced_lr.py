import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("data/processed/master_features.csv")
df["sentiment_std"]  = df["sentiment_std"].fillna(0)
df["ai_hype_index"]  = df["ai_hype_index"].fillna(df["ai_hype_index"].mean())

train = df[df["year"] == 2022]
val   = df[df["year"] == 2023]
test  = df[df["year"] == 2024]
y_train, y_val, y_test = train["target"], val["target"], test["target"]

BASELINE   = ["prior_5d_return","implied_vol_proxy","sector_momentum"]
SENTIMENT  = ["prior_5d_return","implied_vol_proxy","sector_momentum",
              "sentiment_avg","sentiment_momentum","pct_positive","pct_negative"]
SPILLOVER  = ["prior_5d_return","implied_vol_proxy","sector_momentum",
              "sentiment_avg","sentiment_momentum","pct_positive","pct_negative",
              "ai_hype_index"]

results = []
print("=" * 60)
print("LOGISTIC REGRESSION — THREE FEATURE SETS (test set)")
print("=" * 60)

for name, feats in [("Baseline (market only)", BASELINE),
                    ("+ Sentiment features",   SENTIMENT),
                    ("+ AI Hype Index",         SPILLOVER)]:
    scaler  = StandardScaler()
    X_tr    = scaler.fit_transform(train[feats])
    X_te    = scaler.transform(test[feats])
    # Tune C on val set
    best_auc, best_model = 0, None
    for C in [0.01, 0.1, 0.5, 1.0, 2.0]:
        m = LogisticRegression(C=C, random_state=42, max_iter=1000)
        m.fit(X_tr, y_train)
        a = roc_auc_score(y_val, m.predict_proba(scaler.transform(val[feats]))[:,1])
        if a > best_auc:
            best_auc, best_model = a, m

    y_pred = best_model.predict(X_te)
    y_prob = best_model.predict_proba(X_te)[:,1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    f1  = f1_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred)

    print(f"\n  {name}:")
    print(f"    Accuracy : {acc:.3f}")
    print(f"    ROC-AUC  : {auc:.3f}")
    print(f"    F1-Score : {f1:.3f}")
    print(f"    Confusion: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")
    results.append({"model": name, "accuracy": round(acc,3),
                    "auc": round(auc,3), "f1": round(f1,3)})

results_df = pd.DataFrame(results)
results_df.to_csv("data/processed/results_table.csv", index=False)

print(f"\n{'='*60}")
print("  FINAL COMPARISON TABLE")
print(f"{'='*60}")
print(results_df.to_string(index=False))

b_auc = results[0]["auc"]
s_auc = results[1]["auc"]
h_auc = results[2]["auc"]
print(f"\n  Sentiment lift over baseline:       {s_auc - b_auc:+.3f} AUC")
print(f"  AI Hype Index lift over sentiment:  {h_auc - s_auc:+.3f} AUC")
print(f"  Total lift (baseline → spillover):  {h_auc - b_auc:+.3f} AUC")
