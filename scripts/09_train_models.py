import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings("ignore")

# ── Load master dataset ────────────────────────────────────────────────────
print("Loading master features...")
df = pd.read_csv("data/processed/master_features.csv")
print(f"  {len(df)} events  |  target balance: {df['target'].value_counts().to_dict()}\n")

# ── Impute missing values ──────────────────────────────────────────────────
df["sentiment_std"] = df["sentiment_std"].fillna(0)
df["ai_hype_index"] = df["ai_hype_index"].fillna(df["ai_hype_index"].mean())

# ── Feature sets ──────────────────────────────────────────────────────────
BASELINE_FEATURES = [
    "prior_5d_return", "implied_vol_proxy", "sector_momentum"
]
ENHANCED_FEATURES = [
    "prior_5d_return", "implied_vol_proxy", "sector_momentum",
    "sentiment_avg", "sentiment_std", "sentiment_momentum",
    "mention_volume", "pct_positive", "pct_negative",
    "ai_hype_index"
]
TARGET = "target"

# ── Time-aware train / val / test split ───────────────────────────────────
train = df[df["year"] == 2022]
val   = df[df["year"] == 2023]
test  = df[df["year"] == 2024]
print(f"Split — Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")
print(f"  (2022=train, 2023=val, 2024=test — no shuffling, no leakage)\n")

def evaluate(name, y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    f1  = f1_score(y_true, y_pred)
    cm  = confusion_matrix(y_true, y_pred)
    print(f"  {name}:")
    print(f"    Accuracy : {acc:.3f}")
    print(f"    ROC-AUC  : {auc:.3f}")
    print(f"    F1-Score : {f1:.3f}")
    print(f"    Confusion: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")
    return {"model": name, "accuracy": round(acc,3), "auc": round(auc,3), "f1": round(f1,3)}

results = []

# ══════════════════════════════════════════════════════════════════════════
# MODEL 1 — BASELINE: Logistic Regression (market features only)
# ══════════════════════════════════════════════════════════════════════════
print("=" * 55)
print("MODEL 1: Baseline — Logistic Regression (market only)")
print("=" * 55)

X_train_b = train[BASELINE_FEATURES]
X_val_b   = val[BASELINE_FEATURES]
X_test_b  = test[BASELINE_FEATURES]
y_train   = train[TARGET]
y_val     = val[TARGET]
y_test    = test[TARGET]

scaler = StandardScaler()
X_train_b_s = scaler.fit_transform(X_train_b)
X_val_b_s   = scaler.transform(X_val_b)
X_test_b_s  = scaler.transform(X_test_b)

lr = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
lr.fit(X_train_b_s, y_train)

print("\nValidation set:")
r = evaluate("Baseline LR (val)",  y_val,  lr.predict(X_val_b_s),  lr.predict_proba(X_val_b_s)[:,1])
print("\nTest set:")
r = evaluate("Baseline LR (test)", y_test, lr.predict(X_test_b_s), lr.predict_proba(X_test_b_s)[:,1])
results.append(r)

# ══════════════════════════════════════════════════════════════════════════
# MODEL 2 — ENHANCED: XGBoost (market + sentiment + spillover)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("MODEL 2: Enhanced — XGBoost (all features)")
print("=" * 55)

X_train_e = train[ENHANCED_FEATURES]
X_val_e   = val[ENHANCED_FEATURES]
X_test_e  = test[ENHANCED_FEATURES]

# Tune on val set
best_auc, best_params, best_model = 0, {}, None
for depth in [2, 3, 4]:
    for n in [50, 100, 150]:
        m = xgb.XGBClassifier(
            max_depth=depth, n_estimators=n,
            learning_rate=0.05, subsample=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, verbosity=0
        )
        m.fit(X_train_e, y_train)
        auc = roc_auc_score(y_val, m.predict_proba(X_val_e)[:,1])
        if auc > best_auc:
            best_auc, best_params, best_model = auc, {"depth": depth, "n": n}, m

print(f"\nBest params (val AUC={best_auc:.3f}): {best_params}")
print("\nValidation set:")
evaluate("Enhanced XGB (val)",  y_val,  best_model.predict(X_val_e),  best_model.predict_proba(X_val_e)[:,1])
print("\nTest set:")
r = evaluate("Enhanced XGB (test)", y_test, best_model.predict(X_test_e), best_model.predict_proba(X_test_e)[:,1])
results.append(r)

# ── SHAP feature importance ────────────────────────────────────────────────
print("\n" + "=" * 55)
print("SHAP Feature Importance (test set)")
print("=" * 55)
explainer   = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test_e)
mean_shap   = pd.Series(
    np.abs(shap_values).mean(axis=0),
    index=ENHANCED_FEATURES
).sort_values(ascending=False)
print("\nFeature importance (mean |SHAP|):")
print(mean_shap.round(4).to_string())

# ── Save everything ────────────────────────────────────────────────────────
results_df = pd.DataFrame(results)
results_df.to_csv("data/processed/results_table.csv", index=False)
mean_shap.reset_index().rename(columns={"index":"feature", 0:"mean_shap"})\
         .to_csv("data/processed/shap_values.csv", index=False)

print(f"\n✅ Results saved → data/processed/results_table.csv")
print(f"✅ SHAP saved    → data/processed/shap_values.csv")

print(f"\n{'='*55}")
print(f"  MODEL COMPARISON SUMMARY")
print(f"{'='*55}")
print(results_df.to_string(index=False))
sentiment_lift = results[1]["auc"] - results[0]["auc"]
print(f"\n  Sentiment lift over baseline (AUC): {sentiment_lift:+.3f}")
if sentiment_lift > 0:
    print("  ✅ Sentiment features ADD predictive value!")
else:
    print("  ⚠️  Baseline competitive — interesting finding to discuss!")
