from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


REPO_ROOT = Path(__file__).resolve().parent
FINAL_DATA_PATH = REPO_ROOT / "data" / "final" / "master_features.csv"
MOCK_DATA_PATH = REPO_ROOT / "data" / "mock" / "mock_master_features.csv"
MODELS_DIR = REPO_ROOT / "models"
OUTPUTS_DIR = REPO_ROOT / "outputs"
BASELINE_MODEL_PATH = MODELS_DIR / "model_baseline.pkl"
XGB_MODEL_PATH = MODELS_DIR / "model_xgb.pkl"
RESULTS_PATH = OUTPUTS_DIR / "results_table.csv"
BASELINE_IMPORTANCE_PATH = OUTPUTS_DIR / "baseline_feature_importance.csv"
SHAP_VALUES_PATH = OUTPUTS_DIR / "shap_values.csv"

FEATURE_COLUMNS = [
    "ai_hype_index",
    "sentiment_avg",
    "sentiment_momentum",
    "mention_volume",
    "peer_sentiment_avg",
    "prior_5d_return",
    "implied_vol_proxy",
    "sector_momentum",
]
TARGET_COLUMN = "target"


def load_dataset() -> pd.DataFrame:
    data_path = FINAL_DATA_PATH if FINAL_DATA_PATH.exists() else MOCK_DATA_PATH
    source_name = "real master_features.csv" if data_path == FINAL_DATA_PATH else "mock_master_features.csv"
    print(f"Using dataset source: {source_name} ({data_path.relative_to(REPO_ROOT)})")

    df = pd.read_csv(data_path)
    df["event_date"] = pd.to_datetime(df["event_date"])
    if "ai_hype_index" not in df.columns and "ai_hype" in df.columns:
        df["ai_hype_index"] = df["ai_hype"]
    if "ai_hype_index" not in df.columns:
        df["ai_hype_index"] = pd.NA
    if "peer_sentiment_avg" not in df.columns and "peer_sentiment" in df.columns:
        df["peer_sentiment_avg"] = df["peer_sentiment"]
    if "peer_sentiment_avg" not in df.columns:
        df["peer_sentiment_avg"] = pd.NA
    if "company_sentiment" not in df.columns and "transcript_sentiment" in df.columns:
        df["company_sentiment"] = df["transcript_sentiment"].fillna(df.get("sentiment_avg"))
    if "company_sentiment" not in df.columns and "sentiment_avg" in df.columns:
        df["company_sentiment"] = df["sentiment_avg"]
    if "implied_vol_proxy" not in df.columns and "volatility_proxy" in df.columns:
        df["implied_vol_proxy"] = df["volatility_proxy"]

    missing_features = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_features:
        missing_text = ", ".join(missing_features)
        raise ValueError(f"Dataset is missing required feature columns: {missing_text}")

    missing_target = TARGET_COLUMN not in df.columns
    if missing_target:
        raise ValueError(f"Dataset is missing required target column: {TARGET_COLUMN}")

    return df.sort_values("event_date").reset_index(drop=True)


def split_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    target_split = max(int(len(df) * 0.8), 1)
    candidate_splits = range(1, len(df))

    valid_splits = [
        split_index
        for split_index in candidate_splits
        if df.loc[: split_index - 1, TARGET_COLUMN].nunique() > 1
        and df.loc[split_index:, TARGET_COLUMN].nunique() > 1
    ]

    if valid_splits:
        split_index = min(valid_splits, key=lambda split: abs(split - target_split))
        X_train = df.loc[: split_index - 1, FEATURE_COLUMNS]
        X_test = df.loc[split_index:, FEATURE_COLUMNS]
        y_train = df.loc[: split_index - 1, TARGET_COLUMN]
        y_test = df.loc[split_index:, TARGET_COLUMN]
        return X_train, X_test, y_train, y_test

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )


def build_baseline_model() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[("numeric", numeric_transformer, FEATURE_COLUMNS)]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def build_xgb_model() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="mean"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[("numeric", numeric_transformer, FEATURE_COLUMNS)]
    )

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "AUC": roc_auc_score(y_test, probabilities),
        "F1": f1_score(y_test, predictions, zero_division=0),
    }


def save_model(model: Pipeline, path: Path) -> None:
    with path.open("wb") as file:
        pickle.dump(model, file)


def save_baseline_feature_importance(model: Pipeline) -> None:
    coefficients = model.named_steps["model"].coef_[0]
    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "coefficient": coefficients,
            "abs_coefficient": pd.Series(coefficients).abs(),
        }
    ).sort_values("abs_coefficient", ascending=False)
    importance_df.to_csv(BASELINE_IMPORTANCE_PATH, index=False)


def save_shap_summary(model: Pipeline, X_reference: pd.DataFrame) -> None:
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    transformed_reference = preprocessor.transform(X_reference)
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(transformed_reference)

    if isinstance(shap_values, list):
        shap_array = shap_values[1]
    else:
        shap_array = shap_values

    shap_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "mean_abs_shap": np.abs(shap_array).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(SHAP_VALUES_PATH, index=False)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)

    baseline_model = build_baseline_model()
    baseline_model.fit(X_train, y_train)
    save_model(baseline_model, BASELINE_MODEL_PATH)
    save_baseline_feature_importance(baseline_model)

    xgb_model = build_xgb_model()
    xgb_model.fit(X_train, y_train)
    save_model(xgb_model, XGB_MODEL_PATH)
    save_shap_summary(xgb_model, X_train)

    results_df = pd.DataFrame(
        [
            {"Model": "Baseline Logistic Regression", **evaluate_model(baseline_model, X_test, y_test)},
            {"Model": "XGBoost", **evaluate_model(xgb_model, X_test, y_test)},
        ]
    )
    results_df.to_csv(RESULTS_PATH, index=False)

    print(f"Saved baseline model to {BASELINE_MODEL_PATH}")
    print(f"Saved XGBoost model to {XGB_MODEL_PATH}")
    print(f"Saved metrics to {RESULTS_PATH}")
    print(f"Saved baseline feature importance to {BASELINE_IMPORTANCE_PATH}")
    print(f"Saved SHAP summary to {SHAP_VALUES_PATH}")


if __name__ == "__main__":
    main()
