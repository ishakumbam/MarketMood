from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent
MARKET_PATH = REPO_ROOT / "data" / "features" / "market_features.csv"
COMPANY_PATH = REPO_ROOT / "data" / "processed" / "company_sentiment_features.csv"
SPILLOVER_PATH = REPO_ROOT / "data" / "features" / "spillover_features.csv"
RETURNS_PATH = REPO_ROOT / "data" / "raw" / "earnings_returns.csv"
OUTPUT_PATH = REPO_ROOT / "data" / "final" / "master_features.csv"

REQUIRED_FILES = {
    "market_features": MARKET_PATH,
    "company_sentiment_features": COMPANY_PATH,
    "earnings_returns": RETURNS_PATH,
}

DATE_COLUMN_CANDIDATES = ("event_date", "earnings_date", "date")
SPILLOVER_LOOKBACK_DAYS = 30


def require_files() -> None:
    missing_files = [str(path.relative_to(REPO_ROOT)) for path in REQUIRED_FILES.values() if not path.exists()]
    if missing_files:
        missing_text = ", ".join(missing_files)
        raise FileNotFoundError(f"Missing required input file(s): {missing_text}")


def normalize_columns(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [column.strip() for column in normalized.columns]
    normalized.columns = [
        "ticker" if column.lower() == "ticker" else column
        for column in normalized.columns
    ]

    date_columns = [column for column in normalized.columns if column in DATE_COLUMN_CANDIDATES]
    if len(date_columns) != 1:
        raise ValueError(
            f"{dataset_name} must contain exactly one date column from {DATE_COLUMN_CANDIDATES}, "
            f"found: {date_columns}"
        )

    date_column = date_columns[0]
    normalized = normalized.rename(columns={date_column: "event_date"})

    required_columns = {"ticker", "event_date"}
    missing_columns = required_columns - set(normalized.columns)
    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(f"{dataset_name} is missing required column(s): {missing_text}")

    normalized["ticker"] = normalized["ticker"].astype(str).str.strip().str.upper()
    normalized["event_date"] = pd.to_datetime(normalized["event_date"], errors="raise").dt.normalize()
    return normalized


def load_dataset(dataset_name: str, path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    normalized = normalize_columns(df, dataset_name)
    print(f"Loaded {dataset_name}: {path.relative_to(REPO_ROOT)} ({len(normalized)} rows)")
    return normalized


def merge_required_datasets(
    market_df: pd.DataFrame,
    company_df: pd.DataFrame,
    returns_df: pd.DataFrame,
) -> pd.DataFrame:
    merged = market_df.merge(
        company_df,
        on=["ticker", "event_date"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_company"),
    )
    print(f"Rows after market + company merge: {len(merged)}")

    merged = merged.merge(
        returns_df,
        on=["ticker", "event_date"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_returns"),
    )
    print(f"Rows after adding returns: {len(merged)}")
    return merged


def try_merge_spillover(master_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    if not SPILLOVER_PATH.exists():
        return master_df, "spillover_features.csv not found; created master_features.csv without spillover columns."

    spillover_df = load_dataset("spillover_features", SPILLOVER_PATH)
    spillover_df = spillover_df.rename(
        columns={
            "peer_sentiment": "peer_sentiment_avg",
            "ai_hype": "ai_hype_index",
        }
    )
    spillover_subset = spillover_df[["ticker", "event_date", "peer_sentiment_avg", "ai_hype_index"]].copy()
    merged_groups = []

    for ticker, master_group in master_df.groupby("ticker", sort=False):
        master_group = master_group.sort_values("event_date").reset_index(drop=True)
        spillover_group = spillover_subset[spillover_subset["ticker"] == ticker].sort_values("event_date").reset_index(drop=True)

        if spillover_group.empty:
            master_group["peer_sentiment_avg"] = pd.NA
            master_group["ai_hype_index"] = pd.NA
            merged_groups.append(master_group)
            continue

        merged_group = pd.merge_asof(
            master_group,
            spillover_group[["event_date", "peer_sentiment_avg", "ai_hype_index"]],
            on="event_date",
            direction="backward",
            tolerance=pd.Timedelta(days=SPILLOVER_LOOKBACK_DAYS),
        )
        merged_groups.append(merged_group)

    merged = pd.concat(merged_groups, ignore_index=True)

    matched_rows = merged["ai_hype_index"].notna().sum()
    if matched_rows == 0:
        return (
            master_df,
            "spillover_features.csv had no usable same-ticker rows within 30 days before earnings events; "
            "created master_features.csv without spillover values.",
        )

    message = (
        f"spillover_features.csv merged with backward same-ticker matching inside a "
        f"{SPILLOVER_LOOKBACK_DAYS}-day window; populated spillover values for {matched_rows} of {len(merged)} rows."
    )
    return merged, message


def align_output_schema(master_df: pd.DataFrame) -> pd.DataFrame:
    aligned = master_df.copy()

    if "company_sentiment" not in aligned.columns:
        if "transcript_sentiment" in aligned.columns:
            aligned["company_sentiment"] = aligned["transcript_sentiment"].fillna(aligned["sentiment_avg"])
        else:
            aligned["company_sentiment"] = aligned["sentiment_avg"]

    if "ai_hype_index" not in aligned.columns:
        aligned["ai_hype_index"] = pd.NA

    if "peer_sentiment_avg" not in aligned.columns:
        aligned["peer_sentiment_avg"] = pd.NA

    return aligned


def main() -> None:
    require_files()

    market_df = load_dataset("market_features", MARKET_PATH)
    company_df = load_dataset("company_sentiment_features", COMPANY_PATH)
    returns_df = load_dataset("earnings_returns", RETURNS_PATH)

    print(f"Rows before merge - market_features: {len(market_df)}")
    print(f"Rows before merge - company_sentiment_features: {len(company_df)}")
    print(f"Rows before merge - earnings_returns: {len(returns_df)}")

    master_df = merge_required_datasets(market_df, company_df, returns_df)
    master_df, spillover_message = try_merge_spillover(master_df)
    master_df = align_output_schema(master_df)
    print(spillover_message)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    master_df = master_df.sort_values(["event_date", "ticker"]).reset_index(drop=True)
    master_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Final row count: {len(master_df)}")
    print(f"Final output path: {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print(f"Final columns: {list(master_df.columns)}")


if __name__ == "__main__":
    main()
