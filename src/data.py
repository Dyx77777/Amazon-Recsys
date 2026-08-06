"""Data pipeline primitives: load raw reviews, dedupe, temporal split, ID mapping.

Used by scripts/build_dataset.py. Kept small and dependency-free (pure pandas).
"""
import pandas as pd

RAW_COLUMNS = [
    "Id",
    "product_id",
    "UserId",
    "ProfileName",
    "HelpfulnessNumerator",
    "HelpfulnessDenominator",
    "Score",
    "Time",
    "Summary",
    "Text",
]


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Dedupe by (UserId, product_id), keeping the row with the latest Time."""
    return df.sort_values("Time").drop_duplicates(
        subset=["UserId", "product_id"], keep="last"
    )


def temporal_split(
    df: pd.DataFrame, valid_cutoff: pd.Timestamp, test_cutoff: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Global temporal split. train: Time < valid_cutoff.
    valid: valid_cutoff <= Time < test_cutoff. test: Time >= test_cutoff.
    Cutoffs are pd.Timestamp; df['Time'] is a Unix timestamp column.
    """
    dt = pd.to_datetime(df["Time"], unit="s")
    train = df[dt < valid_cutoff]
    valid = df[(dt >= valid_cutoff) & (dt < test_cutoff)]
    test = df[dt >= test_cutoff]
    return train, valid, test


def build_id_maps(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build user/item ID maps from train only (sorted for determinism)."""
    user_ids = sorted(train["UserId"].unique())
    item_ids = sorted(train["product_id"].unique())
    user_map = pd.DataFrame({"UserId": user_ids, "user_idx": range(len(user_ids))})
    item_map = pd.DataFrame(
        {"product_id": item_ids, "item_idx": range(len(item_ids))}
    )
    return user_map, item_map
