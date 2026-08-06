"""Stage 4a: train-period-only statistical features for ranking, per SPEC
v1.6 §2.4. Every stat here is computed from artifacts/train.csv exclusively;
none of it ever touches valid/test rows, so a sample drawn from valid cannot
leak into its own features by construction (train and valid are disjoint
(UserId, product_id) pairs post-dedup, see scripts/build_features.py's
anti-leakage checks).
"""
import numpy as np
import pandas as pd


def compute_user_stats_train(train_df: pd.DataFrame, user_idx_of: dict) -> pd.DataFrame:
    df = train_df.copy()
    df["user_idx"] = df["UserId"].map(user_idx_of)
    grp = df.groupby("user_idx")["Score"]
    stats = grp.agg(
        user_hist_count="count",
        user_avg_score="mean",
        user_score_var=lambda s: s.var(ddof=0),
    ).reset_index()
    return stats


def compute_item_stats_train(train_df: pd.DataFrame) -> pd.DataFrame:
    """Keyed by raw product_id (not item_idx) so items outside item_map
    (never seen in train at all) simply have no row -> detectable as missing
    after merge, rather than silently mapping to nothing."""
    grp = train_df.groupby("product_id")["Score"]
    stats = grp.agg(
        item_hist_count="count",
        item_avg_score="mean",
        item_score_var=lambda s: s.var(ddof=0),
    ).reset_index()
    return stats


def compute_item_helpfulness_train(train_df: pd.DataFrame) -> pd.DataFrame:
    df = train_df[train_df["HelpfulnessDenominator"] > 0].copy()
    df["ratio"] = df["HelpfulnessNumerator"] / df["HelpfulnessDenominator"]
    stats = (
        df.groupby("product_id")["ratio"]
        .mean()
        .reset_index()
        .rename(columns={"ratio": "item_helpfulness_ratio"})
    )
    return stats


def build_feature_matrix(
    samples: pd.DataFrame,
    user_stats: pd.DataFrame,
    item_stats: pd.DataFrame,
    item_helpfulness: pd.DataFrame,
    itemcf_candidates: pd.DataFrame,
    train_global_avg_score: float,
    train_global_helpfulness: float,
    itemcf_missing_rank: int,
) -> tuple[pd.DataFrame, dict]:
    """Left-join train-period stats onto each sample; fill missing values
    with a documented policy; return (feature_df, missing_rate_report)."""
    df = samples.merge(user_stats, on="user_idx", how="left")
    df = df.merge(item_stats, on="product_id", how="left")
    df = df.merge(item_helpfulness, on="product_id", how="left")
    df = df.merge(
        itemcf_candidates.rename(columns={"score": "itemcf_score", "rank": "itemcf_rank"}),
        on=["user_idx", "item_idx"],
        how="left",
    )

    missing = {
        "user_stats_missing": int(df["user_hist_count"].isna().sum()),
        "item_stats_missing": int(df["item_hist_count"].isna().sum()),
        "item_helpfulness_missing": int(df["item_helpfulness_ratio"].isna().sum()),
        "itemcf_missing_overall": int(df["itemcf_score"].isna().sum()),
        "itemcf_missing_pos": int(df.loc[df["label"] == 1, "itemcf_score"].isna().sum()),
        "itemcf_missing_neg": int(df.loc[df["label"] == 0, "itemcf_score"].isna().sum()),
        "n_samples": len(df),
    }

    df["item_hist_count"] = df["item_hist_count"].fillna(0)
    df["item_avg_score"] = df["item_avg_score"].fillna(train_global_avg_score)
    df["item_score_var"] = df["item_score_var"].fillna(0.0)
    df["item_helpfulness_ratio"] = df["item_helpfulness_ratio"].fillna(train_global_helpfulness)
    df["itemcf_score"] = df["itemcf_score"].fillna(0.0)
    df["itemcf_rank"] = df["itemcf_rank"].fillna(itemcf_missing_rank)

    return df, missing
