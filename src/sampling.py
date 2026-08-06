"""Stage 4a: positive/negative ranking-sample construction from the valid
period, per SPEC v1.8 §2.4. Positives = valid interactions with Score >=
threshold AND (u,i) present in that user's ItemCF candidate pool (v1.8 fix:
without this constraint, negatives are 100% guaranteed to be real candidates
while positives mostly aren't, making "is this a real candidate" itself a
near-perfect spurious predictor of the label -- see reports/ranking_eval.md's
sentinel-AUC diagnosis for the pre-fix measurement). Negatives = that user's
ItemCF candidates minus items the user actually interacted with in valid
(any score), sampled at a fixed neg:pos ratio with a fixed seed.
"""
import numpy as np
import pandas as pd


def build_ranking_samples(
    valid_df: pd.DataFrame,
    itemcf_candidates: pd.DataFrame,
    eligible_user_idx: set,
    user_idx_of: dict,
    item_idx_of: dict,
    item_id_of: dict,
    pos_score_threshold: int,
    neg_pos_ratio: int,
    seed: int,
) -> tuple[pd.DataFrame, list]:
    valid = valid_df.copy()
    valid["user_idx"] = valid["UserId"].map(user_idx_of)
    valid = valid[valid["user_idx"].isin(eligible_user_idx)]

    pos_raw = (
        valid[valid["Score"] >= pos_score_threshold][["user_idx", "product_id"]]
        .drop_duplicates()
    )
    pos_raw["item_idx"] = pos_raw["product_id"].map(item_idx_of)  # NaN for cold (non-train) items

    # SPEC v1.8: positive must also be in that user's ItemCF candidate pool.
    cand_pairs = itemcf_candidates[["user_idx", "item_idx"]].drop_duplicates()
    pos = pos_raw.merge(cand_pairs, on=["user_idx", "item_idx"], how="inner").assign(label=1)

    valid_interacted = valid.groupby("user_idx")["product_id"].apply(set).to_dict()
    cand_by_user = {u: g for u, g in itemcf_candidates.groupby("user_idx")}
    pos_counts = pos.groupby("user_idx").size().to_dict()

    rng = np.random.default_rng(seed)
    neg_rows = []
    shortage_log = []

    for u in sorted(pos_counts.keys()):
        n_pos = pos_counts[u]
        n_neg_needed = n_pos * neg_pos_ratio
        cand_group = cand_by_user.get(u)
        if cand_group is None:
            continue
        interacted = valid_interacted.get(u, set())
        cand_items = cand_group["item_idx"].to_numpy()
        cand_pids = np.array([item_id_of[i] for i in cand_items])
        mask = ~np.isin(cand_pids, list(interacted)) if interacted else np.ones(len(cand_pids), dtype=bool)
        avail_idx = cand_items[mask]
        avail_pid = cand_pids[mask]
        n_avail = len(avail_idx)
        n_take = min(n_neg_needed, n_avail)
        if n_take < n_neg_needed:
            shortage_log.append((int(u), n_pos, n_neg_needed, n_avail))
        if n_take == 0:
            continue
        chosen = rng.choice(n_avail, size=n_take, replace=False)
        for i in chosen:
            neg_rows.append((u, avail_pid[i], avail_idx[i]))

    neg = pd.DataFrame(neg_rows, columns=["user_idx", "product_id", "item_idx"])
    neg["label"] = 0

    samples = pd.concat(
        [pos[["user_idx", "product_id", "item_idx", "label"]], neg[["user_idx", "product_id", "item_idx", "label"]]],
        ignore_index=True,
    )
    return samples, shortage_log


def assign_popularity_buckets(item_stats: pd.DataFrame, n_buckets: int) -> pd.DataFrame:
    """Decile-style popularity buckets from train-period item_hist_count, used
    only by build_hard_negative_samples. Ties/sparse tails can collapse
    buckets (duplicates='drop'), so the realized bucket count may be < n_buckets."""
    df = item_stats.copy()
    df["pop_bucket"] = pd.qcut(df["item_hist_count"], q=n_buckets, labels=False, duplicates="drop")
    return df


def build_hard_negative_samples(
    valid_df: pd.DataFrame,
    itemcf_candidates: pd.DataFrame,
    eligible_user_idx: set,
    user_idx_of: dict,
    item_idx_of: dict,
    item_id_of: dict,
    item_bucket_of: dict,
    pos_score_threshold: int,
    neg_pos_ratio: int,
    seed: int,
) -> tuple[pd.DataFrame, list]:
    """Exploratory hard-negative sampling (see reports/hard_negative_exp.md).

    Positive definition is unchanged from build_ranking_samples (valid Score>=
    threshold AND in that user's ItemCF candidate pool). The only change is
    HOW negatives are picked: instead of a uniform random draw from the
    user's remaining candidates, each negative is drawn from the candidate(s)
    whose train-period popularity bucket is CLOSEST to that specific positive
    item's bucket (same bucket first, then the next-closest buckets), so
    positive and negative items end up matched on item popularity. This is
    meant to strip out "is this a popular/good item" as a distinguishing
    signal, isolating whatever personalization signal remains.

    Negative sampling is therefore done per-positive-row (not per-user like
    the random baseline), since the target bucket differs per positive; a
    per-user "already used as negative" set prevents the same item being
    reused as a negative for two different positives of the same user.
    """
    valid = valid_df.copy()
    valid["user_idx"] = valid["UserId"].map(user_idx_of)
    valid = valid[valid["user_idx"].isin(eligible_user_idx)]

    pos_raw = valid[valid["Score"] >= pos_score_threshold][["user_idx", "product_id"]].drop_duplicates()
    pos_raw["item_idx"] = pos_raw["product_id"].map(item_idx_of)
    cand_pairs = itemcf_candidates[["user_idx", "item_idx"]].drop_duplicates()
    pos = pos_raw.merge(cand_pairs, on=["user_idx", "item_idx"], how="inner").assign(label=1)

    valid_interacted = valid.groupby("user_idx")["product_id"].apply(set).to_dict()
    cand_by_user = {u: g for u, g in itemcf_candidates.groupby("user_idx")}

    rng = np.random.default_rng(seed)
    neg_rows = []
    shortage_log = []
    used_by_user: dict = {}

    for _, prow in pos.sort_values(["user_idx", "item_idx"]).iterrows():
        u = int(prow["user_idx"])
        i_pos = int(prow["item_idx"])
        target_bucket = item_bucket_of.get(i_pos)

        cand_group = cand_by_user.get(u)
        if cand_group is None or target_bucket is None:
            continue
        interacted = valid_interacted.get(u, set())
        cand_items = cand_group["item_idx"].to_numpy()
        cand_pids = np.array([item_id_of[i] for i in cand_items])
        mask = ~np.isin(cand_pids, list(interacted)) if interacted else np.ones(len(cand_pids), dtype=bool)
        avail = cand_items[mask]

        used = used_by_user.setdefault(u, set())
        avail = np.array([i for i in avail if i != i_pos and i not in used])
        n_avail = len(avail)
        n_take = min(neg_pos_ratio, n_avail)
        if n_take < neg_pos_ratio:
            shortage_log.append((u, i_pos, neg_pos_ratio, n_avail))
        if n_take == 0:
            continue

        buckets = np.array([item_bucket_of.get(int(i), 10_000) for i in avail])  # unseen items sort last
        dist = np.abs(buckets - target_bucket).astype(float)
        jitter = rng.random(len(dist)) * 1e-6  # reproducible random tie-break within equal distance
        order = np.argsort(dist + jitter)
        chosen = avail[order][:n_take]
        for it in chosen:
            neg_rows.append((u, item_id_of[int(it)], int(it)))
            used.add(int(it))

    neg = pd.DataFrame(neg_rows, columns=["user_idx", "product_id", "item_idx"])
    neg["label"] = 0

    samples = pd.concat(
        [pos[["user_idx", "product_id", "item_idx", "label"]], neg[["user_idx", "product_id", "item_idx", "label"]]],
        ignore_index=True,
    )
    return samples, shortage_log
