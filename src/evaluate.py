"""Recall evaluation: eligible users, ground truth, binary NDCG, dual-coverage
metrics (SPEC v1.4 §2.3). Strict product_id matching, no twin-ID normalization.
"""
import numpy as np
import pandas as pd


def compute_eligible_users(
    train_df: pd.DataFrame, period_df: pd.DataFrame, min_train_history: int
) -> set:
    """Raw UserId set: train history >= min_train_history AND has an
    interaction in the given period (valid or test)."""
    train_counts = train_df.groupby("UserId").size()
    eligible_train_users = set(train_counts[train_counts >= min_train_history].index)
    period_users = set(period_df["UserId"].unique())
    return eligible_train_users & period_users


def build_ground_truth(
    period_df: pd.DataFrame, user_idx_of: dict, eval_user_idx: set
) -> dict:
    """user_idx -> set(product_id) of ALL items the user interacted with in
    the period (binary hit definition, Score ignored). Kept in product_id
    space (not item_idx) so cold items absent from item_map still count as
    ground truth, per SPEC's literal 'all real interactions' definition."""
    df = period_df[["UserId", "product_id"]].copy()
    df["user_idx"] = df["UserId"].map(user_idx_of)
    df = df[df["user_idx"].isin(eval_user_idx)]
    return df.groupby("user_idx")["product_id"].apply(set).to_dict()


def ndcg_binary(topk_product_ids: list, gt_set: set, k: int) -> float:
    dcg = 0.0
    for rank, pid in enumerate(topk_product_ids[:k], start=1):
        if pid in gt_set:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(len(gt_set), k)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_method(
    candidates_df: pd.DataFrame,
    eval_user_idx: set,
    ground_truth: dict,
    item_id_of: dict,
    k_list: list,
    item_universe_size: int,
    denom_mode: str,
) -> dict:
    """denom_mode: 'with_candidates' (口径①, denominator = users with >=1
    candidate) or 'all_eval_users' (口径②, denominator = all eval users,
    zero-candidate users score 0). Coverage is only meaningful/reported under
    'with_candidates' (zero-candidate users never contribute recommended
    items either way, so the numerator is identical regardless of mode)."""
    users_with_candidates = set(candidates_df["user_idx"].unique())
    if denom_mode == "with_candidates":
        target_users = eval_user_idx & users_with_candidates
    elif denom_mode == "all_eval_users":
        target_users = set(eval_user_idx)
    else:
        raise ValueError(f"unknown denom_mode: {denom_mode}")

    cand_sorted = candidates_df.sort_values(["user_idx", "rank"])
    grouped_items = cand_sorted.groupby("user_idx")["item_idx"].apply(list)

    per_k = {k: {"recall": [], "hitrate": [], "ndcg": []} for k in k_list}
    recommended_items_per_k = {k: set() for k in k_list}

    for u in target_users:
        gt_set = ground_truth.get(u, set())
        item_idx_list = grouped_items.get(u, [])
        topk_pid_full = [item_id_of[i] for i in item_idx_list]
        for k in k_list:
            topk_pid = topk_pid_full[:k]
            hits = set(topk_pid) & gt_set
            recall = len(hits) / len(gt_set) if gt_set else 0.0
            hitrate = 1.0 if hits else 0.0
            ndcg = ndcg_binary(topk_pid, gt_set, k)
            per_k[k]["recall"].append(recall)
            per_k[k]["hitrate"].append(hitrate)
            per_k[k]["ndcg"].append(ndcg)
            if denom_mode == "with_candidates":
                recommended_items_per_k[k].update(item_idx_list[:k])

    result = {}
    for k in k_list:
        n = len(per_k[k]["recall"])
        entry = {
            "recall": float(np.mean(per_k[k]["recall"])) if n else float("nan"),
            "hitrate": float(np.mean(per_k[k]["hitrate"])) if n else float("nan"),
            "ndcg": float(np.mean(per_k[k]["ndcg"])) if n else float("nan"),
            "n_users": n,
        }
        if denom_mode == "with_candidates":
            entry["coverage"] = len(recommended_items_per_k[k]) / item_universe_size
        result[k] = entry
    return result
