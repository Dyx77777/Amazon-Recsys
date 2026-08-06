"""surprise SVD as a matrix-factorization recall baseline (SPEC §2.2/§2.2 note:
surprise only for this SVD baseline, never for main recall). Only generates
candidates for the users actually needed for evaluation, not the full user
base, since fitting is fast but scoring every (user, item) pair is not.

Scoring uses the fitted algo's own latent factors (pu, qi, bu, bi, global
mean) combined via a small batched dense matmul, instead of surprise's
per-pair .predict() loop (which would take ~n_eval_users * n_items Python
calls). This dense scoring is inherent to how SVD works (its factors are
dense by construction) and is unrelated to the sparse-matrix red line, which
concerns not densifying the ItemCF item x item / user x item matrices.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from surprise import Dataset, Reader, SVD


def fit_svd(train_df: pd.DataFrame, user_idx_of: dict, item_idx_of: dict, n_factors: int, n_epochs: int, seed: int):
    df = pd.DataFrame(
        {
            "user_idx": train_df["UserId"].map(user_idx_of),
            "item_idx": train_df["product_id"].map(item_idx_of),
            "Score": train_df["Score"],
        }
    )
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[["user_idx", "item_idx", "Score"]], reader)
    trainset = data.build_full_trainset()
    algo = SVD(n_factors=n_factors, n_epochs=n_epochs, random_state=seed)
    algo.fit(trainset)
    return algo, trainset


def generate_candidates_svd(
    algo: SVD,
    trainset,
    R: sparse.csr_matrix,
    eval_user_idx: list,
    n_items: int,
    topn: int,
    batch_size: int = 500,
) -> pd.DataFrame:
    """R: full (n_users x n_items) train interaction matrix from itemcf.py,
    used only to mask each user's already-interacted items (small per-row
    slices, consistent with the sparse red line)."""
    global_mean = trainset.global_mean
    pu, qi, bu, bi = algo.pu, algo.qi, algo.bu, algo.bi

    # our item_idx (0..n_items-1) -> surprise inner iid; verify a clean 1:1
    # alignment so qi/bi can be reindexed once instead of per batch.
    inner_of_item = np.array([trainset.to_inner_iid(i) for i in range(n_items)])
    qi_aligned = qi[inner_of_item]  # (n_items, n_factors), row i == our item_idx i
    bi_aligned = bi[inner_of_item]  # (n_items,)

    user_chunks, item_chunks, score_chunks, rank_chunks = [], [], [], []

    for start in range(0, len(eval_user_idx), batch_size):
        batch = eval_user_idx[start : start + batch_size]
        inner_u = np.array([trainset.to_inner_uid(u) for u in batch])
        pu_batch = pu[inner_u]  # (batch, n_factors)
        bu_batch = bu[inner_u]  # (batch,)

        scores = global_mean + bu_batch[:, None] + bi_aligned[None, :] + pu_batch @ qi_aligned.T

        for li, u in enumerate(batch):
            row = scores[li].copy()
            h0, h1 = R.indptr[u], R.indptr[u + 1]
            hist = R.indices[h0:h1]
            if hist.size:
                row[hist] = -np.inf

            if n_items > topn:
                top_pos = np.argpartition(-row, topn - 1)[:topn]
            else:
                top_pos = np.arange(n_items)
            top_pos = top_pos[np.argsort(-row[top_pos])]

            k = top_pos.size
            user_chunks.append(np.full(k, u, dtype=np.int32))
            item_chunks.append(top_pos.astype(np.int32))
            score_chunks.append(row[top_pos].astype(np.float32))
            rank_chunks.append(np.arange(1, k + 1, dtype=np.int16))

    return pd.DataFrame(
        {
            "user_idx": np.concatenate(user_chunks),
            "item_idx": np.concatenate(item_chunks),
            "score": np.concatenate(score_chunks),
            "rank": np.concatenate(rank_chunks),
        }
    )
