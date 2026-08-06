"""ItemCF recall + popularity baseline. Pure scipy sparse throughout.

Per CLAUDE.md's sparse-matrix red line: never call .toarray()/.todense() or
np.asarray() on the full user x item or item x item matrices. The only dense
arrays here are small O(n_users) or O(n_items) 1-D vectors (popularity, IUF
weights) produced by sparse reductions (.sum(axis=...)), or single-row/column
slices used for per-row top-K selection.
"""
import numpy as np
import pandas as pd
from scipy import sparse


def load_id_maps(artifacts_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    user_map = pd.read_csv(f"{artifacts_dir}/user_id_map.csv")
    item_map = pd.read_csv(f"{artifacts_dir}/item_id_map.csv")
    return user_map, item_map


def build_interaction_matrix(
    train_df: pd.DataFrame, user_map: pd.DataFrame, item_map: pd.DataFrame
) -> sparse.csr_matrix:
    """Binary (implicit-feedback) user x item CSR matrix. Score is ignored."""
    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
    rows = train_df["UserId"].map(user_idx_of).to_numpy()
    cols = train_df["product_id"].map(item_idx_of).to_numpy()
    n_users, n_items = len(user_map), len(item_map)
    data = np.ones(len(train_df), dtype=np.float32)
    R = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
    R.sum_duplicates()
    R.data[:] = 1.0
    return R


def filter_items_by_min_users(
    R: sparse.csr_matrix, min_users: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (kept item indices, full item popularity vector). Popularity is
    a small O(n_items) dense reduction, not a densified matrix."""
    item_pop = np.asarray(R.sum(axis=0)).ravel()
    keep_idx = np.flatnonzero(item_pop >= min_users)
    return keep_idx, item_pop


def compute_iuf_weights(R: sparse.csr_matrix) -> np.ndarray:
    """1 / log(1 + |Iu|) per user, from the (unfiltered) full history length."""
    hist_len = np.asarray(R.sum(axis=1)).ravel()
    return 1.0 / np.log1p(hist_len)


def topk_truncate_rows(mat: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    """Keep only the top-k values per row. Operates one row-slice at a time
    (allowed by the sparse red line); never touches the full matrix densely."""
    mat = mat.tocsr()
    indptr, indices, data = mat.indptr, mat.indices, mat.data
    new_idx_chunks, new_data_chunks, new_indptr = [], [], [0]
    for i in range(mat.shape[0]):
        start, end = indptr[i], indptr[i + 1]
        row_idx = indices[start:end]
        row_data = data[start:end]
        if row_data.size > k:
            top_pos = np.argpartition(-row_data, k - 1)[:k]
            row_idx = row_idx[top_pos]
            row_data = row_data[top_pos]
        new_idx_chunks.append(row_idx)
        new_data_chunks.append(row_data)
        new_indptr.append(new_indptr[-1] + row_data.size)
    new_indices = np.concatenate(new_idx_chunks) if new_idx_chunks else np.array([], dtype=indices.dtype)
    new_data = np.concatenate(new_data_chunks) if new_data_chunks else np.array([], dtype=data.dtype)
    return sparse.csr_matrix(
        (new_data, new_indices, np.array(new_indptr)), shape=mat.shape
    )


def compute_itemcf_similarity(
    R_f: sparse.csr_matrix,
    iuf_weights: np.ndarray,
    item_pop_f: np.ndarray,
    topk: int,
) -> tuple[sparse.csr_matrix, int]:
    """sim(i,j) = sum_{u in Ui n Uj} iuf(u) / sqrt(|Ui|*|Uj|), diagonal removed,
    truncated to top-K neighbors per item. Fully sparse: R_w and C are built
    via sparse @ sparse / diag @ sparse products, which only materialize
    nonzero entries (no dense n_items x n_items array is ever created).

    Returns (sim, raw_cooccurrence_nnz) where the latter is C's nnz *before*
    top-K truncation, for diagnostics on how much the truncation compresses.
    """
    D_iuf = sparse.diags(iuf_weights)
    R_w = (D_iuf @ R_f).tocsr()  # IUF-weighted rows, still sparse
    C = (R_w.T @ R_f).tocsr()  # item x item co-occurrence, IUF-weighted
    C.setdiag(0)
    C.eliminate_zeros()
    raw_nnz = C.nnz

    inv_sqrt_pop = 1.0 / np.sqrt(item_pop_f)
    D_inv = sparse.diags(inv_sqrt_pop)
    sim = (D_inv @ C @ D_inv).tocsr()

    return topk_truncate_rows(sim, topk), raw_nnz


def generate_candidates_itemcf(
    R_f: sparse.csr_matrix,
    sim: sparse.csr_matrix,
    filtered_item_indices: np.ndarray,
    topn: int,
    batch_size: int = 5000,
) -> pd.DataFrame:
    """For each user: score = sum over history items' similarity rows, mask
    out items already in train history, take top-N. Batched sparse @ sparse
    products; per-user work is on small row-slices only."""
    n_users = R_f.shape[0]
    user_chunks, item_chunks, score_chunks, rank_chunks = [], [], [], []

    for start in range(0, n_users, batch_size):
        end = min(start + batch_size, n_users)
        R_batch = R_f[start:end]
        scores_batch = (R_batch @ sim).tocsr()
        s_indptr, s_indices, s_data = (
            scores_batch.indptr,
            scores_batch.indices,
            scores_batch.data,
        )
        h_indptr, h_indices = R_batch.indptr, R_batch.indices

        for li in range(end - start):
            s0, s1 = s_indptr[li], s_indptr[li + 1]
            cand_idx = s_indices[s0:s1]
            cand_score = s_data[s0:s1]

            h0, h1 = h_indptr[li], h_indptr[li + 1]
            hist = h_indices[h0:h1]
            if hist.size and cand_idx.size:
                mask = ~np.isin(cand_idx, hist, assume_unique=True)
                cand_idx = cand_idx[mask]
                cand_score = cand_score[mask]

            n = cand_idx.size
            if n == 0:
                continue
            if n > topn:
                top_pos = np.argpartition(-cand_score, topn - 1)[:topn]
                cand_idx = cand_idx[top_pos]
                cand_score = cand_score[top_pos]
            order = np.argsort(-cand_score)
            cand_idx = cand_idx[order]
            cand_score = cand_score[order]

            k = cand_idx.size
            user_chunks.append(np.full(k, start + li, dtype=np.int32))
            item_chunks.append(filtered_item_indices[cand_idx].astype(np.int32))
            score_chunks.append(cand_score.astype(np.float32))
            rank_chunks.append(np.arange(1, k + 1, dtype=np.int16))

    return _assemble_candidate_frame(user_chunks, item_chunks, score_chunks, rank_chunks)


def generate_candidates_popularity(
    R: sparse.csr_matrix, item_pop: np.ndarray, topn: int, margin: int = 500
) -> pd.DataFrame:
    """Global popularity ranking (all items, unfiltered), per user excluding
    their own train history. margin must exceed the max per-user history
    length so the candidate pool never runs dry after masking."""
    order = np.argsort(-item_pop)
    pool_size = topn + margin
    top_pool = order[:pool_size]
    pool_scores = item_pop[top_pool]

    n_users = R.shape[0]
    indptr, indices = R.indptr, R.indices
    user_chunks, item_chunks, score_chunks, rank_chunks = [], [], [], []

    for u in range(n_users):
        h0, h1 = indptr[u], indptr[u + 1]
        hist = indices[h0:h1]
        if hist.size:
            mask = ~np.isin(top_pool, hist, assume_unique=True)
            cand_idx = top_pool[mask][:topn]
            cand_score = pool_scores[mask][:topn]
        else:
            cand_idx = top_pool[:topn]
            cand_score = pool_scores[:topn]

        k = cand_idx.size
        if k == 0:
            continue
        user_chunks.append(np.full(k, u, dtype=np.int32))
        item_chunks.append(cand_idx.astype(np.int32))
        score_chunks.append(cand_score.astype(np.float32))
        rank_chunks.append(np.arange(1, k + 1, dtype=np.int16))

    return _assemble_candidate_frame(user_chunks, item_chunks, score_chunks, rank_chunks)


def _assemble_candidate_frame(user_chunks, item_chunks, score_chunks, rank_chunks) -> pd.DataFrame:
    user_arr = np.concatenate(user_chunks) if user_chunks else np.array([], dtype=np.int32)
    item_arr = np.concatenate(item_chunks) if item_chunks else np.array([], dtype=np.int32)
    score_arr = np.concatenate(score_chunks) if score_chunks else np.array([], dtype=np.float32)
    rank_arr = np.concatenate(rank_chunks) if rank_chunks else np.array([], dtype=np.int16)
    return pd.DataFrame(
        {"user_idx": user_arr, "item_idx": item_arr, "score": score_arr, "rank": rank_arr}
    )
