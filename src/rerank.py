"""Stage 5: MMR re-ranking with content-based (TF-IDF) diversity. Per SPEC
§2.5 / CLAUDE.md item 8: diversity must use Summary+Text content similarity,
never behavioral/recall vectors. Only builds TF-IDF over items that actually
appear in some user's Top-K reranking candidates, never the full catalog.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def truncate_words(text, max_words):
    if not isinstance(text, str) or not text:
        return ""
    words = text.split()
    return " ".join(words[:max_words])


def build_item_text_corpus(train_df: pd.DataFrame, item_ids: set, text_max_words: int) -> dict:
    """product_id -> concatenated (Summary + truncated Text) across all its
    TRAIN-period reviews. Only builds text for the given item_ids (the actual
    rerank candidate universe), not the full catalog."""
    df = train_df[train_df["product_id"].isin(item_ids)]
    texts = {}
    for pid, group in df.groupby("product_id"):
        parts = []
        for summary, text in zip(group["Summary"].fillna(""), group["Text"].fillna("")):
            parts.append(str(summary))
            parts.append(truncate_words(str(text), text_max_words))
        texts[pid] = " ".join(parts)
    return texts


def build_tfidf_matrix(item_ids: list, texts: dict):
    """Returns (tfidf_matrix, item_row_of) for the given item_ids, in that
    order. Items with no text (shouldn't happen for train-period candidates)
    get an empty-string document."""
    docs = [texts.get(pid, "") for pid in item_ids]
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(docs)
    item_row_of = {pid: i for i, pid in enumerate(item_ids)}
    return vectorizer, matrix, item_row_of


def normalize_relevance_per_user(df: pd.DataFrame, score_col: str, user_col: str = "user_idx") -> pd.Series:
    """Min-max normalize score_col within each user's own candidate group.
    Users with a single candidate (max==min) get a constant 1.0 (no
    information to normalize, avoid div-by-zero)."""
    def _norm(group):
        lo, hi = group.min(), group.max()
        if hi - lo < 1e-12:
            return pd.Series(1.0, index=group.index)
        return (group - lo) / (hi - lo)
    return df.groupby(user_col)[score_col].transform(_norm)


def compute_user_similarity(candidate_pids: list, tfidf_matrix, item_row_of: dict) -> np.ndarray:
    """Precompute the (n x n) pairwise content-similarity matrix for one
    user's candidate set. Independent of lambda, so callers should compute
    this once per user and reuse it across a lambda sweep."""
    n = len(candidate_pids)
    if n <= 1:
        return np.zeros((n, n))
    rows = [item_row_of[pid] for pid in candidate_pids]
    return cosine_similarity(tfidf_matrix[rows])


def greedy_mmr(candidate_pids: list, relevance_scores: list, sim_matrix: np.ndarray, k: int, lam: float) -> list:
    """Greedy MMR selection given a precomputed pairwise similarity matrix
    (see compute_user_similarity). relevance_scores: parallel list of
    normalized relevance in [0,1]. Returns selected product_ids in MMR pick
    order (length min(k, n_candidates))."""
    n = len(candidate_pids)
    rel = np.asarray(relevance_scores, dtype=float)
    remaining = set(range(n))
    selected = []
    while remaining and len(selected) < k:
        if selected:
            div_penalty = sim_matrix[:, selected].max(axis=1)
        else:
            div_penalty = np.zeros(n)
        mmr_scores = lam * rel - (1 - lam) * div_penalty
        best_i = max(remaining, key=lambda i: mmr_scores[i])
        selected.append(best_i)
        remaining.discard(best_i)
    return [candidate_pids[i] for i in selected]


def intra_list_distance(pids: list, tfidf_matrix, item_row_of: dict) -> float:
    """Average pairwise (1 - cosine similarity) over all pairs in the list.
    Returns nan for lists with < 2 items (undefined)."""
    if len(pids) < 2:
        return float("nan")
    rows = [item_row_of[pid] for pid in pids]
    sim = cosine_similarity(tfidf_matrix[rows])
    n = len(rows)
    iu = np.triu_indices(n, k=1)
    dists = 1 - sim[iu]
    return float(dists.mean())


def apply_business_rules(candidates, rules: list = None):
    """Pluggable business-rule filter hook (SPEC §2.5: 数据缺"图文/视频""运营
    推广""可靠类目"等字段，预留可插拔规则接口但暂不启用). Currently a no-op:
    with rules=None (or empty), returns candidates unchanged (works on either
    a per-user list of product_ids post-MMR, or a candidates DataFrame,
    whichever the caller passes). Each rule is expected to be a
    callable(candidates) -> candidates of the same shape when this is wired
    up in a later stage."""
    if not rules:
        return candidates
    for rule in rules:
        candidates = rule(candidates)
    return candidates
