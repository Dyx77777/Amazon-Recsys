"""Stage 2 sanity check: read-only validation of artifacts/ recall outputs.
Does not recompute anything, does not modify any file. Uses only .venv's python.

Each check is a plain `assert` with a message carrying the offending numbers;
failures are caught, reported, and checking continues so a single run surfaces
every violation. Prints "ALL CHECKS PASSED" only if every assertion held.
"""
import sys

import numpy as np
import pandas as pd
from scipy import sparse

ARTIFACTS_DIR = "artifacts"
EXPECTED_ITEMCF_COVERAGE = 168594  # reported at the end of scripts/run_recall.py
SAMPLE_SIZE = 50
SAMPLE_SEED = 42

failures = []


def run_check(name, fn):
    try:
        fn()
    except AssertionError as e:
        failures.append(name)
        print(f"[FAIL] {name}: {e}")
    else:
        print(f"[OK]   {name}")


def main():
    print("=" * 60)
    print("加载产物 (只读, 不重新计算)")
    print("=" * 60)
    sim = sparse.load_npz(f"{ARTIFACTS_DIR}/itemcf_similarity.npz").tocsr()
    filtered_item_indices = np.load(f"{ARTIFACTS_DIR}/itemcf_filtered_item_indices.npy")
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    user_map = pd.read_csv(f"{ARTIFACTS_DIR}/user_id_map.csv")
    item_map = pd.read_csv(f"{ARTIFACTS_DIR}/item_id_map.csv")
    train = pd.read_csv(f"{ARTIFACTS_DIR}/train.csv", usecols=["UserId", "product_id"])
    print(f"sim: shape={sim.shape}, nnz={sim.nnz}")
    print(f"filtered_item_indices: {len(filtered_item_indices)}")
    print(f"itemcf_candidates: {len(itemcf_candidates)} 行")
    print(f"train: {len(train)} 行")

    print()
    print("=" * 60)
    print("1. 相似度矩阵检查")
    print("=" * 60)

    def check_1a_positive():
        data = sim.data
        min_val = data.min() if data.size else float("nan")
        assert (data > 0).all(), f"存在 <=0 的非零值, min={min_val}"

    def check_1a_upper_bound():
        data = sim.data
        max_val = data.max() if data.size else float("nan")
        bad = data[data > 1 + 1e-6]
        assert bad.size == 0, f"存在 >1 的值, max={max_val}, 超界数量={bad.size}"

    def check_1b_diagonal():
        diag = sim.diagonal()
        nnz_diag = np.count_nonzero(diag)
        bad_positions = np.flatnonzero(diag)[:5]
        assert nnz_diag == 0, f"对角线非零元数={nnz_diag}, 示例位置={bad_positions.tolist()}"

    run_check("1a. 相似度非零值全部 > 0", check_1a_positive)
    run_check("1a. 相似度非零值全部 <= 1", check_1a_upper_bound)
    run_check("1b. 相似度矩阵对角线全为 0", check_1b_diagonal)

    print()
    print("=" * 60)
    print("2. ItemCF 候选检查")
    print("=" * 60)

    def check_2a_topn():
        counts = itemcf_candidates.groupby("user_idx").size()
        max_count = counts.max()
        bad_user = counts.idxmax()
        assert max_count <= 100, f"最大候选数={max_count} (user_idx={bad_user}), 超过 Top-N=100"

    def check_2b_no_dup():
        dup_mask = itemcf_candidates.duplicated(subset=["user_idx", "item_idx"])
        n_dup = int(dup_mask.sum())
        example = itemcf_candidates[dup_mask].head(3).to_dict("records")
        assert n_dup == 0, f"重复 (user_idx,item_idx) 数量={n_dup}, 示例={example}"

    def check_2c_rank_score_order():
        df_sorted = itemcf_candidates.sort_values(["user_idx", "rank"])
        user_arr = df_sorted["user_idx"].to_numpy()
        score_arr = df_sorted["score"].to_numpy()
        same_user = user_arr[1:] == user_arr[:-1]
        score_increased = (score_arr[1:] - score_arr[:-1]) > 1e-6
        violation = same_user & score_increased
        n_violations = int(violation.sum())
        first_bad_idx = np.flatnonzero(violation)[:3]
        examples = [
            (
                int(df_sorted.iloc[i]["user_idx"]),
                float(df_sorted.iloc[i]["score"]),
                float(df_sorted.iloc[i + 1]["score"]),
            )
            for i in first_bad_idx
        ]
        assert n_violations == 0, (
            f"rank升序时score未降序的相邻对数量={n_violations}, "
            f"示例(user_idx, score_i, score_i+1)={examples}"
        )

    def check_2d_no_history_leak():
        user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
        item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
        train_user_idx = train["UserId"].map(user_idx_of)
        train_item_idx = train["product_id"].map(item_idx_of)
        train_by_user = pd.DataFrame(
            {"user_idx": train_user_idx, "item_idx": train_item_idx}
        )

        candidate_users = itemcf_candidates["user_idx"].unique()
        rng = np.random.default_rng(SAMPLE_SEED)
        n_sample = min(SAMPLE_SIZE, len(candidate_users))
        sample_users = rng.choice(candidate_users, size=n_sample, replace=False)

        violations = []
        for u in sample_users:
            hist = set(train_by_user.loc[train_by_user["user_idx"] == u, "item_idx"])
            cand_items = set(
                itemcf_candidates.loc[itemcf_candidates["user_idx"] == u, "item_idx"]
            )
            overlap = hist & cand_items
            if overlap:
                violations.append((int(u), sorted(overlap)[:5]))
        print(f"  已抽查用户数: {n_sample}")
        assert len(violations) == 0, f"候选中含已交互物品的用户(前5例)={violations[:5]}"

    run_check("2a. 每用户候选数 <= 100", check_2a_topn)
    run_check("2b. 每用户候选内无重复物品", check_2b_no_dup)
    run_check("2c. rank升序与score降序一致", check_2c_rank_score_order)
    run_check(f"2d. 抽查{SAMPLE_SIZE}用户候选不含train已交互物品", check_2d_no_history_leak)

    print()
    print("=" * 60)
    print("3. 规模一致性")
    print("=" * 60)
    print(f"  相似度矩阵行数: {sim.shape[0]}")
    print(f"  filtered_item_indices 长度: {len(filtered_item_indices)}")
    coverage = itemcf_candidates["user_idx"].nunique()
    print(f"  ItemCF候选覆盖用户数: {coverage} (上次报告值: {EXPECTED_ITEMCF_COVERAGE})")

    def check_3a_shape_matches_filtered():
        assert sim.shape[0] == len(filtered_item_indices), (
            f"sim行数={sim.shape[0]} != filtered_item_indices长度={len(filtered_item_indices)}"
        )

    def check_3b_coverage_matches_report():
        assert coverage == EXPECTED_ITEMCF_COVERAGE, (
            f"实际覆盖用户数={coverage} != 上次报告值={EXPECTED_ITEMCF_COVERAGE}"
        )

    run_check("3a. 相似度矩阵行数 == 过滤后物品数", check_3a_shape_matches_filtered)
    run_check("3b. 候选覆盖用户数 == 上次报告的 168594", check_3b_coverage_matches_report)

    print()
    print("=" * 60)
    if failures:
        print(f"{len(failures)} 项检查未通过:")
        for name in failures:
            print(f"  - {name}")
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
