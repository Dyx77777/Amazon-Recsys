"""Stage 5 diagnostic (read-only, no config/param/product changes): is the
unexpected Recall@10 INCREASE after MMR reranking (0.1204 -> 0.1243, see
reports/rerank_eval.md) a real content-diversity benefit, or an artifact of
score ties at the rank-10/11 boundary in the pre-MMR ranking?

Splits the 3757 evaluable users into:
  A = boundary-tie users (hgb_score at rank 10 == hgb_score at rank 11 in the
      pre-MMR ranking, so which item lands at rank 10 is arbitrary)
  B = no-tie users (rank 10 strictly beats rank 11, pre-MMR top-10 is
      unambiguous)
and compares each group's own before/after Recall@10 and NDCG@10. If the
gain is concentrated in A, it's noise; if A and B gain similarly, it's more
likely a real MMR effect. Reuses the exact same model/candidates/MMR logic
as scripts/run_rerank.py (8-feature hgb per config's excluded_features) so
this diagnoses the actual numbers already in reports/rerank_eval.md. Does
not modify config.yaml, retrain anything differently, or touch existing
reports.
"""
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, "src")
from evaluate import build_ground_truth, compute_eligible_users, evaluate_method  # noqa: E402
from features import (  # noqa: E402
    build_feature_matrix,
    compute_item_helpfulness_train,
    compute_item_stats_train,
    compute_user_stats_train,
)
from itemcf import load_id_maps  # noqa: E402
from ranking import fit_ranker, get_feature_columns  # noqa: E402
from rerank import (  # noqa: E402
    build_item_text_corpus,
    build_tfidf_matrix,
    compute_user_similarity,
    greedy_mmr,
    normalize_relevance_per_user,
)
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
FEATURES_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid.csv"
REPORT_PATH = "reports/rerank_tie_diagnosis.md"


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main():
    t0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    min_train_history = config["eval"]["min_train_history"]
    excluded = config["ranking"].get("excluded_features", [])
    rr = config["rerank"]
    top_k = rr["top_k_candidates"]
    top_n = rr["top_n_final"]
    lam = rr["lambda_mmr"]
    text_max_words = rr["text_max_words"]

    print("=" * 60)
    print("加载数据 + 复现 reports/rerank_eval.md 用的同一套模型/候选/MMR (只读诊断)")
    print("=" * 60)
    features = pd.read_csv(FEATURES_PATH)
    feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"排序特征 ({len(feature_cols)}): {feature_cols}")

    train = pd.read_csv(f"{ARTIFACTS_DIR}/train.csv", usecols=[
        "UserId", "product_id", "Score", "HelpfulnessNumerator", "HelpfulnessDenominator", "Summary", "Text",
    ])
    valid = pd.read_csv(f"{ARTIFACTS_DIR}/valid.csv", usecols=["UserId", "product_id", "Score"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))
    item_universe_size = len(item_map)

    final_ranker = fit_ranker("hgb", features, feature_cols, config, seed)

    valid_eval_raw = compute_eligible_users(train, valid, min_train_history)
    valid_eval_idx = {user_idx_of[u] for u in valid_eval_raw}
    valid_gt = build_ground_truth(valid, user_idx_of, valid_eval_idx)

    cand_full = itemcf_candidates[itemcf_candidates["user_idx"].isin(valid_eval_idx)].copy()
    user_stats = compute_user_stats_train(train, user_idx_of)
    item_stats = compute_item_stats_train(train)
    item_helpfulness = compute_item_helpfulness_train(train)
    train_global_avg_score = float(train["Score"].mean())
    train_global_helpfulness = float(
        (train.loc[train["HelpfulnessDenominator"] > 0, "HelpfulnessNumerator"]
         / train.loc[train["HelpfulnessDenominator"] > 0, "HelpfulnessDenominator"]).mean()
    )
    cand_as_samples = cand_full[["user_idx", "item_idx"]].copy()
    cand_as_samples["product_id"] = cand_as_samples["item_idx"].map(item_id_of)
    cand_as_samples["label"] = 0
    cand_features, _ = build_feature_matrix(
        cand_as_samples, user_stats, item_stats, item_helpfulness, itemcf_candidates,
        train_global_avg_score, train_global_helpfulness, config["itemcf"]["topn_candidates"] + 1,
    )
    cand_features["hgb_score"] = final_ranker.score(cand_features)
    print(f"候选特征矩阵 shape: {cand_features.shape} (涉及 {cand_features['user_idx'].nunique()} 用户)")

    topk_df = (
        cand_features.sort_values(["user_idx", "hgb_score"], ascending=[True, False])
        .groupby("user_idx").head(top_k)
        .copy()
    )
    topk_df["relevance_raw"] = topk_df["hgb_score"]
    topk_df["relevance_norm"] = normalize_relevance_per_user(topk_df, "hgb_score")

    candidate_item_ids = set(topk_df["product_id"].unique())
    texts = build_item_text_corpus(train, candidate_item_ids, text_max_words)
    item_id_list = sorted(candidate_item_ids)
    vectorizer, tfidf_matrix, item_row_of = build_tfidf_matrix(item_id_list, texts)
    print(f"TF-IDF 矩阵 shape: {tfidf_matrix.shape} (与 rerank_eval.md 一致)")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("一、按'重排前第10/11名 hgb 分数是否打平' 分组")
    print("=" * 60)
    user_groups = {}
    for u, g in topk_df.groupby("user_idx"):
        pids = g["product_id"].tolist()
        rel_raw = g["relevance_raw"].tolist()
        rel_norm = g["relevance_norm"].tolist()
        sim = compute_user_similarity(pids, tfidf_matrix, item_row_of)
        user_groups[u] = {"pids": pids, "rel_raw": rel_raw, "rel_norm": rel_norm, "sim": sim}

    before_selection = {}
    tie_flag = {}
    for u, grp in user_groups.items():
        order = np.argsort(-np.array(grp["rel_raw"]))
        sorted_scores = np.array(grp["rel_raw"])[order]
        before_selection[u] = [grp["pids"][i] for i in order[:top_n]]
        if len(sorted_scores) > top_n:
            tie_flag[u] = bool(sorted_scores[top_n - 1] == sorted_scores[top_n])
        else:
            tie_flag[u] = False  # 候选不足10+1个, 不存在边界并列这个概念

    group_a = {u for u, is_tie in tie_flag.items() if is_tie}
    group_b = {u for u, is_tie in tie_flag.items() if not is_tie}
    print(f"A组 (边界并列): {len(group_a)} 人")
    print(f"B组 (无并列): {len(group_b)} 人")
    print(f"A+B = {len(group_a) + len(group_b)}, 应等于总用户数 {len(user_groups)}")
    assert len(group_a) + len(group_b) == len(user_groups)

    mmr_selection = {}
    for u, grp in user_groups.items():
        mmr_selection[u] = greedy_mmr(grp["pids"], grp["rel_norm"], grp["sim"], top_n, lam)

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print(f"二、分组评估: 重排前 vs 重排后 (λ={lam}), Recall@10 / NDCG@10")
    print("=" * 60)

    def to_candidates_df(selection_dict, user_subset):
        rows = []
        for u in user_subset:
            for rank, pid in enumerate(selection_dict[u], start=1):
                rows.append((u, item_idx_of[pid], rank))
        return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rank"])

    def eval_group(selection_dict, user_subset, label):
        if not user_subset:
            return None
        df = to_candidates_df(selection_dict, user_subset)
        ev = evaluate_method(df, user_subset, valid_gt, item_id_of, [top_n], item_universe_size, "with_candidates")[top_n]
        print(f"  {label}: n_users={ev['n_users']}, Recall={fmt(ev['recall'])}, NDCG={fmt(ev['ndcg'])}")
        return ev

    print("A组 (边界并列, n=756预期):")
    a_before = eval_group(before_selection, group_a, "  重排前")
    a_after = eval_group(mmr_selection, group_a, "  重排后")
    print("B组 (无并列, n=3001预期):")
    b_before = eval_group(before_selection, group_b, "  重排前")
    b_after = eval_group(mmr_selection, group_b, "  重排后")

    def delta(before, after, key):
        d = after[key] - before[key]
        pct = d / before[key] * 100 if before[key] else float("nan")
        return d, pct

    a_recall_delta, a_recall_pct = delta(a_before, a_after, "recall")
    a_ndcg_delta, a_ndcg_pct = delta(a_before, a_after, "ndcg")
    b_recall_delta, b_recall_pct = delta(b_before, b_after, "recall")
    b_ndcg_delta, b_ndcg_pct = delta(b_before, b_after, "ndcg")

    print(f"\nA组 Recall变化: {fmt(a_recall_delta)} ({fmt(a_recall_pct,2)}%), NDCG变化: {fmt(a_ndcg_delta)} ({fmt(a_ndcg_pct,2)}%)")
    print(f"B组 Recall变化: {fmt(b_recall_delta)} ({fmt(b_recall_pct,2)}%), NDCG变化: {fmt(b_ndcg_delta)} ({fmt(b_ndcg_pct,2)}%)")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("三、判据判定")
    print("=" * 60)
    # judge: compare magnitude of gain concentration
    a_share = None
    verdict = None
    verdict_reason = ""
    if a_recall_pct is not None and b_recall_pct is not None and not (np.isnan(a_recall_pct) or np.isnan(b_recall_pct)):
        if b_recall_pct <= 0.2 and a_recall_pct > b_recall_pct * 3:
            verdict = "噪声"
            verdict_reason = f"B组几乎无提升甚至下降 ({fmt(b_recall_pct,2)}%)，提升集中在A组 ({fmt(a_recall_pct,2)}%)"
        elif abs(a_recall_pct - b_recall_pct) <= max(abs(a_recall_pct), abs(b_recall_pct)) * 0.5:
            verdict = "真实收益"
            verdict_reason = f"A组 ({fmt(a_recall_pct,2)}%) 与 B组 ({fmt(b_recall_pct,2)}%) 提升幅度接近"
        else:
            verdict = "无法判定"
            verdict_reason = f"A组 ({fmt(a_recall_pct,2)}%) 与 B组 ({fmt(b_recall_pct,2)}%) 既不是'集中在A组'也不是'幅度相近'，证据不足以明确归类"
    else:
        verdict = "无法判定"
        verdict_reason = "分母为0或数据异常，无法计算变化百分比"
    print(f"判定: {verdict}")
    print(f"依据: {verdict_reason}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("四、补充观察: A组内被换出/换入物品的内容相似度 与 是否真实命中")
    print("=" * 60)
    added_hit = 0
    removed_hit = 0
    added_total = 0
    removed_total = 0
    sim_vals = []
    for u in group_a:
        before_set = set(before_selection[u])
        after_set = set(mmr_selection[u])
        added = after_set - before_set
        removed = before_set - after_set
        gt = valid_gt.get(u, set())
        for pid in added:
            added_total += 1
            if pid in gt:
                added_hit += 1
        for pid in removed:
            removed_total += 1
            if pid in gt:
                removed_hit += 1
        if added and removed:
            rows_added = [item_row_of[p] for p in added]
            rows_removed = [item_row_of[p] for p in removed]
            sim = cosine_similarity(tfidf_matrix[rows_removed], tfidf_matrix[rows_added])
            sim_vals.append(float(sim.mean()))

    added_hit_rate = added_hit / added_total if added_total else float("nan")
    removed_hit_rate = removed_hit / removed_total if removed_total else float("nan")
    avg_removed_added_sim = float(np.mean(sim_vals)) if sim_vals else float("nan")
    print(f"A组内 (换入)物品总数={added_total}, 真实命中数={added_hit}, 命中率={fmt(added_hit_rate,4)}")
    print(f"A组内 (换出)物品总数={removed_total}, 真实命中数={removed_hit}, 命中率={fmt(removed_hit_rate,4)}")
    print(f"换出物品 vs 换入物品 平均内容相似度 (每用户内配对求均值后再跨用户平均): {fmt(avg_removed_added_sim)}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(
        len(group_a), len(group_b), len(user_groups),
        a_before, a_after, b_before, b_after,
        a_recall_delta, a_recall_pct, a_ndcg_delta, a_ndcg_pct,
        b_recall_delta, b_recall_pct, b_ndcg_delta, b_ndcg_pct,
        verdict, verdict_reason,
        added_total, added_hit, added_hit_rate,
        removed_total, removed_hit, removed_hit_rate,
        avg_removed_added_sim, lam,
    )
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")
    print(f"总耗时: {time.time() - t0:.1f}s")


def build_report(
    n_a, n_b, n_total,
    a_before, a_after, b_before, b_after,
    a_recall_delta, a_recall_pct, a_ndcg_delta, a_ndcg_pct,
    b_recall_delta, b_recall_pct, b_ndcg_delta, b_ndcg_pct,
    verdict, verdict_reason,
    added_total, added_hit, added_hit_rate,
    removed_total, removed_hit, removed_hit_rate,
    avg_removed_added_sim, lam,
):
    lines = []
    lines.append("# 阶段5 重排 Recall 提升溯源诊断 (边界并列 vs 无并列拆分)")
    lines.append("")
    lines.append(
        "**运行标识**：`scripts/diagnose_rerank_ties.py`，复用与 `reports/rerank_eval.md` 完全相同的模型/候选/MMR "
        f"（λ={lam}），只做只读诊断，不改任何配置或产物。"
    )
    lines.append("")
    lines.append(
        "背景：`reports/rerank_eval.md` 显示 λ=0.7 重排后 Recall@10 从 0.1204 升到 0.1243（+3.25%），方向"
        "出乎 MMR 预期（预期应轻微下降）。已知 3757 个可评估用户中有一部分在重排前基线的第10/11名 hgb 分数"
        "打平（tie），这批用户'重排前第10位是谁'带随意性。本诊断把用户拆成边界并列(A)/无并列(B)两组，"
        "分别看 Recall/NDCG 提升幅度，判定这次'不降反升'是噪声还是真实收益。"
    )
    lines.append("")

    lines.append("## 一、分组人数")
    lines.append("")
    lines.append(f"A组（边界并列）：**{n_a}** 人；B组（无并列）：**{n_b}** 人；A+B = {n_a + n_b}，总用户数 = {n_total}。")
    lines.append("")

    lines.append("## 二、分组评估：重排前 vs 重排后")
    lines.append("")
    lines.append("| 组 | 阶段 | n_users | Recall@10 | NDCG@10 |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| A (并列) | 重排前 | {a_before['n_users']} | {fmt(a_before['recall'])} | {fmt(a_before['ndcg'])} |")
    lines.append(f"| A (并列) | 重排后 | {a_after['n_users']} | {fmt(a_after['recall'])} | {fmt(a_after['ndcg'])} |")
    lines.append(f"| B (无并列) | 重排前 | {b_before['n_users']} | {fmt(b_before['recall'])} | {fmt(b_before['ndcg'])} |")
    lines.append(f"| B (无并列) | 重排后 | {b_after['n_users']} | {fmt(b_after['recall'])} | {fmt(b_after['ndcg'])} |")
    lines.append("")
    lines.append(
        f"**A组变化**：Recall {fmt(a_recall_delta)}（{fmt(a_recall_pct, 2)}%），NDCG {fmt(a_ndcg_delta)}（{fmt(a_ndcg_pct, 2)}%）。"
    )
    lines.append(
        f"**B组变化**：Recall {fmt(b_recall_delta)}（{fmt(b_recall_pct, 2)}%），NDCG {fmt(b_ndcg_delta)}（{fmt(b_ndcg_pct, 2)}%）。"
    )
    lines.append("")

    lines.append("## 三、判据判定")
    lines.append("")
    lines.append(f"**判定：{verdict}**")
    lines.append("")
    lines.append(f"依据：{verdict_reason}")
    lines.append("")

    lines.append("## 四、补充观察：A组内换出/换入物品的内容相似度与真实命中率")
    lines.append("")
    lines.append(
        f"A组用户'重排后新增'的物品共 {added_total} 个，其中真实命中（属于该用户 valid 期真实交互）"
        f"{added_hit} 个，命中率 = **{fmt(added_hit_rate, 4)}**。"
    )
    lines.append(
        f"A组用户'重排后被换掉'的物品共 {removed_total} 个，其中真实命中 {removed_hit} 个，"
        f"命中率 = **{fmt(removed_hit_rate, 4)}**。"
    )
    lines.append(
        f"换出物品与换入物品的平均内容相似度（TF-IDF 余弦，每用户内配对求均值后再跨用户平均）= "
        f"**{fmt(avg_removed_added_sim)}**。"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
