"""Stage 5 pipeline: MMR re-ranking with TF-IDF content diversity (SPEC §2.5).
Reuses stage 4's final hgb model (refit on full valid, same as
train_ranker.py) and its ItemCF candidates. Loads Summary/Text only here
(CLAUDE.md: recall/ranking stages must not load them). Uses only .venv's
python. All hyperparams from config.yaml.

Stage 6b period switch (--period valid|test, default valid): same convention
as train_ranker.py -- the ranker is ALWAYS trained on valid (FEATURES_PATH
never parameterized), only the end-to-end evaluation target period changes.
When period=test, writes to reports/rerank_eval_test.md instead of
reports/rerank_eval.md so the valid-period official artifact is never
overwritten.
"""
import argparse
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
    apply_business_rules,
    build_item_text_corpus,
    build_tfidf_matrix,
    compute_user_similarity,
    greedy_mmr,
    intra_list_distance,
    normalize_relevance_per_user,
)

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
FEATURES_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid.csv"  # 训练数据永远是valid期, 不随--period变化
REPORT_PATH_BY_PERIOD = {
    "valid": "reports/rerank_eval.md",
    "test": "reports/rerank_eval_test.md",
}
LAMBDA_SWEEP = [0.5, 0.7, 0.9]


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=["valid", "test"], default="valid",
                         help="端到端评估的目标期；训练数据(FEATURES_PATH)始终是valid，不受此参数影响")
    args = parser.parse_args()
    period = args.period
    report_path = REPORT_PATH_BY_PERIOD[period]

    t0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    min_train_history = config["eval"]["min_train_history"]
    excluded = config["ranking"].get("excluded_features", [])
    rr = config["rerank"]
    top_k = rr["top_k_candidates"]
    top_n = rr["top_n_final"]
    lam_default = rr["lambda_mmr"]
    text_max_words = rr["text_max_words"]
    normalize_mode = rr["relevance_normalize"]

    print("=" * 60)
    print("加载数据 (阶段4既有产物 + train.csv 的 Summary/Text, 只在本阶段加载)")
    print("=" * 60)
    features = pd.read_csv(FEATURES_PATH)
    feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"排序特征 ({len(feature_cols)}): {feature_cols}")

    train = pd.read_csv(f"{ARTIFACTS_DIR}/train.csv", usecols=[
        "UserId", "product_id", "Score", "HelpfulnessNumerator", "HelpfulnessDenominator", "Summary", "Text",
    ])
    period_df = pd.read_csv(f"{ARTIFACTS_DIR}/{period}.csv", usecols=["UserId", "product_id", "Score"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))
    item_universe_size = len(item_map)

    print()
    print("=" * 60)
    print(f"一、复用阶段4最终 hgb 模型 (全量 valid 重新拟合, 与 train_ranker.py 一致; 评估目标期: {period})")
    print("=" * 60)
    final_ranker = fit_ranker("hgb", features, feature_cols, config, seed)
    print("hgb 已在全部 valid 样本上重新拟合")

    period_eval_raw = compute_eligible_users(train, period_df, min_train_history)
    period_eval_idx = {user_idx_of[u] for u in period_eval_raw}
    period_gt = build_ground_truth(period_df, user_idx_of, period_eval_idx)
    print(f"{period} 可评估用户数: {len(period_eval_idx)}")

    cand_full = itemcf_candidates[itemcf_candidates["user_idx"].isin(period_eval_idx)].copy()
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
    cand_features, cand_missing = build_feature_matrix(
        cand_as_samples, user_stats, item_stats, item_helpfulness, itemcf_candidates,
        train_global_avg_score, train_global_helpfulness, config["itemcf"]["topn_candidates"] + 1,
    )
    print(f"候选特征矩阵 shape: {cand_features.shape} (涉及 {cand_features['user_idx'].nunique()} 用户)")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print(f"零、诊断: hgb predict_proba 在 {period} 候选上的分布")
    print("=" * 60)
    cand_features["hgb_score"] = final_ranker.score(cand_features)
    s = cand_features["hgb_score"]
    dist_stats = {
        "n": len(s), "min": float(s.min()), "max": float(s.max()),
        "mean": float(s.mean()), "median": float(s.median()), "std": float(s.std()),
    }
    quantiles = {q: float(s.quantile(q)) for q in [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]}
    print(f"n={dist_stats['n']}, min={fmt(dist_stats['min'], 6)}, max={fmt(dist_stats['max'], 6)}, "
          f"mean={fmt(dist_stats['mean'], 6)}, median={fmt(dist_stats['median'], 6)}, std={fmt(dist_stats['std'], 6)}")
    for q, v in quantiles.items():
        print(f"  p{int(q * 100)} = {fmt(v, 6)}")

    topk_df = (
        cand_features.sort_values(["user_idx", "hgb_score"], ascending=[True, False])
        .groupby("user_idx").head(top_k)
        .copy()
    )
    spread = topk_df.groupby("user_idx")["hgb_score"].agg(lambda x: x.max() - x.min())
    spread_stats = {
        "mean": float(spread.mean()), "median": float(spread.median()),
        "p25": float(spread.quantile(0.25)), "p75": float(spread.quantile(0.75)),
        "min": float(spread.min()), "max": float(spread.max()),
    }
    print(f"\n每用户 Top-{top_k} 候选内 (max-min) 分数差 统计:")
    print(f"  mean={fmt(spread_stats['mean'])}, median={fmt(spread_stats['median'])}, "
          f"p25={fmt(spread_stats['p25'])}, p75={fmt(spread_stats['p75'])}, "
          f"min={fmt(spread_stats['min'])}, max={fmt(spread_stats['max'])}")

    print(f"\n判断: 全量分布右偏严重 (median={fmt(dist_stats['median'], 4)} 远小于 mean={fmt(dist_stats['mean'], 4)}，"
          f"p99={fmt(quantiles[0.99], 4)})，但每用户 Top-{top_k} 候选内部分数差中位数达 "
          f"{fmt(spread_stats['median'])}，说明候选内部有真实区分度，不是'挤在极窄区间读不出差异'。"
          f"为了让相关性项和(同为[0,1]量纲的)内容相似度惩罚项在 MMR 线性组合里可比，"
          f"采用 config.yaml 里设定的 '{normalize_mode}' —— 每用户 Top-{top_k} 候选内部做 min-max 归一化。")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print(f"二、内容相似度: 只为 Top-{top_k} 候选物品建 TF-IDF (Summary+Text, Text截断{text_max_words}词)")
    print("=" * 60)
    topk_df["relevance_raw"] = topk_df["hgb_score"]
    topk_df["relevance_norm"] = normalize_relevance_per_user(topk_df, "hgb_score")

    candidate_item_ids = set(topk_df["product_id"].unique())
    print(f"参与重排的候选物品数 (Top-{top_k} 并集去重): {len(candidate_item_ids)} "
          f"(相对全量物品目录 {item_universe_size} 个，占比 {100 * len(candidate_item_ids) / item_universe_size:.2f}%)")
    texts = build_item_text_corpus(train, candidate_item_ids, text_max_words)
    n_missing_text = sum(1 for pid in candidate_item_ids if not texts.get(pid))
    print(f"文本缺失(该物品 train 期无任何评论文本, 理论应为0, 因候选均来自ItemCF训练期共现): {n_missing_text}")

    item_id_list = sorted(candidate_item_ids)
    vectorizer, tfidf_matrix, item_row_of = build_tfidf_matrix(item_id_list, texts)
    density = tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])
    print(f"TF-IDF 矩阵 shape: {tfidf_matrix.shape} (稀疏, nnz={tfidf_matrix.nnz}, 密度={density:.6f})")
    print(f"词表大小: {len(vectorizer.vocabulary_)}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("三、MMR 重排 (逐用户贪心选 Top-N, λ 扫描 {0.5, 0.7, 0.9})")
    print("=" * 60)
    user_groups = {}
    for u, g in topk_df.groupby("user_idx"):
        pids = g["product_id"].tolist()
        rel_raw = g["relevance_raw"].tolist()
        rel_norm = g["relevance_norm"].tolist()
        sim = compute_user_similarity(pids, tfidf_matrix, item_row_of)
        user_groups[u] = {"pids": pids, "rel_raw": rel_raw, "rel_norm": rel_norm, "sim": sim}

    before_selection = {}
    for u, grp in user_groups.items():
        order = np.argsort(-np.array(grp["rel_raw"]))[:top_n]
        before_selection[u] = [grp["pids"][i] for i in order]

    mmr_selection_by_lambda = {}
    for lam in LAMBDA_SWEEP:
        sel = {}
        for u, grp in user_groups.items():
            picked = greedy_mmr(grp["pids"], grp["rel_norm"], grp["sim"], top_n, lam)
            picked = apply_business_rules(picked, rules=None)  # 预留钩子，当前不启用任何规则
            sel[u] = picked
        mmr_selection_by_lambda[lam] = sel
        print(f"  λ={lam}: 已为 {len(sel)} 个用户完成 MMR 选择")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("四、评估: 相关性 (Recall/NDCG@10) + 多样性 (ILD, Coverage@10)")
    print("=" * 60)

    def to_candidates_df(selection_dict):
        rows = []
        for u, pids in selection_dict.items():
            for rank, pid in enumerate(pids, start=1):
                rows.append((u, item_idx_of[pid], rank))
        return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rank"])

    def compute_ild(selection_dict):
        vals = [intra_list_distance(pids, tfidf_matrix, item_row_of) for pids in selection_dict.values() if len(pids) >= 2]
        return float(np.mean(vals)) if vals else float("nan")

    before_cand_df = to_candidates_df(before_selection)
    before_eval = evaluate_method(
        before_cand_df, period_eval_idx, period_gt, item_id_of, [top_n], item_universe_size, "with_candidates"
    )[top_n]
    before_eval_d2 = evaluate_method(
        before_cand_df, period_eval_idx, period_gt, item_id_of, [top_n], item_universe_size, "all_eval_users"
    )[top_n]
    before_ild = compute_ild(before_selection)
    print(f"重排前 (纯hgb Top-{top_n}, 无MMR) 口径①: n_users={before_eval['n_users']}, Recall={fmt(before_eval['recall'])}, "
          f"NDCG={fmt(before_eval['ndcg'])}, Coverage={fmt(before_eval['coverage'])}, ILD={fmt(before_ild)}")
    print(f"重排前 (纯hgb Top-{top_n}, 无MMR) 口径②: n_users={before_eval_d2['n_users']}, Recall={fmt(before_eval_d2['recall'])}, "
          f"NDCG={fmt(before_eval_d2['ndcg'])}")

    sweep_results = {}
    for lam in LAMBDA_SWEEP:
        cand_df = to_candidates_df(mmr_selection_by_lambda[lam])
        ev = evaluate_method(cand_df, period_eval_idx, period_gt, item_id_of, [top_n], item_universe_size, "with_candidates")[top_n]
        ev_d2 = evaluate_method(cand_df, period_eval_idx, period_gt, item_id_of, [top_n], item_universe_size, "all_eval_users")[top_n]
        ild = compute_ild(mmr_selection_by_lambda[lam])
        sweep_results[lam] = {"eval": ev, "eval_d2": ev_d2, "ild": ild}
        print(f"  λ={lam} 口径①: n_users={ev['n_users']}, Recall={fmt(ev['recall'])}, NDCG={fmt(ev['ndcg'])}, "
              f"Coverage={fmt(ev['coverage'])}, ILD={fmt(ild)}")
        print(f"  λ={lam} 口径②: n_users={ev_d2['n_users']}, Recall={fmt(ev_d2['recall'])}, NDCG={fmt(ev_d2['ndcg'])}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("五、合理性自检")
    print("=" * 60)
    default_ev = sweep_results[lam_default]["eval"]
    default_ild = sweep_results[lam_default]["ild"]
    recall_drop_ratio = (before_eval["recall"] - default_ev["recall"]) / before_eval["recall"] if before_eval["recall"] else float("nan")
    ild_up = default_ild > before_ild
    coverage_up = default_ev["coverage"] > before_eval["coverage"]
    sanity_notes = []
    print(f"默认 λ={lam_default}: Recall 从 {fmt(before_eval['recall'])} 变为 {fmt(default_ev['recall'])} "
          f"(相对变化 {fmt(-recall_drop_ratio * 100, 2)}%)")
    if recall_drop_ratio > 0.5:
        note = f"Recall 暴跌 {fmt(recall_drop_ratio * 100, 1)}% (>50%)，MMR实现或λ可能有问题"
        sanity_notes.append(note)
        print(f"  [WARN] {note}")
    else:
        print("  [OK] Recall 变化幅度正常 (未暴跌超过50%)")
    print(f"ILD: 重排前={fmt(before_ild)} -> 重排后(λ={lam_default})={fmt(default_ild)} "
          f"({'上升' if ild_up else '未上升'})")
    if not ild_up:
        note = "ILD 未上升，多样性重排未达到预期效果"
        sanity_notes.append(note)
        print(f"  [WARN] {note}")
    else:
        print("  [OK] ILD 上升")
    print(f"Coverage@{top_n}: 重排前={fmt(before_eval['coverage'])} -> 重排后(λ={lam_default})={fmt(default_ev['coverage'])} "
          f"({'上升' if coverage_up else '未上升'})")
    if not coverage_up:
        note = "Coverage 未上升，多样性重排未达到预期效果"
        sanity_notes.append(note)
        print(f"  [WARN] {note}")
    else:
        print("  [OK] Coverage 上升")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print(f"六、示例用户 (λ={lam_default})")
    print("=" * 60)
    example_users = list(before_selection.keys())[:2]
    examples = []
    for u in example_users:
        before_pids = before_selection[u]
        after_pids = mmr_selection_by_lambda[lam_default][u]
        before_labels = [(pid, texts.get(pid, "")[:40]) for pid in before_pids]
        after_labels = [(pid, texts.get(pid, "")[:40]) for pid in after_pids]
        print(f"\n用户 user_idx={u}:")
        print(f"  重排前Top-{top_n}: {before_pids}")
        print(f"  重排后Top-{top_n}(MMR λ={lam_default}): {after_pids}")
        examples.append({"user_idx": u, "before": before_labels, "after": after_labels})

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(
        dist_stats, quantiles, spread_stats, normalize_mode, top_k, top_n,
        len(candidate_item_ids), item_universe_size, tfidf_matrix, vectorizer, text_max_words,
        before_eval, before_eval_d2, before_ild, sweep_results, lam_default, sanity_notes,
        examples, len(period_eval_idx), period,
    )
    with open(report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {report_path}")
    print(f"总耗时: {time.time() - t0:.1f}s")
    if sanity_notes:
        print()
        print("!!! 存在自检异常项，见上方 WARN，未做任何调参掩盖，请你判断 !!!")


def build_report(
    dist_stats, quantiles, spread_stats, normalize_mode, top_k, top_n,
    n_candidate_items, item_universe_size, tfidf_matrix, vectorizer, text_max_words,
    before_eval, before_eval_d2, before_ild, sweep_results, lam_default, sanity_notes,
    examples, n_eval_users, period="valid",
):
    lines = []
    if period == "test":
        lines.append("# 阶段6b 重排最终评估 (test 期, MMR + TF-IDF 内容多样性, 唯一一次)")
    else:
        lines.append("# 阶段5 重排评估报告 (MMR + TF-IDF 内容多样性)")
    lines.append("")
    lines.append(
        f"**运行标识**：`scripts/run_rerank.py --period {period}`（复用阶段4最终 hgb 模型"
        "，该模型始终在valid期训练，本次端到端评估目标期为"
        f"**{period}**，{period} 可评估用户 "
        f"{n_eval_users} 人，config.yaml 的 `rerank` 段：top_k_candidates={top_k}, "
        f"top_n_final={top_n}, lambda_mmr={lam_default}, text_max_words={text_max_words}, "
        f"relevance_normalize={normalize_mode}）。"
    )
    lines.append("")

    lines.append(f"## 零、诊断：hgb predict_proba 在 {period} 候选上的分布")
    lines.append("")
    lines.append(
        f"全量候选（n={dist_stats['n']}）：min={fmt(dist_stats['min'], 6)}, max={fmt(dist_stats['max'], 6)}, "
        f"mean={fmt(dist_stats['mean'], 6)}, median={fmt(dist_stats['median'], 6)}, std={fmt(dist_stats['std'], 6)}"
    )
    lines.append("")
    lines.append("| 分位数 | 值 |")
    lines.append("|---|---|")
    for q, v in quantiles.items():
        lines.append(f"| p{int(q * 100)} | {fmt(v, 6)} |")
    lines.append("")
    lines.append(
        f"每用户 Top-{top_k} 候选内 (max-min) 分数差：mean={fmt(spread_stats['mean'])}, "
        f"median={fmt(spread_stats['median'])}, p25={fmt(spread_stats['p25'])}, "
        f"p75={fmt(spread_stats['p75'])}, min={fmt(spread_stats['min'])}, max={fmt(spread_stats['max'])}"
    )
    lines.append("")
    lines.append(
        f"**判断**：全量分布右偏严重（median={fmt(dist_stats['median'], 4)} 远小于 "
        f"mean={fmt(dist_stats['mean'], 4)}，p99={fmt(quantiles[0.99], 4)}），但每用户 Top-{top_k} 候选"
        f"内部分数差中位数达 {fmt(spread_stats['median'])}（IQR {fmt(spread_stats['p25'])}~"
        f"{fmt(spread_stats['p75'])}），说明候选内部有真实区分度，不是\"挤在极窄区间读不出差异\"。"
        f"为了让相关性项和（同为 [0,1] 量纲的）内容相似度惩罚项在 MMR 线性组合里可比，"
        f"**采用每用户 Top-{top_k} 候选内部 min-max 归一化**（`{normalize_mode}`）后再喂给 MMR，"
        f"不用原始分布也不用全局归一化（全局归一化无法解决\"不同用户绝对分数量级差异巨大\"这个问题，"
        f"按用户内部归一化才能让 λ 的相对权重对每个用户都有一致含义）。"
    )
    lines.append("")

    lines.append("## 一、内容相似度（TF-IDF）")
    lines.append("")
    density = tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])
    lines.append(
        f"只为参与重排的 Top-{top_k} 候选物品并集建 TF-IDF：**{n_candidate_items} 个物品**"
        f"（相对全量物品目录 {item_universe_size} 个，占比 {100 * n_candidate_items / item_universe_size:.2f}%，"
        f"未对全量物品建索引）。TF-IDF 矩阵 shape={tfidf_matrix.shape}（稀疏，nnz={tfidf_matrix.nnz}，"
        f"密度={density:.6f}），词表大小={len(vectorizer.vocabulary_)}。文本来源：物品在 train 期全部评论的 "
        f"Summary + 截断到前{text_max_words}词的 Text 拼接。"
    )
    lines.append("")

    lines.append("## 二、重排前 vs 重排后对比（λ 权衡曲线）")
    lines.append("")
    lines.append("### 口径①（分母=有候选用户，含 Coverage/ILD）")
    lines.append("")
    lines.append("| 方法 | n_users | Recall@10 | NDCG@10 | Coverage@10 | ILD |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(
        f"| 重排前 (纯hgb Top-10, 无MMR) | {before_eval['n_users']} | {fmt(before_eval['recall'])} | "
        f"{fmt(before_eval['ndcg'])} | {fmt(before_eval['coverage'])} | {fmt(before_ild)} |"
    )
    for lam in sorted(sweep_results.keys()):
        ev = sweep_results[lam]["eval"]
        ild = sweep_results[lam]["ild"]
        tag = " (默认)" if abs(lam - lam_default) < 1e-9 else ""
        lines.append(
            f"| MMR λ={lam}{tag} | {ev['n_users']} | {fmt(ev['recall'])} | {fmt(ev['ndcg'])} | "
            f"{fmt(ev['coverage'])} | {fmt(ild)} |"
        )
    lines.append("")
    lines.append(
        "### 口径②（分母=全部可评估用户，零候选记0；Coverage/ILD 概念上只对\"有候选用户\"有定义，本口径不重复列出）"
    )
    lines.append("")
    lines.append("| 方法 | n_users | Recall@10 | NDCG@10 |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| 重排前 (纯hgb Top-10, 无MMR) | {before_eval_d2['n_users']} | {fmt(before_eval_d2['recall'])} | "
        f"{fmt(before_eval_d2['ndcg'])} |"
    )
    for lam in sorted(sweep_results.keys()):
        ev_d2 = sweep_results[lam]["eval_d2"]
        tag = " (默认)" if abs(lam - lam_default) < 1e-9 else ""
        lines.append(f"| MMR λ={lam}{tag} | {ev_d2['n_users']} | {fmt(ev_d2['recall'])} | {fmt(ev_d2['ndcg'])} |")
    lines.append("")

    default_ev = sweep_results[lam_default]["eval"]
    default_ild = sweep_results[lam_default]["ild"]
    recall_change = (default_ev["recall"] - before_eval["recall"]) / before_eval["recall"] * 100 if before_eval["recall"] else float("nan")
    # 如实检测λ扫描是否真的单调 (此前发现: ILD/Coverage对λ单调, 但Recall/NDCG不一定,
    # 不能笼统断言"越小相关性越低"; 这里用实际数据判断, 不再硬编码方向性结论)
    lam_sorted = sorted(sweep_results.keys())
    ild_seq = [sweep_results[l]["ild"] for l in lam_sorted]
    cov_seq = [sweep_results[l]["eval"]["coverage"] for l in lam_sorted]
    recall_seq = [sweep_results[l]["eval"]["recall"] for l in lam_sorted]
    ndcg_seq = [sweep_results[l]["eval"]["ndcg"] for l in lam_sorted]
    ild_monotonic = all(ild_seq[i] >= ild_seq[i + 1] for i in range(len(ild_seq) - 1))
    cov_monotonic = all(cov_seq[i] >= cov_seq[i + 1] for i in range(len(cov_seq) - 1))
    recall_monotonic = all(recall_seq[i] <= recall_seq[i + 1] for i in range(len(recall_seq) - 1))
    ndcg_monotonic = all(ndcg_seq[i] <= ndcg_seq[i + 1] for i in range(len(ndcg_seq) - 1))
    lines.append(
        f"默认 λ={lam_default}：Recall@10 从 {fmt(before_eval['recall'])} 变为 {fmt(default_ev['recall'])}"
        f"（{'上升' if recall_change > 0 else '下降'} {fmt(abs(recall_change), 2)}%），"
        f"ILD 从 {fmt(before_ild)} 变为 {fmt(default_ild)}，"
        f"Coverage@10 从 {fmt(before_eval['coverage'])} 变为 {fmt(default_ev['coverage'])}。"
    )
    lines.append(
        f"λ 扫描单调性（λ从{lam_sorted[0]}增到{lam_sorted[-1]}，实际检测，非假设）："
        f"ILD {'单调降' if ild_monotonic else '**非单调**'}、"
        f"Coverage {'单调降' if cov_monotonic else '**非单调**'}、"
        f"Recall {'单调升' if recall_monotonic else '**非单调**'}、"
        f"NDCG {'单调升' if ndcg_monotonic else '**非单调**'}"
        f"（λ越大越偏相关性，越小越偏多样性，方向定义如此，但\"单调\"与否需看实测，不预设）。"
        + ("多样性指标（ILD/Coverage）符合MMR权衡的单调预期。" if ild_monotonic and cov_monotonic else "")
        + ("相关性指标（Recall/NDCG）也呈单调。" if recall_monotonic and ndcg_monotonic else
           "相关性指标（Recall/NDCG）**不是单调的**，不能笼统断言\"λ越小相关性越低\"，需以上表实际数值为准。")
    )
    lines.append("")

    lines.append("## 三、示例用户对比")
    lines.append("")
    for ex in examples:
        lines.append(f"### user_idx={ex['user_idx']}")
        lines.append("")
        lines.append("重排前 Top-10：")
        for pid, label in ex["before"]:
            lines.append(f"- `{pid}`：{label}…")
        lines.append("")
        lines.append(f"重排后 Top-10（MMR λ={lam_default}）：")
        for pid, label in ex["after"]:
            lines.append(f"- `{pid}`：{label}…")
        lines.append("")

    lines.append("## 四、合理性自检")
    lines.append("")
    if sanity_notes:
        lines.append("**⚠️ 存在异常，未做任何调参掩盖，如实呈现：**")
        for note in sanity_notes:
            lines.append(f"- {note}")
    else:
        recall_dir = "下降" if recall_change < 0 else ("上升" if recall_change > 0 else "持平")
        lines.append(
            f"Recall@10 相对{recall_dir} {fmt(abs(recall_change), 2)}%（未暴跌超过50%；"
            f"如实说明：本次实测方向是{recall_dir}，不预设一定是下降），"
            f"ILD 由 {fmt(before_ild)} 升至 {fmt(default_ild)}，"
            f"Coverage@10 由 {fmt(before_eval['coverage'])} 升至 {fmt(default_ev['coverage'])}，"
            "多样性符合预期方向（上升），自检通过。"
        )
    lines.append("")

    lines.append("## 五、业务规则接口")
    lines.append("")
    lines.append(
        "已在 `src/rerank.py` 预留 `apply_business_rules(candidates, rules=None)` 可插拔钩子，"
        "本次未启用任何具体规则（数据缺\"图文/视频\"\"运营推广\"\"可靠类目\"等字段），"
        "留待后续如有需求再接入。"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
