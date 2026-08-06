"""Supplementary experiment (company-requested item 1): layered metrics that
strictly separate the recall layer's whole-catalog ceiling (ItemCF
Recall@candidate-pool-size) from the ranking layer's in-pool efficiency
(how much of that ceiling the ranker actually surfaces into Top-10), plus two
new rank-shift diagnostics. valid only. Does not touch config.yaml, does not
touch the test set, does not retrain/overwrite any stage 4/5/6 artifact or
report.

Per the task's explicit citation whitelist (only these two, everything else
below is freshly computed by this script):
  - ItemCF Recall/HitRate/NDCG/Coverage @10/@20/@50 -> reports/recall_eval.md
  - hgb holdout AUC = 0.9534 -> reports/ranking_eval.md / reports/auc_fix.md
"""
import sys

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

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
REPORT_PATH = "reports/layered_metrics.md"
RUN_TAG = "scripts/layered_metrics.py"

# Cited from reports/recall_eval.md "## valid 集结果" table (K=10/20/50). NOT
# recomputed here per task instruction §一.2 ("从已有报告取，注明来源、不重算").
CITED_RECALL_SOURCE = "reports/recall_eval.md 「## valid 集结果」表 (K=10/20/50)，本次不重算"
CITED_RECALL = {
    10: {
        "d1": {"n_users": 3757, "recall": 0.0142, "hitrate": 0.0319, "ndcg": 0.0098, "coverage": 0.2010},
        "d2": {"n_users": 3780, "recall": 0.0141, "hitrate": 0.0317, "ndcg": 0.0097},
    },
    20: {
        "d1": {"n_users": 3757, "recall": 0.0255, "hitrate": 0.0546, "ndcg": 0.0134, "coverage": 0.2937},
        "d2": {"n_users": 3780, "recall": 0.0254, "hitrate": 0.0542, "ndcg": 0.0133},
    },
    50: {
        "d1": {"n_users": 3757, "recall": 0.0735, "hitrate": 0.1443, "ndcg": 0.0260, "coverage": 0.3933},
        "d2": {"n_users": 3780, "recall": 0.0730, "hitrate": 0.1434, "ndcg": 0.0259},
    },
}

# Cited from reports/ranking_eval.md §一 (hgb, holdout 上评估). NOT rerun here
# per task instruction §二.4.
CITED_AUC_HGB = 0.9534
CITED_AUC_SOURCE = "reports/ranking_eval.md §一 / reports/auc_fix.md（hgb, holdout AUC），本次不重跑"

# Cross-check reference only (not used as a substitute for this script's own
# computation): reports/ranking_eval.md §四 端到端表, hgb, K=10.
REF_RANKING_EVAL_AFTER10 = {"d1_recall": 0.1204, "d2_recall": 0.1197}


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def pct(x, digits=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.{digits}f}%"


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    min_train_history = config["eval"]["min_train_history"]
    excluded = config["ranking"].get("excluded_features", [])
    run_tag = f"{RUN_TAG} (seed={seed}, period=valid only, excluded_features={excluded})"

    print("=" * 60)
    print("加载数据 (阶段1/2/4a既有产物, 只读)")
    print("=" * 60)
    print(f"运行标识: {run_tag}")
    train = pd.read_csv(
        f"{ARTIFACTS_DIR}/train.csv",
        usecols=["UserId", "product_id", "Score", "HelpfulnessNumerator", "HelpfulnessDenominator"],
    )
    valid = pd.read_csv(f"{ARTIFACTS_DIR}/valid.csv", usecols=["UserId", "product_id", "Score"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    features = pd.read_csv(f"{ARTIFACTS_DIR}/ranking_features_valid.csv")
    feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"train={len(train)}, valid={len(valid)}, itemcf_candidates={len(itemcf_candidates)}")
    print(f"排序特征 (已排除 {excluded}, 剩 {len(feature_cols)}): {feature_cols}")

    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))
    item_universe_size = len(item_map)

    print()
    print("=" * 60)
    print(f"可评估用户 (train >= {min_train_history} 条历史 且 valid 有交互)")
    print("=" * 60)
    valid_eval_raw = compute_eligible_users(train, valid, min_train_history)
    valid_eval_idx = {user_idx_of[u] for u in valid_eval_raw}
    print(f"valid 可评估用户数: {len(valid_eval_idx)}")
    valid_gt = build_ground_truth(valid, user_idx_of, valid_eval_idx)

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("一、召回层：候选池天花板 (Recall@100，双口径，本次真实计算)")
    print("=" * 60)
    recall_ceiling_d1 = evaluate_method(
        itemcf_candidates, valid_eval_idx, valid_gt, item_id_of, [10, 100], item_universe_size, "with_candidates"
    )
    recall_ceiling_d2 = evaluate_method(
        itemcf_candidates, valid_eval_idx, valid_gt, item_id_of, [10, 100], item_universe_size, "all_eval_users"
    )
    for k in (10, 100):
        e1, e2 = recall_ceiling_d1[k], recall_ceiling_d2[k]
        print(f"  K={k} 口径①: n_users={e1['n_users']}, recall={fmt(e1['recall'])}, "
              f"hitrate={fmt(e1['hitrate'])}, ndcg={fmt(e1['ndcg'])}, coverage={fmt(e1.get('coverage'))}")
        print(f"  K={k} 口径②: n_users={e2['n_users']}, recall={fmt(e2['recall'])}, "
              f"hitrate={fmt(e2['hitrate'])}, ndcg={fmt(e2['ndcg'])}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("二、排序层：全量valid重新拟合hgb最终模型 + 对候选池重打分 (本次真实执行)")
    print("=" * 60)
    final_ranker = fit_ranker("hgb", features, feature_cols, config, seed)
    print(f"hgb 已在全部 {len(features)} 条 valid 样本上重新拟合 (与 ranking_eval.md §五方法完全一致)")

    cand_full = itemcf_candidates[itemcf_candidates["user_idx"].isin(valid_eval_idx)].copy()
    print(f"待重排序的候选行数: {len(cand_full)}, 涉及用户数: {cand_full['user_idx'].nunique()}")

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
    assert cand_missing["itemcf_missing_overall"] == 0
    print(f"候选特征矩阵 shape: {cand_features.shape}, itemcf特征缺失(应为0): {cand_missing['itemcf_missing_overall']}")

    model_scores = final_ranker.score(cand_features)
    rescored = cand_features[["user_idx", "item_idx"]].copy()
    rescored["score"] = model_scores
    rescored = rescored.sort_values(["user_idx", "score"], ascending=[True, False])
    rescored["rank"] = rescored.groupby("user_idx").cumcount() + 1

    after_d1 = evaluate_method(rescored, valid_eval_idx, valid_gt, item_id_of, [10], item_universe_size, "with_candidates")
    after_d2 = evaluate_method(rescored, valid_eval_idx, valid_gt, item_id_of, [10], item_universe_size, "all_eval_users")
    print(f"  排序后(hgb) K=10 口径①: n_users={after_d1[10]['n_users']}, recall={fmt(after_d1[10]['recall'])}, "
          f"hitrate={fmt(after_d1[10]['hitrate'])}, ndcg={fmt(after_d1[10]['ndcg'])}")
    print(f"  排序后(hgb) K=10 口径②: n_users={after_d2[10]['n_users']}, recall={fmt(after_d2[10]['recall'])}, "
          f"hitrate={fmt(after_d2[10]['hitrate'])}, ndcg={fmt(after_d2[10]['ndcg'])}")
    print(f"  交叉核对 (对照 reports/ranking_eval.md §四 K=10 hgb, 本次不作为数字来源，仅核对方法一致性): "
          f"口径①Recall官方={REF_RANKING_EVAL_AFTER10['d1_recall']} vs 本次={fmt(after_d1[10]['recall'])}; "
          f"口径②Recall官方={REF_RANKING_EVAL_AFTER10['d2_recall']} vs 本次={fmt(after_d2[10]['recall'])}")

    pool_efficiency_d1 = after_d1[10]["recall"] / recall_ceiling_d1[100]["recall"] if recall_ceiling_d1[100]["recall"] else float("nan")
    pool_efficiency_d2 = after_d2[10]["recall"] / recall_ceiling_d2[100]["recall"] if recall_ceiling_d2[100]["recall"] else float("nan")
    print(f"  池内效率 口径①: {fmt(after_d1[10]['recall'])} / {fmt(recall_ceiling_d1[100]['recall'])} = {pct(pool_efficiency_d1)}")
    print(f"  池内效率 口径②: {fmt(after_d2[10]['recall'])} / {fmt(recall_ceiling_d2[100]['recall'])} = {pct(pool_efficiency_d2)}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("三、命中率与平均排名变化 (新算)")
    print("=" * 60)
    before_d1_hr = recall_ceiling_d1[10]["hitrate"]
    before_d2_hr = recall_ceiling_d2[10]["hitrate"]
    after_d1_hr = after_d1[10]["hitrate"]
    after_d2_hr = after_d2[10]["hitrate"]
    print(f"  HitRate@10 口径①: 排序前={fmt(before_d1_hr)} -> 排序后(hgb)={fmt(after_d1_hr)}")
    print(f"  HitRate@10 口径②: 排序前={fmt(before_d2_hr)} -> 排序后(hgb)={fmt(after_d2_hr)}")

    rank_before_df = cand_full[["user_idx", "item_idx", "rank"]].rename(columns={"rank": "rank_before"})
    rank_after_df = rescored[["user_idx", "item_idx", "rank"]].rename(columns={"rank": "rank_after"})
    merged = rank_before_df.merge(rank_after_df, on=["user_idx", "item_idx"], how="inner")
    assert len(merged) == len(cand_full), "候选池前后排名合并应逐行对应，行数不一致说明重打分丢行"

    merged["product_id"] = merged["item_idx"].map(item_id_of)
    gt_rows = [(u, pid) for u, pids in valid_gt.items() for pid in pids]
    gt_df = pd.DataFrame(gt_rows, columns=["user_idx", "product_id"])
    gt_df["is_hit"] = True
    merged = merged.merge(gt_df, on=["user_idx", "product_id"], how="left")
    merged["is_hit"] = merged["is_hit"].fillna(False)
    hits = merged[merged["is_hit"]].copy()
    hits["improvement"] = hits["rank_before"] - hits["rank_after"]  # positive = moved to a better (lower) rank

    n_hits = len(hits)
    n_users_with_hits = hits["user_idx"].nunique()
    mean_rank_before = float(hits["rank_before"].mean())
    mean_rank_after = float(hits["rank_after"].mean())
    mean_improvement = float(hits["improvement"].mean())
    pct_improved = float((hits["improvement"] > 0).mean())
    pct_worsened = float((hits["improvement"] < 0).mean())
    pct_unchanged = float((hits["improvement"] == 0).mean())
    print(f"  候选池内真实命中物品行数: {n_hits} (涉及 {n_users_with_hits} 个用户)")
    print(f"  排序前平均排名: {fmt(mean_rank_before,2)}, 排序后平均排名: {fmt(mean_rank_after,2)}")
    print(f"  平均提升名次 (排序前-排序后, 正=变好): {fmt(mean_improvement,2)}")
    print(f"  提升为正/为负/持平占比: {pct(pct_improved)} / {pct(pct_worsened)} / {pct(pct_unchanged)}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(
        run_tag, len(valid_eval_idx), recall_ceiling_d1, recall_ceiling_d2,
        after_d1, after_d2, pool_efficiency_d1, pool_efficiency_d2,
        n_hits, n_users_with_hits, mean_rank_before, mean_rank_after, mean_improvement,
        pct_improved, pct_worsened, pct_unchanged,
    )
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")


def build_report(
    run_tag, n_eval_users, recall_ceiling_d1, recall_ceiling_d2,
    after_d1, after_d2, pool_efficiency_d1, pool_efficiency_d2,
    n_hits, n_users_with_hits, mean_rank_before, mean_rank_after, mean_improvement,
    pct_improved, pct_worsened, pct_unchanged,
):
    lines = []
    lines.append("# 补充实验：分层指标——召回层全库天花板 vs 排序层池内效率 (valid, 只读补充实验)")
    lines.append("")
    lines.append("**运行标识**（本报告标注为「本次运行」的数字均来自此单次执行；标注为「引用」的数字"
                 "均来自已发布报告，未重算/未重跑）：")
    lines.append(f"`{run_tag}`")
    lines.append("")
    lines.append(
        "**背景**：周报用「排序前 Recall@10=0.0142 → 排序后 0.1204」直接对比，容易被误读为排序层"
        "凭空创造了 8.48 倍效果。实际上排序层只能在 ItemCF 已召回的候选池内部重排，其效果上限是"
        "候选池本身的 Recall@候选池大小（当前 `itemcf.topn_candidates=100`）。本报告把「召回层能"
        "召回多少」和「排序层把召回到的东西挤进 Top-10 的效率」拆开报告。"
    )
    lines.append("")
    lines.append(
        "**范围声明**：只在 valid 上执行，未触碰 test；未修改 `config.yaml`、未改任何模型/超参；"
        "未重跑或覆盖阶段4/5/6已产出的任何 artifacts/reports。"
    )
    lines.append("")
    lines.append(f"valid 可评估用户数：**{n_eval_users}**（train 期历史≥3 且 valid 期有交互，与阶段3口径一致）。")
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 一、召回层：全库 Recall 完整梯度（含候选池天花板 Recall@100）")
    lines.append("")
    lines.append(f"K=10/20/50 三行**引用**自 {CITED_RECALL_SOURCE}；K=100 两行为**本次运行**真实计算"
                 "（同一套 `itemcf_candidates.csv`、同一套评估函数，K=100 即候选池全量，是排序层"
                 "无论怎么优化都无法超越的天花板）。")
    lines.append("")
    lines.append("### 口径①（分母=有候选用户）")
    lines.append("")
    lines.append("| K | 来源 | n_users | Recall | HitRate | NDCG | Coverage |")
    lines.append("|---|---|---|---|---|---|---|")
    for k in (10, 20, 50):
        c = CITED_RECALL[k]["d1"]
        lines.append(f"| {k} | 引用 | {c['n_users']} | {fmt(c['recall'])} | {fmt(c['hitrate'])} | {fmt(c['ndcg'])} | {fmt(c['coverage'])} |")
    e = recall_ceiling_d1[100]
    lines.append(f"| **100（候选池天花板）** | **本次运行** | {e['n_users']} | **{fmt(e['recall'])}** | {fmt(e['hitrate'])} | {fmt(e['ndcg'])} | {fmt(e.get('coverage'))} |")
    lines.append("")
    lines.append("### 口径②（分母=全部可评估用户，零候选记0）")
    lines.append("")
    lines.append("| K | 来源 | n_users | Recall | HitRate | NDCG |")
    lines.append("|---|---|---|---|---|---|")
    for k in (10, 20, 50):
        c = CITED_RECALL[k]["d2"]
        lines.append(f"| {k} | 引用 | {c['n_users']} | {fmt(c['recall'])} | {fmt(c['hitrate'])} | {fmt(c['ndcg'])} |")
    e2 = recall_ceiling_d2[100]
    lines.append(f"| **100（候选池天花板）** | **本次运行** | {e2['n_users']} | **{fmt(e2['recall'])}** | {fmt(e2['hitrate'])} | {fmt(e2['ndcg'])} |")
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 二、排序层：池内效率")
    lines.append("")
    lines.append(f"AUC=**{CITED_AUC_HGB}**（**引用** {CITED_AUC_SOURCE}）。AUC 衡量的是候选池内正负样本"
                 "（valid 期正样本 vs 采样负样本）的区分能力，是一个**池内的分类指标**；下面的 Recall "
                 "是**全库口径**（分母覆盖全部可评估用户的全部真实交互，含候选池外命中不到的部分），"
                 "两者口径不同，**不可直接比较数值大小**。")
    lines.append("")
    lines.append("| 指标 | 口径①（有候选用户） | 口径②（全部可评估用户） | 来源 |")
    lines.append("|---|---|---|---|")
    lines.append(f"| 召回层候选池天花板 Recall@100 | {fmt(recall_ceiling_d1[100]['recall'])} | {fmt(recall_ceiling_d2[100]['recall'])} | 本次运行（同上§一） |")
    lines.append(f"| 排序后(hgb) Recall@10 | {fmt(after_d1[10]['recall'])} | {fmt(after_d2[10]['recall'])} | **本次运行**（全量valid重新拟合hgb+对候选池重打分） |")
    lines.append(f"| **池内效率** = 排序后Recall@10 ÷ 候选池天花板Recall@100 | **{pct(pool_efficiency_d1)}** | **{pct(pool_efficiency_d2)}** | 本次运行，两数相除 |")
    lines.append("")
    lines.append(
        f"**交叉核对**（不作为本报告数字来源，仅验证本次重新拟合的模型与方法与既有官方报告一致）："
        f"`reports/ranking_eval.md` §四 端到端表 hgb K=10 口径①Recall=**{REF_RANKING_EVAL_AFTER10['d1_recall']}**、"
        f"口径②Recall=**{REF_RANKING_EVAL_AFTER10['d2_recall']}**，与本次运行结果"
        f"（口径①{fmt(after_d1[10]['recall'])}、口径②{fmt(after_d2[10]['recall'])}）"
        f"{'完全一致' if abs(after_d1[10]['recall']-REF_RANKING_EVAL_AFTER10['d1_recall'])<1e-4 and abs(after_d2[10]['recall']-REF_RANKING_EVAL_AFTER10['d2_recall'])<1e-4 else '存在差异（如实标注，未强行对齐）'}。"
    )
    lines.append("")
    lines.append(
        f"**含义**：候选池里已经真实存在的命中（天花板 Recall@100），排序层把其中"
        f"口径①下 **{pct(pool_efficiency_d1)}**、口径②下 **{pct(pool_efficiency_d2)}** 挤进了 Top-10。"
        "换句话说，排序前后 Recall@10 从 0.0142 涨到 0.1204，这个提升不是排序层"
        "「凭空创造」出来的——候选池里本来就有更多命中（Recall@100 远高于 Recall@10），排序层的"
        "真实工作是把候选池内已经存在、但排在10名开外的命中挪到前10名，池内效率数字是对这个"
        "「挪动能力」的直接量化，而不是对「召回上限」的量化（召回上限是§一的候选池天花板决定的，"
        "排序层无法超越它）。"
    )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 三、命中率与平均排名变化（新算，本次运行）")
    lines.append("")
    lines.append("### HitRate@10 排序前 vs 排序后")
    lines.append("")
    lines.append("| 口径 | 排序前(纯ItemCF) | 排序后(hgb) |")
    lines.append("|---|---|---|")
    lines.append(f"| 口径①（有候选用户） | {fmt(recall_ceiling_d1[10]['hitrate'])} | {fmt(after_d1[10]['hitrate'])} |")
    lines.append(f"| 口径②（全部可评估用户） | {fmt(recall_ceiling_d2[10]['hitrate'])} | {fmt(after_d2[10]['hitrate'])} |")
    lines.append("")
    lines.append("### 候选池内真实命中物品的排名变化")
    lines.append("")
    lines.append(
        "定义：对每个 valid 可评估用户，取其 ItemCF 候选池中「同时也是该用户 valid 期真实交互过」"
        "的物品（即候选池内的真实命中）。排序前排名 = 该物品按 itemcf_score 降序在该用户候选池内"
        "的排名（`itemcf_candidates.csv` 自带的 `rank` 列）；排序后排名 = 该物品按 hgb 分数降序在"
        "同一候选池内重新排出的排名。提升名次 = 排序前排名 − 排序后排名（正数=排序后名次更靠前/"
        "更好）。"
    )
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---|")
    lines.append(f"| 候选池内真实命中物品行数 | {n_hits}（涉及 {n_users_with_hits} 个用户） |")
    lines.append(f"| 排序前平均排名 | {fmt(mean_rank_before,2)} |")
    lines.append(f"| 排序后平均排名 | {fmt(mean_rank_after,2)} |")
    lines.append(f"| 平均提升名次 | {fmt(mean_improvement,2)} |")
    lines.append(f"| 提升为正（排序后更靠前）占比 | {pct(pct_improved)} |")
    lines.append(f"| 提升为负（排序后更靠后）占比 | {pct(pct_worsened)} |")
    lines.append(f"| 持平占比 | {pct(pct_unchanged)} |")
    lines.append("")
    if pct_worsened > 0:
        lines.append(
            f"**如实说明**：{pct(pct_worsened)} 的命中物品排序后名次反而变差（不是全部命中都被"
            "排序层改善），这是本次真实运行的结果，未挑选子集掩盖。"
        )
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 四、真实性说明")
    lines.append("")
    lines.append(
        "- 本报告除「引用」明确标注的两类数字（ItemCF Recall/HitRate/NDCG/Coverage@10/20/50 来自"
        "`reports/recall_eval.md`；hgb holdout AUC=0.9534 来自 `reports/ranking_eval.md`/"
        "`reports/auc_fix.md`）外，全部数字来自本次脚本单次执行的真实输出，未从已有报告反推或"
        "编造。"
    )
    lines.append(
        "- 未修改 `config.yaml`、未改动任何模型/超参/排序配置，未触碰 test 集，未重跑或覆盖阶段"
        "4/5/6已产出的任何 artifacts/reports。"
    )
    lines.append(
        "- 排序层最终模型的重新拟合方法（全量valid拟合hgb + 对候选池重打分）与 "
        "`scripts/train_ranker.py` §五/六完全一致，本次结果与 `reports/ranking_eval.md` 的交叉"
        "核对已在 §二列出，用于验证本次独立执行复现了官方方法。"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
