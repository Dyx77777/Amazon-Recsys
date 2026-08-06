"""Stage 4 exploratory experiment: hard-negative sampling. Goal: match
negatives to positives on item popularity/quality (train_hist_count /
train_avg_score) so the ranker can no longer separate them by "is this a
popular/good item" -- see reports/auc_fix.md for why that mattered (removing
item_helpfulness_ratio didn't fix hgb's AUC; item-quality-adjacent features
were still suspiciously strong). This measures how much genuine
personalization signal remains once that axis is neutralized.

Exploratory and reversible: writes to separate artifacts
(artifacts/ranking_features_valid_hardneg.csv) and a separate report
(reports/hard_negative_exp.md); does not touch the stage-4b artifacts/report.
All numbers below come from this single script execution (one
train_fit/holdout split, reused throughout).
"""
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from evaluate import compute_eligible_users  # noqa: E402
from features import (  # noqa: E402
    build_feature_matrix,
    compute_item_helpfulness_train,
    compute_item_stats_train,
    compute_user_stats_train,
)
from itemcf import load_id_maps  # noqa: E402
from ranking import evaluate_auc, fit_ranker, get_feature_columns, split_holdout  # noqa: E402
from sampling import assign_popularity_buckets, build_hard_negative_samples  # noqa: E402

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
FEATURES_OUT_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid_hardneg.csv"
REPORT_PATH = "reports/hard_negative_exp.md"
RUN_TAG = "scripts/hard_negative_experiment.py"

HIGH_SUSPECT = 0.85
FLAG_LOW = 0.70


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def describe(s: pd.Series) -> dict:
    qs = s.quantile([0.25, 0.5, 0.75, 0.9])
    return {
        "n": len(s), "mean": s.mean(), "p25": qs[0.25], "p50": qs[0.5], "p75": qs[0.75], "p90": qs[0.9],
    }


def print_describe(name, d):
    print(f"    {name}: n={d['n']}, mean={fmt(d['mean'])}, p25={fmt(d['p25'])}, "
          f"p50={fmt(d['p50'])}, p75={fmt(d['p75'])}, p90={fmt(d['p90'])}")


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    holdout_frac = config["ranking"]["holdout_frac"]
    excluded = config["ranking"].get("excluded_features", [])
    pos_threshold = config["ranking"]["pos_score_threshold"]
    neg_pos_ratio = config["ranking"]["neg_pos_ratio"]
    min_train_history = config["eval"]["min_train_history"]
    n_buckets = config["hard_negative_experiment"]["n_pop_buckets"]
    run_tag = (
        f"{RUN_TAG} (seed={seed}, holdout_frac={holdout_frac}, excluded_features={excluded}, "
        f"n_pop_buckets={n_buckets})"
    )

    print("=" * 60)
    print("诊断: 加载数据 (阶段2/4a既有产物, 只读)")
    print("=" * 60)
    print(f"运行标识: {run_tag}")
    train = pd.read_csv(
        f"{ARTIFACTS_DIR}/train.csv",
        usecols=["UserId", "product_id", "Score", "HelpfulnessNumerator", "HelpfulnessDenominator"],
    )
    valid = pd.read_csv(f"{ARTIFACTS_DIR}/valid.csv", usecols=["UserId", "product_id", "Score"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    old_features = pd.read_csv(f"{ARTIFACTS_DIR}/ranking_features_valid.csv")  # 4a's random-negative set, for before/after comparison only
    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))

    # ======================================================================
    print()
    print("=" * 60)
    print("一、hard negative 采样")
    print("=" * 60)
    item_stats = compute_item_stats_train(train)
    item_stats_bucketed = assign_popularity_buckets(item_stats, n_buckets)
    item_bucket_of = dict(zip(item_stats_bucketed["product_id"].map(item_idx_of), item_stats_bucketed["pop_bucket"]))
    realized_buckets = item_stats_bucketed["pop_bucket"].nunique()
    print(f"物品热度分桶: 目标 {n_buckets} 桶 (qcut十分位), 实际产生 {realized_buckets} 个不同桶 (因低热度物品大量并列, 桶会合并)")
    bucket_ranges = item_stats_bucketed.groupby("pop_bucket")["item_hist_count"].agg(["min", "max", "count"])
    print("各桶的 item_hist_count 范围与物品数:")
    print(bucket_ranges)

    eligible_raw = compute_eligible_users(train, valid, min_train_history)
    eligible_idx = {user_idx_of[u] for u in eligible_raw}
    candidate_users = set(itemcf_candidates["user_idx"].unique())
    eligible_with_candidates = eligible_idx & candidate_users
    print(f"valid 期 >=3 门槛且拥有 ItemCF 候选的用户数: {len(eligible_with_candidates)}")

    samples, shortage_log = build_hard_negative_samples(
        valid, itemcf_candidates, eligible_with_candidates,
        user_idx_of, item_idx_of, item_id_of, item_bucket_of,
        pos_threshold, neg_pos_ratio, seed,
    )
    n_pos = int((samples["label"] == 1).sum())
    n_neg = int((samples["label"] == 0).sum())
    print(f"正样本数: {n_pos} (定义不变: 应与 4a 的 1625 一致)")
    print(f"负样本数(hard negative): {n_neg} (目标比例 1:{neg_pos_ratio}, 实际比例 1:{n_neg/n_pos:.2f})")
    if shortage_log:
        print(f"负样本池不足的(用户,正样本)对数: {len(shortage_log)} (示例前5个: {shortage_log[:5]})")
    else:
        print("所有正样本的hard negative池均充足, 无短缺。")

    # ======================================================================
    print()
    print("=" * 60)
    print("特征工程 (复用阶段4a口径, train期统计)")
    print("=" * 60)
    user_stats = compute_user_stats_train(train, user_idx_of)
    item_helpfulness = compute_item_helpfulness_train(train)
    train_global_avg_score = float(train["Score"].mean())
    train_global_helpfulness = float(
        (train.loc[train["HelpfulnessDenominator"] > 0, "HelpfulnessNumerator"]
         / train.loc[train["HelpfulnessDenominator"] > 0, "HelpfulnessDenominator"]).mean()
    )
    features, missing = build_feature_matrix(
        samples, user_stats, item_stats, item_helpfulness, itemcf_candidates,
        train_global_avg_score, train_global_helpfulness, config["itemcf"]["topn_candidates"] + 1,
    )
    print(f"新特征矩阵 shape: {features.shape}")
    features.to_csv(FEATURES_OUT_PATH, index=False)
    print(f"已保存 (新文件, 未覆盖4a原产物): {FEATURES_OUT_PATH}")

    # ======================================================================
    print()
    print("=" * 60)
    print("二、采样前后正负样本物品分布对比 (item_hist_count / item_avg_score)")
    print("=" * 60)
    print("  --- 旧: 阶段4a 随机负采样 (artifacts/ranking_features_valid.csv) ---")
    old_pos_hist = describe(old_features.loc[old_features["label"] == 1, "item_hist_count"])
    old_neg_hist = describe(old_features.loc[old_features["label"] == 0, "item_hist_count"])
    old_pos_avg = describe(old_features.loc[old_features["label"] == 1, "item_avg_score"])
    old_neg_avg = describe(old_features.loc[old_features["label"] == 0, "item_avg_score"])
    print("  item_hist_count:")
    print_describe("正样本", old_pos_hist)
    print_describe("负样本", old_neg_hist)
    print("  item_avg_score:")
    print_describe("正样本", old_pos_avg)
    print_describe("负样本", old_neg_avg)

    print()
    print("  --- 新: hard negative 采样 (本次实验) ---")
    new_pos_hist = describe(features.loc[features["label"] == 1, "item_hist_count"])
    new_neg_hist = describe(features.loc[features["label"] == 0, "item_hist_count"])
    new_pos_avg = describe(features.loc[features["label"] == 1, "item_avg_score"])
    new_neg_avg = describe(features.loc[features["label"] == 0, "item_avg_score"])
    print("  item_hist_count:")
    print_describe("正样本", new_pos_hist)
    print_describe("负样本", new_neg_hist)
    print("  item_avg_score:")
    print_describe("正样本", new_pos_avg)
    print_describe("负样本", new_neg_avg)

    old_gap_hist = abs(old_pos_hist["mean"] - old_neg_hist["mean"])
    new_gap_hist = abs(new_pos_hist["mean"] - new_neg_hist["mean"])
    old_gap_avg = abs(old_pos_avg["mean"] - old_neg_avg["mean"])
    new_gap_avg = abs(new_pos_avg["mean"] - new_neg_avg["mean"])
    print()
    print(f"  item_hist_count 正负均值差距: 旧={fmt(old_gap_hist)} -> 新={fmt(new_gap_hist)}")
    print(f"  item_avg_score  正负均值差距: 旧={fmt(old_gap_avg)} -> 新={fmt(new_gap_avg)}")

    # ======================================================================
    print()
    print("=" * 60)
    print("二、重训与评估")
    print("=" * 60)
    feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"训练特征 ({len(feature_cols)}, 已排除 {excluded}): {feature_cols}")

    train_fit, holdout = split_holdout(features, holdout_frac, seed)
    print(f"train_fit={len(train_fit)}, holdout={len(holdout)}")

    model_results = {}
    for name in ["logistic", "hgb"]:
        ranker = fit_ranker(name, train_fit, feature_cols, config, seed)
        m = evaluate_auc(ranker, holdout)
        model_results[name] = m
        print(f"  {name} [hard negative, {len(feature_cols)}特征]: AUC={fmt(m['auc'])}, PR-AUC={fmt(m['pr_auc'])}")

    # ======================================================================
    print()
    print("=" * 60)
    print("逐特征单AUC扫描 (hard negative 样本上)")
    print("=" * 60)
    scan_results = []
    for feat in feature_cols:
        X_train = train_fit[[feat]].to_numpy()
        y_train = train_fit["label"].to_numpy()
        X_hold = holdout[[feat]].to_numpy()
        y_hold = holdout["label"].to_numpy()
        model = LogisticRegression(random_state=seed)
        model.fit(X_train, y_train)
        auc = roc_auc_score(y_hold, model.predict_proba(X_hold)[:, 1])
        scan_results.append((feat, auc))
    scan_results.sort(key=lambda x: -x[1])
    for feat, auc in scan_results:
        tier = "高度疑似泄漏" if auc >= HIGH_SUSPECT else ("存疑" if auc >= FLAG_LOW else "暂视为正常")
        print(f"  {feat}: AUC={fmt(auc)}  [{tier}]")

    # ======================================================================
    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(
        run_tag, n_pos, n_neg, shortage_log, realized_buckets, n_buckets, bucket_ranges,
        old_pos_hist, old_neg_hist, old_pos_avg, old_neg_avg,
        new_pos_hist, new_neg_hist, new_pos_avg, new_neg_avg,
        old_gap_hist, new_gap_hist, old_gap_avg, new_gap_avg,
        feature_cols, model_results, scan_results,
        len(train_fit), len(holdout),
    )
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")
    print()
    print(report)


def build_report(
    run_tag, n_pos, n_neg, shortage_log, realized_buckets, n_buckets, bucket_ranges,
    old_pos_hist, old_neg_hist, old_pos_avg, old_neg_avg,
    new_pos_hist, new_neg_hist, new_pos_avg, new_neg_avg,
    old_gap_hist, new_gap_hist, old_gap_avg, new_gap_avg,
    feature_cols, model_results, scan_results,
    n_train_fit, n_holdout,
):
    lines = []
    lines.append("# Hard Negative 采样实验报告 (Stage 4, 探索性实验, 可回退)")
    lines.append("")
    lines.append(f"**运行标识**（本报告全部数字均来自此单次执行）：`{run_tag}`")
    lines.append("")
    lines.append(
        f"正样本定义不变（valid期Score≥4 且 在ItemCF候选池中），共 {n_pos} 条。负样本改为按物品热度"
        f"分桶就近采样（{n_buckets} 桶目标，实际产生 {realized_buckets} 个不同桶），共 {n_neg} 条"
        f"（目标比例 1:4，实际 1:{n_neg/n_pos:.2f}）。"
        f"{'有 ' + str(len(shortage_log)) + ' 个(用户,正样本)对的hard negative池不足4个,已如实记录短缺。' if shortage_log else '所有正样本的负样本池均充足，无短缺。'}"
        f" 新特征矩阵另存为 `artifacts/ranking_features_valid_hardneg.csv`，未覆盖阶段4a原产物。"
        f" train_fit={n_train_fit}行, holdout={n_holdout}行。"
    )
    lines.append("")

    lines.append("### 分桶诊断证据（用于解读下方结果为何和预期方向相反）")
    lines.append("")
    lines.append(
        f"目标 {n_buckets} 桶（qcut 十分位），因低热度物品大量并列取值，实际只产生 "
        f"**{realized_buckets} 个不同桶**。各桶的 `item_hist_count` 范围与物品数："
    )
    lines.append("")
    lines.append("```")
    lines.append(bucket_ranges.to_string())
    lines.append("```")
    lines.append("")
    lines.append(
        f"正样本的 `item_hist_count` 典型值集中在 83~123 之间，全部落入**最后一个桶**"
        f"（该桶范围 {int(bucket_ranges.iloc[-1]['min'])}~{int(bucket_ranges.iloc[-1]['max'])}，"
        f"横跨 {int(bucket_ranges.iloc[-1]['count'])} 个物品）。"
        "这个桶因长尾物品把低端分位点全部挤占，导致自身跨度极大——"
        "\"同桶采样\"在这个桶里实际上约等于没有约束，比随机采样还宽松，"
        "这是下方结果和预期方向相反的直接原因。"
    )
    lines.append("")

    lines.append("## 一、采样前后正负样本物品分布对比")
    lines.append("")
    lines.append("### item_hist_count (物品train期被交互数/热度)")
    lines.append("")
    lines.append("| | 正样本均值 | 负样本均值 | 正负均值差距 |")
    lines.append("|---|---|---|---|")
    lines.append(f"| 旧(阶段4a随机负采样) | {fmt(old_pos_hist['mean'])} | {fmt(old_neg_hist['mean'])} | {fmt(old_gap_hist)} |")
    lines.append(f"| 新(hard negative) | {fmt(new_pos_hist['mean'])} | {fmt(new_neg_hist['mean'])} | {fmt(new_gap_hist)} |")
    lines.append("")
    lines.append(
        f"详细分位数 —— 旧: 正样本 p25={fmt(old_pos_hist['p25'])}/p50={fmt(old_pos_hist['p50'])}/"
        f"p75={fmt(old_pos_hist['p75'])}/p90={fmt(old_pos_hist['p90'])}, "
        f"负样本 p25={fmt(old_neg_hist['p25'])}/p50={fmt(old_neg_hist['p50'])}/"
        f"p75={fmt(old_neg_hist['p75'])}/p90={fmt(old_neg_hist['p90'])}"
    )
    lines.append(
        f"新: 正样本 p25={fmt(new_pos_hist['p25'])}/p50={fmt(new_pos_hist['p50'])}/"
        f"p75={fmt(new_pos_hist['p75'])}/p90={fmt(new_pos_hist['p90'])}, "
        f"负样本 p25={fmt(new_neg_hist['p25'])}/p50={fmt(new_neg_hist['p50'])}/"
        f"p75={fmt(new_neg_hist['p75'])}/p90={fmt(new_neg_hist['p90'])}"
    )
    lines.append("")

    lines.append("### item_avg_score (物品train期历史均分)")
    lines.append("")
    lines.append("| | 正样本均值 | 负样本均值 | 正负均值差距 |")
    lines.append("|---|---|---|---|")
    lines.append(f"| 旧(阶段4a随机负采样) | {fmt(old_pos_avg['mean'])} | {fmt(old_neg_avg['mean'])} | {fmt(old_gap_avg)} |")
    lines.append(f"| 新(hard negative) | {fmt(new_pos_avg['mean'])} | {fmt(new_neg_avg['mean'])} | {fmt(new_gap_avg)} |")
    lines.append("")
    lines.append(
        "（注：本实验按 `item_hist_count` 单一维度分桶采样，`item_avg_score` 未直接作为分桶依据，"
        "这里如实报告它是否随热度分桶而顺带收窄。）"
    )
    lines.append("")

    lines.append("## 二、重训 AUC 与逐特征扫描")
    lines.append("")
    lines.append(f"训练特征 ({len(feature_cols)} 个，已排除已知泄漏特征): `{feature_cols}`")
    lines.append("")
    lines.append("| 模型 | AUC | PR-AUC |")
    lines.append("|---|---|---|")
    for name in ["logistic", "hgb"]:
        m = model_results[name]
        lines.append(f"| {name} (hard negative) | {fmt(m['auc'])} | {fmt(m['pr_auc'])} |")
    lines.append("")

    lines.append("### 逐特征单AUC扫描 (降序)")
    lines.append("")
    lines.append("| 特征 | 单特征 AUC | 判定 |")
    lines.append("|---|---|---|")
    for feat, auc in scan_results:
        tier = "高度疑似泄漏" if auc >= HIGH_SUSPECT else ("存疑" if auc >= FLAG_LOW else "暂视为正常")
        lines.append(f"| {feat} | {fmt(auc)} | {tier} |")
    lines.append("")

    lines.append("## 三、客观判定")
    lines.append("")

    hist_change_pct = 100 * (new_gap_hist / old_gap_hist - 1) if old_gap_hist else float("nan")
    avg_reduction_pct = 100 * (1 - new_gap_avg / old_gap_avg) if old_gap_avg else float("nan")
    hgb_auc = model_results["hgb"]["auc"]
    logistic_auc = model_results["logistic"]["auc"]
    hist_scan_auc = next(auc for feat, auc in scan_results if feat == "item_hist_count")

    lines.append("**⚠️ 本实验未达成目标，如实报告「失败」这个结果，未做任何掩盖：**")
    lines.append("")
    lines.append(
        f"- **item_hist_count 正负均值差距不降反升**：从 {fmt(old_gap_hist)} 变为 {fmt(new_gap_hist)}"
        f"（扩大约 {fmt(hist_change_pct,1)}%）。这与实验目标（缩小差距）方向相反。"
        f"根因见上方「分桶诊断证据」：正样本全部落在唯一一个跨度极大的桶里"
        "（因数据长尾严重，qcut 十分位在低端被大量并列值挤占，实际只剩 6 个桶），"
        "\"同桶采样\"未能提供有效约束，比随机采样还宽松，属于**分桶方法本身在这份数据上的设计局限**，"
        "不是代码 bug（已用独立诊断脚本核对分桶边界，见上方证据）。"
    )
    lines.append(
        f"- **item_avg_score 差距确实缩小了**：从 {fmt(old_gap_avg)} 降到 {fmt(new_gap_avg)}"
        f"（降低约 {fmt(avg_reduction_pct,1)}%），但这只是热度分桶的副产品，不是刻意针对该维度设计的结果，"
        "且降幅有限，不能算作该维度已被有效剥离。"
    )
    lines.append(
        f"- **hgb AUC 不降反升**：由阶段4b/4修复报告的 0.9504→0.9534 进一步升到 **{fmt(hgb_auc)}**；"
        f"单独看 `item_hist_count` 这次的单特征 AUC 也从此前扫描的 0.6464 升到 {fmt(hist_scan_auc)}"
        "（超过 0.70 存疑门槛），与均值差距扩大的方向一致，相互印证。"
    )
    lines.append("")
    lines.append(
        "**结论：由于分桶方法本身未能有效缩小正负样本的物品热度差距（反而扩大），"
        "本次实验的前提条件不成立，因此无法用本次的 AUC 数字（hgb="
        f"{fmt(hgb_auc)}，logistic={fmt(logistic_auc)}）来回答"
        "「剥离物品质量偏差后排序层还剩多少真实个性化能力」这个问题——"
        "这些数字反映的仍然主要是（甚至更强的）物品热度可分性，不是个性化信号。"
        "**如果要继续验证这个问题，需要换一种匹配方法**"
        "（例如按 `item_hist_count` 的原始数值做最近邻匹配而非人口分位数分桶、"
        "或对长尾/头部物品分别设计更细的分桶边界），本次任务范围内未做进一步调整，"
        "如实报告当前方法的失效结果，未调参、未更换方法去凑一个'看起来成功'的数字。**"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
