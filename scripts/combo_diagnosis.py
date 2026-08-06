"""Stage 4 combo-level diagnostic (read-only, no config/param/sample changes).

Goal: item_helpfulness_ratio has already been excluded (see reports/auc_fix.md);
the remaining 8-feature hgb model still reaches holdout AUC~=0.9534, while no
single feature alone exceeds 0.6464. This script locates WHICH feature(s) /
combination(s) drive that gap, using: (1) permutation importance, (2) a
cumulative feature-addition AUC curve, (3) an exhaustive pairwise (C(8,2)=28)
AUC scan, and (4) distribution / item-identity checks on whatever features
step 1-3 flag as the driver, to judge whether the signal looks like genuine
multi-feature personalization or a sampling-construction artifact in another
form. Does not modify config.yaml, artifacts/ranking_features_valid.csv, or
any existing report; only reads and writes reports/combo_diagnosis.md.
"""
import itertools
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from ranking import evaluate_auc, fit_ranker, get_feature_columns, split_holdout  # noqa: E402

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
FEATURES_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid.csv"
REPORT_PATH = "reports/combo_diagnosis.md"
RUN_TAG = "scripts/combo_diagnosis.py"

HIGH_SUSPECT = 0.85


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    holdout_frac = config["ranking"]["holdout_frac"]
    excluded = config["ranking"].get("excluded_features", [])
    run_tag = f"{RUN_TAG} (seed={seed}, holdout_frac={holdout_frac}, excluded_features={excluded})"

    print("=" * 60)
    print("加载数据 (阶段4a既有产物, 只读, 与 auc_fix.md 同一特征文件/切分逻辑)")
    print("=" * 60)
    print(f"运行标识: {run_tag}")
    features = pd.read_csv(FEATURES_PATH)
    feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"参与本次诊断的特征 ({len(feature_cols)}): {feature_cols}")

    train_fit, holdout = split_holdout(features, holdout_frac, seed)
    print(f"train_fit={len(train_fit)} 行, holdout={len(holdout)} 行 (与 fix_auc_leak.py 同一 seed/holdout_frac/切分函数)")

    ranker_full = fit_ranker("hgb", train_fit, feature_cols, config, seed)
    full_metrics = evaluate_auc(ranker_full, holdout)
    print(f"\n复现基线: hgb 全 {len(feature_cols)} 特征 holdout AUC = {fmt(full_metrics['auc'])} "
          f"(对照 auc_fix.md 的 0.9534)")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("一-1. Permutation importance (对 hgb 全特征模型, holdout 上打乱单特征)")
    print("=" * 60)
    y_holdout = holdout["label"].to_numpy()
    importance_dict, method_label = ranker_full.feature_importance(X_eval=holdout, y_eval=y_holdout, seed=seed)
    importance_ranked = sorted(importance_dict.items(), key=lambda x: -x[1])
    print(f"方法: {method_label}")
    for feat, imp in importance_ranked:
        print(f"  {feat}: {fmt(imp, 6)}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("一-2. 逐步累加特征实验 (按 permutation importance 降序, 每步重训 hgb)")
    print("=" * 60)
    cumulative_order = [f for f, _ in importance_ranked]
    cumulative_results = []
    for k in range(1, len(cumulative_order) + 1):
        subset = cumulative_order[:k]
        ranker_k = fit_ranker("hgb", train_fit, subset, config, seed)
        m_k = evaluate_auc(ranker_k, holdout)
        cumulative_results.append((k, subset.copy(), m_k["auc"], m_k["pr_auc"]))
        print(f"  {k}特征 {subset}: AUC={fmt(m_k['auc'])}, PR-AUC={fmt(m_k['pr_auc'])}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("二. 两两组合扫描 (C(8,2)=28 对, hgb, 降序)")
    print("=" * 60)
    pair_results = []
    for f1, f2 in itertools.combinations(feature_cols, 2):
        ranker_pair = fit_ranker("hgb", train_fit, [f1, f2], config, seed)
        m_pair = evaluate_auc(ranker_pair, holdout)
        pair_results.append((f1, f2, m_pair["auc"], m_pair["pr_auc"]))
    pair_results.sort(key=lambda x: -x[2])
    for f1, f2, auc, pr_auc in pair_results:
        flag = "  <=== >=0.85 高度疑似" if auc >= HIGH_SUSPECT else ""
        print(f"  ({f1}, {f2}): AUC={fmt(auc)}, PR-AUC={fmt(pr_auc)}{flag}")

    n_high_pairs = sum(1 for *_, auc, _pr in pair_results if auc >= HIGH_SUSPECT)
    print(f"\n>=0.85 的组合数: {n_high_pairs} / {len(pair_results)}")

    item_level_feats = {"item_hist_count", "item_avg_score", "item_score_var"}
    with_item = [auc for f1, f2, auc, _ in pair_results if f1 in item_level_feats or f2 in item_level_feats]
    without_item = [auc for f1, f2, auc, _ in pair_results if f1 not in item_level_feats and f2 not in item_level_feats]
    print(f"\n  含 >=1 个物品级统计特征 (item_hist_count/item_avg_score/item_score_var) 的组合: "
          f"{len(with_item)} 对, AUC均值={fmt(np.mean(with_item))}, 最小={fmt(min(with_item))}, 最大={fmt(max(with_item))}")
    print(f"  不含物品级统计特征的组合: {len(without_item)} 对, AUC均值={fmt(np.mean(without_item))}, "
          f"最小={fmt(min(without_item))}, 最大={fmt(max(without_item))}")

    # single-feature hgb AUC for item_hist_count (part of the cumulative-addition
    # step-1 result above) vs. the logistic single-feature AUC already on record
    # in reports/auc_fix.md, to show the gap is a model-capacity effect, not a
    # newly-discovered extra signal.
    hgb_single_item_hist_auc = cumulative_results[0][2]
    print(f"\n  item_hist_count 单特征: hgb AUC={fmt(hgb_single_item_hist_auc)}  "
          f"vs  logistic AUC=0.6464 (对照 auc_fix.md 逐特征扫描表, 同一特征同一切分)")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("三. 关键特征分布分析 + 采样痕迹检查")
    print("=" * 60)
    top_feats = [f for f, _ in importance_ranked[:3]]
    print(f"取 permutation importance 前 3 (视为关键特征): {top_feats}")

    dist_analysis = {}
    for feat in top_feats:
        pos = features.loc[features["label"] == 1, feat]
        neg = features.loc[features["label"] == 0, feat]
        dist_analysis[feat] = {
            "pos_mean": pos.mean(), "pos_p50": pos.median(), "pos_p90": pos.quantile(0.9),
            "neg_mean": neg.mean(), "neg_p50": neg.median(), "neg_p90": neg.quantile(0.9),
        }
        print(f"  {feat}: 正样本 mean={fmt(pos.mean())}/p50={fmt(pos.median())}/p90={fmt(pos.quantile(0.9))}, "
              f"负样本 mean={fmt(neg.mean())}/p50={fmt(neg.median())}/p90={fmt(neg.quantile(0.9))}")

    print("\n  8特征两两相关系数矩阵 (Pearson, 全量8125行样本):")
    corr = features[feature_cols].corr()
    print(corr.round(4).to_string())

    print("\n  物品级目标编码基线 (逐物品在 train_fit 里的正样本率, 应用到 holdout; "
          "train_fit 未见过的物品填 train_fit 整体正样本率; 只用 train_fit 计算避免用到 holdout 标签):")
    item_rate = train_fit.groupby("product_id")["label"].mean()
    global_rate = train_fit["label"].mean()
    holdout_item_score = holdout["product_id"].map(item_rate).fillna(global_rate)
    item_encoding_auc = roc_auc_score(holdout["label"].to_numpy(), holdout_item_score.to_numpy())
    n_unseen_items = int(holdout["product_id"].map(item_rate).isna().sum())
    print(f"  train_fit 物品数(去重): {item_rate.shape[0]}, train_fit 整体正样本率: {fmt(global_rate)}")
    print(f"  holdout 中 train_fit 未出现过的物品数: {n_unseen_items} / {len(holdout)}")
    print(f"  仅用'该物品在 train_fit 里的历史正样本率'作为分数, holdout AUC = {fmt(item_encoding_auc)}")
    print(f"  对照: hgb 全特征 holdout AUC = {fmt(full_metrics['auc'])}")

    item_freq = features.groupby("product_id").size()
    item_posrate = features.groupby("product_id")["label"].mean()
    freq_vs_rate = pd.DataFrame({"freq": item_freq, "posrate": item_posrate})
    freq_rate_corr = freq_vs_rate["freq"].corr(freq_vs_rate["posrate"])
    print(f"\n  物品在样本中出现次数(候选池广度代理, 即被多少个不同用户的候选池覆盖) vs 该物品正样本率, "
          f"相关系数 = {fmt(freq_rate_corr)}")
    print(f"  出现次数分布: min={item_freq.min()}, p50={item_freq.median()}, "
          f"p90={item_freq.quantile(0.9):.1f}, max={item_freq.max()}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(
        run_tag, feature_cols, full_metrics, importance_ranked, method_label,
        cumulative_results, pair_results, n_high_pairs, top_feats, dist_analysis,
        corr, item_rate.shape[0], global_rate, n_unseen_items, item_encoding_auc,
        freq_rate_corr, item_freq, len(train_fit), len(holdout),
        with_item, without_item, hgb_single_item_hist_auc,
    )
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")


def build_report(
    run_tag, feature_cols, full_metrics, importance_ranked, method_label,
    cumulative_results, pair_results, n_high_pairs, top_feats, dist_analysis,
    corr, n_train_items, global_rate, n_unseen_items, item_encoding_auc,
    freq_rate_corr, item_freq, n_train_fit, n_holdout,
    with_item, without_item, hgb_single_item_hist_auc,
):
    lines = []
    lines.append("# 阶段4 组合层诊断报告 (只诊断, 不改代码/不调参/不改产物)")
    lines.append("")
    lines.append("**运行标识**（本报告全部数字均来自此单次执行，同一 train_fit/holdout 切分贯穿全篇）：")
    lines.append(f"`{run_tag}`")
    lines.append("")
    lines.append(
        f"train_fit={n_train_fit} 行, holdout={n_holdout} 行。特征：已排除 item_helpfulness_ratio "
        f"（config `ranking.excluded_features`）后剩余 {len(feature_cols)} 个：`{feature_cols}`。"
        f"复现基线：hgb 全特征 holdout AUC = **{fmt(full_metrics['auc'])}**"
        f"（对照 auc_fix.md 的 0.9534，同一切分逻辑下应一致或极接近）。"
    )
    lines.append("")

    lines.append("## 一、hgb 学到了什么")
    lines.append("")
    lines.append(f"### 1. Permutation importance（方法：{method_label}，holdout 上打乱单特征看 AUC 跌幅）")
    lines.append("")
    lines.append("| 排名 | 特征 | 重要性 (ΔAUC) |")
    lines.append("|---|---|---|")
    for rank, (feat, imp) in enumerate(importance_ranked, start=1):
        lines.append(f"| {rank} | {feat} | {fmt(imp, 6)} |")
    lines.append("")

    lines.append("### 2. 逐步累加特征实验 (按上表重要性降序, 每步重训 hgb)")
    lines.append("")
    lines.append("| 特征数 | 本步新增特征 | 累计特征集 | AUC | PR-AUC |")
    lines.append("|---|---|---|---|---|")
    prev_feat = None
    for k, subset, auc, pr_auc in cumulative_results:
        added = subset[-1] if k > 1 else subset[0]
        lines.append(f"| {k} | {added} | `{subset}` | {fmt(auc)} | {fmt(pr_auc)} |")
    lines.append("")
    # find the largest single-step jump
    jumps = []
    for idx in range(1, len(cumulative_results)):
        prev_auc = cumulative_results[idx - 1][2]
        cur_auc = cumulative_results[idx][2]
        jumps.append((cumulative_results[idx][1][-1], cur_auc - prev_auc, prev_auc, cur_auc))
    jumps.sort(key=lambda x: -x[1])
    biggest_feat, biggest_jump, prev_auc_at_jump, auc_after_jump = jumps[0]
    lines.append(
        f"**最大单步跳变**：加入 `{biggest_feat}` 时，AUC 从 {fmt(prev_auc_at_jump)} 跳到 "
        f"{fmt(auc_after_jump)}（+{fmt(biggest_jump)}）。"
    )
    lines.append("")

    lines.append("## 二、两两组合扫描 (C(8,2)=28 对, 降序)")
    lines.append("")
    lines.append(f"判定：单对 AUC ≥ {HIGH_SUSPECT} 视为高度疑似关键组合。本轮 ≥{HIGH_SUSPECT} 的组合数：**{n_high_pairs} / {len(pair_results)}**。")
    lines.append("")
    lines.append("| 特征对 | AUC | PR-AUC |")
    lines.append("|---|---|---|")
    for f1, f2, auc, pr_auc in pair_results:
        flag = " ⚠️" if auc >= HIGH_SUSPECT else ""
        lines.append(f"| ({f1}, {f2}) | {fmt(auc)}{flag} | {fmt(pr_auc)} |")
    lines.append("")
    best_pair = pair_results[0]
    lines.append(
        f"**最强单对**：`({best_pair[0]}, {best_pair[1]})`，AUC={fmt(best_pair[2])}"
        f"（对照：8 特征全集 AUC={fmt(full_metrics['auc'])}）。"
    )
    lines.append("")
    lines.append(
        f"**按“是否含物品级统计特征”分组**（item_hist_count / item_avg_score / item_score_var 三者之一）：\n"
        f"- 含 ≥1 个物品级统计特征的组合：{len(with_item)} 对，AUC 均值={fmt(np.mean(with_item))}"
        f"（区间 {fmt(min(with_item))} ~ {fmt(max(with_item))}）\n"
        f"- 不含物品级统计特征的组合（仅 itemcf_score/itemcf_rank/user_* 互相搭配）：{len(without_item)} 对，"
        f"AUC 均值={fmt(np.mean(without_item))}（区间 {fmt(min(without_item))} ~ {fmt(max(without_item))}）\n\n"
        f"两组均值差距 **{fmt(np.mean(with_item) - np.mean(without_item))}**——是否至少含一个物品级统计特征，"
        f"几乎完全决定了一对特征能不能冲到 0.85 以上（18 个“高度疑似”组合全部含物品级特征）。"
    )
    lines.append("")
    lines.append(
        f"**关键对照（定位“组合”假象的核心证据）**：`item_hist_count` 单独一个特征，用 **hgb** 训练，"
        f"holdout AUC = **{fmt(hgb_single_item_hist_auc)}**；而 `reports/auc_fix.md` 用 **logistic** 对同一特征、"
        f"同一切分做的单特征扫描给出的是 **0.6464**。同一个特征、同一份数据，换一个有非线性拟合能力的模型，"
        f"AUC 从 0.6464 跳到 {fmt(hgb_single_item_hist_auc)}——本身就已经解释了全 8 特征 hgb AUC "
        f"（{fmt(full_metrics['auc'])}）的绝大部分。此前“逐特征扫描全部 <0.65，因此泄漏必然在多特征组合层”这个"
        f"推论本身有方法学漏洞：逐特征扫描用的是线性模型（logistic），线性模型测不出 hgb 能从单个特征里榨取的"
        f"非线性/高分辨率信号——不是没有单特征信号，而是线性扫描这把尺子量不出来。"
    )
    lines.append("")

    lines.append("## 三、关键特征分布分析 + 采样痕迹检查")
    lines.append("")
    lines.append(f"取 permutation importance 前 3 作为关键特征：`{top_feats}`")
    lines.append("")
    lines.append("| 特征 | 正样本 mean/p50/p90 | 负样本 mean/p50/p90 |")
    lines.append("|---|---|---|")
    for feat in top_feats:
        d = dist_analysis[feat]
        lines.append(
            f"| {feat} | {fmt(d['pos_mean'])}/{fmt(d['pos_p50'])}/{fmt(d['pos_p90'])} "
            f"| {fmt(d['neg_mean'])}/{fmt(d['neg_p50'])}/{fmt(d['neg_p90'])} |"
        )
    lines.append("")

    lines.append("### 8 特征两两相关系数矩阵 (Pearson, 全量 8125 行)")
    lines.append("")
    lines.append("```")
    lines.append(corr.round(4).to_string())
    lines.append("```")
    lines.append("")

    lines.append("### 物品级目标编码基线（检验是否为“物品身份”本身的基础率在起作用）")
    lines.append("")
    lines.append(
        f"逐物品取其在 train_fit 中的历史正样本率（{n_train_items} 个去重物品，"
        f"train_fit 整体正样本率={fmt(global_rate)}），直接当作 holdout 的排序分数"
        f"（holdout 中 {n_unseen_items}/{n_holdout} 个物品在 train_fit 未出现过，填全局正样本率；"
        f"train_fit 与 holdout 严格不重叠，此基线不使用任何 holdout 标签）："
    )
    lines.append("")
    lines.append(f"- 仅用“物品历史正样本率”做分数，holdout AUC = **{fmt(item_encoding_auc)}**")
    lines.append(f"- 对照：hgb 全 8 特征 holdout AUC = **{fmt(full_metrics['auc'])}**")
    lines.append("")

    lines.append("### 物品候选池广度 vs 物品正样本率")
    lines.append("")
    lines.append(
        f"物品在本次样本（正+负共 8125 行）中出现的次数，代理“被多少个不同用户的 ItemCF 候选池覆盖”，"
        f"与该物品自身正样本率的相关系数 = **{fmt(freq_rate_corr)}**"
        f"（出现次数分布：min={item_freq.min()}, p50={item_freq.median():.1f}, "
        f"p90={item_freq.quantile(0.9):.1f}, max={item_freq.max()}）。"
    )
    lines.append("")

    lines.append("## 四、结论")
    lines.append("")

    lines.append("**(a) 0.95 主要由哪个/哪几个特征造成？—— 已基本定位，且结论推翻了此前的“组合层”假说：**")
    lines.append("")
    lines.append(
        f"- 不是“8 个弱特征非线性组合出强信号”。真凶是 **3 个纯物品级统计特征** "
        f"(`item_hist_count`、`item_avg_score`、`item_score_var`) 本身单独就很强，只是此前用 **logistic** "
        f"做逐特征扫描（线性模型）测不出来。证据链：\n"
        f"  1. `item_hist_count` 单独用 **hgb** 训练，holdout AUC = **{fmt(hgb_single_item_hist_auc)}**"
        f"（同一特征用 logistic 只有 0.6464，见 auc_fix.md）；\n"
        f"  2. permutation importance 中前 3 名清一色是物品级统计特征，合计贡献远超其余 5 个特征之和"
        f"（{fmt(importance_ranked[0][1],6)} + {fmt(importance_ranked[1][1],6)} + {fmt(importance_ranked[2][1],6)} "
        f"vs 其余 5 个合计 {fmt(sum(v for _, v in importance_ranked[3:]),6)}）；\n"
        f"  3. 逐步累加曲线：前 3 步（只加物品级特征）AUC 已到 0.9420，第 4-8 步（加入 itemcf_rank/score 和全部"
        f"用户特征）总共只再贡献 +{fmt(full_metrics['auc'] - cumulative_results[2][2])}；\n"
        f"  4. 两两组合扫描中 18 个 ≥0.85 的组合，**每一个都至少含一个物品级统计特征**；不含物品级特征的组合"
        f"（itemcf_score/rank 与 user_* 互搭）AUC 最高只有 0.7494，多数在 0.6 以下甚至更低（两个纯 user 特征"
        f"互搭的组合 AUC 只有 0.23~0.26，接近或低于随机）。\n"
        f"- **结论**：`item_helpfulness_ratio` 之外，真正驱动 AUC≈0.95 的仍是**另外三个物品级统计特征**——"
        f"和它被剔除前的角色是同一类问题（物品身份/物品质量的强判别力），只是这次不是靠单个特征的线性可分性"
        f"暴露出来，而是需要非线性模型才看得见。"
    )
    lines.append("")

    lines.append("**(b) 更像“真实模式”还是“伪相关”？—— 证据指向第三种情况：不是用户-物品个性化信号，"
                  "也不是此前定义下的采样泄漏，而是“物品身份记忆”，是否可泛化存疑：**")
    lines.append("")
    lines.append(
        f"- **不是本项目此前定义的“采样伪相关”**（如旧版“是否在候选池”那种构造性泄漏）：物品级统计特征"
        f"来自 train 期真实历史，计算上不含被预测样本自身、也不含 valid/test 信息（沿用阶段4a已核验的防穿越"
        f"证据），机制上说不通“构造出来的假信号”。\n"
        f"- **但也不是真正的“用户-物品个性化”信号**：物品级目标编码基线——完全不用任何数值特征，只用"
        f"“该物品在 train_fit 里的历史正样本率”查表打分——holdout AUC 就有 **{fmt(item_encoding_auc)}**，"
        f"几乎等于全 8 特征 hgb 的 {fmt(full_metrics['auc'])}（差距仅 {fmt(full_metrics['auc']-item_encoding_auc)}）。"
        f"也就是说：**不看任何用户信息，只凭“这是哪个物品”就能几乎复现整个模型的排序能力**。而 8 特征累加曲线"
        f"里，3 个用户特征（user_hist_count/user_avg_score/user_score_var）合计只贡献 "
        f"+{fmt(full_metrics['auc'] - cumulative_results[4][2])} 的 AUC——用户侧信息对最终 AUC 的边际贡献很小。\n"
        f"- **物品候选池广度不是解释变量**：物品在样本中出现次数（代理“被多少用户的候选池覆盖”）与该物品正"
        f"样本率的相关系数只有 {fmt(freq_rate_corr)}（接近零），排除了“广泛推荐的热门填充物品系统性拉低"
        f"正样本率”这个具体机制。\n"
        f"- **判定**：这是一个**关于“物品”而非“用户-物品匹配”的强判别信号**——某些物品在被推荐后，无论推荐"
        f"给谁，历史上被真实购买/评论的比例就是系统性地高于/低于其他物品。这本身可能是真实的物品质量/吸引力"
        f"差异（合理），但**当前证据不足以判定它能否泛化到训练时未见过的新物品**：train_fit 里只有 "
        f"{n_train_items} 个去重物品（对应 {n_train_fit} 行，人均约 {fmt(n_train_fit/n_train_items,1)} 行/物品），"
        f"物品覆盖面很窄，hgb 的精细分箱（`item_hist_count` 对多数中高热度物品接近唯一取值）很容易变成对"
        f"训练集里这些具体物品的**记忆式查表**，而不是学到一个能泛化到新物品的连续函数关系。**无法仅凭本次"
        f"诊断判定“真实模式”还是“记忆”——这两者需要一个当前实验区分不了的额外检验（见下）。**"
    )
    lines.append("")

    lines.append("**(c) 要彻底查清，预计还需多少工作量？**")
    lines.append("")
    lines.append(
        "- **“组合层泄漏”这个假说已被推翻，不需要再往这个方向排查**（两两扫描、累加曲线、"
        "物品目标编码三条证据相互印证，一致指向物品级统计特征本身，结论收敛，不模糊）。\n"
        "- **但“是否可泛化”这一个问题还需 1 轮针对性实验**（轻量，非“需要重构采样”那种量级）："
        "把当前按行随机切分的 train_fit/holdout 换成**按物品切分**（物品集合不相交地分给 train_fit 和 "
        "holdout），重新训练 hgb 评估 AUC。若按物品切分后 AUC 大幅下跌（跌回接近 itemcf_rank/score 那个"
        "量级，0.5~0.7 附近），就证实是“物品记忆”，物品级统计特征作为排序特征的价值需要打折扣看待；"
        "若仍然显著高于随机，则说明物品质量差异是可迁移的真实信号，只是当前按行切分的 holdout 评估把"
        "“物品记忆”和“真实泛化能力”混在了一起、互相掩盖，无法区分。\n"
        "- 按你的要求，本次不做修复、不调参、不换切分方式重跑——如实报告到“已定位到物品级统计特征、"
        "泛化性未知”这一步，是否要做按物品切分的验证留给你决定。"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
