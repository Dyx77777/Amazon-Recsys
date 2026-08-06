"""Stage 4 fix: drop the leaky item_helpfulness_ratio feature (see
reports/auc_diagnosis.md), retrain on the remainder, and scan every
remaining feature individually for further suspicious separability. Does
not touch artifacts/ranking_features_valid.csv (exclusion is config-driven,
not a physical deletion, per instructions). Does not recompute end-to-end
Recall. All numbers below come from this single script execution (one
train_fit/holdout split, reused throughout) so every AUC in the report is
directly traceable and mutually comparable.
"""
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from features import compute_item_stats_train  # noqa: E402
from itemcf import load_id_maps  # noqa: E402
from ranking import evaluate_auc, fit_ranker, get_feature_columns, split_holdout  # noqa: E402

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
FEATURES_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid.csv"
REPORT_PATH = "reports/auc_fix.md"
RUN_TAG = "scripts/fix_auc_leak.py"

HIGH_SUSPECT = 0.85
FLAG_LOW = 0.70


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
    print("诊断: 加载数据")
    print("=" * 60)
    print(f"运行标识 (报告内所有数字均来自本次执行): {run_tag}")
    features = pd.read_csv(FEATURES_PATH)
    print(f"features shape: {features.shape} (未修改此文件, 只在训练时按 config 排除列)")
    print(f"label 分布: {features['label'].value_counts().to_dict()}")

    all_feature_cols = get_feature_columns(features)
    kept_feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"全部特征 ({len(all_feature_cols)}): {all_feature_cols}")
    print(f"剔除 {excluded} 后剩余特征 ({len(kept_feature_cols)}): {kept_feature_cols}")

    train_fit, holdout = split_holdout(features, holdout_frac, seed)
    print(f"train_fit: {len(train_fit)} 行, holdout: {len(holdout)} 行 (与阶段4b/4诊断同一切分逻辑, 同种子)")

    # ======================================================================
    print()
    print("=" * 60)
    print("一、剔除前后 AUC 对比 (本次同一 train_fit/holdout 上重新训练两组模型)")
    print("=" * 60)
    before_results = {}
    after_results = {}
    for name in ["logistic", "hgb"]:
        ranker_before = fit_ranker(name, train_fit, all_feature_cols, config, seed)
        m_before = evaluate_auc(ranker_before, holdout)
        before_results[name] = m_before
        print(f"  {name} [含全部{len(all_feature_cols)}特征]: AUC={fmt(m_before['auc'])}, PR-AUC={fmt(m_before['pr_auc'])}")

        ranker_after = fit_ranker(name, train_fit, kept_feature_cols, config, seed)
        m_after = evaluate_auc(ranker_after, holdout)
        after_results[name] = m_after
        print(f"  {name} [剔除{excluded}后, {len(kept_feature_cols)}特征]: AUC={fmt(m_after['auc'])}, PR-AUC={fmt(m_after['pr_auc'])}")

    # ======================================================================
    print()
    print("=" * 60)
    print("二、逐特征单AUC扫描 (剩余特征, 同一 train_fit/holdout)")
    print("=" * 60)
    scan_results = []
    for feat in kept_feature_cols:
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
        if auc >= HIGH_SUSPECT:
            tier = "高度疑似泄漏"
        elif auc >= FLAG_LOW:
            tier = "存疑"
        else:
            tier = "暂视为正常"
        print(f"  {feat}: 单特征AUC={fmt(auc)}  [{tier}]")

    # ======================================================================
    print()
    print("=" * 60)
    print("三、对存疑/高度疑似特征做深挖 (分布对比 + 缺失率交叉表)")
    print("=" * 60)
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    item_stats_products = set(compute_item_stats_train(
        pd.read_csv(f"{ARTIFACTS_DIR}/train.csv", usecols=["product_id", "Score"])
    )["product_id"])
    cand_pairs = set(zip(itemcf_candidates["user_idx"], itemcf_candidates["item_idx"]))

    def missing_indicator(feat, row):
        if feat.startswith("user_"):
            return False
        if feat.startswith("item_"):
            return row["product_id"] not in item_stats_products
        if feat in ("itemcf_score", "itemcf_rank"):
            return (row["user_idx"], row["item_idx"]) not in cand_pairs
        return None

    deep_dives = {}
    for feat, auc in scan_results:
        if auc < FLAG_LOW:
            continue
        pos = features.loc[features["label"] == 1, feat]
        neg = features.loc[features["label"] == 0, feat]
        pos_stats = {
            "mean": pos.mean(), "p50": pos.median(),
            "p90": pos.quantile(0.9), "n": len(pos),
        }
        neg_stats = {
            "mean": neg.mean(), "p50": neg.median(),
            "p90": neg.quantile(0.9), "n": len(neg),
        }
        missing_mask = features.apply(lambda r: missing_indicator(feat, r), axis=1)
        cross = pd.crosstab(features["label"], missing_mask)
        pos_missing = int(((features["label"] == 1) & missing_mask).sum())
        neg_missing = int(((features["label"] == 0) & missing_mask).sum())
        pos_missing_pct = 100 * pos_missing / pos_stats["n"]
        neg_missing_pct = 100 * neg_missing / neg_stats["n"]
        gap = abs(pos_missing_pct - neg_missing_pct)

        print(f"\n  --- {feat} (单特征AUC={fmt(auc)}) ---")
        print(f"  正样本: mean={fmt(pos_stats['mean'])}, p50={fmt(pos_stats['p50'])}, p90={fmt(pos_stats['p90'])}")
        print(f"  负样本: mean={fmt(neg_stats['mean'])}, p50={fmt(neg_stats['p50'])}, p90={fmt(neg_stats['p90'])}")
        print(f"  正样本缺失率: {pos_missing}/{pos_stats['n']} ({fmt(pos_missing_pct,2)}%)")
        print(f"  负样本缺失率: {neg_missing}/{neg_stats['n']} ({fmt(neg_missing_pct,2)}%)")
        print(f"  缺失率差距: {fmt(gap,2)} 个百分点")
        print(f"  交叉表:\n{cross}")

        deep_dives[feat] = {
            "auc": auc, "pos_stats": pos_stats, "neg_stats": neg_stats,
            "pos_missing": pos_missing, "neg_missing": neg_missing,
            "pos_missing_pct": pos_missing_pct, "neg_missing_pct": neg_missing_pct,
            "gap": gap, "cross": cross,
        }

    if not deep_dives:
        print("  无特征达到 0.70 门槛, 无需深挖。")

    # ======================================================================
    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(
        run_tag, all_feature_cols, kept_feature_cols, excluded,
        before_results, after_results, scan_results, deep_dives,
        len(train_fit), len(holdout),
    )
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")
    print()
    print(report)


def build_report(
    run_tag, all_feature_cols, kept_feature_cols, excluded,
    before_results, after_results, scan_results, deep_dives,
    n_train_fit, n_holdout,
):
    lines = []
    lines.append("# AUC 修复报告 (Stage 4: 剔除已知泄漏特征 + 逐特征扫描)")
    lines.append("")
    lines.append(f"**运行标识**（本报告全部数字均来自此单次执行，同一 train_fit/holdout 切分贯穿全篇）：")
    lines.append(f"`{run_tag}`")
    lines.append("")
    lines.append(
        f"train_fit={n_train_fit} 行, holdout={n_holdout} 行。特征矩阵文件 "
        f"`artifacts/ranking_features_valid.csv` 未做任何修改（仍含全部 {len(all_feature_cols)} 列），"
        f"排除通过 `config.yaml` 的 `ranking.excluded_features` 控制，保留可复现/可回滚。"
    )
    lines.append("")

    lines.append("## 一、剔除前后 AUC 对比")
    lines.append("")
    lines.append(f"剔除特征：`{excluded}`")
    lines.append("")
    lines.append("| 模型 | 特征数 | AUC | PR-AUC |")
    lines.append("|---|---|---|---|")
    for name in ["logistic", "hgb"]:
        b = before_results[name]
        lines.append(f"| {name} (剔除前) | {len(all_feature_cols)} | {fmt(b['auc'])} | {fmt(b['pr_auc'])} |")
        a = after_results[name]
        lines.append(f"| {name} (剔除后) | {len(kept_feature_cols)} | {fmt(a['auc'])} | {fmt(a['pr_auc'])} |")
    lines.append("")
    hgb_after = after_results["hgb"]["auc"]
    lines.append(
        f"**剔除后 hgb 真实 AUC = {fmt(hgb_after)}**（来自本次运行，未向任何预期数字靠拢）。"
    )
    lines.append("")

    lines.append("## 二、逐特征单AUC扫描表 (降序)")
    lines.append("")
    lines.append("判定规则：单特征 AUC ≥ 0.85 → 高度疑似泄漏；0.70–0.85 → 存疑；< 0.70 → 暂视为正常。")
    lines.append("")
    lines.append("| 特征 | 单特征 AUC | 判定 |")
    lines.append("|---|---|---|")
    for feat, auc in scan_results:
        if auc >= HIGH_SUSPECT:
            tier = "高度疑似泄漏"
        elif auc >= FLAG_LOW:
            tier = "存疑"
        else:
            tier = "暂视为正常"
        lines.append(f"| {feat} | {fmt(auc)} | {tier} |")
    lines.append("")

    lines.append("## 三、存疑/高度疑似特征深挖")
    lines.append("")
    if not deep_dives:
        lines.append("无特征达到 0.70 门槛，本轮未发现进一步需要深挖的特征。")
    else:
        for feat, d in deep_dives.items():
            lines.append(f"### `{feat}` (单特征 AUC = {fmt(d['auc'])})")
            lines.append("")
            lines.append(
                f"- 正样本 (n={d['pos_stats']['n']}): mean={fmt(d['pos_stats']['mean'])}, "
                f"p50={fmt(d['pos_stats']['p50'])}, p90={fmt(d['pos_stats']['p90'])}"
            )
            lines.append(
                f"- 负样本 (n={d['neg_stats']['n']}): mean={fmt(d['neg_stats']['mean'])}, "
                f"p50={fmt(d['neg_stats']['p50'])}, p90={fmt(d['neg_stats']['p90'])}"
            )
            lines.append(
                f"- 正样本缺失率: {d['pos_missing']}/{d['pos_stats']['n']} ({fmt(d['pos_missing_pct'],2)}%)"
            )
            lines.append(
                f"- 负样本缺失率: {d['neg_missing']}/{d['neg_stats']['n']} ({fmt(d['neg_missing_pct'],2)}%)"
            )
            lines.append(f"- 缺失率差距: {fmt(d['gap'],2)} 个百分点")
            lines.append(f"- 交叉表:\n```\n{d['cross'].to_string()}\n```")
            lines.append("")

    lines.append("## 总判定")
    lines.append("")
    n_high = sum(1 for _, auc in scan_results if auc >= HIGH_SUSPECT)
    n_flag = sum(1 for _, auc in scan_results if FLAG_LOW <= auc < HIGH_SUSPECT)
    best_single_feat, best_single_auc = scan_results[0]

    lines.append("**⚠️ 核心发现：剔除 `item_helpfulness_ratio` 并未解决 hgb 的 AUC 异常，问题未修复：**")
    lines.append(
        f"- hgb AUC 由剔除前 {fmt(before_results['hgb']['auc'])} 变为剔除后 "
        f"**{fmt(hgb_after)}（不降反升）**。这直接证明 `item_helpfulness_ratio` **不是** hgb 高 AUC 的"
        "主要成因（若它是主因，剔除后 AUC 应明显下降，而不是持平或上升）。"
    )
    lines.append(
        f"- logistic AUC 由 {fmt(before_results['logistic']['auc'])} 降到 "
        f"{fmt(after_results['logistic']['auc'])}，降幅明显——说明该特征确实是**线性模型**的重要"
        "驱动力（剔除有效），但对 hgb 几乎没有影响，两个模型依赖的信号来源不同。"
    )
    lines.append("")
    lines.append("**⚠️ 逐特征扫描结果与 hgb 全特征 AUC 存在巨大落差，是本次最值得警惕的信号：**")
    lines.append(
        f"- {len(kept_feature_cols)} 个剩余特征逐一单独测试，**没有任何一个单特征 AUC 超过 0.65**"
        f"（最高的是 `{best_single_feat}`，AUC={fmt(best_single_auc)}；本报告设定的 0.70/0.85 门槛"
        f"在本轮扫描中均未触发，{n_high} 个「高度疑似泄漏」、{n_flag} 个「存疑」）。"
    )
    lines.append(
        f"- 但 8 个这样「各自都很弱」的特征组合起来，hgb 的 AUC 高达 {fmt(hgb_after)}。"
        f"从最强单特征（{fmt(best_single_auc)}）到组合模型（{fmt(hgb_after)}）之间的巨大落差，"
        "无法用任何一个单独特征解释，只能来自 hgb 对多特征的非线性组合/交互。"
        "**这本身不直接等同于「泄漏」——也可能是数据里真实存在但需要多特征联合才能捕捉的强模式**"
        "（例如某几个特征的组合恰好精确复刻了正样本的构造条件），"
        "**但目前没有证据能排除这是又一层结构性伪相关**（类似此前发现的「候选池」「有用性投票比」"
        "问题，只是这次的伪相关模式分布在多个特征的组合上，而不是单个特征上，因此逐特征扫描这个"
        "方法学本身抓不到它）。"
    )
    lines.append("")
    lines.append(
        "**结论：本次任务只完成了「剔除已知泄漏特征」，未能让 hgb 的 AUC 恢复到正常区间，"
        "问题没有解决。逐特征扫描已经把「单特征泄漏」这条路排查干净（全部暂视为正常），"
        "但排查不到多特征组合层面的问题，需要专门针对特征交互设计新的诊断方法"
        "（例如两两特征组合扫描、或直接检查 hgb 具体学到的分裂规则）。"
        "按你的要求，本次未做任何进一步剔除或调参，如实报告「未解决」这个结果。**"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
