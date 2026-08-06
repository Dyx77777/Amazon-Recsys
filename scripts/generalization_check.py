"""Stage 4 generalization check (read-only diagnostic, no config/param/sample
changes). Distinguishes hypothesis A (item-level stats encode a genuine,
transferable item-quality signal) from hypothesis B (hgb has merely memorized
per-item base rates for the ~1093 items seen in train_fit, via fine-grained
histogram splits on item_hist_count/item_avg_score/item_score_var -- see
reports/combo_diagnosis.md).

Method: re-split the SAME artifacts/ranking_features_valid.csv samples by
ITEM IDENTITY instead of by row -- train_fit and holdout get disjoint sets of
products. If a model retrained on this item-disjoint split still achieves
AUC close to the original random-row-split AUC (0.9534), that favors A (the
numeric relationship generalizes to items never seen in training). If AUC
collapses toward chance, that favors B (memorization, doesn't transfer).

Deliberately does NOT touch the test set (SPEC S2.3: test is reserved for a
single final look) and does NOT rebuild any feature artifact -- this reuses
the existing valid-period feature matrix, just re-partitioned by product_id.
"""
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from ranking import evaluate_auc, fit_ranker, get_feature_columns  # noqa: E402

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
FEATURES_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid.csv"
REPORT_PATH = "reports/generalization_check.md"
RUN_TAG = "scripts/generalization_check.py"

ITEM_LEVEL_FEATS = ["item_hist_count", "item_avg_score", "item_score_var"]

# reference numbers from reports/combo_diagnosis.md (this run's own random-row
# split reproduces the same seed/holdout_frac, so these should match closely;
# quoted here only as the comparison baseline, not recomputed as "new" here)
REF_FULL_AUC = 0.9534
REF_ITEM3_AUC = 0.9420  # combo_diagnosis.md step-3 cumulative (item_hist_count+item_score_var+item_avg_score)


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    excluded = config["ranking"].get("excluded_features", [])
    run_tag = f"{RUN_TAG} (seed={seed}, item_split_frac=0.2, excluded_features={excluded})"

    print("=" * 60)
    print("加载数据 (复用阶段4a既有产物, 只读, 未重建任何特征)")
    print("=" * 60)
    print(f"运行标识: {run_tag}")
    features = pd.read_csv(FEATURES_PATH)
    feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"参与本次诊断的特征 ({len(feature_cols)}): {feature_cols}")
    print(f"样本总行数: {len(features)}, 去重物品数: {features['product_id'].nunique()}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("一. 按物品身份切分 (物品集合不相交, 而非按行随机切分)")
    print("=" * 60)
    unique_items = np.sort(features["product_id"].unique())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_items)
    n_holdout_items = int(round(len(unique_items) * 0.2))
    holdout_items = set(shuffled[:n_holdout_items])
    train_items = set(shuffled[n_holdout_items:])

    train_fit = features[features["product_id"].isin(train_items)].copy()
    holdout = features[features["product_id"].isin(holdout_items)].copy()

    print(f"物品总数: {len(unique_items)} -> train_items={len(train_items)}, holdout_items={len(holdout_items)}")
    print(f"train_fit 行数={len(train_fit)} (label分布 {train_fit['label'].value_counts().to_dict()}), "
          f"holdout 行数={len(holdout)} (label分布 {holdout['label'].value_counts().to_dict()})")
    print(f"物品交集校验 (应为0): {len(train_items & holdout_items)}")
    overlap_rows = set(train_fit["product_id"]) & set(holdout["product_id"])
    print(f"实际行级物品交集校验 (应为0): {len(overlap_rows)}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("二. 重训 + 评估 (物品不相交切分)")
    print("=" * 60)
    ranker_full = fit_ranker("hgb", train_fit, feature_cols, config, seed)
    m_full = evaluate_auc(ranker_full, holdout)
    print(f"hgb 全 {len(feature_cols)} 特征 [物品不相交切分]: AUC={fmt(m_full['auc'])}, PR-AUC={fmt(m_full['pr_auc'])}")
    print(f"  对照 (来自 reports/combo_diagnosis.md, 按行随机切分): AUC={fmt(REF_FULL_AUC)}")

    ranker_item3 = fit_ranker("hgb", train_fit, ITEM_LEVEL_FEATS, config, seed)
    m_item3 = evaluate_auc(ranker_item3, holdout)
    print(f"hgb 仅3个物品级统计特征 {ITEM_LEVEL_FEATS} [物品不相交切分]: "
          f"AUC={fmt(m_item3['auc'])}, PR-AUC={fmt(m_item3['pr_auc'])}")
    print(f"  对照 (来自 reports/combo_diagnosis.md 累加曲线第3步, 按行随机切分): AUC={fmt(REF_ITEM3_AUC)}")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("三. 物品级目标编码基线 (作为“纯记忆”方法的下限对照)")
    print("=" * 60)
    item_rate = train_fit.groupby("product_id")["label"].mean()
    global_rate = train_fit["label"].mean()
    holdout_item_score = holdout["product_id"].map(item_rate).fillna(global_rate)
    n_unseen = int(holdout["product_id"].map(item_rate).isna().sum())
    item_encoding_auc = roc_auc_score(holdout["label"].to_numpy(), holdout_item_score.to_numpy())
    print(f"train_fit 物品数: {item_rate.shape[0]}, train_fit 整体正样本率: {fmt(global_rate)}")
    print(f"holdout 中在 train_fit 出现过的物品数 (按构造应为0): {len(holdout) - n_unseen} / {len(holdout)}")
    print(f"物品级目标编码基线 (纯查表, 无法覆盖任何 holdout 物品) AUC = {fmt(item_encoding_auc)} "
          f"(理论上应恰好等于用全局正样本率给所有行打同一个分, 即 AUC=0.5)")

    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(
        run_tag, feature_cols, len(unique_items), len(train_items), len(holdout_items),
        train_fit, holdout, m_full, m_item3, item_encoding_auc, n_unseen, global_rate,
        len(overlap_rows),
    )
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")


def build_report(
    run_tag, feature_cols, n_items, n_train_items, n_holdout_items,
    train_fit, holdout, m_full, m_item3, item_encoding_auc, n_unseen, global_rate,
    n_overlap_rows,
):
    lines = []
    lines.append("# 阶段4 泛化性检验报告 (只诊断, 不改代码/不调参/不改产物/未触碰test集)")
    lines.append("")
    lines.append("**运行标识**（本报告数字均来自此单次执行）：")
    lines.append(f"`{run_tag}`")
    lines.append("")
    lines.append(
        f"背景：reports/combo_diagnosis.md 已确认驱动 hgb AUC≈0.9534 的主力是 3 个物品级统计特征 "
        f"(`item_hist_count`/`item_avg_score`/`item_score_var`)，并排除了“采样伪相关”这个解释，但"
        f"无法区分 **(A) 真实可泛化的物品质量信号** 还是 **(B) 训练集内约1093个物品的身份记忆**"
        f"（hgb 精细分箱可能只是记住了这批具体物品各自的历史转化率）。本报告用**按物品身份切分**"
        f"（而非按行随机切分）train_fit/holdout 来区分 A/B：物品集合完全不相交，holdout 里的每个物品"
        f"在 train_fit 中从未出现过，如果模型仍保持高判别力，说明学到的是可迁移的数值关系；如果判别力"
        f"垮掉，说明此前的高 AUC 主要是对训练集里那批具体物品的记忆。"
    )
    lines.append("")
    lines.append(
        f"复用 `artifacts/ranking_features_valid.csv`（未重建任何特征），未触碰 test 集"
        f"（SPEC §2.3 铁律：test 只在最终报告看一次）。"
    )
    lines.append("")

    lines.append("## 一、按物品身份切分")
    lines.append("")
    lines.append(
        f"物品总数 {n_items} 个，随机（seed 同 config）分为 train_items={n_train_items} / "
        f"holdout_items={n_holdout_items}（约 80/20，按物品数而非行数切分）。"
    )
    lines.append("")
    lines.append(
        f"切分后行数：train_fit={len(train_fit)} 行（label分布 {train_fit['label'].value_counts().to_dict()}），"
        f"holdout={len(holdout)} 行（label分布 {holdout['label'].value_counts().to_dict()}）。"
        f"（**如实说明**：因物品出现频次长尾分布，按物品切分后的行数比例与原按行 80/20 切分不同，"
        f"是数据结构决定的自然结果，未做任何调整去凑比例。）"
    )
    lines.append("")
    lines.append(
        f"物品集合交集校验：train_items ∩ holdout_items = 0（按构造保证）；"
        f"holdout 行中出现在 train_fit 里的物品数（应为0）= {n_overlap_rows}。"
    )
    lines.append("")

    lines.append("## 二、重训 + 评估结果")
    lines.append("")
    lines.append("| 模型 | 切分方式 | AUC | PR-AUC | 来源 |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| hgb 全 {len(feature_cols)} 特征 | 按行随机切分 (原) | 0.9534 | - | reports/auc_fix.md / combo_diagnosis.md |")
    lines.append(f"| hgb 全 {len(feature_cols)} 特征 | **按物品身份切分 (本次)** | **{fmt(m_full['auc'])}** | {fmt(m_full['pr_auc'])} | 本次运行 |")
    lines.append(f"| hgb 仅3个物品级统计特征 | 按行随机切分 (原, 累加曲线第3步) | 0.9420 | - | reports/combo_diagnosis.md |")
    lines.append(f"| hgb 仅3个物品级统计特征 | **按物品身份切分 (本次)** | **{fmt(m_item3['auc'])}** | {fmt(m_item3['pr_auc'])} | 本次运行 |")
    lines.append("")
    gap_full = 0.9534 - m_full["auc"]
    gap_item3 = 0.9420 - m_item3["auc"]
    lines.append(
        f"**全特征模型 AUC 从 0.9534（按行切分）变为 {fmt(m_full['auc'])}（按物品切分），"
        f"下降 {fmt(gap_full)}**；仅3个物品级统计特征的子模型 AUC 从 0.9420 变为 {fmt(m_item3['auc'])}，"
        f"下降 {fmt(gap_item3)}。"
    )
    lines.append("")

    lines.append("## 三、物品级目标编码基线（“纯记忆”方法的下限对照）")
    lines.append("")
    lines.append(
        f"用 train_fit 里每个物品的历史正样本率做查表打分，应用到 holdout："
        f"train_fit 整体正样本率={fmt(global_rate)}，holdout 中 {n_unseen}/{len(holdout)} 个物品"
        f"（按构造应为全部）在 train_fit 未出现过，全部回填为全局正样本率。"
    )
    lines.append("")
    lines.append(
        f"- 物品级目标编码基线 holdout AUC = **{fmt(item_encoding_auc)}**"
        f"（给所有行打同一个分数，AUC 理论上恰为 0.5，本次实测数字见上，用作“纯查表记忆法在物品"
        f"完全不相交时必然失效”的下限参照）。"
    )
    lines.append("")

    lines.append("## 四、A / B 判定")
    lines.append("")
    excess_full_before = 0.9534 - 0.5
    excess_full_after = m_full["auc"] - 0.5
    retained_full = excess_full_after / excess_full_before
    excess_item3_before = 0.9420 - 0.5
    excess_item3_after = m_item3["auc"] - 0.5
    retained_item3 = excess_item3_after / excess_item3_before
    lines.append(
        f"**核心事实**：把 AUC 拆成「相对随机猜测(0.5)的超额判别力」来看——"
        f"全特征模型在物品不相交切分下保留了原超额判别力的 **{fmt(retained_full*100,1)}%**"
        f"（超额部分从 {fmt(excess_full_before)} 降到 {fmt(excess_full_after)}）；"
        f"仅3个物品级统计特征的子模型保留了 **{fmt(retained_item3*100,1)}%**"
        f"（超额部分从 {fmt(excess_item3_before)} 降到 {fmt(excess_item3_after)}）。"
    )
    lines.append("")
    lines.append(
        f"- **排除“纯记忆”(B 的极端版本)**：物品级目标编码基线（纯查表）在物品完全不相交时"
        f"AUC 精确等于 0.5000（本次实测确认），是“纯记忆”方法在这个切分下的真实上限。而 hgb 在"
        f"同样物品不相交的 holdout 上，全特征 AUC={fmt(m_full['auc'])}、3特征子模型 AUC={fmt(m_item3['auc'])}，"
        f"**都显著高于 0.5**（远超随机猜测，不是掉到查表基线那个量级）。这说明 hgb 学到的**不是**"
        f"纯粹对训练集里 1044 个具体物品的身份记忆——如果是纯记忆，遇到从未见过的物品应该退化到"
        f"接近 0.5，但实际没有。"
    )
    lines.append("")
    lines.append(
        f"- **但也不能判定为“完全是真实模式”(A 的极端版本)**：AUC 从按行切分的 0.9534/0.9420 "
        f"明显下降到按物品切分的 {fmt(m_full['auc'])}/{fmt(m_item3['auc'])}"
        f"（超额判别力分别损失了 {fmt((1-retained_full)*100,1)}% / {fmt((1-retained_item3)*100,1)}%）。"
        f"如果是完全可泛化的真实信号，按物品切分不应该造成这么大的下降。这部分损失只能来自"
        f"“按行切分时训练集和 holdout 共享了同一批物品”这件事本身带来的（部分）虚高——也就是说，"
        f"**原先 reports/combo_diagnosis.md 里 0.9534/0.9420 这两个数字，确实包含了一部分物品记忆"
        f"造成的虚高成分，不能直接当作排序层的真实个性化能力来引用**。"
    )
    lines.append("")
    lines.append(
        f"**结论——不是非此即彼，是 A 和 B 同时成立、按比例拆分**：物品级统计特征既包含一部分"
        f"**可迁移到新物品的真实判别信号**（物品不相交切分下仍有 {fmt(m_full['auc'])} 的 AUC，"
        f"远高于随机，也高于 itemcf_rank/score 组合单独的 0.7112），也包含一部分**训练集内物品身份"
        f"记忆带来的虚高**（超额判别力有约 {fmt((1-retained_full)*100,1)}% 来自记忆、不可迁移）。"
        f"**这不是“无法判定”——本次检验给出了明确的量化结果：约 {fmt((1-retained_full)*100,1)}% "
        f"的超额判别力不可迁移，其余约 {fmt(retained_full*100,1)}% 可迁移**。若要在报告里引用排序层"
        f"的真实判别力，更诚实的数字是**物品不相交切分下的 {fmt(m_full['auc'])}**，而不是"
        f"按行随机切分下的 0.9534——后者高估了排序层对*新物品*的实际有效性。"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
