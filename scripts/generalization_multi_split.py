"""Supplementary experiment (company-requested, read-only diagnostic):
multi-split (5 random seeds) item-identity generalization check.

reports/generalization_check.md gives a SINGLE item-disjoint train_fit/holdout
split (seed=42): AUC=0.8060, retained excess discriminative power ~=67.5%.
Company asked for the mean and spread across multiple random item splits
instead of one point estimate, plus a per-feature row-split-vs-item-split
comparison flagging which features generalize across items vs which are
item-memorization.

Reuses the exact method of scripts/generalization_check.py (item-identity
disjoint split of the SAME artifacts/ranking_features_valid.csv samples),
just looped over 5 seeds. Does NOT touch config.yaml, does NOT retrain/refresh
any stage 4/5/6 artifact or report, does NOT touch the test set.
"""
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from ranking import fit_ranker, get_feature_columns  # noqa: E402

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
FEATURES_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid.csv"
REPORT_PATH = "reports/generalization_multi_split.md"
RUN_TAG = "scripts/generalization_multi_split.py"

SEEDS = [42, 43, 44, 45, 46]

# Reference numbers quoted from existing reports, NOT recomputed here.
REF_ROW_SPLIT_AUC = 0.9534  # reports/auc_fix.md / combo_diagnosis.md (row-random split, hgb, 8 feats)
REF_SINGLE_ITEM_SPLIT_AUC = 0.8060  # reports/generalization_check.md (single item split, seed=42)
REF_SINGLE_ITEM_SPLIT_RETAINED_PCT = 67.5  # same source

# hgb permutation importance under row-random split, published in
# reports/ranking_eval.md §三 (single run at config seed=42, holdout_frac=0.2).
# Quoted, not recomputed here (instruction: 不重跑阶段4/5/6既有产物).
ROW_SPLIT_IMPORTANCE = {
    "item_hist_count": 0.2580,
    "item_score_var": 0.1580,
    "item_avg_score": 0.0495,
    "itemcf_rank": 0.0152,
    "itemcf_score": 0.0145,
    "user_hist_count": 0.0078,
    "user_avg_score": 0.0070,
    "user_score_var": 0.0061,
}

# Self-defined judgment thresholds for §二 feature annotation (declared, not
# borrowed from any prior report):
MEANINGFUL_ROW_IMPORTANCE_MIN = 0.02  # below this, row-split signal itself too weak to judge retention on
GENERALIZE_RETENTION_MIN = 0.5        # retention ratio >= this -> "跨物品可泛化"
MEMORY_RETENTION_MAX = 0.2            # retention ratio <= this -> "偏物品记忆"


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def item_disjoint_split(features: pd.DataFrame, seed: int):
    unique_items = np.sort(features["product_id"].unique())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_items)
    n_holdout_items = int(round(len(unique_items) * 0.2))
    holdout_items = set(shuffled[:n_holdout_items])
    train_items = set(shuffled[n_holdout_items:])
    train_fit = features[features["product_id"].isin(train_items)].copy()
    holdout = features[features["product_id"].isin(holdout_items)].copy()
    return train_fit, holdout, len(unique_items), len(train_items), len(holdout_items)


def permutation_importance_manual(ranker, X_eval_df, y_eval, feature_cols, seed, n_repeats=10):
    """Same method as ranking.FittedRanker.feature_importance's fallback
    branch (sklearn permutation_importance, scoring=roc_auc), exposed
    standalone so we can call it once per seed without re-deriving X twice."""
    from sklearn.inspection import permutation_importance

    X = X_eval_df[feature_cols].to_numpy()
    result = permutation_importance(
        ranker.model, X, y_eval, n_repeats=n_repeats, random_state=seed, scoring="roc_auc"
    )
    return dict(zip(feature_cols, result.importances_mean.tolist()))


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    excluded = config["ranking"].get("excluded_features", [])
    run_tag = f"{RUN_TAG} (seeds={SEEDS}, item_split_frac=0.2, excluded_features={excluded})"

    print("=" * 60)
    print("加载数据 (复用阶段4a既有产物, 只读, 未重建任何特征)")
    print("=" * 60)
    print(f"运行标识: {run_tag}")
    features = pd.read_csv(FEATURES_PATH)
    feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"参与本次实验的特征 ({len(feature_cols)}): {feature_cols}")
    print(f"样本总行数: {len(features)}, 去重物品数: {features['product_id'].nunique()}")

    per_seed_results = []
    per_seed_importance = []

    for seed in SEEDS:
        print()
        print("=" * 60)
        print(f"seed={seed}")
        print("=" * 60)
        train_fit, holdout, n_items, n_train_items, n_holdout_items = item_disjoint_split(features, seed)
        overlap = len(set(train_fit["product_id"]) & set(holdout["product_id"]))
        print(f"物品总数={n_items}, train_items={n_train_items}, holdout_items={n_holdout_items}, "
              f"train_fit行数={len(train_fit)}, holdout行数={len(holdout)}, 物品交集校验(应为0)={overlap}")

        ranker = fit_ranker("hgb", train_fit, feature_cols, config, seed)
        y_true = holdout["label"].to_numpy()
        y_score = ranker.score(holdout)
        auc = float(roc_auc_score(y_true, y_score))
        retained = (auc - 0.5) / (REF_ROW_SPLIT_AUC - 0.5)
        print(f"hgb 全{len(feature_cols)}特征 [物品不相交切分, seed={seed}]: AUC={fmt(auc)}, "
              f"保留超额判别力={fmt(retained*100,1)}%")

        item_rate = train_fit.groupby("product_id")["label"].mean()
        global_rate = train_fit["label"].mean()
        holdout_item_score = holdout["product_id"].map(item_rate).fillna(global_rate)
        item_encoding_auc = float(roc_auc_score(y_true, holdout_item_score.to_numpy()))
        print(f"物品级目标编码基线(纯记忆下限) AUC={fmt(item_encoding_auc)}")

        importance = permutation_importance_manual(ranker, holdout, y_true, feature_cols, seed)
        print(f"permutation importance (物品不相交切分, seed={seed}): "
              + ", ".join(f"{k}={fmt(v)}" for k, v in importance.items()))

        per_seed_results.append({
            "seed": seed, "n_items": n_items, "n_train_items": n_train_items,
            "n_holdout_items": n_holdout_items, "n_train_fit": len(train_fit),
            "n_holdout": len(holdout), "overlap": overlap, "auc": auc,
            "retained": retained, "item_encoding_auc": item_encoding_auc,
        })
        per_seed_importance.append(importance)

    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(run_tag, feature_cols, per_seed_results, per_seed_importance)
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")


def build_report(run_tag, feature_cols, per_seed_results, per_seed_importance):
    lines = []
    lines.append("# 阶段4 补充实验：物品级切分泛化性检验（5次多随机种子，只诊断，不改配置/不碰test）")
    lines.append("")
    lines.append("**运行标识**（本报告全部数字均来自此单次执行）：")
    lines.append(f"`{run_tag}`")
    lines.append("")
    lines.append(
        f"背景：`reports/generalization_check.md` 给出的 AUC=0.8060、可迁移比例≈67.5% 是**单次**"
        f"按物品身份不相交切分（seed=42）的结果。公司要求改为多次随机划分取均值与波动范围，避免"
        f"用单个点估计代表整体结论。本实验复用 `scripts/generalization_check.py` 完全相同的切分/训练/"
        f"评估方法（物品集合不相交切分 train_fit/holdout，hgb 全特征重训），只是把随机种子从固定的 1 个"
        f"改为 5 个（{', '.join(str(s) for s in [r['seed'] for r in per_seed_results])}），每个种子独立"
        f"做一次完整的切分+训练+评估。**不修改 config.yaml、不改模型/超参、不碰 test 集、不重跑阶段4/5/6"
        f"的既有产物**——`reports/generalization_check.md` 本身不受本次实验影响。"
    )
    lines.append("")

    aucs = np.array([r["auc"] for r in per_seed_results])
    retaineds = np.array([r["retained"] for r in per_seed_results]) * 100
    item_enc_aucs = np.array([r["item_encoding_auc"] for r in per_seed_results])

    lines.append("---")
    lines.append("")
    lines.append("## 一、5次物品级切分实验")
    lines.append("")
    lines.append(
        "每次切分：物品集合按当次 seed 随机打乱后 80/20 分为 train_items/holdout_items（与 "
        "`generalization_check.py` 完全一致的构造方式），在 train_fit 上重训 hgb 全 "
        f"{len(feature_cols)} 特征模型，在物品不相交的 holdout 上评估 AUC。"
    )
    lines.append("")
    lines.append("### 逐次结果")
    lines.append("")
    lines.append("| seed | 物品总数 | train_items | holdout_items | train_fit行数 | holdout行数 | "
                  "物品交集(应为0) | AUC(物品切分) | 保留超额判别力% | 物品目标编码基线AUC |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in per_seed_results:
        lines.append(
            f"| {r['seed']} | {r['n_items']} | {r['n_train_items']} | {r['n_holdout_items']} | "
            f"{r['n_train_fit']} | {r['n_holdout']} | {r['overlap']} | {fmt(r['auc'])} | "
            f"{fmt(r['retained']*100,1)} | {fmt(r['item_encoding_auc'])} |"
        )
    lines.append("")

    auc_mean, auc_std, auc_min, auc_max = aucs.mean(), aucs.std(ddof=1), aucs.min(), aucs.max()
    ret_mean, ret_std, ret_min, ret_max = retaineds.mean(), retaineds.std(ddof=1), retaineds.min(), retaineds.max()
    enc_mean, enc_std = item_enc_aucs.mean(), item_enc_aucs.std(ddof=1)

    lines.append("### 汇总：均值 ± 标准差，波动范围（5次，ddof=1）")
    lines.append("")
    lines.append("| 指标 | 均值 | 标准差 | 最小值 | 最大值 | 波动幅度(max-min) |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(f"| AUC(物品不相交切分) | {fmt(auc_mean)} | {fmt(auc_std)} | {fmt(auc_min)} | {fmt(auc_max)} | {fmt(auc_max-auc_min)} |")
    lines.append(f"| 保留超额判别力(%) | {fmt(ret_mean,1)} | {fmt(ret_std,1)} | {fmt(ret_min,1)} | {fmt(ret_max,1)} | {fmt(ret_max-ret_min,1)} |")
    lines.append(f"| 物品目标编码基线AUC | {fmt(enc_mean)} | {fmt(enc_std)} | - | - | - |")
    lines.append("")

    spread = ret_max - ret_min
    lines.append("### 与单次结果（`generalization_check.md`，seed=42）对照")
    lines.append("")
    lines.append(
        f"单次结果：AUC=**{fmt(REF_SINGLE_ITEM_SPLIT_AUC)}**、保留超额判别力≈**{REF_SINGLE_ITEM_SPLIT_RETAINED_PCT}%**。"
        f"本次 5 次实验：AUC 均值=**{fmt(auc_mean)}**（区间 {fmt(auc_min)}~{fmt(auc_max)}）、"
        f"保留比例均值=**{fmt(ret_mean,1)}%**（区间 {fmt(ret_min,1)}%~{fmt(ret_max,1)}%）。"
    )
    lines.append("")
    seed42_row = next(r for r in per_seed_results if r["seed"] == 42)
    lines.append(
        f"**如实说明**：本次 5 次实验中 seed=42 那一次的 AUC={fmt(seed42_row['auc'])}，与 "
        f"`generalization_check.md` 记录的 0.8060 {'完全一致' if abs(seed42_row['auc']-REF_SINGLE_ITEM_SPLIT_AUC)<1e-4 else '存在差异（如实标注，未强行对齐）'}"
        f"（两者理论上应使用相同的切分/训练逻辑与相同 seed，一致性可作为本脚本复现了原方法的交叉验证证据）。"
    )
    lines.append("")
    if spread > 10:
        lines.append(
            f"⚠️ **5 次结果的保留比例波动幅度为 {fmt(spread,1)} 个百分点，超过 10 个百分点**——"
            f"如实报告：单次点估计（无论是原来的 67.5% 还是本次任一单次结果）都不能代表整体结论，"
            f"应以**区间 [{fmt(ret_min,1)}%, {fmt(ret_max,1)}%]（均值 {fmt(ret_mean,1)}%）**引用可迁移比例，"
            f"而不是挑其中一次或强行报一个点值。"
        )
    else:
        lines.append(
            f"5 次结果的保留比例波动幅度为 {fmt(spread,1)} 个百分点，未超过 10 个百分点，"
            f"与单次结果（{REF_SINGLE_ITEM_SPLIT_RETAINED_PCT}%）落在同一量级，本次多种子实验**支持**"
            f"原单次结论的量级，但仍建议以本次区间 [{fmt(ret_min,1)}%, {fmt(ret_max,1)}%] 而非单点引用，"
            f"因为区间本身就是 5 次实测给出的诚实结果，不是刻意取整或靠拢到 67.5%。"
        )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 二、特征泛化能力标注")
    lines.append("")
    lines.append(
        "对 8 个特征分别对比「按行随机切分」（数字来自 `reports/ranking_eval.md` §三已发布的 hgb "
        "permutation importance，单次运行 seed=42，本次不重跑）与「按物品不相交切分」（本次 5 次实验"
        "的 permutation importance 均值 ± 标准差，与上面 AUC 用同一批 holdout、同一次模型拟合算出，"
        "口径一致）。"
    )
    lines.append("")
    lines.append("| 特征 | 按行切分 importance | 物品切分 importance(5次均值±std) | 物品切分 min~max | "
                  "保留比例(物品切分均值/按行切分) | 判定 |")
    lines.append("|---|---|---|---|---|---|")

    judged = []
    for feat in feature_cols:
        row_imp = ROW_SPLIT_IMPORTANCE.get(feat)
        item_vals = np.array([imp[feat] for imp in per_seed_importance])
        item_mean, item_std = item_vals.mean(), item_vals.std(ddof=1)
        item_min, item_max = item_vals.min(), item_vals.max()
        if row_imp is None or row_imp < MEANINGFUL_ROW_IMPORTANCE_MIN:
            verdict = "不明确"
            reason = f"按行切分 importance 本身 < {MEANINGFUL_ROW_IMPORTANCE_MIN}（信号太弱，比例判据不可靠）"
            retention_str = "n/a"
        else:
            retention = item_mean / row_imp
            retention_str = fmt(retention * 100, 1) + "%"
            if retention >= GENERALIZE_RETENTION_MIN:
                verdict = "跨物品可泛化"
                reason = f"保留比例 {fmt(retention*100,1)}% ≥ {int(GENERALIZE_RETENTION_MIN*100)}%"
            elif retention <= MEMORY_RETENTION_MAX:
                verdict = "偏物品记忆"
                reason = f"保留比例 {fmt(retention*100,1)}% ≤ {int(MEMORY_RETENTION_MAX*100)}%"
            else:
                verdict = "不明确"
                reason = f"保留比例 {fmt(retention*100,1)}% 落在 {int(MEMORY_RETENTION_MAX*100)}%~{int(GENERALIZE_RETENTION_MIN*100)}% 之间"
        judged.append((feat, row_imp, item_mean, item_std, item_min, item_max, retention_str, verdict, reason))
        lines.append(
            f"| {feat} | {fmt(row_imp) if row_imp is not None else 'n/a'} | "
            f"{fmt(item_mean)} ± {fmt(item_std)} | {fmt(item_min)}~{fmt(item_max)} | "
            f"{retention_str} | **{verdict}** |"
        )
    lines.append("")

    lines.append("### 判据说明（本次自定，非沿用任何已有报告的判据）")
    lines.append("")
    lines.append(
        f"1. 若「按行切分 importance」< **{MEANINGFUL_ROW_IMPORTANCE_MIN}**（ΔAUC 太小，本身接近噪声"
        f"量级），保留比例的分母不可靠，直接判「不明确」，不勉强算比例。"
    )
    lines.append(
        f"2. 否则计算保留比例 = 物品切分5次均值 / 按行切分值：≥ **{int(GENERALIZE_RETENTION_MIN*100)}%** 判"
        f"「跨物品可泛化」；≤ **{int(MEMORY_RETENTION_MAX*100)}%** 判「偏物品记忆」；介于两者之间判「不明确」，"
        f"不强行二选一。"
    )
    lines.append(
        "3. 阈值（0.02 / 50% / 20%）为本次报告自行设定，用于让判定可复现、可核查，不代表业界公认标准，"
        "如需不同的严格度可调整阈值重新分类（本报告已把每个特征的原始数字都列出，改判据不需要重新实验）。"
    )
    lines.append("")

    n_generalize = sum(1 for j in judged if j[7] == "跨物品可泛化")
    n_memory = sum(1 for j in judged if j[7] == "偏物品记忆")
    n_unclear = sum(1 for j in judged if j[7] == "不明确")
    lines.append(
        f"**汇总**：{n_generalize} 个特征判「跨物品可泛化」，{n_memory} 个判「偏物品记忆」，"
        f"{n_unclear} 个判「不明确」。"
    )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 三、真实性说明")
    lines.append("")
    lines.append(
        "- 本报告全部数字来自本次脚本单次执行的真实输出，5 个种子的切分、训练、评估均独立完成，"
        "未挑选任何一次结果代表整体，也未向 `generalization_check.md` 的 67.5%/32.5% 靠拢或调整。"
    )
    lines.append(
        "- 未修改 `config.yaml`、未改动任何模型/超参/排序配置，未触碰 test 集，未重跑或覆盖阶段4/5/6"
        "已产出的任何 artifacts/reports（`reports/generalization_check.md` 保持不变，作为单次结果的"
        "历史记录继续存在）。"
    )
    lines.append(
        "- 5 次实验复用同一份 `artifacts/ranking_features_valid.csv`，仅随机种子不同，因此本报告衡量的"
        "是「切分随机性带来的波动」，不衡量数据本身随时间的变化（数据源与阶段4完全相同）。"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
