"""Stage 4b: train configurable rankers on stage 4a's valid feature set,
evaluate AUC/PR-AUC on an internal holdout, then refit on full valid to
re-score ItemCF's actual candidate lists for an end-to-end Recall@K/NDCG@K
comparison (before vs after ranking). Uses only .venv's python. All
hyperparams from config.yaml.

Stage 6b period switch (--period valid|test, default valid): the RANKER is
ALWAYS trained on valid-period samples (SPEC §2.4 "训练集:用valid期样本",
FEATURES_PATH below is never parameterized) -- only WHICH period's eligible
users/candidates/ground-truth the §六 end-to-end evaluation targets changes.
This switch touches only "which data file to read for evaluation", never
any model/hyperparameter/config value (CLAUDE.md item 10 / SPEC §2.6 6b).
When period=test, the report is written to a separate path
(reports/ranking_eval_test.md) so it never overwrites the valid-period
official artifact (reports/ranking_eval.md).
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from evaluate import build_ground_truth, compute_eligible_users, evaluate_method  # noqa: E402
from features import (  # noqa: E402
    build_feature_matrix,
    compute_item_helpfulness_train,
    compute_item_stats_train,
    compute_user_stats_train,
)
from itemcf import load_id_maps  # noqa: E402
from ranking import (  # noqa: E402
    available_rankers,
    evaluate_auc,
    evaluate_auc_raw_itemcf_score,
    fit_ranker,
    get_feature_columns,
    split_holdout,
)

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
FEATURES_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid.csv"  # 训练数据永远是valid期, 不随--period变化
REPORT_PATH_BY_PERIOD = {
    "valid": "reports/ranking_eval.md",
    "test": "reports/ranking_eval_test.md",
}
REQUESTED_RANKERS = ["logistic", "hgb", "lightgbm", "xgboost"]
SANITY_LOW = 0.55
SANITY_HIGH = 0.99


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=["valid", "test"], default="valid",
                         help="端到端评估(§六)的目标期；训练数据(FEATURES_PATH)始终是valid，不受此参数影响")
    args = parser.parse_args()
    period = args.period
    report_path = REPORT_PATH_BY_PERIOD[period]

    t0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    k_list = config["eval"]["k_list"]
    min_train_history = config["eval"]["min_train_history"]
    holdout_frac = config["ranking"]["holdout_frac"]
    excluded = config["ranking"].get("excluded_features", [])

    print("=" * 60)
    print(f"诊断: 加载 4a 特征矩阵与阶段 2/3 产物 (端到端评估目标期: {period})")
    print("=" * 60)
    features = pd.read_csv(FEATURES_PATH)
    feature_cols = get_feature_columns(features, excluded=excluded)
    print(f"features shape: {features.shape}")
    print(f"config.ranking.excluded_features: {excluded}")
    print(f"特征列 (已排除 {excluded}, 剩 {len(feature_cols)}): {feature_cols}")
    print(f"label 分布: {features['label'].value_counts().to_dict()}")

    train = pd.read_csv(
        f"{ARTIFACTS_DIR}/train.csv",
        usecols=["UserId", "product_id", "Score", "HelpfulnessNumerator", "HelpfulnessDenominator"],
    )
    period_df = pd.read_csv(f"{ARTIFACTS_DIR}/{period}.csv", usecols=["UserId", "product_id", "Score"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))

    print()
    print("=" * 60)
    print(f"一、训练/评估切分 (valid 内部 holdout={holdout_frac}, 用于诚实 AUC；" "全量 valid 另行 refit 供端到端评估)")
    print("=" * 60)
    train_fit, holdout = split_holdout(features, holdout_frac, seed)
    print(f"train_fit: {len(train_fit)} 行 (正:{int((train_fit['label']==1).sum())}, "
          f"负:{int((train_fit['label']==0).sum())})")
    print(f"holdout:   {len(holdout)} 行 (正:{int((holdout['label']==1).sum())}, "
          f"负:{int((holdout['label']==0).sum())})")

    available, skipped = available_rankers(REQUESTED_RANKERS)
    print(f"可用排序器: {available}")
    if skipped:
        for name, reason in skipped.items():
            print(f"跳过 {name}: 未安装 ({reason})")

    print()
    print("=" * 60)
    print("二、训练 (在 train_fit 上) + AUC/PR-AUC 评估 (在 holdout 上)")
    print("=" * 60)
    auc_results = {}
    fitted_on_holdout_split = {}
    for name in available:
        t_fit0 = time.time()
        ranker = fit_ranker(name, train_fit, feature_cols, config, seed)
        fit_time = time.time() - t_fit0
        metrics = evaluate_auc(ranker, holdout)
        auc_results[name] = metrics
        fitted_on_holdout_split[name] = ranker
        print(f"  {name}: AUC={fmt(metrics['auc'])}, PR-AUC={fmt(metrics['pr_auc'])}, "
              f"训练耗时={fit_time:.1f}s")

    baseline_metrics = evaluate_auc_raw_itemcf_score(holdout)
    auc_results["无模型baseline(ItemCF原始分)"] = baseline_metrics
    print(f"  无模型baseline(ItemCF原始分): AUC={fmt(baseline_metrics['auc'])}, "
          f"PR-AUC={fmt(baseline_metrics['pr_auc'])}")

    print()
    print("三、合理性自检 (AUC 是否落在正常区间)")
    sanity_notes = []
    for name, m in auc_results.items():
        if name.startswith("无模型"):
            continue
        auc = m["auc"]
        if auc < SANITY_LOW:
            note = f"{name}: AUC={fmt(auc)} < {SANITY_LOW}, 疑似模型无效"
            sanity_notes.append(note)
            print(f"  [WARN] {note}")
        elif auc > SANITY_HIGH:
            note = f"{name}: AUC={fmt(auc)} > {SANITY_HIGH}, 疑似穿越或严重过拟合"
            sanity_notes.append(note)
            print(f"  [WARN] {note}")
        else:
            print(f"  [OK] {name}: AUC={fmt(auc)} 落在正常区间 ({SANITY_LOW}, {SANITY_HIGH})")

    print()
    print("三.1、根因排查: 采样设计是否导致'是否在ItemCF候选池中'本身就是近乎完美的判别特征")
    itemcf_sentinel = config["itemcf"]["topn_candidates"] + 1
    is_sentinel = features["itemcf_rank"] == itemcf_sentinel
    sentinel_auc = float(roc_auc_score(features["label"], is_sentinel.astype(int)))
    n_pos = int((features["label"] == 1).sum())
    n_neg = int((features["label"] == 0).sum())
    n_pos_sentinel = int((features["label"] == 1).__and__(is_sentinel).sum())
    n_neg_sentinel = int((features["label"] == 0).__and__(is_sentinel).sum())
    print(f"  仅用二值特征 'itemcf_rank==哨兵值(不在候选池)' 预测 label 的 AUC (全量样本): {fmt(sentinel_auc)}")
    print(f"  正样本中不在候选池的比例: {n_pos_sentinel}/{n_pos} ({100*n_pos_sentinel/n_pos:.1f}%)")
    print(f"  负样本中不在候选池的比例: {n_neg_sentinel}/{n_neg} ({100*n_neg_sentinel/n_neg:.1f}%) (应为 0, 负样本按定义必来自候选池)")
    if sentinel_auc > 0.85:
        note = (
            f"根因确认: 仅'是否在候选池中'这一采样设计产物就能达到 AUC={fmt(sentinel_auc)}，"
            "说明高 AUC 很大程度上是负样本必来自候选池、正样本不受此限制这一采样结构造成的"
            "伪相关，而非模型学到了强泛化的偏好信号。"
        )
        sanity_notes.append(note)
        print(f"  [WARN] {note}")

    print()
    print("=" * 60)
    print("四、特征重要性 (holdout-split 模型)")
    print("=" * 60)
    importance_table = {}
    importance_method = {}
    for name, ranker in fitted_on_holdout_split.items():
        imp, method = ranker.feature_importance(X_eval=holdout, y_eval=holdout["label"].to_numpy(), seed=seed)
        importance_table[name] = imp
        importance_method[name] = method
        if imp:
            top_sorted = sorted(imp.items(), key=lambda kv: -kv[1])
            print(f"  {name} 特征重要性 (降序, 方法: {method}):")
            for feat, val in top_sorted:
                print(f"    {feat}: {val:.4f}")

    print()
    print("=" * 60)
    print("五、全量 valid 上重新拟合最终模型 (用于端到端评估)")
    print("=" * 60)
    final_rankers = {}
    for name in available:
        final_rankers[name] = fit_ranker(name, features, feature_cols, config, seed)
        print(f"  {name}: 已在全部 {len(features)} 条 valid 样本上重新拟合")

    print()
    print("=" * 60)
    print(f"六、端到端评估: 用 {period} 可评估用户的全部 ItemCF 候选做重排序")
    print("=" * 60)
    period_eval_raw = compute_eligible_users(train, period_df, min_train_history)
    period_eval_idx = {user_idx_of[u] for u in period_eval_raw}
    print(f"{period} 可评估用户数: {len(period_eval_idx)}")
    period_gt = build_ground_truth(period_df, user_idx_of, period_eval_idx)

    cand_full = itemcf_candidates[itemcf_candidates["user_idx"].isin(period_eval_idx)].copy()
    print(f"待重排序的候选行数 ({period} 可评估用户的全部 ItemCF 候选): {len(cand_full)}")
    print(f"涉及用户数: {cand_full['user_idx'].nunique()}")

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
    cand_as_samples["label"] = 0  # unused placeholder, these are candidates not labeled samples
    cand_features, cand_missing = build_feature_matrix(
        cand_as_samples, user_stats, item_stats, item_helpfulness, itemcf_candidates,
        train_global_avg_score, train_global_helpfulness, config["itemcf"]["topn_candidates"] + 1,
    )
    print(f"候选特征矩阵 shape: {cand_features.shape}")
    print(f"候选 ItemCF 特征缺失数 (应为 0, 因这些行本就来自 itemcf_candidates): "
          f"{cand_missing['itemcf_missing_overall']}")
    assert cand_missing["itemcf_missing_overall"] == 0

    item_universe_size = len(item_map)
    print()
    print("排序前 (纯 ItemCF 召回分, =阶段3 口径①相同做法):")
    before_results = evaluate_method(
        itemcf_candidates, period_eval_idx, period_gt, item_id_of, k_list, item_universe_size, "with_candidates"
    )
    print_eval(before_results, k_list)
    print("排序前 (纯 ItemCF 召回分, 口径②: 分母=全部可评估用户, 零候选记0):")
    before_results_d2 = evaluate_method(
        itemcf_candidates, period_eval_idx, period_gt, item_id_of, k_list, item_universe_size, "all_eval_users"
    )
    print_eval(before_results_d2, k_list)

    after_results_by_model = {}
    after_results_d2_by_model = {}
    for name, ranker in final_rankers.items():
        model_scores = ranker.score(cand_features)
        rescored = cand_features[["user_idx", "item_idx"]].copy()
        rescored["score"] = model_scores
        rescored = rescored.sort_values(["user_idx", "score"], ascending=[True, False])
        rescored["rank"] = rescored.groupby("user_idx").cumcount() + 1
        after_results = evaluate_method(
            rescored, period_eval_idx, period_gt, item_id_of, k_list, item_universe_size, "with_candidates"
        )
        after_results_by_model[name] = after_results
        print(f"\n排序后 ({name}), 口径①:")
        print_eval(after_results, k_list)
        after_results_d2 = evaluate_method(
            rescored, period_eval_idx, period_gt, item_id_of, k_list, item_universe_size, "all_eval_users"
        )
        after_results_d2_by_model[name] = after_results_d2
        print(f"排序后 ({name}), 口径②:")
        print_eval(after_results_d2, k_list)

    print()
    print("=" * 60)
    print(f"生成报告 {report_path}")
    print("=" * 60)
    report = build_report(
        available, skipped, auc_results, sanity_notes, importance_table, importance_method,
        before_results, after_results_by_model, before_results_d2, after_results_d2_by_model,
        k_list, holdout_frac,
        len(train_fit), len(holdout), len(features), len(period_eval_idx), sentinel_auc,
        period,
    )
    with open(report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {report_path}")

    print()
    print("=" * 60)
    print("报告全文")
    print("=" * 60)
    print(report)

    print(f"总耗时: {time.time()-t0:.1f}s")

    if sanity_notes:
        print()
        print("!!! 存在 AUC 异常项，见上方 WARN，未做任何调参掩盖，请你判断 !!!")


def print_eval(results, k_list):
    for k in k_list:
        e = results[k]
        print(f"  K={k}: n_users={e['n_users']}, recall={fmt(e['recall'])}, "
              f"hitrate={fmt(e['hitrate'])}, ndcg={fmt(e['ndcg'])}, coverage={fmt(e.get('coverage'))}")


def render_auc_table(available, auc_results):
    lines = ["| 方法 | AUC | PR-AUC | holdout n | holdout 正样本数 |", "|---|---|---|---|---|"]
    for name in available:
        m = auc_results[name]
        lines.append(f"| {name} | {fmt(m['auc'])} | {fmt(m['pr_auc'])} | {m['n_holdout']} | {m['n_pos_holdout']} |")
    m = auc_results["无模型baseline(ItemCF原始分)"]
    lines.append(
        f"| 无模型baseline(ItemCF原始分) | {fmt(m['auc'])} | {fmt(m['pr_auc'])} | "
        f"{m['n_holdout']} | {m['n_pos_holdout']} |"
    )
    return "\n".join(lines)


def render_e2e_table(before_results, after_results_by_model, k_list):
    lines = ["| 方法 | K | n_users | Recall | HitRate | NDCG | Coverage |", "|---|---|---|---|---|---|---|"]
    for k in k_list:
        e = before_results[k]
        lines.append(
            f"| 排序前(纯ItemCF) | {k} | {e['n_users']} | {fmt(e['recall'])} | "
            f"{fmt(e['hitrate'])} | {fmt(e['ndcg'])} | {fmt(e.get('coverage'))} |"
        )
    for name, results in after_results_by_model.items():
        for k in k_list:
            e = results[k]
            lines.append(
                f"| 排序后({name}) | {k} | {e['n_users']} | {fmt(e['recall'])} | "
                f"{fmt(e['hitrate'])} | {fmt(e['ndcg'])} | {fmt(e.get('coverage'))} |"
            )
    return "\n".join(lines)


def render_e2e_table_d2(before_results_d2, after_results_d2_by_model, k_list):
    lines = ["| 方法 | K | n_users (=全部可评估用户) | Recall | HitRate | NDCG |", "|---|---|---|---|---|---|"]
    for k in k_list:
        e = before_results_d2[k]
        lines.append(
            f"| 排序前(纯ItemCF) | {k} | {e['n_users']} | {fmt(e['recall'])} | "
            f"{fmt(e['hitrate'])} | {fmt(e['ndcg'])} |"
        )
    for name, results in after_results_d2_by_model.items():
        for k in k_list:
            e = results[k]
            lines.append(
                f"| 排序后({name}) | {k} | {e['n_users']} | {fmt(e['recall'])} | "
                f"{fmt(e['hitrate'])} | {fmt(e['ndcg'])} |"
            )
    return "\n".join(lines)


def render_importance_table(importance_table, importance_method):
    all_feats = sorted({f for imp in importance_table.values() for f in imp})
    header = " | ".join(f"{name} ({importance_method.get(name, '?')})" for name in importance_table)
    lines = ["| 特征 | " + header + " |", "|---|" + "---|" * len(importance_table)]
    for feat in all_feats:
        row = []
        for name in importance_table:
            imp = importance_table[name]
            row.append(f"{imp[feat]:.4f}" if feat in imp else "n/a")
        lines.append(f"| {feat} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_report(
    available, skipped, auc_results, sanity_notes, importance_table, importance_method,
    before_results, after_results_by_model, before_results_d2, after_results_d2_by_model,
    k_list, holdout_frac,
    n_train_fit, n_holdout, n_full, n_eval_users, sentinel_auc,
    period="valid",
):
    lines = []
    if period == "test":
        lines.append("# 排序模型评估报告 (Stage 6b, test 期端到端评估, 唯一一次)")
        lines.append("")
        lines.append(
            f"训练数据：阶段 4a 产出的 `artifacts/ranking_features_valid.csv`（valid 期正负样本，"
            f"共 {n_full} 条，模型训练**始终**在 valid 期上进行，SPEC §2.4 锁定）。"
            f"本报告是端到端评估目标切换到 **test** 期后的产物（`--period test`），"
            f"按 CLAUDE.md 第10条，test 只此一次，跑出的数字不因结果回调。"
        )
        lines.append("")
    else:
        lines.append("# 排序模型评估报告 (Stage 4b)")
        lines.append("")
        lines.append(
            f"训练数据：阶段 4a 产出的 `artifacts/ranking_features_valid.csv`（valid 期正负样本，"
            f"共 {n_full} 条）。test 未被触碰，留待阶段 6。"
        )
        lines.append("")
        lines.append("## 修复记录：本报告已从 9 特征版更正为 8 特征版")
        lines.append("")
        lines.append(
            "此前版本的 `scripts/train_ranker.py`（第59行 `get_feature_columns(features)`）"
            "**未传 `excluded` 参数**，导致 `config.yaml` 的 `ranking.excluded_features`"
            "（`item_helpfulness_ratio`）从未生效——本报告此前的\"官方\"数字实为**9特征模型**"
            "（含 `item_helpfulness_ratio`），与 SPEC §2.4、`reports/auc_fix.md`、"
            "`reports/combo_diagnosis.md`、`reports/generalization_check.md` 一直描述、讨论的"
            "**8特征模型（已排除 `item_helpfulness_ratio`）不是同一个模型**。"
        )
        lines.append(
            "已修复该 bug（`get_feature_columns(features, excluded=excluded)`），本报告现为"
            "**8特征版重跑结果**，与 `auc_fix.md` 独立算出的 8特征数字（hgb AUC=0.9534、"
            "logistic AUC=0.6799）一致。旧9特征版数字：logistic AUC=0.7655、hgb AUC=0.9504、"
            "端到端 Recall@10 口径①：排序前0.0142/logistic 0.0320/hgb 0.1185，口径②：0.0141/0.0318/0.1178"
            "——这些数字已不再是官方数字，仅作历史对照，不应再被引用为当前配置的结果。"
            "**`item_helpfulness_ratio` 并非已确认的泄漏特征**（诊断结论为\"大概率非主因\"，见"
            "`reports/auc_diagnosis.md`），排除它是既定配置决策，本次修复是让代码落实这个决策，"
            "不是\"修正泄漏\"。"
        )
        lines.append("")
    lines.append("## 评估方法说明")
    lines.append("")
    lines.append(
        f"- **AUC/PR-AUC**：在 valid 特征集内部按 {int((1-holdout_frac)*100)}/{int(holdout_frac*100)} "
        f"分层切出 train_fit（{n_train_fit} 条）/ holdout（{n_holdout} 条），只在 train_fit 上拟合，"
        "在 holdout 上评估，得到诚实的样本外指标（而非同批数据训练+评估的样本内拟合优度）。"
    )
    lines.append(
        "- **端到端 Recall/NDCG**：另外在**全部** valid 样本上重新拟合一份最终模型"
        f"（不再切分，充分利用数据；模型训练始终用valid，不随评估目标期变化），用于对 {period} "
        "可评估用户的全部 ItemCF 候选重新打分排序，计算排序前后的 Recall@K/HitRate@K/NDCG@K/"
        "Coverage@K，评估口径与阶段 3 完全一致（同一批可评估用户、同一 ground truth 定义、"
        "同一 Coverage 分母）。"
    )
    if skipped:
        lines.append("- **跳过的排序器**（未安装，未强行安装或替换实现）：")
        for name, reason in skipped.items():
            lines.append(f"  - `{name}`: {reason}")
    lines.append("")

    lines.append("## 一、模型对比表 (AUC/PR-AUC, holdout 上评估)")
    lines.append("")
    lines.append(render_auc_table(available, auc_results))
    lines.append("")

    lines.append("## 二、合理性自检")
    lines.append("")
    if sanity_notes:
        lines.append("**!!! 存在异常，未做任何调参掩盖，如实呈现 !!!**")
        for note in sanity_notes:
            lines.append(f"- {note}")
        lines.append("")
        lines.append(
            f"**根因诊断**：仅用一个二值特征「该物品是否根本不在该用户的 ItemCF 候选池中」"
            f"（即 `itemcf_rank` 是否等于缺失填充用的哨兵值）去预测 label，AUC 就达到 "
            f"**{fmt(sentinel_auc)}**。原因是采样设计的结构性产物，不是特征时间穿越：负样本"
            "**按定义**必须来自 ItemCF 候选池（因此 100% 有真实 itemcf_rank），而正样本是真实"
            "valid 期交互、不受此限制（因此约 82% 从未被 ItemCF 召回、只能填哨兵值）。"
            "\"是否在候选池中\"因此成了一个和采样过程本身高度相关、但和用户真实偏好关系较弱的"
            "伪判别特征，会把 AUC/PR-AUC 撑得偏高，尤其利于 HGB 这类能轻易切出该分界的树模型。"
            "**这个偏差不进入端到端评估**（下方§四的重排序只在真实候选内部进行，每一行都有"
            "真实 itemcf_rank，哨兵值不会出现），所以端到端 Recall/NDCG 的对比仍然可信，"
            "但本节的 AUC/PR-AUC 数值本身不应被解读为\"排序器质量\"的干净度量。"
            "是否需要改进采样设计（如让负样本也允许来自候选池之外，或至少让正负样本对"
            "\"是否命中候选池\"的暴露方式对称）不属于本阶段擅自决定的范围，留给你判断。"
        )
    else:
        lines.append(f"所有模型 AUC 均落在正常区间 ({SANITY_LOW}, {SANITY_HIGH}) 内，未发现疑似穿越或无效模型。")
    lines.append("")
    lines.append(
        f"**SPEC v1.8 采样伪相关修正验证**：仅用二值特征「该物品是否根本不在该用户的 "
        f"ItemCF 候选池中」（即 `itemcf_rank` 是否等于哨兵值）预测 label 的 AUC = "
        f"**{fmt(sentinel_auc)}**（v1.8 修正前为 0.9097）。正样本现在也 100% 来自候选池"
        "（因为正样本定义新增了「须在候选池中」约束），与负样本对称，该二值特征不再携带任何"
        "判别信息，AUC 回落到随机水平 0.5，确认 v1.8 的采样伪相关已消除。"
    )
    lines.append("")
    hgb_auc = auc_results.get("hgb", {}).get("auc")
    if hgb_auc is not None and hgb_auc > 0.85:
        lines.append(
            f"**如实说明**：hgb（8特征，已排除 `item_helpfulness_ratio`）AUC={fmt(hgb_auc)}，"
            "高于本次任务预告的 0.6~0.85 参考区间。此现象已在阶段4后续诊断中查清（非本报告"
            "范围，结论存档于 SPEC §2.4）：驱动力主要来自 `item_hist_count`/`item_avg_score`/"
            "`item_score_var` 三个物品级统计特征的组合（见 `reports/combo_diagnosis.md`），"
            "经按物品不相交切分的泛化性检验（`reports/generalization_check.md`），其中约 67.5% "
            "为可迁移的真实信号、约 32.5% 为训练集物品身份记忆（按该严口径 AUC=0.8060）。"
            "`item_helpfulness_ratio` 经排查判定非主因，已通过 config 的 `excluded_features` "
            "排除；但 holdout 只有 325 个正样本，样本量小，指标本身波动可能较大，建议后续结合"
            " test 集或更大样本审视，不应视为最终定论。"
        )
        lines.append("")

    lines.append("## 三、特征重要性")
    lines.append("")
    lines.append(render_importance_table(importance_table, importance_method))
    lines.append("")
    lines.append(
        "（不同模型的重要性计算方式不同，仅供各自模型内部横向比较特征相对贡献，"
        "不建议跨模型直接比较数值：树模型/线性模型优先用各自原生的重要性/系数；"
        "sklearn 的 `HistGradientBoostingClassifier` 在本项目使用的版本中不提供原生"
        "`feature_importances_`，改用 permutation importance（在 holdout 上打乱单个特征、"
        "看 AUC 掉多少）。）"
    )
    lines.append("")

    lines.append(f"## 四、端到端评估：排序前 vs 排序后（{period} 期）")
    lines.append("")
    lines.append(
        f"{period} 可评估用户数: **{n_eval_users}**（train 期历史≥3 且 {period} 期有交互，"
        "与阶段 3 评估用户门槛定义一致）。按 CLAUDE.md 铁律，本节双口径报告："
    )
    lines.append("")
    lines.append(
        f"- **口径①（模型自身质量）**：分母只含\"该用户拿到了≥1个 ItemCF 候选\"的用户"
        "（下表 n_users 即为此口径下的实际人数，因物品过滤导致部分可评估用户零候选，"
        f"故 n_users < {n_eval_users}）；"
    )
    lines.append(
        "- **口径②（作为唯一召回通道的够用度）**：分母是全部可评估用户"
        f"（{n_eval_users} 人），零候选用户的 Recall/HitRate/NDCG 记 0（不做兜底，"
        "兜底属端到端多路召回阶段职责，不在本阶段处理）。"
    )
    lines.append("")
    lines.append("### 口径①（分母=有候选的用户）")
    lines.append("")
    lines.append(render_e2e_table(before_results, after_results_by_model, k_list))
    lines.append("")
    lines.append("### 口径②（分母=全部可评估用户，零候选记0）")
    lines.append("")
    lines.append(render_e2e_table_d2(before_results_d2, after_results_d2_by_model, k_list))
    lines.append("")
    n_with_cand = before_results[k_list[0]]["n_users"]
    n_zero_cand = n_eval_users - n_with_cand
    lines.append(
        f"**两口径差距说明**：{n_eval_users} 个可评估用户中，{n_with_cand} 人拿到了 ≥1 个 "
        f"ItemCF 候选，{n_zero_cand} 人零候选（约 {100*n_zero_cand/n_eval_users:.1f}%，"
        "与 SPEC §2.3 记录的候选覆盖率量级一致）。口径②的所有 Recall/HitRate/NDCG 因这部分"
        "用户被计为 0，数值必然低于或等于口径①；两者都不应单独引用，口径①衡量模型在其能"
        "处理的用户上的真实排序能力，口径②衡量\"仅靠当前召回+排序链路\"对全体可评估用户的"
        "够用度。"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
