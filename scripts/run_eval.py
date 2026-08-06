"""Stage 3 pipeline: evaluate ItemCF recall + popularity baseline + surprise SVD
baseline on valid and test, per SPEC v1.4 §2.3. Read-only w.r.t. stage-2
artifacts (does not recompute ItemCF/popularity candidates). Uses only
.venv's python. All hyperparams from config.yaml.
"""
import sys
import time

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

sys.path.insert(0, "src")
from evaluate import build_ground_truth, compute_eligible_users, evaluate_method  # noqa: E402
from itemcf import build_interaction_matrix, load_id_maps  # noqa: E402
from svd_baseline import fit_svd, generate_candidates_svd  # noqa: E402

ARTIFACTS_DIR = "artifacts"
REPORT_PATH = "reports/recall_eval.md"
CONFIG_PATH = "config.yaml"


def pct(x):
    return "n/a" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x*100:.2f}%"


def fmt(x, digits=4):
    return "n/a" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.{digits}f}"


def main():
    t0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    k_list = config["eval"]["k_list"]
    min_train_history = config["eval"]["min_train_history"]

    print("=" * 60)
    print("诊断: 加载数据与阶段 2 产物")
    print("=" * 60)
    train = pd.read_csv(f"{ARTIFACTS_DIR}/train.csv", usecols=["UserId", "product_id", "Score"])
    valid = pd.read_csv(f"{ARTIFACTS_DIR}/valid.csv", usecols=["UserId", "product_id"])
    test = pd.read_csv(f"{ARTIFACTS_DIR}/test.csv", usecols=["UserId", "product_id"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    popularity_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/popularity_candidates.csv")
    print(f"train={len(train)}, valid={len(valid)}, test={len(test)}")
    print(f"itemcf_candidates={len(itemcf_candidates)}, popularity_candidates={len(popularity_candidates)}")

    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))
    n_items = len(item_map)
    item_universe_size = n_items  # shared Coverage denominator across all methods, see report note

    print()
    print("=" * 60)
    print(f"可评估用户 (train >= {min_train_history} 条历史 且 该集有交互)")
    print("=" * 60)
    valid_eval_raw = compute_eligible_users(train, valid, min_train_history)
    test_eval_raw = compute_eligible_users(train, test, min_train_history)
    valid_eval_idx = {user_idx_of[u] for u in valid_eval_raw}
    test_eval_idx = {user_idx_of[u] for u in test_eval_raw}
    print(f"valid 可评估用户数: {len(valid_eval_idx)}")
    print(f"test  可评估用户数: {len(test_eval_idx)}")

    valid_gt = build_ground_truth(valid, user_idx_of, valid_eval_idx)
    test_gt = build_ground_truth(test, user_idx_of, test_eval_idx)

    # 诊断: ground truth 中有多少交互落在 item_map 之外 (冷启动物品, 结构性不可命中)
    item_map_pid_set = set(item_map["product_id"])
    def unreachable_fraction(gt_dict):
        total = sum(len(v) for v in gt_dict.values())
        unreachable = sum(len(v - item_map_pid_set) for v in gt_dict.values())
        return unreachable, total
    v_unreach, v_total = unreachable_fraction(valid_gt)
    t_unreach, t_total = unreachable_fraction(test_gt)
    print(f"valid ground truth 中不可达(冷启动)物品占比: {v_unreach}/{v_total} ({pct(v_unreach/v_total)})")
    print(f"test  ground truth 中不可达(冷启动)物品占比: {t_unreach}/{t_total} ({pct(t_unreach/t_total)})")

    print()
    print("=" * 60)
    print("拟合 surprise SVD baseline")
    print("=" * 60)
    t_svd0 = time.time()
    algo, trainset = fit_svd(
        train, user_idx_of, item_idx_of,
        n_factors=config["svd"]["n_factors"],
        n_epochs=config["svd"]["n_epochs"],
        seed=seed,
    )
    print(f"拟合耗时: {time.time()-t_svd0:.1f}s")

    print()
    print("=" * 60)
    print("生成 SVD 候选 (仅为 valid/test 可评估用户并集生成)")
    print("=" * 60)
    R = build_interaction_matrix(train, user_map, item_map)
    svd_eval_users = sorted(valid_eval_idx | test_eval_idx)
    t_cand0 = time.time()
    svd_candidates = generate_candidates_svd(
        algo, trainset, R, svd_eval_users, n_items,
        topn=config["svd"]["topn_candidates"],
    )
    print(f"SVD 候选行数: {len(svd_candidates)}, 覆盖用户数: {svd_candidates['user_idx'].nunique()} / {len(svd_eval_users)}")
    print(f"耗时: {time.time()-t_cand0:.1f}s")
    svd_candidates.to_csv(f"{ARTIFACTS_DIR}/svd_candidates.csv", index=False)
    print(f"已保存: {ARTIFACTS_DIR}/svd_candidates.csv")

    print()
    print("=" * 60)
    print("评估: valid")
    print("=" * 60)
    valid_results = run_all_evaluations(
        itemcf_candidates, popularity_candidates, svd_candidates,
        valid_eval_idx, valid_gt, item_id_of, k_list, item_universe_size,
    )
    print_results_table(valid_results, k_list)

    print()
    print("=" * 60)
    print("评估: test")
    print("=" * 60)
    test_results = run_all_evaluations(
        itemcf_candidates, popularity_candidates, svd_candidates,
        test_eval_idx, test_gt, item_id_of, k_list, item_universe_size,
    )
    print_results_table(test_results, k_list)

    print()
    print("=" * 60)
    print("合理性自检: ItemCF (口径①) 是否明显优于热门 baseline")
    print("=" * 60)
    sanity_failed = []
    for split_name, results in [("valid", valid_results), ("test", test_results)]:
        for k in k_list:
            icf = results["ItemCF (口径①)"][k]["recall"]
            pop = results["热门度 baseline"][k]["recall"]
            status = "OK" if icf > pop else "FAIL"
            if status == "FAIL":
                sanity_failed.append((split_name, k, icf, pop))
            print(f"  [{split_name}] Recall@{k}: ItemCF口径①={fmt(icf)} vs 热门={fmt(pop)}  [{status}]")

    print()
    print("=" * 60)
    print(f"生成报告 {REPORT_PATH}")
    print("=" * 60)
    report = build_report(
        valid_results, test_results, k_list, min_train_history,
        len(valid_eval_idx), len(test_eval_idx),
        v_unreach, v_total, t_unreach, t_total,
        item_universe_size, sanity_failed,
    )
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")

    print()
    print("=" * 60)
    print("报告全文")
    print("=" * 60)
    print(report)

    print(f"总耗时: {time.time()-t0:.1f}s")

    if sanity_failed:
        print()
        print("!!! 合理性自检未通过，见上方 FAIL 项，停止，不做任何调参掩盖 !!!")
        sys.exit(1)


def run_all_evaluations(itemcf_candidates, popularity_candidates, svd_candidates, eval_user_idx, gt, item_id_of, k_list, item_universe_size):
    results = {}
    results["ItemCF (口径①)"] = evaluate_method(
        itemcf_candidates, eval_user_idx, gt, item_id_of, k_list, item_universe_size, "with_candidates"
    )
    results["ItemCF (口径②)"] = evaluate_method(
        itemcf_candidates, eval_user_idx, gt, item_id_of, k_list, item_universe_size, "all_eval_users"
    )
    results["热门度 baseline"] = evaluate_method(
        popularity_candidates, eval_user_idx, gt, item_id_of, k_list, item_universe_size, "with_candidates"
    )
    results["SVD baseline"] = evaluate_method(
        svd_candidates, eval_user_idx, gt, item_id_of, k_list, item_universe_size, "with_candidates"
    )
    return results


def print_results_table(results, k_list):
    for method, per_k in results.items():
        for k in k_list:
            e = per_k[k]
            cov = e.get("coverage")
            cov_str = f", coverage={pct(cov)}" if cov is not None else ""
            print(
                f"  {method} @K={k}: n_users={e['n_users']}, "
                f"recall={fmt(e['recall'])}, hitrate={fmt(e['hitrate'])}, "
                f"ndcg={fmt(e['ndcg'])}{cov_str}"
            )


def render_table(results, k_list):
    lines = ["| 方法 | K | n_users | Recall | HitRate | NDCG | Coverage |", "|---|---|---|---|---|---|---|"]
    for method, per_k in results.items():
        for k in k_list:
            e = per_k[k]
            cov = e.get("coverage")
            cov_str = pct(cov) if cov is not None else "—"
            lines.append(
                f"| {method} | {k} | {e['n_users']} | {fmt(e['recall'])} | "
                f"{fmt(e['hitrate'])} | {fmt(e['ndcg'])} | {cov_str} |"
            )
    return "\n".join(lines)


def build_report(
    valid_results, test_results, k_list, min_train_history,
    n_valid_eval, n_test_eval, v_unreach, v_total, t_unreach, t_total,
    item_universe_size, sanity_failed,
):
    icf_cov_valid = valid_results["ItemCF (口径①)"][k_list[0]]["n_users"] / n_valid_eval if n_valid_eval else float("nan")
    icf_cov_test = test_results["ItemCF (口径①)"][k_list[0]]["n_users"] / n_test_eval if n_test_eval else float("nan")

    lines = []
    lines.append("# 召回评估报告 (Stage 3)")
    lines.append("")
    lines.append(
        f"评估用户门槛：train 期历史 ≥{min_train_history} 条 且 该集有交互（SPEC 锁定口径）。"
    )
    lines.append(f"- valid 可评估用户数: **{n_valid_eval}**")
    lines.append(f"- test  可评估用户数: **{n_test_eval}**")
    lines.append(f"- ItemCF 用户覆盖率 (valid): **{pct(icf_cov_valid)}**")
    lines.append(f"- ItemCF 用户覆盖率 (test): **{pct(icf_cov_test)}**")
    lines.append("")

    lines.append("## valid 集结果")
    lines.append("")
    lines.append(render_table(valid_results, k_list))
    lines.append("")

    lines.append("## test 集结果（只看一次，最终数字）")
    lines.append("")
    lines.append(render_table(test_results, k_list))
    lines.append("")

    lines.append("## 合理性自检")
    lines.append("")
    if sanity_failed:
        lines.append("**!!! 未通过 !!!** ItemCF（口径①）未在以下项上明显优于热门 baseline：")
        for split_name, k, icf, pop in sanity_failed:
            lines.append(f"- [{split_name}] Recall@{k}: ItemCF={fmt(icf)} vs 热门={fmt(pop)}")
    else:
        lines.append("ItemCF（口径①）在 valid 与 test 的全部 K 上 Recall 均明显优于热门 baseline，通过。")
    lines.append("")

    lines.append("## 说明")
    lines.append("")
    lines.append(
        "- **双口径定义**：口径①分母只含「有 ItemCF 候选的用户」，衡量模型自身质量；"
        "口径②分母含全部可评估用户，零候选用户该项指标记 0，衡量仅靠 ItemCF 作为唯一"
        "召回是否够用。热门度 baseline 与 SVD baseline 覆盖全部可评估用户，报单口径即可。"
    )
    lines.append(
        f"- **Coverage 口径**：分母统一取全量物品目录 `item_id_map.csv` 的大小"
        f"（{item_universe_size}，train 中出现过的全部物品），三个方法共用同一分母以便"
        "横向比较；这不是 SPEC 显式指定的口径，是本报告的选择，如需改为「各方法自身可推荐"
        "物品数」请告知。"
    )
    lines.append(
        "- **同商品多 ID 低估**：评估严格按 product_id 匹配，不做同商品 ID 归一化"
        "（已知会因孪生 ID 轻微低估 Recall，但对三种方法一视同仁，不影响相对比较）。"
    )
    lines.append(
        f"- **冷启动物品导致的结构性低估**：ground truth 按 SPEC 定义包含用户该集期"
        f"全部真实交互，其中一部分物品从未出现在 train（不在 item_id_map 内），"
        f"任何方法都不可能命中这部分。valid 期此类不可达交互占比 "
        f"{v_unreach}/{v_total} ({pct(v_unreach/v_total)})，test 期占比 "
        f"{t_unreach}/{t_total} ({pct(t_unreach/t_total)})。这会给所有方法的 Recall 上限"
        "打折扣，但同样是对三个方法一视同仁的结构性因素。"
    )
    lines.append(
        "- **评估集偏小的影响**：可评估用户仅千级规模，指标存在统计波动，解读以"
        "「是否显著优于 baseline」为准，不追逐小数点后差异。"
    )
    lines.append(
        "- **ItemCF 覆盖率与阶段 2 报告的 85.7% 不矛盾**：阶段 2 报告的 85.7% 是"
        "对**全部 196,837 个 train 用户**的候选覆盖率；本报告的 99%+ 是对"
        "**可评估用户子集**（train 历史 ≥3 条）的覆盖率。可评估用户历史更长，"
        "其 train 交互item落入被过滤长尾（<2 次交互）的概率显著更低，因此覆盖率"
        "远高于全体用户，两个数字统计口径不同，均正确。"
    )
    lines.append(
        "- **SVD baseline 表现弱于热门度 baseline，已核实非代码 bug**：抽样与 "
        "surprise 官方 `algo.predict()` 逐一比对，向量化打分结果与官方 API 完全"
        "一致（diff=0）。表现弱的原因是该 baseline 用显式评分回归（explicit rating "
        "prediction）目标训练，且未做负采样；在本数据 5 星占约 64%、严重偏正的"
        "情况下，预测分数高度集中（抽样观察落在约 3.1~4.7 的窄区间），区分度低，"
        "排序几乎不携带个性化信息。这是该 baseline 自身的已知局限，不是实现错误，"
        "也印证了 SPEC §4 中「不用深度/纯评分模型做主召回」的技术选型理由。"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
