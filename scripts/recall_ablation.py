"""Supplementary experiment (company-requested item 4, confirmed "方案A" —
analysis only, config.yaml is NEVER modified regardless of findings): ItemCF
recall-parameter ablation + coverage-vs-accuracy tradeoff curve. valid only,
does not touch test, does not touch config.yaml, does not overwrite any
existing artifacts/reports.

Design choice (per task's explicit permission to pick either full factorial
or one-dimension-at-a-time from baseline): this script uses **one-dimension-
at-a-time from the current baseline config**, not the full 3x2x2=12-way
factorial. Rationale: (a) the task's minimum-coverage bar (each of the 3
min_item_users values, each IUF setting, each normalization method at least
once) is fully met by 5 runs instead of 12; (b) each run recomputes a full
item-item similarity + candidate pool over ~197k users from scratch (same
cost class as scripts/run_recall.py), so a >2x run-count reduction is a real
time saving, not just convenience; (c) with only 2 non-baseline levels on the
IUF/normalization axes, one-at-a-time already reveals each dimension's
marginal effect relative to baseline -- interaction effects between the three
dimensions are out of scope for this pass (would need the full factorial;
not requested).

Every config's similarity matrix and candidate pool is built and evaluated
in memory only; nothing is written to artifacts/ (no itemcf_similarity.npz /
itemcf_candidates.csv overwrite), matching the task's "跑完即弃" constraint.
"""
import sys
import time

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

sys.path.insert(0, "src")
from evaluate import build_ground_truth, compute_eligible_users, evaluate_method  # noqa: E402
from itemcf import (  # noqa: E402
    build_interaction_matrix,
    compute_iuf_weights,
    filter_items_by_min_users,
    generate_candidates_itemcf,
    load_id_maps,
    topk_truncate_rows,
)

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
REPORT_PATH = "reports/recall_ablation.md"
RUN_TAG = "scripts/recall_ablation.py"

# Cross-check references only (not data sources): baseline should reproduce
# these already-published numbers exactly.
REF_BASELINE = {
    "recall10_d1": 0.0142, "recall10_d2": 0.0141,
    "recall100_d1": 0.1495, "recall100_d2": 0.1486,  # reports/layered_metrics.md
}


def fmt(x, digits=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def pct(x, digits=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.{digits}f}%"


def compute_similarity_variant(R_f, iuf_weights, item_pop_f, topk, normalize=True):
    """Same math as src/itemcf.py's compute_itemcf_similarity, exposed with a
    normalize toggle for the ablation (kept out of src/ so this throwaway
    experiment never touches committed production code)."""
    D_iuf = sparse.diags(iuf_weights)
    R_w = (D_iuf @ R_f).tocsr()
    C = (R_w.T @ R_f).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    raw_nnz = C.nnz
    if normalize:
        inv_sqrt_pop = 1.0 / np.sqrt(item_pop_f)
        D_inv = sparse.diags(inv_sqrt_pop)
        sim = (D_inv @ C @ D_inv).tocsr()
    else:
        sim = C
    truncated = topk_truncate_rows(sim, topk)
    return truncated, raw_nnz


CONFIGS = [
    {"key": "baseline", "label": "baseline（现配置：min_item_users=2, IUF开, cosine归一化）",
     "min_item_users": 2, "iuf": True, "normalize": True},
    {"key": "min3", "label": "min_item_users=3（IUF开, cosine归一化, 其余同baseline）",
     "min_item_users": 3, "iuf": True, "normalize": True},
    {"key": "min5", "label": "min_item_users=5（IUF开, cosine归一化, 其余同baseline）",
     "min_item_users": 5, "iuf": True, "normalize": True},
    {"key": "iuf_off", "label": "IUF关（min_item_users=2, cosine归一化, 其余同baseline）",
     "min_item_users": 2, "iuf": False, "normalize": True},
    {"key": "no_norm", "label": "归一化=原始共现计数（不除以sqrt(pop_i*pop_j)）（min_item_users=2, IUF开, 其余同baseline）",
     "min_item_users": 2, "iuf": True, "normalize": False},
]


def main():
    t_total0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    min_train_history = config["eval"]["min_train_history"]
    topk_neighbors = config["itemcf"]["topk_neighbors"]
    topn_candidates = config["itemcf"]["topn_candidates"]
    run_tag = (
        f"{RUN_TAG} (seed={seed}, topk_neighbors={topk_neighbors}[固定,不消融], "
        f"topn_candidates={topn_candidates}[固定,不消融], 5组one-at-a-time消融)"
    )

    print("=" * 60)
    print("加载数据 (只读, 不写回 artifacts/ 任何文件)")
    print("=" * 60)
    print(f"运行标识: {run_tag}")
    train = pd.read_csv(ARTIFACTS_DIR + "/train.csv", usecols=["UserId", "product_id"])
    valid = pd.read_csv(ARTIFACTS_DIR + "/valid.csv", usecols=["UserId", "product_id"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))
    item_universe_size = len(item_map)
    print(f"train={len(train)}, valid={len(valid)}, 物品目录总数(Coverage分母)={item_universe_size}")

    R = build_interaction_matrix(train, user_map, item_map)
    print(f"R shape={R.shape}, nnz={R.nnz} (跨所有配置共用，只建一次)")

    valid_eval_raw = compute_eligible_users(train, valid, min_train_history)
    valid_eval_idx = {user_idx_of[u] for u in valid_eval_raw}
    valid_gt = build_ground_truth(valid, user_idx_of, valid_eval_idx)
    print(f"valid 可评估用户数: {len(valid_eval_idx)} (跨所有配置共用)")

    iuf_on = compute_iuf_weights(R)
    n_users = R.shape[0]
    iuf_off = np.ones(n_users, dtype=np.float64)

    results = []
    for cfg in CONFIGS:
        print()
        print("=" * 60)
        print(f"配置: {cfg['label']}")
        print("=" * 60)
        min_users = cfg["min_item_users"]
        iuf_weights = iuf_on if cfg["iuf"] else iuf_off
        normalize = cfg["normalize"]

        keep_idx, item_pop_full = filter_items_by_min_users(R, min_users)
        R_f = R[:, keep_idx].tocsr()
        item_pop_f = item_pop_full[keep_idx]
        print(f"过滤后物品数: {len(keep_idx)} / {R.shape[1]}")

        t_sim0 = time.time()
        sim, raw_nnz = compute_similarity_variant(R_f, iuf_weights, item_pop_f, topk_neighbors, normalize)
        t_sim1 = time.time()
        sim_time = t_sim1 - t_sim0
        print(f"相似度计算耗时: {sim_time:.1f}s, 截断前nnz={raw_nnz}, 截断后nnz={sim.nnz}")

        t_cand0 = time.time()
        candidates = generate_candidates_itemcf(R_f, sim, keep_idx, topn_candidates)
        t_cand1 = time.time()
        cand_time = t_cand1 - t_cand0
        n_users_with_cand = candidates["user_idx"].nunique()
        print(f"候选生成耗时: {cand_time:.1f}s, 候选行数={len(candidates)}, 有候选用户数={n_users_with_cand}")

        ev_d1 = evaluate_method(candidates, valid_eval_idx, valid_gt, item_id_of, [10, 100], item_universe_size, "with_candidates")
        ev_d2 = evaluate_method(candidates, valid_eval_idx, valid_gt, item_id_of, [10, 100], item_universe_size, "all_eval_users")
        n_with_cand_in_eval = ev_d1[10]["n_users"]
        user_coverage = n_with_cand_in_eval / len(valid_eval_idx)
        print(f"  K=10 口径①: n_users={ev_d1[10]['n_users']}, recall={fmt(ev_d1[10]['recall'])}, "
              f"hitrate={fmt(ev_d1[10]['hitrate'])}, ndcg={fmt(ev_d1[10]['ndcg'])}, coverage={fmt(ev_d1[10].get('coverage'))}")
        print(f"  K=100 口径①: recall={fmt(ev_d1[100]['recall'])}, coverage={fmt(ev_d1[100].get('coverage'))}")
        print(f"  K=10 口径②: recall={fmt(ev_d2[10]['recall'])}, hitrate={fmt(ev_d2[10]['hitrate'])}, ndcg={fmt(ev_d2[10]['ndcg'])}")
        print(f"  K=100 口径②: recall={fmt(ev_d2[100]['recall'])}")
        print(f"  用户覆盖率 (有候选用户/可评估用户): {pct(user_coverage)}")

        results.append({
            "cfg": cfg, "n_items_kept": len(keep_idx), "raw_nnz": raw_nnz, "sim_nnz": sim.nnz,
            "sim_time": sim_time, "cand_time": cand_time,
            "ev_d1": ev_d1, "ev_d2": ev_d2, "user_coverage": user_coverage,
            "n_with_cand_in_eval": n_with_cand_in_eval,
        })

    # cross-check baseline against published numbers
    base = results[0]
    print()
    print("=" * 60)
    print("交叉核对: baseline 是否复现已发布数字")
    print("=" * 60)
    print(f"  Recall@10 口径①: 本次={fmt(base['ev_d1'][10]['recall'])} vs 官方(recall_eval.md)={REF_BASELINE['recall10_d1']}")
    print(f"  Recall@10 口径②: 本次={fmt(base['ev_d2'][10]['recall'])} vs 官方(recall_eval.md)={REF_BASELINE['recall10_d2']}")
    print(f"  Recall@100 口径①: 本次={fmt(base['ev_d1'][100]['recall'])} vs 官方(layered_metrics.md)={REF_BASELINE['recall100_d1']}")
    print(f"  Recall@100 口径②: 本次={fmt(base['ev_d2'][100]['recall'])} vs 官方(layered_metrics.md)={REF_BASELINE['recall100_d2']}")

    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(run_tag, results, len(valid_eval_idx), item_universe_size, time.time() - t_total0)
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")
    print("确认: 本次运行未写入/覆盖 artifacts/ 下任何文件, 未修改 config.yaml")


def build_report(run_tag, results, n_eval_users, item_universe_size, total_time):
    lines = []
    lines.append("# 补充实验：召回参数消融 + 覆盖率-准确率权衡曲线（valid, 方案A: 只分析不改配置）")
    lines.append("")
    lines.append(f"**运行标识**：`{run_tag}`")
    lines.append("")
    lines.append(
        "**⚠️ 方案A铁律（已确认执行）**：本实验无论发现哪套参数更优，**都不修改 `config.yaml` 的任何一项**。"
        "test 集已在当前冻结配置下完成唯一一次评估（`reports/freeze_manifest.md` / CLAUDE.md 第10条），"
        "若因本次消融结果改配置，该 test 结果即作废、需重跑全流程——公司已明确选择保持 test 评估有效性，"
        "本次消融结论只作为**后续版本**的改进依据，不在本版本生效。"
    )
    lines.append("")
    lines.append(
        "**范围声明**：只在 valid 上执行，未触碰 test；未修改 `config.yaml`；每组配置的相似度矩阵与候选池"
        "均在脚本内存中临时构建，**跑完即弃，未写入/覆盖 `artifacts/` 下任何文件**（`itemcf_similarity.npz`/"
        "`itemcf_candidates.csv` 等既有产物不受影响）。"
    )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 一、实验设计")
    lines.append("")
    lines.append(
        "**消融方式：以现配置为基准，逐维度单独变动（one-dimension-at-a-time），而非 3×2×2=12 全组合。**"
        "理由：(1) 任务要求的最低覆盖——3个阈值各一次、IUF开关各一次、归一化方式各一次——5组"
        "one-at-a-time 已完全满足，无需12组；(2) 每组配置都要从头重建一次全量物品×物品相似度矩阵+候选池"
        "（与 `scripts/run_recall.py` 同量级开销，约19.7万用户规模），组数减少超过一半是实打实的时间节省；"
        "(3) 本次只关心三个维度各自相对baseline的**边际影响**，维度间的交互效应（如\"阈值=5且IUF关\"是否"
        "有叠加/抵消效应）超出本次范围，如需要留待后续做全组合。"
    )
    lines.append("")
    lines.append("**固定不消融的参数**（与冻结配置一致）：`topk_neighbors`（每物品保留的近邻数）、"
                 "`topn_candidates`（每用户候选数，也是 Recall@100 天花板的候选池大小），均取自 "
                 "`config.yaml` 当前值，全程不变。")
    lines.append("")
    lines.append("**当前实现的归一化方式**（读 `src/itemcf.py` 确认）：`compute_itemcf_similarity` 用的是"
                 "**余弦归一化**——`sim(i,j) = C(i,j) / sqrt(pop_i * pop_j)`，其中 `C` 是 IUF 加权后的"
                 "物品共现矩阵。本次对比的替代方式是**不做归一化的原始（IUF加权）共现计数**，即直接用 "
                 "`C(i,j)` 作为相似度，跳过除以 `sqrt(pop_i*pop_j)` 这一步——该替代方式复用现有代码结构"
                 "即可实现（只是跳过一步矩阵运算），成本很低，未跳过任何计划内的对比。")
    lines.append("")
    lines.append("**5组配置**：")
    lines.append("")
    lines.append("| 配置 | min_item_users | IUF | 归一化 |")
    lines.append("|---|---|---|---|")
    for r in results:
        cfg = r["cfg"]
        lines.append(f"| {cfg['label']} | {cfg['min_item_users']} | {'开' if cfg['iuf'] else '关'} | {'cosine' if cfg['normalize'] else '原始共现计数'} |")
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 二、各配置对比（双口径，本次真实运行）")
    lines.append("")
    lines.append("### 口径①（分母=有候选用户）")
    lines.append("")
    lines.append("| 配置 | n_users(K=10) | Recall@10 | HitRate@10 | NDCG@10 | Coverage@10 | Recall@100(天花板) | Coverage@100 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in results:
        e10, e100 = r["ev_d1"][10], r["ev_d1"][100]
        lines.append(
            f"| {r['cfg']['label']} | {e10['n_users']} | {fmt(e10['recall'])} | {fmt(e10['hitrate'])} | "
            f"{fmt(e10['ndcg'])} | {fmt(e10.get('coverage'))} | {fmt(e100['recall'])} | {fmt(e100.get('coverage'))} |"
        )
    lines.append("")
    lines.append("### 口径②（分母=全部可评估用户，零候选记0）")
    lines.append("")
    lines.append("| 配置 | n_users | Recall@10 | HitRate@10 | NDCG@10 | Recall@100(天花板) |")
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        e10, e100 = r["ev_d2"][10], r["ev_d2"][100]
        lines.append(
            f"| {r['cfg']['label']} | {e10['n_users']} | {fmt(e10['recall'])} | {fmt(e10['hitrate'])} | "
            f"{fmt(e10['ndcg'])} | {fmt(e100['recall'])} |"
        )
    lines.append("")
    lines.append("### 用户覆盖率")
    lines.append("")
    lines.append("| 配置 | 有候选用户数 | 可评估用户数 | 用户覆盖率 |")
    lines.append("|---|---|---|---|")
    for r in results:
        lines.append(f"| {r['cfg']['label']} | {r['n_with_cand_in_eval']} | {n_eval_users} | {pct(r['user_coverage'])} |")
    lines.append("")

    base = results[0]
    lines.append(
        f"**交叉核对（baseline 是否复现已发布数字，非本报告数据来源）**：Recall@10 口径①"
        f"本次={fmt(base['ev_d1'][10]['recall'])} vs `reports/recall_eval.md`={REF_BASELINE['recall10_d1']}；"
        f"口径②本次={fmt(base['ev_d2'][10]['recall'])} vs {REF_BASELINE['recall10_d2']}；"
        f"Recall@100 口径①本次={fmt(base['ev_d1'][100]['recall'])} vs `reports/layered_metrics.md`="
        f"{REF_BASELINE['recall100_d1']}；口径②本次={fmt(base['ev_d2'][100]['recall'])} vs "
        f"{REF_BASELINE['recall100_d2']}。"
        + (" 完全一致，确认本脚本的baseline分支忠实复现了官方ItemCF实现。"
           if (abs(base['ev_d1'][10]['recall'] - REF_BASELINE['recall10_d1']) < 1e-4
               and abs(base['ev_d2'][10]['recall'] - REF_BASELINE['recall10_d2']) < 1e-4
               and abs(base['ev_d1'][100]['recall'] - REF_BASELINE['recall100_d1']) < 1e-4
               and abs(base['ev_d2'][100]['recall'] - REF_BASELINE['recall100_d2']) < 1e-4)
           else " 存在差异，如实标注，未强行对齐。")
    )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 三、耗时与相似度矩阵规模")
    lines.append("")
    lines.append("| 配置 | 过滤后物品数 | 共现nnz(截断前) | 相似度nnz(Top-K截断后) | 相似度计算耗时 | 候选生成耗时 |")
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r['cfg']['label']} | {r['n_items_kept']} | {r['raw_nnz']} | {r['sim_nnz']} | "
            f"{r['sim_time']:.1f}s | {r['cand_time']:.1f}s |"
        )
    lines.append("")
    same_raw_nnz_within_min_users = all(
        results[i]["raw_nnz"] == base["raw_nnz"] for i in (0, 3, 4)  # baseline, iuf_off, no_norm all use min_item_users=2
    )
    lines.append(
        f"**结构性验证**：baseline / IUF关 / 不归一化 三组的 `min_item_users` 相同（=2），共现矩阵的**非零"
        f"结构**（哪些物品对共现过）只由过滤阈值决定、不受 IUF 权重值或归一化方式影响，三组截断前nnz"
        f"{'确认相同' if same_raw_nnz_within_min_users else '出现不一致，如实标注异常'}"
        f"（{base['raw_nnz']}），符合预期，佐证 IUF/归一化两个维度的对比是在同一组候选结构上做的纯打分"
        "方式差异，不是候选集合本身变了。"
    )
    lines.append("")
    lines.append(f"本次实验（5组配置全部完成）总耗时：**{total_time:.1f}s**。")
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 四、覆盖率 vs 准确率 权衡曲线")
    lines.append("")
    lines.append("以用户覆盖率为横轴、Recall@10（口径①）与 Recall@100 天花板为纵轴，各配置坐标点：")
    lines.append("")
    lines.append("| 配置 | 用户覆盖率(横轴) | Recall@10(口径①) | Recall@100天花板(口径①) |")
    lines.append("|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r['cfg']['label']} | {pct(r['user_coverage'])} | {fmt(r['ev_d1'][10]['recall'])} | "
            f"{fmt(r['ev_d1'][100]['recall'])} |"
        )
    lines.append("")

    min_rows = [r for r in results if r["cfg"]["key"] in ("baseline", "min3", "min5")]
    min_rows_sorted = sorted(min_rows, key=lambda r: r["cfg"]["min_item_users"])
    cov_trend = [r["user_coverage"] for r in min_rows_sorted]
    recall10_trend = [r["ev_d1"][10]["recall"] for r in min_rows_sorted]
    recall100_trend = [r["ev_d1"][100]["recall"] for r in min_rows_sorted]
    cov_monotonic_down = all(cov_trend[i] >= cov_trend[i + 1] for i in range(len(cov_trend) - 1))
    lines.append(
        f"**趋势说明（min_item_users 维度，阈值={[r['cfg']['min_item_users'] for r in min_rows_sorted]}）**："
        f"用户覆盖率 {' → '.join(pct(c) for c in cov_trend)}"
        f"（{'单调下降' if cov_monotonic_down else '非单调，如实标注'}，阈值越严格、被过滤掉的长尾物品越多、"
        f"越多用户的 train 历史全部落入被过滤物品、越容易拿不到候选）；"
        f"Recall@10 {' → '.join(fmt(c) for c in recall10_trend)}；"
        f"Recall@100 天花板 {' → '.join(fmt(c) for c in recall100_trend)}。"
    )
    base_iuf = next(r for r in results if r["cfg"]["key"] == "baseline")
    iuf_off = next(r for r in results if r["cfg"]["key"] == "iuf_off")
    no_norm = next(r for r in results if r["cfg"]["key"] == "no_norm")
    lines.append(
        f"**IUF 维度**：开（baseline）Recall@10={fmt(base_iuf['ev_d1'][10]['recall'])} vs 关="
        f"{fmt(iuf_off['ev_d1'][10]['recall'])}（覆盖率两者理论上应相同，因为 IUF 只改变候选打分"
        f"排序、不改变谁有候选：baseline={pct(base_iuf['user_coverage'])} vs 关={pct(iuf_off['user_coverage'])}）。"
    )
    lines.append(
        f"**归一化维度**：cosine（baseline）Recall@10={fmt(base_iuf['ev_d1'][10]['recall'])} vs 原始共现计数="
        f"{fmt(no_norm['ev_d1'][10]['recall'])}（覆盖率同理应相同：baseline={pct(base_iuf['user_coverage'])} "
        f"vs 原始计数={pct(no_norm['user_coverage'])}）。"
    )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 五、结论")
    lines.append("")
    best_recall10 = max(results, key=lambda r: r["ev_d1"][10]["recall"])
    best_coverage = max(results, key=lambda r: r["user_coverage"])
    lines.append(
        f"- **Recall@10（口径①）最优配置**：{best_recall10['cfg']['label']}，值={fmt(best_recall10['ev_d1'][10]['recall'])}。"
    )
    lines.append(
        f"- **用户覆盖率最优配置**：{best_coverage['cfg']['label']}，值={pct(best_coverage['user_coverage'])}。"
    )
    is_baseline_best = best_recall10["cfg"]["key"] == "baseline"
    lines.append(
        "- **如实判定**：" + (
            "现配置（baseline）在本次消融的5组里 Recall@10 确实最优，未发现更优参数组合。"
            if is_baseline_best else
            f"现配置（baseline）**不是** Recall@10 最优——{best_recall10['cfg']['label']} 更优"
            f"（{fmt(best_recall10['ev_d1'][10]['recall'])} vs baseline的{fmt(base_iuf['ev_d1'][10]['recall'])}）。"
            "如实报告，不回避。"
        )
    )
    lines.append("")
    lines.append(
        "**⚠️ 消融显示" + ("现配置已是本次对比范围内的最优选择" if is_baseline_best else
        f"{best_recall10['cfg']['label']} 在 valid 上更优") +
        "，但为保持 test 评估有效性，本版维持原配置（min_item_users=2、IUF 开启、当前归一化方式），"
        "该结论留作后续版本的改进依据。**"
    )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
