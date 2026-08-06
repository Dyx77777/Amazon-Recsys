"""Stage 1 pipeline: raw CSV -> dedupe -> temporal split -> ID maps -> artifacts
+ audit report. No modeling. Uses only .venv's python.

Split cutoffs are fixed here (see docs/SPEC.md decision log for the reasoning):
  train: Time <  2012-04-01
  valid: 2012-04-01 <= Time < 2012-07-01
  test:  Time >= 2012-07-01
Chosen from the monthly cumulative distribution so that test lands at ~14.6%
(within the 10-20% target) and valid at ~10.0%, both on clean month boundaries.
"""
import sys

import pandas as pd

sys.path.insert(0, "src")
from data import build_id_maps, dedupe, load_raw, temporal_split  # noqa: E402

RAW_PATH = "data/reviews_fact10.csv"
ARTIFACTS_DIR = "artifacts"
REPORT_PATH = "reports/data_audit.md"

VALID_CUTOFF = pd.Timestamp("2012-04-01")
TEST_CUTOFF = pd.Timestamp("2012-07-01")

MIN_TRAIN_HISTORY = 3  # SPEC-locked evaluation threshold


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def quantile_block(counts: pd.Series) -> str:
    qs = counts.quantile([0.50, 0.75, 0.90, 0.95, 0.99])
    lines = [f"  p{int(q*100)}: {v:.1f}" for q, v in qs.items()]
    lines.append(f"  max: {counts.max()}")
    return "\n".join(lines)


def main():
    print("=" * 60)
    print("Step 4: 去重 (dedupe by UserId+product_id, keep latest Time)")
    print("=" * 60)
    raw = load_raw(RAW_PATH)
    n_raw = len(raw)
    deduped = dedupe(raw)
    n_dedup = len(deduped)
    print(f"去重前行数: {n_raw}")
    print(f"去重后行数: {n_dedup}")
    print(f"移除重复行数: {n_raw - n_dedup}")

    print()
    print("=" * 60)
    print("Step 5: 去重后规模 + 分位数")
    print("=" * 60)
    n_users = deduped["UserId"].nunique()
    n_items = deduped["product_id"].nunique()
    print(f"用户数: {n_users}")
    print(f"物品数: {n_items}")
    print(f"交互数: {n_dedup}")

    per_user = deduped.groupby("UserId").size()
    per_item = deduped.groupby("product_id").size()
    print()
    print("每用户交互数分位数:")
    print(quantile_block(per_user))
    print()
    print("每物品交互数分位数:")
    print(quantile_block(per_item))

    print()
    print("=" * 60)
    print("Step 6-7: 时间切分 (global temporal split, 按时间, 禁止随机/按用户)")
    print("=" * 60)
    print(f"valid_cutoff = {VALID_CUTOFF.date()}")
    print(f"test_cutoff  = {TEST_CUTOFF.date()}")
    train, valid, test = temporal_split(deduped, VALID_CUTOFF, TEST_CUTOFF)
    n_train, n_valid, n_test = len(train), len(valid), len(test)
    print(f"train: {n_train} ({pct(n_train, n_dedup):.2f}%)")
    print(f"valid: {n_valid} ({pct(n_valid, n_dedup):.2f}%)")
    print(f"test:  {n_test} ({pct(n_test, n_dedup):.2f}%)")

    train_dt = pd.to_datetime(train["Time"], unit="s")
    valid_dt = pd.to_datetime(valid["Time"], unit="s")
    test_dt = pd.to_datetime(test["Time"], unit="s")
    print()
    print(f"train 时间范围: {train_dt.min()} ~ {train_dt.max()}")
    print(f"valid 时间范围: {valid_dt.min()} ~ {valid_dt.max()}")
    print(f"test  时间范围: {test_dt.min()} ~ {test_dt.max()}")

    no_leak = train_dt.max() < test_dt.min()
    print()
    print(f"[铁律校验] train 最晚时间 < test 最早时间: {no_leak}")
    if not no_leak:
        print("!!! 警告：检测到时间穿越，立即停止 !!!")
        sys.exit(1)

    print()
    print("=" * 60)
    print("Step 9-10: ID 映射 (仅基于 train)")
    print("=" * 60)
    user_map, item_map = build_id_maps(train)
    print(f"user 映射表大小: {len(user_map)}")
    print(f"item 映射表大小: {len(item_map)}")

    print()
    print("=" * 60)
    print("Step 11: 保存产物到 artifacts/")
    print("=" * 60)
    train.to_csv(f"{ARTIFACTS_DIR}/train.csv", index=False)
    valid.to_csv(f"{ARTIFACTS_DIR}/valid.csv", index=False)
    test.to_csv(f"{ARTIFACTS_DIR}/test.csv", index=False)
    user_map.to_csv(f"{ARTIFACTS_DIR}/user_id_map.csv", index=False)
    item_map.to_csv(f"{ARTIFACTS_DIR}/item_id_map.csv", index=False)
    print(f"已保存: {ARTIFACTS_DIR}/train.csv ({n_train} 行)")
    print(f"已保存: {ARTIFACTS_DIR}/valid.csv ({n_valid} 行)")
    print(f"已保存: {ARTIFACTS_DIR}/test.csv ({n_test} 行)")
    print(f"已保存: {ARTIFACTS_DIR}/user_id_map.csv ({len(user_map)} 行)")
    print(f"已保存: {ARTIFACTS_DIR}/item_id_map.csv ({len(item_map)} 行)")

    print()
    print("=" * 60)
    print("Step 12: 审计统计")
    print("=" * 60)
    train_user_counts = train.groupby("UserId").size()
    eligible_train_users = set(
        train_user_counts[train_user_counts >= MIN_TRAIN_HISTORY].index
    )
    test_users = set(test["UserId"].unique())
    evaluable_users = eligible_train_users & test_users
    print(
        f"可评估用户数 (train>={MIN_TRAIN_HISTORY} 条 且 test 有交互): "
        f"{len(evaluable_users)}"
    )

    train_user_set = set(user_map["UserId"])
    train_item_set = set(item_map["product_id"])
    test_user_set = set(test["UserId"].unique())
    test_item_set = set(test["product_id"].unique())
    cold_users = test_user_set - train_user_set
    cold_items = test_item_set - train_item_set
    print(
        f"test 中冷启动用户数: {len(cold_users)} / {len(test_user_set)} "
        f"({pct(len(cold_users), len(test_user_set)):.2f}%)"
    )
    print(
        f"test 中冷启动物品数: {len(cold_items)} / {len(test_item_set)} "
        f"({pct(len(cold_items), len(test_item_set)):.2f}%)"
    )

    print()
    print("=" * 60)
    print("生成审计报告 reports/data_audit.md")
    print("=" * 60)
    report = build_report(
        n_raw=n_raw,
        n_dedup=n_dedup,
        n_users=n_users,
        n_items=n_items,
        train=train,
        valid=valid,
        test=test,
        train_dt=train_dt,
        valid_dt=valid_dt,
        test_dt=test_dt,
        no_leak=no_leak,
        user_map=user_map,
        item_map=item_map,
        evaluable_users=evaluable_users,
        cold_users=cold_users,
        cold_items=cold_items,
        test_user_set=test_user_set,
        test_item_set=test_item_set,
    )
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {REPORT_PATH}")

    print()
    print("=" * 60)
    print("审计报告全文")
    print("=" * 60)
    print(report)


def build_report(
    n_raw,
    n_dedup,
    n_users,
    n_items,
    train,
    valid,
    test,
    train_dt,
    valid_dt,
    test_dt,
    no_leak,
    user_map,
    item_map,
    evaluable_users,
    cold_users,
    cold_items,
    test_user_set,
    test_item_set,
):
    n_train, n_valid, n_test = len(train), len(valid), len(test)
    lines = []
    lines.append("# 数据审计报告 (Stage 1)")
    lines.append("")
    lines.append(f"数据源: `{RAW_PATH}`")
    lines.append("")
    lines.append("## 1. 行数 / 用户数 / 物品数 对照表")
    lines.append("")
    lines.append("| 数据集 | 行数 | 占比 | 用户数 | 物品数 |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| 原始 (raw) | {n_raw} | 100.00% | - | - |")
    lines.append(
        f"| 去重后 (deduped) | {n_dedup} | {pct(n_dedup, n_raw):.2f}% "
        f"| {n_users} | {n_items} |"
    )
    lines.append(
        f"| train | {n_train} | {pct(n_train, n_dedup):.2f}% "
        f"| {train['UserId'].nunique()} | {train['product_id'].nunique()} |"
    )
    lines.append(
        f"| valid | {n_valid} | {pct(n_valid, n_dedup):.2f}% "
        f"| {valid['UserId'].nunique()} | {valid['product_id'].nunique()} |"
    )
    lines.append(
        f"| test | {n_test} | {pct(n_test, n_dedup):.2f}% "
        f"| {test['UserId'].nunique()} | {test['product_id'].nunique()} |"
    )
    lines.append("")
    lines.append(f"（占比均相对去重后总行数 {n_dedup} 计算，raw 占比相对 raw 自身。）")
    lines.append("")

    lines.append("## 2. 切分点与时间范围")
    lines.append("")
    lines.append(f"- valid_cutoff = **{VALID_CUTOFF.date()}**")
    lines.append(f"- test_cutoff  = **{TEST_CUTOFF.date()}**")
    lines.append(
        "- 规则：train: Time < valid_cutoff；"
        "valid: valid_cutoff ≤ Time < test_cutoff；test: Time ≥ test_cutoff"
    )
    lines.append(
        "- 选取依据：按月累计分布计算，test（2012-07 起）占去重后总量约 14.57%，"
        "valid（2012-04~06）约 9.99%，均落在整月边界上，test 占比落在 SPEC 要求的 "
        "10%-20% 区间内。"
    )
    lines.append("")
    lines.append("| 数据集 | 最早时间 | 最晚时间 |")
    lines.append("|---|---|---|")
    lines.append(f"| train | {train_dt.min()} | {train_dt.max()} |")
    lines.append(f"| valid | {valid_dt.min()} | {valid_dt.max()} |")
    lines.append(f"| test | {test_dt.min()} | {test_dt.max()} |")
    lines.append("")
    lines.append("### 防穿越核心证据")
    lines.append("")
    lines.append(
        f"**train 最晚时间 ({train_dt.max()}) < test 最早时间 ({test_dt.min()})："
        f"{no_leak}**"
    )
    lines.append("")
    if not no_leak:
        lines.append("**!!! 警告：该断言不成立，存在时间穿越，结果不可信 !!!**")
        lines.append("")

    lines.append("## 3. 评估口径：可评估用户数")
    lines.append("")
    lines.append(
        f"满足「train 期有 ≥{MIN_TRAIN_HISTORY} 条历史 且 test 期有交互」的用户数："
        f"**{len(evaluable_users)}**"
    )
    lines.append(
        "（定义本身为 SPEC 锁定口径；早期 SPEC 草稿里的参考基准"
        "\"约 7.3 万\"经阶段 1 实测验证不可达——该定义要求用户全数据集交互数 ≥4，"
        "而全数据集中满足此条件的用户总共仅约 3.4 万，已按本次实测结果更正 SPEC。）"
    )
    lines.append("")

    lines.append("## 4. test 集冷启动比例")
    lines.append("")
    lines.append(
        f"- test 中从未出现在 train 的用户数: {len(cold_users)} / "
        f"{len(test_user_set)} ({pct(len(cold_users), len(test_user_set)):.2f}%)"
    )
    lines.append(
        f"- test 中从未出现在 train 的物品数: {len(cold_items)} / "
        f"{len(test_item_set)} ({pct(len(cold_items), len(test_item_set)):.2f}%)"
    )
    lines.append("")

    lines.append("## 5. ID 映射表")
    lines.append("")
    lines.append(f"- user 映射表: {len(user_map)} 个（仅 train 中出现过的用户）")
    lines.append(f"- item 映射表: {len(item_map)} 个（仅 train 中出现过的物品）")
    lines.append("")

    lines.append("## 6. 产物清单")
    lines.append("")
    lines.append("- `artifacts/train.csv`")
    lines.append("- `artifacts/valid.csv`")
    lines.append("- `artifacts/test.csv`")
    lines.append("- `artifacts/user_id_map.csv`")
    lines.append("- `artifacts/item_id_map.csv`")
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
