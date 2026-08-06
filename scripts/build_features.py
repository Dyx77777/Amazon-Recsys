"""Stage 4a: build ranking samples + train-period-only features from valid,
plus anti-leakage evidence. No model training here (stage 4b). Uses only
.venv's python. All hyperparams from config.yaml.
"""
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, "src")
from evaluate import compute_eligible_users  # noqa: E402
from features import (  # noqa: E402
    build_feature_matrix,
    compute_item_helpfulness_train,
    compute_item_stats_train,
    compute_user_stats_train,
)
from itemcf import load_id_maps  # noqa: E402
from sampling import build_ranking_samples  # noqa: E402

ARTIFACTS_DIR = "artifacts"
CONFIG_PATH = "config.yaml"
OUT_PATH = f"{ARTIFACTS_DIR}/ranking_features_valid.csv"


def main():
    t0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    min_train_history = config["eval"]["min_train_history"]
    pos_threshold = config["ranking"]["pos_score_threshold"]
    neg_pos_ratio = config["ranking"]["neg_pos_ratio"]
    itemcf_topn = config["itemcf"]["topn_candidates"]

    print("=" * 60)
    print("诊断: 加载数据")
    print("=" * 60)
    train = pd.read_csv(
        f"{ARTIFACTS_DIR}/train.csv",
        usecols=["UserId", "product_id", "Score", "Time", "HelpfulnessNumerator", "HelpfulnessDenominator"],
    )
    valid = pd.read_csv(f"{ARTIFACTS_DIR}/valid.csv", usecols=["UserId", "product_id", "Score", "Time"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    itemcf_candidates = pd.read_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv")
    print(f"train={len(train)}, valid={len(valid)}")
    print(f"itemcf_candidates={len(itemcf_candidates)}")

    user_idx_of = dict(zip(user_map["UserId"], user_map["user_idx"]))
    item_idx_of = dict(zip(item_map["product_id"], item_map["item_idx"]))
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))

    print()
    print("=" * 60)
    print("一、构造训练样本")
    print("=" * 60)
    eligible_raw = compute_eligible_users(train, valid, min_train_history)
    eligible_idx = {user_idx_of[u] for u in eligible_raw}
    candidate_users = set(itemcf_candidates["user_idx"].unique())
    eligible_with_candidates = eligible_idx & candidate_users
    print(f"valid 期 >=3 门槛可评估用户数: {len(eligible_idx)}")
    print(f"其中同时拥有 ItemCF 候选的用户数: {len(eligible_with_candidates)}")

    samples, shortage_log = build_ranking_samples(
        valid, itemcf_candidates, eligible_with_candidates,
        user_idx_of, item_idx_of, item_id_of,
        pos_threshold, neg_pos_ratio, seed,
    )
    n_pos = int((samples["label"] == 1).sum())
    n_neg = int((samples["label"] == 0).sum())
    n_users_involved = samples["user_idx"].nunique()
    print(f"正样本数: {n_pos}")
    print(f"负样本数: {n_neg} (目标比例 1:{neg_pos_ratio}, 实际比例 1:{n_neg/n_pos:.2f})")
    print(f"涉及用户数: {n_users_involved}")
    if shortage_log:
        print(f"负样本池不足的用户数: {len(shortage_log)} (示例前5个: {shortage_log[:5]})")
    else:
        print("所有用户负样本池均充足，无短缺。")

    print()
    print("=" * 60)
    print("二、特征工程 (仅用 train 期数据)")
    print("=" * 60)
    user_stats = compute_user_stats_train(train, user_idx_of)
    item_stats = compute_item_stats_train(train)
    item_helpfulness = compute_item_helpfulness_train(train)
    train_global_avg_score = float(train["Score"].mean())
    train_global_helpfulness = float(
        (train.loc[train["HelpfulnessDenominator"] > 0, "HelpfulnessNumerator"]
         / train.loc[train["HelpfulnessDenominator"] > 0, "HelpfulnessDenominator"]).mean()
    )
    print(f"user_stats: {len(user_stats)} 用户 (来自 train)")
    print(f"item_stats: {len(item_stats)} 物品 (来自 train, 按 product_id)")
    print(f"item_helpfulness: {len(item_helpfulness)} 物品有有效投票 (Denominator>0)")
    print(f"train 全局平均分 (缺失物品分数填充值): {train_global_avg_score:.4f}")
    print(f"train 全局有用性投票比 (缺失填充值): {train_global_helpfulness:.4f}")

    features, missing = build_feature_matrix(
        samples, user_stats, item_stats, item_helpfulness, itemcf_candidates,
        train_global_avg_score, train_global_helpfulness, itemcf_topn + 1,
    )
    print()
    print("缺失特征填充策略与比例:")
    print(f"  用户统计缺失 (应恒为 0, 结构性保证 train>={min_train_history}): "
          f"{missing['user_stats_missing']} / {missing['n_samples']}")
    print(f"  物品统计缺失 (冷启动物品, 填 train 全局均分/方差0/热度0): "
          f"{missing['item_stats_missing']} / {missing['n_samples']} "
          f"({100*missing['item_stats_missing']/missing['n_samples']:.2f}%)")
    print(f"  有用性投票比缺失 (填 train 全局有用性投票比): "
          f"{missing['item_helpfulness_missing']} / {missing['n_samples']} "
          f"({100*missing['item_helpfulness_missing']/missing['n_samples']:.2f}%)")
    print(f"  ItemCF 分数/排名缺失 (填 score=0, rank={itemcf_topn+1}):")
    print(f"    正样本: {missing['itemcf_missing_pos']} / {n_pos} "
          f"({100*missing['itemcf_missing_pos']/n_pos:.2f}%) "
          f"(符合预期: 大多数正样本未被 ItemCF 命中)")
    print(f"    负样本: {missing['itemcf_missing_neg']} / {n_neg} "
          f"({100*missing['itemcf_missing_neg']/n_neg:.2f}%) (应恒为 0, 负样本必来自候选)")

    assert missing["user_stats_missing"] == 0, "用户统计出现缺失，违反结构性保证！"
    assert missing["itemcf_missing_neg"] == 0, "负样本出现 ItemCF 特征缺失，说明负样本未必来自候选，逻辑有误！"

    print()
    print("=" * 60)
    print("三、防穿越证据")
    print("=" * 60)
    train_dt = pd.to_datetime(train["Time"], unit="s")
    valid_dt = pd.to_datetime(valid["Time"], unit="s")
    print(f"train 时间范围: {train_dt.min()} ~ {train_dt.max()}")
    print(f"valid 时间范围: {valid_dt.min()} ~ {valid_dt.max()}")
    no_leak_time = train_dt.max() < valid_dt.min()
    print(f"[核心证据 1] train 最晚时间 < valid 最早时间: {no_leak_time}")
    if not no_leak_time:
        print("!!! 警告: 时间穿越, 停止 !!!")
        sys.exit(1)

    train_pairs = set(zip(train["UserId"], train["product_id"]))
    valid_pairs = set(zip(valid["UserId"], valid["product_id"]))
    overlap = train_pairs & valid_pairs
    print(f"[核心证据 2] train 与 valid 的 (UserId,product_id) 重叠数: {len(overlap)} (应为 0)")
    if len(overlap) != 0:
        print("!!! 警告: train/valid 存在重复交互, 停止 !!!")
        sys.exit(1)

    print()
    print("[核心证据 3] 随机抽 3 个样本, 展示其特征的 train 期数据来源:")
    rng = np.random.default_rng(seed)
    demo_rows = features.sample(n=3, random_state=seed)
    for _, row in demo_rows.iterrows():
        u, pid, label = int(row["user_idx"]), row["product_id"], int(row["label"])
        raw_uid = user_map.loc[user_map["user_idx"] == u, "UserId"].iloc[0]
        print(f"  样本 (user_idx={u}, product_id={pid}, label={label}):")
        print(f"    user_avg_score={row['user_avg_score']:.4f}, user_hist_count={row['user_hist_count']:.0f}")
        contributing = train[train["UserId"] == raw_uid]
        print(f"    -> 该值来自 train.csv 中该用户的 {len(contributing)} 条记录, "
              f"时间范围 {pd.to_datetime(contributing['Time'], unit='s').min()} ~ "
              f"{pd.to_datetime(contributing['Time'], unit='s').max()} (全部 < valid 最早时间 {valid_dt.min()})")
        is_self_included = ((contributing["UserId"] == raw_uid) & (contributing["product_id"] == pid)).any()
        print(f"    -> 该 (user,item) 样本本身是否混入这些 train 记录中: {is_self_included} (应为 False, "
              f"因为该样本来自 valid.csv, 与 train.csv 按(UserId,product_id)不重叠, 见证据2)")

    print()
    n_dup = int(features.duplicated(subset=["user_idx", "product_id"]).sum())
    print(f"[核心证据 4] 特征矩阵行数: {len(features)} == 样本数: {len(samples)}: {len(features) == len(samples)}")
    print(f"[核心证据 4] (user_idx,product_id) 重复行数: {n_dup} (应为 0)")
    assert len(features) == len(samples)
    assert n_dup == 0

    print()
    print("=" * 60)
    print("保存特征矩阵")
    print("=" * 60)
    features.to_csv(OUT_PATH, index=False)
    print(f"已保存: {OUT_PATH}")
    print(f"shape: {features.shape}")
    print("列: " + ", ".join(features.columns))
    print()
    print("前 5 行:")
    print(features.head().to_string())

    print()
    print(f"总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
