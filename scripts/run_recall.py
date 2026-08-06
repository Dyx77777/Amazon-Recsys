"""Stage 2 pipeline: ItemCF recall (sparse) + popularity baseline. No evaluation
here (that's stage 3). Uses only .venv's python. All hyperparams from config.yaml.
"""
import ctypes
import sys
import time

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

sys.path.insert(0, "src")
from itemcf import (  # noqa: E402
    build_interaction_matrix,
    compute_itemcf_similarity,
    compute_iuf_weights,
    filter_items_by_min_users,
    generate_candidates_itemcf,
    generate_candidates_popularity,
    load_id_maps,
)

ARTIFACTS_DIR = "artifacts"
TRAIN_PATH = f"{ARTIFACTS_DIR}/train.csv"
CONFIG_PATH = "config.yaml"

RNG_SEED = None  # set from config


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    from ctypes import wintypes as _wt

    _fields_ = [
        ("cb", _wt.DWORD),
        ("PageFaultCount", _wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_memory_mb() -> float:
    """Windows-only peak working set via psapi, no extra dependency.
    Must declare argtypes/restype explicitly: GetCurrentProcess's pseudo
    handle is 64-bit and gets silently truncated/misread without them,
    making GetProcessMemoryInfo fail (verified: returns 0 without this).
    """
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]

    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    handle = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        raise OSError(f"GetProcessMemoryInfo failed, GetLastError={ctypes.get_last_error()}")
    return counters.PeakWorkingSetSize / (1024**2)


def sparse_bytes(mat: sparse.csr_matrix) -> int:
    return mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes


def main():
    t0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    global RNG_SEED
    RNG_SEED = config["seed"]
    np.random.seed(RNG_SEED)

    min_item_users = config["itemcf"]["min_item_users"]
    topk_neighbors = config["itemcf"]["topk_neighbors"]
    topn_itemcf = config["itemcf"]["topn_candidates"]
    topn_pop = config["popularity"]["topn_candidates"]

    print("=" * 60)
    print("诊断: 加载 train + id 映射")
    print("=" * 60)
    train = pd.read_csv(TRAIN_PATH, usecols=["UserId", "product_id"])
    user_map, item_map = load_id_maps(ARTIFACTS_DIR)
    print(f"train 行数: {len(train)}")
    print(f"user_map: {len(user_map)}, item_map: {len(item_map)}")

    print()
    print("=" * 60)
    print("构建 user x item 稀疏交互矩阵 (隐式反馈, 二值)")
    print("=" * 60)
    R = build_interaction_matrix(train, user_map, item_map)
    print(f"R shape: {R.shape}, nnz: {R.nnz}, 类型: {type(R).__name__}")
    print(f"R 稀疏存储字节数(估计): {sparse_bytes(R)/1e6:.2f} MB")

    print()
    print("=" * 60)
    print(f"物品过滤 (min_item_users={min_item_users})")
    print("=" * 60)
    keep_idx, item_pop_full = filter_items_by_min_users(R, min_item_users)
    print(f"过滤前物品数: {R.shape[1]}")
    print(f"过滤后物品数: {len(keep_idx)}")

    R_f = R[:, keep_idx].tocsr()
    item_pop_f = item_pop_full[keep_idx]

    print()
    print("=" * 60)
    print("计算 IUF 权重 (基于完整 train 历史长度, 非过滤后)")
    print("=" * 60)
    iuf = compute_iuf_weights(R)
    print(f"iuf 向量长度: {iuf.shape[0]} (=n_users), min={iuf.min():.4f}, max={iuf.max():.4f}")

    print()
    print("=" * 60)
    print(f"计算 ItemCF 相似度 (余弦 + IUF, Top-K={topk_neighbors})")
    print("=" * 60)
    t_sim0 = time.time()
    sim, raw_cooc_nnz = compute_itemcf_similarity(R_f, iuf, item_pop_f, topk_neighbors)
    t_sim1 = time.time()
    n_items_f = sim.shape[0]
    dense_equiv_bytes = n_items_f * n_items_f * 8  # float64 dense item x item
    print(f"item-item 共现矩阵非零元 (Top-K 截断前): {raw_cooc_nnz}")
    print(f"sim shape: {sim.shape}, nnz (Top-K={topk_neighbors} 截断后): {sim.nnz}")
    print(f"sim 稀疏存储字节数(估计): {sparse_bytes(sim)/1e6:.2f} MB")
    print(
        f"若改为稠密 {n_items_f}x{n_items_f} float64 矩阵需要: "
        f"{dense_equiv_bytes/1e9:.2f} GB "
        f"(=稀疏实现的 {dense_equiv_bytes/sparse_bytes(sim):.0f} 倍，佐证未整体稠密化)"
    )
    print(f"耗时: {t_sim1 - t_sim0:.1f}s")
    peak_after_sim = get_peak_memory_mb()
    print(f"[内存快照] 相似度计算后进程峰值工作集: {peak_after_sim:.1f} MB")

    print()
    print("=" * 60)
    print("保存相似度矩阵到 artifacts/")
    print("=" * 60)
    sparse.save_npz(f"{ARTIFACTS_DIR}/itemcf_similarity.npz", sim)
    np.save(f"{ARTIFACTS_DIR}/itemcf_filtered_item_indices.npy", keep_idx)
    print(f"已保存: {ARTIFACTS_DIR}/itemcf_similarity.npz")
    print(f"已保存: {ARTIFACTS_DIR}/itemcf_filtered_item_indices.npy")

    print()
    print("=" * 60)
    print(f"生成 ItemCF 候选 (Top-N={topn_itemcf})")
    print("=" * 60)
    t_cand0 = time.time()
    itemcf_candidates = generate_candidates_itemcf(R_f, sim, keep_idx, topn_itemcf)
    t_cand1 = time.time()
    print(f"候选行数: {len(itemcf_candidates)}")
    print(f"覆盖用户数: {itemcf_candidates['user_idx'].nunique()} / {R.shape[0]}")
    print(f"耗时: {t_cand1 - t_cand0:.1f}s")
    itemcf_candidates.to_csv(f"{ARTIFACTS_DIR}/itemcf_candidates.csv", index=False)
    print(f"已保存: {ARTIFACTS_DIR}/itemcf_candidates.csv")

    print()
    print("=" * 60)
    print(f"生成热门度 baseline 候选 (Top-N={topn_pop}, 全量物品, 未过滤)")
    print("=" * 60)
    t_pop0 = time.time()
    pop_candidates = generate_candidates_popularity(R, item_pop_full, topn_pop)
    t_pop1 = time.time()
    print(f"候选行数: {len(pop_candidates)}")
    print(f"覆盖用户数: {pop_candidates['user_idx'].nunique()} / {R.shape[0]}")
    print(f"耗时: {t_pop1 - t_pop0:.1f}s")
    pop_candidates.to_csv(f"{ARTIFACTS_DIR}/popularity_candidates.csv", index=False)
    print(f"已保存: {ARTIFACTS_DIR}/popularity_candidates.csv")

    # ---- 验证部分 ----
    item_id_of = dict(zip(item_map["item_idx"], item_map["product_id"]))

    print()
    print("=" * 60)
    print("相似度自检: 5 个高频物品 + 各自 Top-5 相似邻居 (product_id, 真实读取, 非编造)")
    print("=" * 60)
    rng = np.random.default_rng(RNG_SEED)
    # 高频物品: 按过滤后热度排序, 取前 200 名中随机抽 5 个, 避免总是同一批
    top_pop_positions = np.argsort(-item_pop_f)[:200]
    sample_positions = rng.choice(top_pop_positions, size=5, replace=False)
    sim_csr = sim.tocsr()
    for pos in sample_positions:
        item_idx = keep_idx[pos]
        pid = item_id_of[item_idx]
        row_start, row_end = sim_csr.indptr[pos], sim_csr.indptr[pos + 1]
        neighbor_positions = sim_csr.indices[row_start:row_end]
        neighbor_scores = sim_csr.data[row_start:row_end]
        order = np.argsort(-neighbor_scores)[:5]
        print(f"物品 {pid} (train 交互数={int(item_pop_f[pos])}):")
        for o in order:
            npos = neighbor_positions[o]
            nid = item_id_of[keep_idx[npos]]
            print(f"    邻居: {nid}  sim={neighbor_scores[o]:.4f}")

    print()
    print("=" * 60)
    print("示例用户: ItemCF Top-10 vs 热门 baseline Top-10")
    print("=" * 60)
    common_users = sorted(
        set(itemcf_candidates["user_idx"].unique()) & set(pop_candidates["user_idx"].unique())
    )
    sample_users = rng.choice(common_users, size=min(3, len(common_users)), replace=False)
    for u in sample_users:
        icf_top10 = (
            itemcf_candidates[itemcf_candidates["user_idx"] == u]
            .sort_values("rank")
            .head(10)["item_idx"]
            .map(item_id_of)
            .tolist()
        )
        pop_top10 = (
            pop_candidates[pop_candidates["user_idx"] == u]
            .sort_values("rank")
            .head(10)["item_idx"]
            .map(item_id_of)
            .tolist()
        )
        print(f"user_idx={u}:")
        print(f"  ItemCF  top10: {icf_top10}")
        print(f"  热门度  top10: {pop_top10}")
        overlap = set(icf_top10) & set(pop_top10)
        print(f"  两者重叠数: {len(overlap)}")

    t_end = time.time()
    peak_final = get_peak_memory_mb()
    print()
    print("=" * 60)
    print("运行总结")
    print("=" * 60)
    print(f"总耗时: {t_end - t0:.1f}s")
    print(f"进程峰值工作集内存: {peak_final:.1f} MB")


if __name__ == "__main__":
    main()
