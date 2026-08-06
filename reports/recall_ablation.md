# 补充实验：召回参数消融 + 覆盖率-准确率权衡曲线（valid, 方案A: 只分析不改配置）

**运行标识**：`scripts/recall_ablation.py (seed=42, topk_neighbors=200[固定,不消融], topn_candidates=100[固定,不消融], 5组one-at-a-time消融)`

**⚠️ 方案A铁律（已确认执行）**：本实验无论发现哪套参数更优，**都不修改 `config.yaml` 的任何一项**。test 集已在当前冻结配置下完成唯一一次评估（`reports/freeze_manifest.md` / CLAUDE.md 第10条），若因本次消融结果改配置，该 test 结果即作废、需重跑全流程——公司已明确选择保持 test 评估有效性，本次消融结论只作为**后续版本**的改进依据，不在本版本生效。

**范围声明**：只在 valid 上执行，未触碰 test；未修改 `config.yaml`；每组配置的相似度矩阵与候选池均在脚本内存中临时构建，**跑完即弃，未写入/覆盖 `artifacts/` 下任何文件**（`itemcf_similarity.npz`/`itemcf_candidates.csv` 等既有产物不受影响）。

---

## 一、实验设计

**消融方式：以现配置为基准，逐维度单独变动（one-dimension-at-a-time），而非 3×2×2=12 全组合。**理由：(1) 任务要求的最低覆盖——3个阈值各一次、IUF开关各一次、归一化方式各一次——5组one-at-a-time 已完全满足，无需12组；(2) 每组配置都要从头重建一次全量物品×物品相似度矩阵+候选池（与 `scripts/run_recall.py` 同量级开销，约19.7万用户规模），组数减少超过一半是实打实的时间节省；(3) 本次只关心三个维度各自相对baseline的**边际影响**，维度间的交互效应（如"阈值=5且IUF关"是否有叠加/抵消效应）超出本次范围，如需要留待后续做全组合。

**固定不消融的参数**（与冻结配置一致）：`topk_neighbors`（每物品保留的近邻数）、`topn_candidates`（每用户候选数，也是 Recall@100 天花板的候选池大小），均取自 `config.yaml` 当前值，全程不变。

**当前实现的归一化方式**（读 `src/itemcf.py` 确认）：`compute_itemcf_similarity` 用的是**余弦归一化**——`sim(i,j) = C(i,j) / sqrt(pop_i * pop_j)`，其中 `C` 是 IUF 加权后的物品共现矩阵。本次对比的替代方式是**不做归一化的原始（IUF加权）共现计数**，即直接用 `C(i,j)` 作为相似度，跳过除以 `sqrt(pop_i*pop_j)` 这一步——该替代方式复用现有代码结构即可实现（只是跳过一步矩阵运算），成本很低，未跳过任何计划内的对比。

**5组配置**：

| 配置 | min_item_users | IUF | 归一化 |
|---|---|---|---|
| baseline（现配置：min_item_users=2, IUF开, cosine归一化） | 2 | 开 | cosine |
| min_item_users=3（IUF开, cosine归一化, 其余同baseline） | 3 | 开 | cosine |
| min_item_users=5（IUF开, cosine归一化, 其余同baseline） | 5 | 开 | cosine |
| IUF关（min_item_users=2, cosine归一化, 其余同baseline） | 2 | 关 | cosine |
| 归一化=原始共现计数（不除以sqrt(pop_i*pop_j)）（min_item_users=2, IUF开, 其余同baseline） | 2 | 开 | 原始共现计数 |

---

## 二、各配置对比（双口径，本次真实运行）

### 口径①（分母=有候选用户）

| 配置 | n_users(K=10) | Recall@10 | HitRate@10 | NDCG@10 | Coverage@10 | Recall@100(天花板) | Coverage@100 |
|---|---|---|---|---|---|---|---|
| baseline（现配置：min_item_users=2, IUF开, cosine归一化） | 3757 | 0.0142 | 0.0319 | 0.0098 | 0.2010 | 0.1495 | 0.4282 |
| min_item_users=3（IUF开, cosine归一化, 其余同baseline） | 3748 | 0.0158 | 0.0344 | 0.0110 | 0.1815 | 0.1573 | 0.3465 |
| min_item_users=5（IUF开, cosine归一化, 其余同baseline） | 3714 | 0.0166 | 0.0361 | 0.0116 | 0.1472 | 0.1636 | 0.2452 |
| IUF关（min_item_users=2, cosine归一化, 其余同baseline） | 3757 | 0.0135 | 0.0295 | 0.0101 | 0.1478 | 0.1339 | 0.3863 |
| 归一化=原始共现计数（不除以sqrt(pop_i*pop_j)）（min_item_users=2, IUF开, 其余同baseline） | 3757 | 0.0178 | 0.0359 | 0.0131 | 0.1136 | 0.1662 | 0.3563 |

### 口径②（分母=全部可评估用户，零候选记0）

| 配置 | n_users | Recall@10 | HitRate@10 | NDCG@10 | Recall@100(天花板) |
|---|---|---|---|---|---|
| baseline（现配置：min_item_users=2, IUF开, cosine归一化） | 3780 | 0.0141 | 0.0317 | 0.0097 | 0.1486 |
| min_item_users=3（IUF开, cosine归一化, 其余同baseline） | 3780 | 0.0157 | 0.0341 | 0.0109 | 0.1560 |
| min_item_users=5（IUF开, cosine归一化, 其余同baseline） | 3780 | 0.0163 | 0.0354 | 0.0114 | 0.1607 |
| IUF关（min_item_users=2, cosine归一化, 其余同baseline） | 3780 | 0.0134 | 0.0294 | 0.0100 | 0.1331 |
| 归一化=原始共现计数（不除以sqrt(pop_i*pop_j)）（min_item_users=2, IUF开, 其余同baseline） | 3780 | 0.0177 | 0.0357 | 0.0131 | 0.1652 |

### 用户覆盖率

| 配置 | 有候选用户数 | 可评估用户数 | 用户覆盖率 |
|---|---|---|---|
| baseline（现配置：min_item_users=2, IUF开, cosine归一化） | 3757 | 3780 | 99.39% |
| min_item_users=3（IUF开, cosine归一化, 其余同baseline） | 3748 | 3780 | 99.15% |
| min_item_users=5（IUF开, cosine归一化, 其余同baseline） | 3714 | 3780 | 98.25% |
| IUF关（min_item_users=2, cosine归一化, 其余同baseline） | 3757 | 3780 | 99.39% |
| 归一化=原始共现计数（不除以sqrt(pop_i*pop_j)）（min_item_users=2, IUF开, 其余同baseline） | 3757 | 3780 | 99.39% |

**交叉核对（baseline 是否复现已发布数字，非本报告数据来源）**：Recall@10 口径①本次=0.0142 vs `reports/recall_eval.md`=0.0142；口径②本次=0.0141 vs 0.0141；Recall@100 口径①本次=0.1495 vs `reports/layered_metrics.md`=0.1495；口径②本次=0.1486 vs 0.1486。 完全一致，确认本脚本的baseline分支忠实复现了官方ItemCF实现。

---

## 三、耗时与相似度矩阵规模

| 配置 | 过滤后物品数 | 共现nnz(截断前) | 相似度nnz(Top-K截断后) | 相似度计算耗时 | 候选生成耗时 |
|---|---|---|---|---|---|
| baseline（现配置：min_item_users=2, IUF开, cosine归一化） | 34950 | 1884266 | 1378909 | 0.2s | 9.5s |
| min_item_users=3（IUF开, cosine归一化, 其余同baseline） | 25137 | 1640894 | 1203877 | 0.2s | 9.2s |
| min_item_users=5（IUF开, cosine归一化, 其余同baseline） | 16126 | 1339474 | 980781 | 0.1s | 8.5s |
| IUF关（min_item_users=2, cosine归一化, 其余同baseline） | 34950 | 1884266 | 1378909 | 0.2s | 9.6s |
| 归一化=原始共现计数（不除以sqrt(pop_i*pop_j)）（min_item_users=2, IUF开, 其余同baseline） | 34950 | 1884266 | 1378909 | 0.2s | 9.3s |

**结构性验证**：baseline / IUF关 / 不归一化 三组的 `min_item_users` 相同（=2），共现矩阵的**非零结构**（哪些物品对共现过）只由过滤阈值决定、不受 IUF 权重值或归一化方式影响，三组截断前nnz确认相同（1884266），符合预期，佐证 IUF/归一化两个维度的对比是在同一组候选结构上做的纯打分方式差异，不是候选集合本身变了。

本次实验（5组配置全部完成）总耗时：**111.2s**。

---

## 四、覆盖率 vs 准确率 权衡曲线

以用户覆盖率为横轴、Recall@10（口径①）与 Recall@100 天花板为纵轴，各配置坐标点：

| 配置 | 用户覆盖率(横轴) | Recall@10(口径①) | Recall@100天花板(口径①) |
|---|---|---|---|
| baseline（现配置：min_item_users=2, IUF开, cosine归一化） | 99.39% | 0.0142 | 0.1495 |
| min_item_users=3（IUF开, cosine归一化, 其余同baseline） | 99.15% | 0.0158 | 0.1573 |
| min_item_users=5（IUF开, cosine归一化, 其余同baseline） | 98.25% | 0.0166 | 0.1636 |
| IUF关（min_item_users=2, cosine归一化, 其余同baseline） | 99.39% | 0.0135 | 0.1339 |
| 归一化=原始共现计数（不除以sqrt(pop_i*pop_j)）（min_item_users=2, IUF开, 其余同baseline） | 99.39% | 0.0178 | 0.1662 |

**趋势说明（min_item_users 维度，阈值=[2, 3, 5]）**：用户覆盖率 99.39% → 99.15% → 98.25%（单调下降，阈值越严格、被过滤掉的长尾物品越多、越多用户的 train 历史全部落入被过滤物品、越容易拿不到候选）；Recall@10 0.0142 → 0.0158 → 0.0166；Recall@100 天花板 0.1495 → 0.1573 → 0.1636。
**IUF 维度**：开（baseline）Recall@10=0.0142 vs 关=0.0135（覆盖率两者理论上应相同，因为 IUF 只改变候选打分排序、不改变谁有候选：baseline=99.39% vs 关=99.39%）。
**归一化维度**：cosine（baseline）Recall@10=0.0142 vs 原始共现计数=0.0178（覆盖率同理应相同：baseline=99.39% vs 原始计数=99.39%）。

---

## 五、结论

**不给单一"最优配置"结论，按不同目标分别说明**（避免读者根据单一指标误以为应当去掉归一化）：

- **追求 Recall@10（单点准确率）**：原始共现计数最高（0.0178 vs baseline 0.0142），**但代价是 Coverage@10 从 baseline 的 0.2010 降到 0.1136，降幅约 43%**（(0.2010−0.1136)/0.2010≈43.5%）——这是用推荐多样性/覆盖面换来的准确率提升，不是全面更优。
- **追求候选池天花板（Recall@100）**：原始共现计数仍最高（0.1662，较baseline的0.1495 +11.2%），min_item_users=5 次之（0.1636，+9.4%）；但两者代价不同——min_item_users=5 的 Coverage@10 只从 0.2010 降到 0.1472（降约26.8%），用户覆盖率仅从 99.39% 降到 98.25%（约1.14个百分点）；原始共现计数的 Coverage@10 降幅（约43%）明显更大，用户覆盖率则不受影响（仍99.39%，因为该维度只改变候选内部排序、不改变"谁有候选"）。**也就是说，在提高候选池天花板这个目标下，min_item_users 维度用更小的覆盖率代价换到了大部分的提升空间，归一化维度虽然天花板略高，但 Coverage@10 代价约是前者的1.6倍。**
- **追求用户覆盖率与推荐多样性（Coverage@10）**：baseline（现配置）最优，Coverage@10=0.2010、用户覆盖率=99.39%，均为5组中最高。

**机制解释（基于 §二/§四 已有数字的合理推断，标注为分析，非本次新增实测结论）**：cosine 归一化的作用是把相似度除以 `sqrt(pop_i*pop_j)`，用于压制热门物品单纯因为共现次数多而占优；去掉归一化后，相似度直接由原始共现计数主导，热门物品因为本身被更多用户交互过、天然共现次数更高，会系统性地在候选排序中占优，因而命中率（Recall/HitRate/NDCG）上升，但推荐更集中在头部物品、覆盖面（Coverage）下降——这与本报告归一化维度"Recall@10上升、Coverage@10大幅下降"的实测数字方向一致。

**⚠️ 消融显示归一化=原始共现计数（不除以sqrt(pop_i*pop_j)）（min_item_users=2, IUF开, 其余同baseline） 在 valid 上更优，但为保持 test 评估有效性，本版维持原配置（min_item_users=2、IUF 开启、当前归一化方式），该结论留作后续版本的改进依据。**

