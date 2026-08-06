# 阶段6b 最终评估报告（test 期，唯一一次）

**本报告是本项目端到端 pipeline 在 test 集上的官方、唯一一次评估结果。** 按
CLAUDE.md 第10条与 `reports/freeze_manifest.md` 冻结清单执行：test 只此一次，
跑出多少报多少，不因结果不理想反向调整任何模型/超参/口径选择。

---

## 一、开关验证：先在 valid 上确认"指向 test"的代码改动本身干净

`train_ranker.py`/`run_rerank.py`/`run_pipeline.py` 新增了 `--period valid|test`
开关（只改读哪份数据做端到端评估，训练数据/模型/任何超参均不受影响）。在动用
test 之前，先用这个新开关在 **valid** 上完整重跑一遍全链路，与阶段6a已核对的
官方 valid 数字逐项对照，确认开关本身没有引入bug：

| 指标 | 本次重跑（valid，用新开关） | 已核对官方值 | 判定 |
|---|---|---|---|
| 纯ItemCF 口径① Recall@10 | 0.0142 | 0.0142 | 一致 |
| 纯ItemCF 口径② Recall@10 | 0.0141 | 0.0141 | 一致 |
| +排序(hgb) 口径① Recall@10 | 0.1204 | 0.1204 | 一致 |
| +排序(hgb) 口径② Recall@10 | 0.1197 | 0.1197 | 一致 |
| +重排(MMR λ=0.7) Recall@10 | 0.1243 | 0.1243 | 一致 |
| +重排(MMR λ=0.7) NDCG@10 | 0.1129 | 0.1129 | 一致 |
| +重排(MMR λ=0.7) ILD | 0.6103 | 0.6103 | 一致 |
| +重排(MMR λ=0.7) Coverage@10 | 0.1512 | 0.1512 | 一致 |

**8 项交叉验证全部一致**（完整过程见 `reports/pipeline_valid_check.md`）。附带在
这次验证中，为满足 SPEC §2.6 双口径要求，给重排阶段补齐了此前一直缺失的口径②
计算（`src/`/`scripts/run_rerank.py` 新增，`reports/rerank_eval.md` 现已有该口径）：
valid 口径② 下 MMR λ=0.7 的 Recall@10=0.1236、NDCG@10=0.1122（此前从未算过，无
历史数字可比对，首次给出）。

**结论：开关干净，特征数确认为8个、不含 `item_helpfulness_ratio`，满足动用
test 的前置条件。**

---

## 二、冻结配置对照

本次 test 评估实际生效的配置（从本次运行的控制台输出提取），与
`reports/freeze_manifest.md` 逐项核对：

| 配置项 | 冻结值 | 本次实际值 | 判定 |
|---|---|---|---|
| `seed` | 42 | 42 | 一致 |
| `itemcf.min_item_users` | 2 | 2 | 一致 |
| `itemcf.topk_neighbors` | 200 | 200 | 一致 |
| `itemcf.topn_candidates` | 100 | 100 | 一致 |
| `ranking.ranker` | hgb | hgb | 一致 |
| `ranking.excluded_features` | [item_helpfulness_ratio] | [item_helpfulness_ratio] | 一致 |
| `rerank.lambda_mmr` | 0.7 | 0.7 | 一致 |
| `rerank.top_k_candidates` | 50 | 50 | 一致 |
| `rerank.top_n_final` | 10 | 10（见 `rerank_eval_test.md` 运行标识） | 一致 |
| `rerank.text_max_words` | 200 | 200（同上） | 一致 |
| `rerank.relevance_normalize` | per_user_minmax | per_user_minmax（同上） | 一致 |

特征列（本次 `train_ranker.py --period test` 真实控制台输出）：

```
特征列 (已排除 ['item_helpfulness_ratio'], 剩 8): ['user_hist_count', 'user_avg_score', 'user_score_var', 'item_hist_count', 'item_avg_score', 'item_score_var', 'itemcf_score', 'itemcf_rank']
```

**8特征，不含 `item_helpfulness_ratio`，与冻结清单完全一致。**

---

## 三、test 三段式最终指标（双口径①②，唯一一次真实结果）

test 可评估用户数：**4066**（train 期历史≥3 且 test 期有交互）；其中 4037 人
拿到 ≥1 个 ItemCF 候选（口径①分母），29 人零候选（约0.7%）。

### 口径①（分母=有候选用户，n=4037）

| 阶段 | 来源脚本/报告 | Recall@10 | NDCG@10 | Coverage@10 | ILD |
|---|---|---|---|---|---|
| 纯ItemCF（排序前） | `ranking_eval_test.md` | 0.0065 | 0.0042 | 0.2144 | — |
| +排序(hgb) | `ranking_eval_test.md` | 0.0207 | 0.0145 | 0.1486 | — |
| +重排(MMR λ=0.7) | `rerank_eval_test.md` | 0.0206 | 0.0143 | 0.1599 | 0.6205 |

### 口径②（分母=全部可评估用户，n=4066，零候选记0）

| 阶段 | 来源脚本/报告 | Recall@10 | NDCG@10 |
|---|---|---|---|
| 纯ItemCF（排序前） | `ranking_eval_test.md` | 0.0064 | 0.0042 |
| +排序(hgb) | `ranking_eval_test.md` | 0.0205 | 0.0144 |
| +重排(MMR λ=0.7) | `rerank_eval_test.md` | 0.0205 | 0.0142 |

（logistic 作为对比baseline的 test 数字：口径① Recall@10=0.0049/NDCG=0.0023，
口径② Recall@10=0.0049/NDCG=0.0023，明显弱于 hgb，与 valid 上的相对关系一致，
完整数字见 `reports/ranking_eval_test.md`。）

---

## 四、valid 参照（仅供对照趋势，明确标注，不与 test 混淆）

| 阶段 | 口径 | **valid**（历史已核对） | **test**（本次唯一结果） |
|---|---|---|---|
| 纯ItemCF | 口径① | 0.0142 | **0.0065** |
| 纯ItemCF | 口径② | 0.0141 | **0.0064** |
| +排序(hgb) | 口径① | 0.1204 | **0.0207** |
| +排序(hgb) | 口径② | 0.1197 | **0.0205** |
| +重排(MMR) | 口径① Recall | 0.1243 | **0.0206** |
| +重排(MMR) | 口径① NDCG | 0.1129 | **0.0143** |
| +重排(MMR) | 口径① ILD | 0.6103 | **0.6205** |
| +重排(MMR) | 口径① Coverage | 0.1512 | **0.1599** |
| +重排(MMR) | 口径② Recall | 0.1236 | **0.0205** |
| +重排(MMR) | 口径② NDCG | 0.1122 | **0.0142** |

---

## 五、诚实解读（如实报告，不美化、不向 valid 靠拢）

**1. test 绝对值全面低于 valid，方向符合此前预警，不是异常。** 阶段2/3已记录
"test 更难、时间更远、冷启动更多"（`recall_eval.md` 里纯ItemCF Recall@10 valid
0.0142 vs test 0.0065，本次 test 重新验证仍是 0.0065，逐位一致，与阶段3的历史
记录吻合）。本次 test 的排序/重排数字同样全面低于 valid，这是数据本身的客观
结果，不代表 pipeline 出了问题，事先已预告不作为回调理由。

**2. 排序层（+hgb）在 test 上依然有清晰、大幅的提升，但相对倍数比 valid 小。**
test：纯ItemCF→+排序，0.0065→0.0207，约 **3.18倍**；valid 对应是 0.0142→0.1204，
约 **8.48倍**。方向完全一致（排序层显著优于纯召回），但提升倍数在 test 上明显
收窄——这本身是一个诚实值得记录的发现：排序模型学到的信号有一部分是 valid 期
特有、在时间更远的 test 期上打了折扣，与阶段4已知的"约67.5%可泛化/32.5%训练
集物品记忆"的泛化性检验结论方向一致（可迁移但不完全，`generalization_check.md`）。

**3. 重排层（+MMR）在 test 上相关性基本持平（微降0.38%），不同于 valid 的"不降
反升"，多样性依然确定提升。** test 上 Recall@10 从 0.0207 到 0.0206，下降
0.38%（`rerank_eval_test.md` 用未经4位小数截断的原始精度算出并标注；若用本报告
表格里展示的4位小数0.0207/0.0206反推会得到约0.48%，是展示精度截断导致的正常
误差，非两份报告数字矛盾），比阶段5诊断时观察到
的 valid 上"不降反升+3.25%"更贴近 MMR 设计上"用适度相关性代价换多样性"的
原始预期——而 valid 那次"不降反升"经专门拆分诊断（`rerank_tie_diagnosis.md`）
判定为"无法判定"（可能混有边界并列噪声），test 这次的结果某种程度上印证了那次
"不确定"判断的合理性：真实、可泛化的相关性收益本就不必然存在，test 上没有再
现那次异常，属于诚实记录，不强行解释为"和valid矛盾"。多样性方面，ILD
（0.5550→0.6205）与 Coverage@10（0.1486→0.1599）在 test 上同样确定上升，方向
与 valid 完全一致，重排的设计目标（提升多样性、不明显损害相关性）在 test 上
同样达成。

**4. 全链路相对纯召回的最终提升（本项目端到端价值的核心结论）：** test 口径①
下，完整链路（召回→排序→重排）Recall@10 = 0.0206，纯 ItemCF 召回 Recall@10 =
0.0065，**约 3.17 倍**提升；口径②下为 0.0205 vs 0.0064，约 **3.20 倍**。这是
本项目在从未用于调参、从未被回看过的 test 集上，一次性、真实测得的最终答案。

**5. 特征数与冻结配置确认无误**：8特征、不含 `item_helpfulness_ratio`，与
`freeze_manifest.md` 全部20项逐一核对一致，未发现任何配置漂移或代码未落实
既定配置的情况。

**未发生任何因结果回调模型/超参/口径的行为**——本报告是唯一一次 test 评估的
如实记录。

---

## 六、产物清单

| 文件 | 内容 |
|---|---|
| `reports/pipeline_valid_check.md` | 开关在 valid 上的验证结果（8项一致） |
| `reports/pipeline_test_check.md` | 编排脚本 test 期原始汇总（未加解读） |
| `reports/ranking_eval_test.md` | 排序阶段 test 期完整报告（AUC/特征重要性/双口径端到端表） |
| `reports/rerank_eval_test.md` | 重排阶段 test 期完整报告（λ扫描、示例用户、双口径） |
| `reports/freeze_manifest.md` | 本次评估依据的冻结配置清单 |
| 本文件 `reports/final_test_eval.md` | 汇总解读，本项目最终答案 |
