# 阶段6b 冻结清单（跑 test 前，只读 config.yaml，未执行任何脚本）

**本清单为阶段6b跑test前的冻结记录，跑test后不得因结果回调（CLAUDE.md第10条）。** 若跑test后发现"代码未正确执行本清单配置"的纯代码bug，可修复并重新走一遍本清单+6a+6b流程（全程留痕）；但任何因"test分数不理想"而产生的、对下表任一项的改动，一律视为test已被污染，须如实声明作废，不得悄悄改动后重跑当作"第一次"。

以下所有"冻结值"均于本次直接读取 `config.yaml` 得到，逐项列出实际值 + 决策依据。

---

## 一、全局

| 配置项 | 冻结值 | 决策依据 |
|---|---|---|
| `seed` | **42** | CLAUDE.md 铁律"固定随机种子，保证结果可复现"；SPEC §3"固定随机种子"；已在 `stage4_repro_check.md`（阶段4端到端复现验证）与阶段6a验证中反复确认在此种子下全链路可精确复现。 |

## 二、召回（ItemCF）—— `itemcf` / `popularity`

| 配置项 | 冻结值 | 决策依据 |
|---|---|---|
| `itemcf.min_item_users` | **2** | SPEC §2.2 锁定的5项ItemCF设计决策之一"物品过滤阈值：默认≥2"；`reports/recall_eval.md` 证实此配置下 ItemCF Recall@10 显著优于热门baseline（约9–10倍），合理性自检通过。 |
| `itemcf.topk_neighbors` | **200** | **如实说明**：此为ItemCF稀疏实现的工程参数（每个物品只保留Top-200最相似邻居，控制相似度矩阵稀疏度/内存），SPEC §2.2 锁定的5项决策未包含这个具体数值的专门消融依据，未见对比不同 `topk_neighbors` 取值的报告。如需更严格，可在正式冻结前补一次消融，但本次冻结清单任务不涉及，如实标注为"未经消融验证的工程默认值"。 |
| `itemcf.topn_candidates` | **100** | SPEC §2.2"Top-N候选数：默认N=100……候选池须显著大于50"锁定决策，服务于Recall@{10,20,50}评估。 |
| `popularity.topn_candidates` | **100** | 与 `itemcf.topn_candidates` 保持一致，供热门度baseline横向对照。 |

## 三、召回评估门槛 —— `eval`

| 配置项 | 冻结值 | 决策依据 |
|---|---|---|
| `eval.k_list` | **[10, 20, 50]** | SPEC §2.3 锁定"K 取 {10, 20, 50}"。 |
| `eval.min_train_history` | **3** | SPEC §2.3 锁定"评估用户门槛：train期有≥3条历史"；`reports/data_audit.md` 实测该口径下 test 可评估用户 4,066 人（`reports/recall_eval.md` 记录为4,066，与阶段1审计一致）。 |

## 四、排序 —— `ranking`

| 配置项 | 冻结值 | 决策依据 |
|---|---|---|
| `ranking.pos_score_threshold` | **4** | SPEC §2.4 锁定"正样本标签：valid期真实交互且Score≥4"；CLAUDE.md"排序正样本=真实交互且Score≥4"。 |
| `ranking.neg_pos_ratio` | **4**（即1:4） | SPEC §2.4 锁定"负样本……按正:负=1:4采样"。 |
| `ranking.ranker` | **hgb** | SPEC §2.4 / CLAUDE.md 锁定默认 `hgb`；`reports/ranking_eval.md`（8特征官方版）端到端 Recall@10 口径①=0.1204，远超 logistic（0.0178）与不排序（0.0142）；SPEC §2.4"最终排序模型选择：hgb"存档结论。 |
| `ranking.excluded_features` | **[item_helpfulness_ratio]** | `reports/auc_diagnosis.md`（单特征AUC=0.7337，缺失率差1.32pp，判定"非主要泄漏来源"）→ `reports/auc_fix.md`（剔除后hgb AUC反升至0.9534，证明该特征不是hgb高AUC主因，但排除决策仍作为既定配置保留）→ SPEC §2.4"方案B bug修复"存档：8特征为阶段4官方最终配置（`train_ranker.py` 曾漏配置此项，已修复并重新验证）。**注**：该特征并非已确认泄漏，排除它是既定配置决策，非"修正泄漏"。 |
| `ranking.holdout_frac` | **0.2** | **如实说明**：用于内部诚实AUC评估的train_fit/holdout切分比例，属常见工程默认值（80/20），未见专门消融报告支撑这个具体比例；不影响最终端到端模型（该模型始终在全量valid上重新refit）。 |
| `ranking.hgb.max_iter` | **100** | **如实说明**：sklearn `HistGradientBoostingClassifier` 的工程默认参数，未见专门调参/消融报告。 |
| `ranking.logistic.max_iter` | **1000** | **如实说明**：sklearn `LogisticRegression` 相关默认/工程设定，未见针对这个具体数值的专门调参或消融报告。**logistic 不是最终选用的排序器（最终为 hgb），但作为对比baseline会出现在6b最终报告的模型对比中**（如历次 `ranking_eval.md` 的"排序后(logistic)"行），故其超参一并冻结以保清单完整。 |
| `ranking.logistic.C` | **1.0** | **如实说明**：sklearn `LogisticRegression` 的正则化强度参数，未见针对这个具体数值的专门调参或消融报告。角色同上——logistic 作为对比baseline的超参，一并冻结。 |
| `ranking.lightgbm` / `ranking.xgboost` | 配置存在但**未生效** | `lightgbm`/`xgboost` 均未安装，历次运行（含本次预计的6b）均被跳过（`reports/ranking_eval.md`"跳过的排序器"已注明），不参与最终结果，仅 `hgb` 实际生效。 |

## 五、重排 —— `rerank`

| 配置项 | 冻结值 | 决策依据 |
|---|---|---|
| `rerank.top_k_candidates` | **50** | SPEC §2.5 锁定"对排序后Top-50候选做MMR"。 |
| `rerank.top_n_final` | **10** | SPEC §2.5 锁定"输出最终Top-10"。 |
| `rerank.lambda_mmr` | **0.7** | SPEC §2.5 锁定"λ=0.7默认（相关性主导，留30%给多样性）"；`reports/rerank_eval.md` λ∈{0.5,0.7,0.9}扫描中，λ=0.7为SPEC锁定的默认运行点（Recall=0.1243/NDCG=0.1129，为三组中NDCG最高）。 |
| `rerank.text_max_words` | **200** | SPEC §2.5"Text做长度截断，如每条取前~200词，控噪声与计算量"。 |
| `rerank.relevance_normalize` | **per_user_minmax** | `reports/rerank_eval.md` §零诊断：hgb原始分数分布右偏严重（全量n=360161，median=0.0226远小于mean=0.0860），但每用户Top-50候选内部分数差中位数达0.6655，有真实区分度；故采用每用户内部min-max归一化，而非原始分或全局归一化。 |

## 六、明确不参与本次冻结（如实说明，避免误用）

- `hard_negative_experiment.n_pop_buckets`（=10）：探索性实验参数，**最终pipeline的负采样使用 `build_features.py` 的随机负采样（`src/sampling.py` 的 `build_ranking_samples`），不使用 hard negative 采样**，该实验已判定失败（`reports/hard_negative_exp.md`）且未被采纳，此配置项不影响6b结果。
- `svd.*`：SVD baseline 仅用于阶段3召回对比基线，不参与排序/重排/最终三段式对照。

---

**冻结声明**：以上为 `config.yaml` 当前实际值的完整快照（读取时刻：本次任务执行时），将作为阶段6b跑test的唯一依据。跑test后，本清单不因任何结果反向调整；如需变更，须先声明现有test结果作废。
