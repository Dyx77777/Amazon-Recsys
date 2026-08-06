# 阶段6b 编排pipeline + test 最终评估（唯一一次）

**运行标识**：`scripts/run_pipeline.py --period test`，按序调用阶段1/2/4a/4b/5的既有脚本（本脚本不重新实现任何计算逻辑，所有数字来自各脚本自身产出的报告文件）。**本次评估目标期为 test，按 CLAUDE.md 第10条，只此一次，跑出的数字不因结果回调。**

## 一、调用链

1. **数据管道 (阶段1)** — `scripts/build_dataset.py`
1. **ItemCF召回+热门baseline (阶段2)** — `scripts/run_recall.py`
1. **召回产物只读校验 (阶段2)** — `scripts/check_recall_sanity.py`
1. **排序特征构造 (阶段4a)** — `scripts/build_features.py`
1. **排序训练+端到端评估 (阶段4b)** — `scripts/train_ranker.py --period test`
1. **重排MMR评估 (阶段5)** — `scripts/run_rerank.py --period test`

配置读取自 `config.yaml`：seed=42；itemcf={'min_item_users': 2, 'topk_neighbors': 200, 'topn_candidates': 100}；ranking.ranker=hgb, excluded_features=['item_helpfulness_ratio']；rerank.lambda_mmr=0.7, top_k_candidates=50。

## 二、test 三段式对照（本次编排真实跑出）

| 指标 | 本次编排数值 |
|---|---|
| 纯ItemCF 口径① Recall@10 | 0.0065 |
| 纯ItemCF 口径② Recall@10 | 0.0064 |
| +排序(hgb) 口径① Recall@10 | 0.0207 |
| +排序(hgb) 口径② Recall@10 | 0.0205 |
| +重排(MMR λ=0.7) Recall@10 | 0.0206 |
| +重排(MMR λ=0.7) NDCG@10 | 0.0143 |
| +重排(MMR λ=0.7) ILD | 0.6205 |
| +重排(MMR λ=0.7) Coverage@10 | 0.1599 |

**重排口径②（本次新增能力，无历史官方数字可比对，如实报告数值）：**

| 指标 | 数值 |
|---|---|
| +重排(MMR λ=0.7) 口径② Recall@10 | 0.0205 |
| +重排(MMR λ=0.7) 口径② NDCG@10 | 0.0142 |

## 三、交叉验证说明

**test 期没有已核对的"官方数字"可比对**——上面§二的三段式数字就是本项目端到端pipeline 在 test 上的第一手、也是唯一一次真实结果。本节不做（也不应该做）"是否符合预期"式的一致性判定，只如实呈现。

## 四、特征数确认

从本次 `train_ranker.py` 真实运行的控制台输出中提取：

```
特征列 (已排除 ['item_helpfulness_ratio'], 剩 8): ['user_hist_count', 'user_avg_score', 'user_score_var', 'item_hist_count', 'item_avg_score', 'item_score_var', 'itemcf_score', 'itemcf_rank']
```

✅ 确认为8特征、不含 item_helpfulness_ratio，正确应用了 excluded_features。

## 五、判定

**本报告为 test 期最终结果的原始数字汇总，不做"通过/不通过"判定**（判定需要结合结果解读，留给 `reports/final_test_eval.md` 做）。特征数确认：✅ 8特征、不含item_helpfulness_ratio，与冻结清单一致。

