# 阶段6a 编排pipeline + valid 验证报告（不碰 test）

## 〇、历史修复说明（文本提取bug + 重排口径②缺口，均已解决）

**文本提取bug**：`extract_ranking_eval_numbers` 曾用 `text.find("口径②")` 定位口径②表格，但"口径②"这个词在 `ranking_eval.md` 里出现两次——第一次在 §四 开头的说明段落（在口径①表格**之前**），第二次才是真正的"### 口径②"表格标题；`find()` 取第一次出现的位置，导致误抓口径①的行当成口径②数字。**`train_ranker.py`本身及其产出的报告全程无误**，问题只出在本编排脚本抠数字这一步。已修复为 `split_by_headers`，显式按 `### 口径①`/`### 口径②` 标题切成互不重叠的两段，`extract_rerank_eval_numbers` 也复用了同一模式。
**重排口径②缺口**：`reports/rerank_eval.md` 此前只计算口径①（分母=有候选用户），未给重排阶段算口径②（分母=全部可评估用户、零候选记0），不满足 SPEC §2.6 对三段式全部双口径的要求。已在 `scripts/run_rerank.py` 补上（Coverage/ILD 概念上只对"有候选用户"有定义，不重复列为口径②）。

**运行标识**：`scripts/run_pipeline.py --period valid`，按序调用阶段1/2/4a/4b/5的既有脚本（本脚本不重新实现任何计算逻辑，所有数字来自各脚本自身产出的报告文件）。全程只在 valid 上进行，未触碰 test（CLAUDE.md 第10条 / SPEC §2.6）。

## 一、调用链

1. **数据管道 (阶段1)** — `scripts/build_dataset.py`
1. **ItemCF召回+热门baseline (阶段2)** — `scripts/run_recall.py`
1. **召回产物只读校验 (阶段2)** — `scripts/check_recall_sanity.py`
1. **排序特征构造 (阶段4a)** — `scripts/build_features.py`
1. **排序训练+端到端评估 (阶段4b)** — `scripts/train_ranker.py --period valid`
1. **重排MMR评估 (阶段5)** — `scripts/run_rerank.py --period valid`

配置读取自 `config.yaml`：seed=42；itemcf={'min_item_users': 2, 'topk_neighbors': 200, 'topn_candidates': 100}；ranking.ranker=hgb, excluded_features=['item_helpfulness_ratio']；rerank.lambda_mmr=0.7, top_k_candidates=50。

## 二、valid 三段式对照（本次编排真实跑出）

| 指标 | 本次编排数值 |
|---|---|
| 纯ItemCF 口径① Recall@10 | 0.0142 |
| 纯ItemCF 口径② Recall@10 | 0.0141 |
| +排序(hgb) 口径① Recall@10 | 0.1204 |
| +排序(hgb) 口径② Recall@10 | 0.1197 |
| +重排(MMR λ=0.7) Recall@10 | 0.1243 |
| +重排(MMR λ=0.7) NDCG@10 | 0.1129 |
| +重排(MMR λ=0.7) ILD | 0.6103 |
| +重排(MMR λ=0.7) Coverage@10 | 0.1512 |

**重排口径②（本次新增能力，无历史官方数字可比对，如实报告数值）：**

| 指标 | 数值 |
|---|---|
| +重排(MMR λ=0.7) 口径② Recall@10 | 0.1236 |
| +重排(MMR λ=0.7) 口径② NDCG@10 | 0.1122 |

## 三、交叉验证：与阶段4/5已核对官方数字逐项对照

| 指标 | 本次编排数值 | 官方数值（阶段4/5已核对） | 判定 |
|---|---|---|---|
| 纯ItemCF 口径① Recall@10 | 0.0142 | 0.0142 | **一致** |
| 纯ItemCF 口径② Recall@10 | 0.0141 | 0.0141 | **一致** |
| +排序(hgb) 口径① Recall@10 | 0.1204 | 0.1204 | **一致** |
| +排序(hgb) 口径② Recall@10 | 0.1197 | 0.1197 | **一致** |
| +重排(MMR λ=0.7) Recall@10 | 0.1243 | 0.1243 | **一致** |
| +重排(MMR λ=0.7) NDCG@10 | 0.1129 | 0.1129 | **一致** |
| +重排(MMR λ=0.7) ILD | 0.6103 | 0.6103 | **一致** |
| +重排(MMR λ=0.7) Coverage@10 | 0.1512 | 0.1512 | **一致** |

**8 项交叉验证，全部一致**。

## 四、特征数确认

从本次 `train_ranker.py` 真实运行的控制台输出中提取：

```
特征列 (已排除 ['item_helpfulness_ratio'], 剩 8): ['user_hist_count', 'user_avg_score', 'user_score_var', 'item_hist_count', 'item_avg_score', 'item_score_var', 'itemcf_score', 'itemcf_rank']
```

✅ 确认为8特征、不含 item_helpfulness_ratio，正确应用了 excluded_features。

## 五、判定

**判定：通过。** 本次编排脚本（含 `--period` 开关）从原始数据完整跑通 valid 全链路，三段式（纯ItemCF/+排序/+重排）数字与阶段4/5已核对的官方数字逐项一致，特征数确认为8特征、正确排除了 `item_helpfulness_ratio`，未发现编排脚本自身引入的隐藏bug（含新加的 `--period` 开关本身）。**满足进入6b（test，唯一一次）的前置门槛。**

