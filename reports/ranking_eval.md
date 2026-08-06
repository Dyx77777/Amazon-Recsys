# 排序模型评估报告 (Stage 4b)

训练数据：阶段 4a 产出的 `artifacts/ranking_features_valid.csv`（valid 期正负样本，共 8125 条）。test 未被触碰，留待阶段 6。

## 修复记录：本报告已从 9 特征版更正为 8 特征版

此前版本的 `scripts/train_ranker.py`（第59行 `get_feature_columns(features)`）**未传 `excluded` 参数**，导致 `config.yaml` 的 `ranking.excluded_features`（`item_helpfulness_ratio`）从未生效——本报告此前的"官方"数字实为**9特征模型**（含 `item_helpfulness_ratio`），与 SPEC §2.4、`reports/auc_fix.md`、`reports/combo_diagnosis.md`、`reports/generalization_check.md` 一直描述、讨论的**8特征模型（已排除 `item_helpfulness_ratio`）不是同一个模型**。
已修复该 bug（`get_feature_columns(features, excluded=excluded)`），本报告现为**8特征版重跑结果**，与 `auc_fix.md` 独立算出的 8特征数字（hgb AUC=0.9534、logistic AUC=0.6799）一致。旧9特征版数字：logistic AUC=0.7655、hgb AUC=0.9504、端到端 Recall@10 口径①：排序前0.0142/logistic 0.0320/hgb 0.1185，口径②：0.0141/0.0318/0.1178——这些数字已不再是官方数字，仅作历史对照，不应再被引用为当前配置的结果。**`item_helpfulness_ratio` 并非已确认的泄漏特征**（诊断结论为"大概率非主因"，见`reports/auc_diagnosis.md`），排除它是既定配置决策，本次修复是让代码落实这个决策，不是"修正泄漏"。

## 评估方法说明

- **AUC/PR-AUC**：在 valid 特征集内部按 80/20 分层切出 train_fit（6500 条）/ holdout（1625 条），只在 train_fit 上拟合，在 holdout 上评估，得到诚实的样本外指标（而非同批数据训练+评估的样本内拟合优度）。
- **端到端 Recall/NDCG**：另外在**全部** valid 样本上重新拟合一份最终模型（不再切分，充分利用数据；模型训练始终用valid，不随评估目标期变化），用于对 valid 可评估用户的全部 ItemCF 候选重新打分排序，计算排序前后的 Recall@K/HitRate@K/NDCG@K/Coverage@K，评估口径与阶段 3 完全一致（同一批可评估用户、同一 ground truth 定义、同一 Coverage 分母）。
- **跳过的排序器**（未安装，未强行安装或替换实现）：
  - `lightgbm`: No module named 'lightgbm'
  - `xgboost`: No module named 'xgboost'

## 一、模型对比表 (AUC/PR-AUC, holdout 上评估)

| 方法 | AUC | PR-AUC | holdout n | holdout 正样本数 |
|---|---|---|---|---|
| logistic | 0.6799 | 0.2944 | 1625 | 325 |
| hgb | 0.9534 | 0.8500 | 1625 | 325 |
| 无模型baseline(ItemCF原始分) | 0.4463 | 0.1721 | 1625 | 325 |

## 二、合理性自检

所有模型 AUC 均落在正常区间 (0.55, 0.99) 内，未发现疑似穿越或无效模型。

**SPEC v1.8 采样伪相关修正验证**：仅用二值特征「该物品是否根本不在该用户的 ItemCF 候选池中」（即 `itemcf_rank` 是否等于哨兵值）预测 label 的 AUC = **0.5000**（v1.8 修正前为 0.9097）。正样本现在也 100% 来自候选池（因为正样本定义新增了「须在候选池中」约束），与负样本对称，该二值特征不再携带任何判别信息，AUC 回落到随机水平 0.5，确认 v1.8 的采样伪相关已消除。

**如实说明**：hgb（8特征，已排除 `item_helpfulness_ratio`）AUC=0.9534，高于本次任务预告的 0.6~0.85 参考区间。此现象已在阶段4后续诊断中查清（非本报告范围，结论存档于 SPEC §2.4）：驱动力主要来自 `item_hist_count`/`item_avg_score`/`item_score_var` 三个物品级统计特征的组合（见 `reports/combo_diagnosis.md`），经按物品不相交切分的泛化性检验（`reports/generalization_check.md`），其中约 67.5% 为可迁移的真实信号、约 32.5% 为训练集物品身份记忆（按该严口径 AUC=0.8060）。`item_helpfulness_ratio` 经排查判定非主因，已通过 config 的 `excluded_features` 排除；但 holdout 只有 325 个正样本，样本量小，指标本身波动可能较大，建议后续结合 test 集或更大样本审视，不应视为最终定论。

## 三、特征重要性

| 特征 | logistic (|standardized coef|) | hgb (permutation importance (delta AUC)) |
|---|---|---|
| item_avg_score | 0.4222 | 0.0495 |
| item_hist_count | 0.5569 | 0.2580 |
| item_score_var | 0.1589 | 0.1580 |
| itemcf_rank | 0.2191 | 0.0152 |
| itemcf_score | 0.0583 | 0.0145 |
| user_avg_score | 0.0022 | 0.0070 |
| user_hist_count | 0.0234 | 0.0078 |
| user_score_var | 0.0475 | 0.0061 |

（不同模型的重要性计算方式不同，仅供各自模型内部横向比较特征相对贡献，不建议跨模型直接比较数值：树模型/线性模型优先用各自原生的重要性/系数；sklearn 的 `HistGradientBoostingClassifier` 在本项目使用的版本中不提供原生`feature_importances_`，改用 permutation importance（在 holdout 上打乱单个特征、看 AUC 掉多少）。）

## 四、端到端评估：排序前 vs 排序后（valid 期）

valid 可评估用户数: **3780**（train 期历史≥3 且 valid 期有交互，与阶段 3 评估用户门槛定义一致）。按 CLAUDE.md 铁律，本节双口径报告：

- **口径①（模型自身质量）**：分母只含"该用户拿到了≥1个 ItemCF 候选"的用户（下表 n_users 即为此口径下的实际人数，因物品过滤导致部分可评估用户零候选，故 n_users < 3780）；
- **口径②（作为唯一召回通道的够用度）**：分母是全部可评估用户（3780 人），零候选用户的 Recall/HitRate/NDCG 记 0（不做兜底，兜底属端到端多路召回阶段职责，不在本阶段处理）。

### 口径①（分母=有候选的用户）

| 方法 | K | n_users | Recall | HitRate | NDCG | Coverage |
|---|---|---|---|---|---|---|
| 排序前(纯ItemCF) | 10 | 3757 | 0.0142 | 0.0319 | 0.0098 | 0.2010 |
| 排序前(纯ItemCF) | 20 | 3757 | 0.0255 | 0.0546 | 0.0134 | 0.2937 |
| 排序前(纯ItemCF) | 50 | 3757 | 0.0735 | 0.1443 | 0.0260 | 0.3933 |
| 排序后(logistic) | 10 | 3757 | 0.0178 | 0.0487 | 0.0125 | 0.1050 |
| 排序后(logistic) | 20 | 3757 | 0.0431 | 0.0897 | 0.0224 | 0.1827 |
| 排序后(logistic) | 50 | 3757 | 0.1010 | 0.1722 | 0.0379 | 0.3519 |
| 排序后(hgb) | 10 | 3757 | 0.1204 | 0.2010 | 0.1111 | 0.1402 |
| 排序后(hgb) | 20 | 3757 | 0.1415 | 0.2223 | 0.1152 | 0.2281 |
| 排序后(hgb) | 50 | 3757 | 0.1469 | 0.2284 | 0.1164 | 0.3604 |

### 口径②（分母=全部可评估用户，零候选记0）

| 方法 | K | n_users (=全部可评估用户) | Recall | HitRate | NDCG |
|---|---|---|---|---|---|
| 排序前(纯ItemCF) | 10 | 3780 | 0.0141 | 0.0317 | 0.0097 |
| 排序前(纯ItemCF) | 20 | 3780 | 0.0254 | 0.0542 | 0.0133 |
| 排序前(纯ItemCF) | 50 | 3780 | 0.0730 | 0.1434 | 0.0259 |
| 排序后(logistic) | 10 | 3780 | 0.0177 | 0.0484 | 0.0125 |
| 排序后(logistic) | 20 | 3780 | 0.0428 | 0.0892 | 0.0222 |
| 排序后(logistic) | 50 | 3780 | 0.1004 | 0.1712 | 0.0377 |
| 排序后(hgb) | 10 | 3780 | 0.1197 | 0.1997 | 0.1104 |
| 排序后(hgb) | 20 | 3780 | 0.1406 | 0.2209 | 0.1145 |
| 排序后(hgb) | 50 | 3780 | 0.1460 | 0.2270 | 0.1157 |

**两口径差距说明**：3780 个可评估用户中，3757 人拿到了 ≥1 个 ItemCF 候选，23 人零候选（约 0.6%，与 SPEC §2.3 记录的候选覆盖率量级一致）。口径②的所有 Recall/HitRate/NDCG 因这部分用户被计为 0，数值必然低于或等于口径①；两者都不应单独引用，口径①衡量模型在其能处理的用户上的真实排序能力，口径②衡量"仅靠当前召回+排序链路"对全体可评估用户的够用度。

