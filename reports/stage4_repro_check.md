# 阶段4 端到端复现验证报告 (Reproducibility Check)

**执行方式**：本次从原始数据开始，按下方"最终脚本链"逐一实际执行（`.venv/Scripts/python.exe`），
全部真实运行，无一步跳过；本报告的"新值"列全部来自本次执行的实际输出，"旧值"列引用此前已核对的
`reports/ranking_eval.md`、`reports/auc_fix.md`、`reports/generalization_check.md`。

## 一、最终有效脚本链（按执行顺序）

| 步骤 | 脚本 | 读入 | 产出 |
|---|---|---|---|
| 阶段1 | `scripts/build_dataset.py` | `data/reviews_fact10.csv` | `artifacts/{train,valid,test}.csv`、`user_id_map.csv`、`item_id_map.csv`、`reports/data_audit.md` |
| 阶段2 | `scripts/run_recall.py` | `artifacts/train.csv` | `artifacts/itemcf_similarity.npz`、`itemcf_filtered_item_indices.npy`、`itemcf_candidates.csv`、`popularity_candidates.csv`、`svd_candidates.csv` |
| 阶段2校验 | `scripts/check_recall_sanity.py` | 上一步全部产物（只读） | 无文件产出，仅控制台断言结果 |
| 阶段3 | `scripts/run_eval.py` | `artifacts/{train,valid,test}.csv` + 阶段2三套候选 | `reports/recall_eval.md` |
| 阶段4a | `scripts/build_features.py` | `artifacts/{train,valid}.csv` + `itemcf_candidates.csv` | `artifacts/ranking_features_valid.csv` |
| 阶段4b | `scripts/train_ranker.py` | `artifacts/ranking_features_valid.csv` + `train/valid.csv` + `itemcf_candidates.csv` | `reports/ranking_eval.md`（阶段4最终产物） |

上述 6 步构成"从原始数据到排序评估"的完整最终链路，本次全部重新执行。

## 二、探索性 / 未采用产物清单（不在复现链路中，本次未重跑或另行说明）

| 脚本 | 产物 | 状态 |
|---|---|---|
| `scripts/hard_negative_experiment.py` | `reports/hard_negative_exp.md`、`artifacts/ranking_features_valid_hardneg.csv` | **探索性、已判定失败、未采用**——最终链路的负采样用的是 `build_features.py` 调用的随机负采样，不是这个脚本；本次复现不涉及，未重跑 |
| `scripts/explore_raw_data.py` | 无文件产出，仅控制台打印 | 阶段1探索性脚本，纯打印辅助定切分点，不产出被后续步骤使用的产物，不在链路中 |
| `scripts/check_env.py` | 无文件产出 | 环境依赖版本检查，不属于数据/模型链路 |
| `scripts/diagnose_auc.py` | `reports/auc_diagnosis.md` | 只读诊断脚本，其结论（`item_helpfulness_ratio` 非主因但仍配置排除）已固化进 `config.yaml` 的 `excluded_features`，不影响最终链路产物数字，本次未重跑 |
| `scripts/combo_diagnosis.py` | `reports/combo_diagnosis.md` | 事后诊断脚本（定位真凶特征），不产出被最终链路使用的产物，本次未重跑 |
| `scripts/fix_auc_leak.py` | `reports/auc_fix.md` | 诊断/验证脚本，不产出被最终链路使用的产物，但本次为核对"hgb剔除后AUC=0.9534"这个数字**额外重跑**（见下方执行记录，此步骤出现脚本层面的报错，已如实记录） |
| `scripts/generalization_check.py` | `reports/generalization_check.md` | 诊断脚本（按物品切分泛化性检验），不产出被最终链路使用的产物，但本次为核对"hgb按物品切分AUC=0.8060"这个数字**额外重跑** |

## 三、最终配置项（本次实际读取 `config.yaml` 打印）

```yaml
seed: 42
itemcf:
  min_item_users: 2
  topk_neighbors: 200
  topn_candidates: 100
ranking:
  pos_score_threshold: 4
  neg_pos_ratio: 4
  ranker: hgb
  holdout_frac: 0.2
  excluded_features:
    - item_helpfulness_ratio
  hgb:
    max_iter: 100
  logistic:
    max_iter: 1000
    C: 1.0
```

逐项核对目标要求：

- `ranking.ranker: hgb` —— ✅ 符合
- `ranking.excluded_features` 含 `item_helpfulness_ratio` —— ✅ 符合
- 负采样为随机采样（非 hard negative）—— ✅ 符合：`scripts/build_features.py` 第21行 `from sampling import build_ranking_samples`（随机负采样函数），未调用 `build_hard_negative_samples`（已 grep 源码确认）
- 正样本限定在候选池 —— ✅ 符合：`src/sampling.py` 的 `build_ranking_samples` 内硬编码
  `pos = pos_raw.merge(cand_pairs, on=["user_idx","item_idx"], how="inner")`（v1.8 修正，非 config 项，代码级验证）
- 随机种子固定 —— ✅ 符合：`seed: 42`，全链路所有脚本均从 `config.yaml` 读取同一个 `seed` 传入

## 四、从头复现执行记录

| 步骤 | 脚本 | 退出码 | 结果 |
|---|---|---|---|
| 阶段1 | `build_dataset.py` | 0 | 无报错跑通 |
| 阶段2 | `run_recall.py` | 0 | 无报错跑通 |
| 阶段2校验 | `check_recall_sanity.py` | 0 | `ALL CHECKS PASSED`（全部断言通过） |
| 阶段3 | `run_eval.py` | 0 | 无报错跑通（含 surprise SVD baseline） |
| 阶段4a | `build_features.py` | 0 | 无报错跑通 |
| 阶段4b | `train_ranker.py` | 0 | 无报错跑通，生成最终 `reports/ranking_eval.md` |
| 诊断补充 | `fix_auc_leak.py` | **1** | **报错，如实记录见下** |
| 诊断补充 | `generalization_check.py` | 0 | 无报错跑通 |

**⚠️ `fix_auc_leak.py` 报错的根因排查（如实报告，未掩盖、未跳过）**：

报错发生在脚本**最后一步** `print(report)`（`UnicodeEncodeError: 'gbk' codec can't encode
character '⚠'...`），即 Windows 控制台（cp936 编码）无法打印报告正文里的 "⚠️" 等 emoji 字符。
这与数据计算、模型训练、AUC 结果**完全无关**——报错发生在"已写入: reports/auc_fix.md"这行日志
**之后**，说明报告文件在崩溃前已经被正确写入磁盘。经核对，`reports/auc_fix.md` 文件本身
UTF-8 编码正常、内容完整、所有数字（0.7655/0.6799/0.9504/0.9534）与预期一致。

根因与 `combo_diagnosis.py` 早前修复过的同一类问题相同（该脚本已移除末尾的 `print(report)`
调用规避此问题），但这次触发的是 `fix_auc_leak.py`——这个脚本尚未做同样的修复，是一个真实存在
的、此前未被发现的脚本健壮性缺陷。按你的指令"只做复现与核对，不调参、不为凑一致而改动任何东西"，
**本次未修复此脚本**，如实记录留给你决定是否修。

## 五、重跑数字 vs 已核对旧值对照表

| 指标 | 旧值（此前已核对） | 新值（本次复现） | 判定 |
|---|---|---|---|
| hgb 端到端 Recall@10 口径① | 0.1185 | 0.1185 | **一致** |
| hgb 端到端 Recall@10 口径② | 0.1178 | 0.1178 | **一致** |
| logistic 端到端 Recall@10 口径① | 0.0320 | 0.0320 | **一致** |
| logistic 端到端 Recall@10 口径② | 0.0318 | 0.0318 | **一致** |
| 排序前(纯ItemCF) Recall@10 口径① | 0.0142 | 0.0142 | **一致** |
| 排序前(纯ItemCF) Recall@10 口径② | 0.0141 | 0.0141 | **一致** |
| hgb holdout AUC（9特征，含item_helpfulness_ratio） | 0.9504 | 0.9504 | **一致** |
| hgb holdout AUC（剔除item_helpfulness_ratio后，8特征，按行切分） | 0.9534 | 0.9534 | **一致** |
| logistic holdout AUC（9特征 / 剔除后8特征） | 0.7655 / 0.6799 | 0.7655 / 0.6799 | **一致** |
| hgb 全特征 AUC（按物品不相交切分，严口径） | 0.8060 | 0.8060 | **一致** |

以下作为交叉验证附带核对，均一致：

| 附加指标 | 旧值 | 新值 | 判定 |
|---|---|---|---|
| 阶段3 ItemCF Recall@10 valid 口径①（`reports/recall_eval.md`） | 0.0142 | 0.0142 | **一致** |
| 采样伪相关哨兵诊断 AUC | 0.5000 | 0.5000 | **一致** |
| 物品级目标编码基线 AUC（物品不相交切分下限） | 0.5000 | 0.5000 | **一致** |

## 六、可复现性判定

**全部 10 项关键数字逐一比对，无一处不一致。** 阶段4的最终配置（数据管道 → ItemCF召回 →
召回评估 → 排序特征 → 排序训练与评估）在固定种子（seed=42）下可以从原始数据完整、干净地
重新跑出与此前已核对版本完全相同的结果，证明：

1. 温度切分、ID映射、ItemCF相似度计算、候选生成、正负样本采样、模型训练全链路无隐藏的
   未固定随机性；
2. 此前所有已核对的阶段4结论（真凶特征识别、泛化性拆分67.5%/32.5%、hgb端到端Recall领先、
   双口径Recall数字）建立在一个真实可复现的产物基础之上，不是"一次性侥幸跑出来的数字"；
3. 唯一的意外发现是 `fix_auc_leak.py` 脚本末尾的控制台打印健壮性 bug（与结果正确性无关，
   已如实记录，未做任何修复）。

**阶段4端到端复现验证：通过。**
