# Amazon 基于评论的ItemCF-based推荐系统

轻量化、可离线训练、可公开复现的推荐系统，全链路 **ItemCF 召回 → 排序（LightGBM/HGB）→ 重排（MMR）→ 端到端**。数据：56.1 万条用户-商品交互（去重后）、25.6 万用户、7.4 万商品，密度约 3×10⁻⁵（极度稀疏），68.5% 用户仅有 1 条评论。全部代码在 3080Ti 上可复现（随机种子固定）。数字来源：[`docs/SPEC.md`](docs/SPEC.md) §1、[`reports/data_audit.md`](reports/data_audit.md)。

完整决策依据与实验存档见 [`docs/SPEC.md`](docs/SPEC.md)（含 v1.1→v1.18 完整决策演进史）与 [`reports/project_summary.md`](reports/project_summary.md)（项目整合分析报告，本 README 的详细版）。

---

## 核心结果（test 集，唯一一次评估）

先解释两个贯穿全文的术语：物品过滤会导致约 14.3% 的用户拿不到 ItemCF 候选，因此所有召回/排序/重排指标都报**双口径**——**口径①**分母只含"有候选的用户"（衡量模型自身质量），**口径②**分母含全部可评估用户、零候选用户记 0（衡量作为唯一召回通道是否够用）。评估仅在"train 期历史≥3条 且 该期有交互"的用户上进行。

**test 三段式对照**（口径①，n=4037；来源：[`reports/final_test_eval.md`](reports/final_test_eval.md) §三）：

| 阶段 | Recall@10 | NDCG@10 | Coverage@10 | ILD |
|---|---|---|---|---|
| 纯 ItemCF（排序前） | 0.0065 | 0.0042 | 0.2144 | — |
| +排序（HGB） | 0.0207 | 0.0145 | 0.1486 | — |
| +重排（MMR λ=0.7） | 0.0206 | 0.0143 | 0.1599 | 0.6205 |

口径②（n=4066，零候选记0）：纯ItemCF 0.0064/0.0042 → +排序 0.0205/0.0144 → +重排 0.0205/0.0142。

**Headline**：完整链路相对纯 ItemCF，Recall@10 提升约 **3.17 倍**（口径①）/ **3.20 倍**（口径②）。排序层是提升主力（0.0065→0.0207），重排以 ILD/Coverage 换取多样性、相关性基本持平。test 绝对值显著低于 valid（valid 口径① 排序前0.0142/+排序0.1204/+重排0.1243）——这是预期结果，test 时间更晚、冷启动更多，项目看重相对提升与趋势一致性而非绝对值。

---

## 架构

1. **召回（ItemCF）**：scipy 稀疏矩阵自实现，余弦相似度 + IUF（惩罚活跃用户），物品共现过滤阈值≥2，Top-100 候选，对比热门度 baseline 与 surprise SVD baseline。
2. **排序（LightGBM/HGB）**：sklearn `HistGradientBoostingClassifier`，valid 期训练，正样本=真实交互且 Score≥4 且在 ItemCF 候选池中，负样本 1:4 采样，特征含用户/物品历史统计 + ItemCF 分数/排名，严格防止特征时间穿越。
3. **重排（MMR）**：对排序后 Top-50 做 MMR（λ=0.7），多样性用 Summary+Text 的 TF-IDF 内容相似度，输出最终 Top-10。
4. **端到端**：`run_pipeline.py` 按序调用以上分步脚本、不重新实现任何计算逻辑；test 只在最终评估用一次。

---

## 技术选型理由

- **ItemCF 用 scipy 稀疏矩阵，不用 surprise**：surprise 的 KNN 需构建 74,257² 稠密相似度矩阵（**22–44GB**），标准机器跑不动，且必须过滤掉 **72.5%** 的物品才能运行，会让系统只能推热门、丧失挖掘长尾的核心价值；稀疏实现仅约 **50MB** 且更贴近工业界做法。surprise 仅用于对比用的 SVD baseline。（来源：SPEC §4）
- **排序用 GBDT 而非深度模型**：本数据小样本、特征为稠密人工统计量、无用户属性、无行为序列、无多目标——正是 GBDT 的主场；深度排序在此规模下会过拟合。（来源：SPEC §4）
- **多样性用内容相似度而非行为/召回向量**：行为向量携带热门偏差，不适合度量"内容有多像"；用 Summary+Text 的 TF-IDF 更贴近"多样性"本意。（来源：SPEC §4，CLAUDE.md 铁律）
- **为什么要双口径评估**：物品过滤（≥2 共现）导致约 14.3% 的 train 用户零候选，单一口径要么掩盖模型自身能力、要么掩盖端到端够用度，双口径缺一不可（来源：SPEC §2.3 铁律）。

---

## ⭐ 排序层 AUC 异常排查

这是本项目过程留痕最完整的一段。HGB 排序模型的 holdout AUC 长期停在 **≈0.95**，明显高于"用户统计特征+ItemCF分数"这类弱特征通常应有的区分度，项目为此做了四轮独立诊断，全部数字均可在对应报告中核对：

| 轮次 | 报告 | 发现 |
|---|---|---|
| 1 | [`auc_diagnosis.md`](reports/auc_diagnosis.md) | 怀疑 `item_helpfulness_ratio`（物品有用性投票比）是泄漏源；单特征 AUC=0.7337，正负样本缺失率仅差 1.32pp，**判定非主因** |
| 2 | [`auc_fix.md`](reports/auc_fix.md) | 剔除该特征后 HGB AUC **反升** 0.9504→0.9534（logistic 反降 0.7655→0.6799），证明它不是 HGB 高 AUC 的主因；逐特征扫描 8 个剩余特征，最强单特征仅 0.6464，**无单特征泄漏** |
| 3 | [`combo_diagnosis.md`](reports/combo_diagnosis.md) | 真凶定位：`item_hist_count` 单独用 HGB 训练 AUC=**0.9342**（同一特征用 logistic 只有 0.6464）——不是"多特征组合层泄漏"，而是 3 个物品级统计特征（`item_hist_count`/`item_avg_score`/`item_score_var`）本身的非线性可分性，此前用线性模型扫描根本测不出来 |
| 4 | [`generalization_check.md`](reports/generalization_check.md) | 按物品身份不相交切分重新评估，AUC 降至 **0.8060**，超额判别力保留约 **67.5%**（后经 5 次多种子复核更新为均值 68.3%、**区间 49.3%~99.6%**，该指标本身在当前数据规模下不稳定，见下）|

**结论**：AUC 不适合作为本项目排序器选型的主指标——高 AUC 中相当一部分是训练集物品记忆、且该记忆比例本身波动很大。项目改以**端到端 Recall@10** 选型：HGB（0.1204）远超 logistic（0.0178）与不排序（0.0142），约为 logistic 的 6.76 倍、不排序的 8.48 倍（valid，口径①），这个优势不依赖对 AUC 的解读。

**补充：分层指标**（[`layered_metrics.md`](reports/layered_metrics.md)）把"召回层能召回多少"和"排序层把它挤进 Top-10 的效率"拆开看：候选池天花板 Recall@100=**0.1495**（排序层结构上无法超过它），排序层池内效率=排序后Recall@10÷候选池天花板=**80.6%**；候选池内 2,364 个真实命中的平均排名从 **59.97 提到 7.04**（94.9% 改善、4.5% 反而下降、0.5% 持平）。结论：排序层已接近饱和（剩余空间约19%），**系统瓶颈在召回层**（Recall@100 仅 0.1495，约85%真实交互从未进入候选池）。

---

## 评估方法论

- **全库排序口径**：对每个评估用户在全部候选上排序取 Top-K，禁止用采样负样本评估召回（会得到虚高、不可解读的指标）。
- **双口径**：见"核心结果"节说明。
- **test 只用一次**：CLAUDE.md 铁律——test 集只在最终评估用一次，不因结果不理想反向调整任何模型/超参/口径。执行分两步：**6a**（在 valid 上跑通编排脚本，8 项数字与阶段4/5已有结果逐一核对一致，作为进入 6b 的门槛）→ 落盘**冻结清单**（[`freeze_manifest.md`](reports/freeze_manifest.md)，跑 test 前逐项记录 config.yaml 实际值+决策依据）→ **6b**（test，唯一一次，全程不回调）。
- **Bootstrap 显著性检验**（[`bootstrap_ci.md`](reports/bootstrap_ci.md)）：按用户有放回重采样 B=1000 次，量化了评估集偏小带来的不确定性——召回层 Recall 相对不确定性约 ±22%、排序层约 ±7%、多样性 ILD 仅约 ±1%，解读指标差异时不应纠结小数点后第三位。

---

## 已知局限

如实列出（不美化，含失败实验与不稳定结论）：

1. **评估集偏小**：可评估用户仅约 4,066 人（数据稀疏的客观结果），指标存在统计波动，解读以"是否显著优于 baseline"为准。
2. **HGB 判别力的可泛化比例本身不稳定**：5 次物品切分复核得到 67.5%/66.6%/58.3%/99.6%/49.3%，均值 68.3%、区间 49.3%~99.6%，跨度达 50.2 个百分点——不能用单点值引用（[`generalization_multi_split.md`](reports/generalization_multi_split.md)）。
3. **重排相关性微升的来源存疑**：valid 上重排后 Recall@10 不降反升 3.25%，原判定"无法判定"；bootstrap 子集检验显示占多数的"无并列用户"组差值 95%CI 跨 0，故收敛为"**倾向于**主要来自边界并列噪声"（非"证明"）。test 上该方向已转为符合预期的"微降"。相关性提升**不作为重排收益宣称**。
4. **hard negative 实验失败**：尝试按热度分桶剥离物品质量偏差以隔离"个性化剩多少"，但长尾分布导致分桶方法失效（正样本全落入唯一大跨度桶），未达成目标（[`hard_negative_exp.md`](reports/hard_negative_exp.md)）。
5. **冷启动物品导致结构性 Recall 低估**：ground truth 中一部分物品从未出现在 train，任何方法都不可能命中；valid 期占比 17.93%，test 期占比 33.00%。
6. **同商品多 ID 导致 Recall 结构性低估**：数据集中同一商品常被记录为多个 `product_id`，评估严格按 ID 匹配不做归一化，各方法一视同仁但绝对值偏低。
7. **物品过滤导致零候选用户**：约 14.3%（全体 train 用户口径）/约 0.6%~0.7%（可评估用户子集口径）拿不到 ItemCF 候选，评估阶段不做兜底。
8. **lightgbm/xgboost 未安装**：排序器接口支持四种，但环境中仅 logistic 与 HGB 实际运行过。
9. **召回参数有已知但未采纳的改进空间**：消融显示提高共现过滤阈值或去掉相似度归一化均可推高候选池天花板（最高至 0.1662），但为保持 test 评估有效性本版未采纳（方案A：只分析不改配置），留作后续版本参考（[`recall_ablation.md`](reports/recall_ablation.md)）。
10. **`item_helpfulness_ratio` 方向反直觉未获解释**：正样本均值 0.4207 低于负样本均值 0.5979，与直觉相反，诊断报告如实标注为存疑点，未强行归因。

完整 15 条局限见 [`reports/project_summary.md`](reports/project_summary.md) 第六节。

---

## 复现步骤

**环境**：Python 3.10（本项目开发环境为 3.10.7），纯 CPU，无需 GPU。

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows；Linux/Mac 用 source .venv/bin/activate
pip install -r requirements.txt   # 29 个依赖，均已锁定精确版本
```

**数据获取**：原始数据 `data/reviews_fact10.csv`（约 288MB，精确 301,463,255 字节）**未包含在本仓库中**——超出 GitHub 单文件 100MB 限制，且已在 `.gitignore` 中排除。数据来源为 Amazon Fine Food Reviews 评论数据集；请自行获取后放置于 `data/reviews_fact10.csv`。

**中间产物**：`artifacts/` 目录同样未包含在仓库中（同样超出 100MB 限制，且可由脚本一键重新生成），仅保留 `.gitkeep` 维持目录结构。

**运行方式**（任选其一）：

一键编排（推荐）：
```bash
python scripts/run_pipeline.py --period valid   # 6a：先在 valid 上验证全链路
python scripts/run_pipeline.py --period test    # 6b：test，仅在你自己复现时执行一次
```

或手动按阶段执行（`run_pipeline.py` 内部即是按此顺序调用，`run_eval.py` 为独立的阶段3评估脚本、不接受 `--period`、单次运行同时输出 valid+test 两期结果，不在编排脚本调用范围内）：
```bash
python scripts/build_dataset.py
python scripts/run_recall.py
python scripts/check_recall_sanity.py   # 只读校验，不产出文件
python scripts/run_eval.py              # 阶段3，独立评估，产出 recall_eval.md
python scripts/build_features.py
python scripts/train_ranker.py --period valid   # 或 test
python scripts/run_rerank.py --period valid     # 或 test
```

---

## 项目结构

```
Recsys/
├── docs/SPEC.md          # 完整规格 + 决策演进史（v1.1→v1.18）
├── CLAUDE.md              # 协作铁律
├── config.yaml            # 全部超参与路径，代码不硬编码
├── requirements.txt       # 29 个依赖，已锁版本
├── LICENSE                # MIT
├── src/                   # 核心算法实现（8 个模块）
├── scripts/                # 20 个可执行脚本，见下表
├── artifacts/              # 中间产物（不进仓库，可重新生成）
├── data/                   # 原始数据（不进仓库，需自行放置）
└── reports/                 # 21 份评估/诊断报告 + 项目整合分析报告
```

**`src/` 模块**：`data.py`（数据管道）、`itemcf.py`（ItemCF+热门baseline，全程稀疏矩阵）、`evaluate.py`（召回评估）、`features.py`（防穿越特征构造）、`sampling.py`（排序正负样本构造）、`ranking.py`（可配置排序器接口）、`rerank.py`（MMR+TF-IDF）、`svd_baseline.py`（SVD对比baseline）。

**脚本索引**——区分"最终链路"（构成 6b 官方结果）与"探索性/诊断性"（保留作完整审计留痕，含失败实验，不建议删除）：

| 最终链路（8个） | 对应阶段 |
|---|---|
| `build_dataset.py` | 1 数据管道 |
| `run_recall.py` | 2 ItemCF召回+热门baseline |
| `check_recall_sanity.py` | 2 只读校验 |
| `run_eval.py` | 3 召回评估 → `recall_eval.md` |
| `build_features.py` | 4a 排序特征构造 |
| `train_ranker.py` | 4b 排序训练+评估 → `ranking_eval.md` |
| `run_rerank.py` | 5 重排评估 → `rerank_eval.md` |
| `run_pipeline.py` | 6 编排脚本（含 `--period valid\|test`） |

| 探索性/诊断性（12个） | 产出报告 |
|---|---|
| `explore_raw_data.py` | 无（阶段1探索，纯打印） |
| `check_env.py` | 无（环境依赖检查） |
| `diagnose_auc.py` | `auc_diagnosis.md` |
| `fix_auc_leak.py`¹ | `auc_fix.md` |
| `combo_diagnosis.py` | `combo_diagnosis.md` |
| `hard_negative_experiment.py` | `hard_negative_exp.md`（**失败实验**） |
| `generalization_check.py` | `generalization_check.md` |
| `diagnose_rerank_ties.py` | `rerank_tie_diagnosis.md` |
| `layered_metrics.py` | `layered_metrics.md` |
| `bootstrap_ci.py` | `bootstrap_ci.md` |
| `generalization_multi_split.py` | `generalization_multi_split.md` |
| `recall_ablation.py` | `recall_ablation.md` |

¹ `fix_auc_leak.py` 在 Windows GBK 控制台运行到末尾打印报告正文中的 emoji 字符时会报 `UnicodeEncodeError`——**不影响 `auc_fix.md` 文件本身的正确写入**（报错发生在写入完成之后），如需复现该脚本请留意此已知问题。

**报告命名约定**：`*_eval.md` 为 valid 集结果，`*_eval_test.md` 为对应的 test 集结果（如 `ranking_eval.md`/`ranking_eval_test.md`、`rerank_eval.md`/`rerank_eval_test.md`）；`pipeline_valid_check.md`/`pipeline_test_check.md` 同理。

---

## License

[MIT](LICENSE)
