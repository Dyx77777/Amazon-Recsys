# 阶段4 组合层诊断报告 (只诊断, 不改代码/不调参/不改产物)

**运行标识**（本报告全部数字均来自此单次执行，同一 train_fit/holdout 切分贯穿全篇）：
`scripts/combo_diagnosis.py (seed=42, holdout_frac=0.2, excluded_features=['item_helpfulness_ratio'])`

train_fit=6500 行, holdout=1625 行。特征：已排除 item_helpfulness_ratio （config `ranking.excluded_features`）后剩余 8 个：`['user_hist_count', 'user_avg_score', 'user_score_var', 'item_hist_count', 'item_avg_score', 'item_score_var', 'itemcf_score', 'itemcf_rank']`。复现基线：hgb 全特征 holdout AUC = **0.9534**（对照 auc_fix.md 的 0.9534，同一切分逻辑下应一致或极接近）。

## 一、hgb 学到了什么

### 1. Permutation importance（方法：permutation importance (delta AUC)，holdout 上打乱单特征看 AUC 跌幅）

| 排名 | 特征 | 重要性 (ΔAUC) |
|---|---|---|
| 1 | item_hist_count | 0.258033 |
| 2 | item_score_var | 0.157989 |
| 3 | item_avg_score | 0.049499 |
| 4 | itemcf_rank | 0.015240 |
| 5 | itemcf_score | 0.014467 |
| 6 | user_hist_count | 0.007801 |
| 7 | user_avg_score | 0.007008 |
| 8 | user_score_var | 0.006088 |

### 2. 逐步累加特征实验 (按上表重要性降序, 每步重训 hgb)

| 特征数 | 本步新增特征 | 累计特征集 | AUC | PR-AUC |
|---|---|---|---|---|
| 1 | item_hist_count | `['item_hist_count']` | 0.9342 | 0.7316 |
| 2 | item_score_var | `['item_hist_count', 'item_score_var']` | 0.9403 | 0.7659 |
| 3 | item_avg_score | `['item_hist_count', 'item_score_var', 'item_avg_score']` | 0.9420 | 0.7649 |
| 4 | itemcf_rank | `['item_hist_count', 'item_score_var', 'item_avg_score', 'itemcf_rank']` | 0.9402 | 0.7784 |
| 5 | itemcf_score | `['item_hist_count', 'item_score_var', 'item_avg_score', 'itemcf_rank', 'itemcf_score']` | 0.9500 | 0.8411 |
| 6 | user_hist_count | `['item_hist_count', 'item_score_var', 'item_avg_score', 'itemcf_rank', 'itemcf_score', 'user_hist_count']` | 0.9505 | 0.8486 |
| 7 | user_avg_score | `['item_hist_count', 'item_score_var', 'item_avg_score', 'itemcf_rank', 'itemcf_score', 'user_hist_count', 'user_avg_score']` | 0.9527 | 0.8480 |
| 8 | user_score_var | `['item_hist_count', 'item_score_var', 'item_avg_score', 'itemcf_rank', 'itemcf_score', 'user_hist_count', 'user_avg_score', 'user_score_var']` | 0.9534 | 0.8500 |

**最大单步跳变**：加入 `itemcf_score` 时，AUC 从 0.9402 跳到 0.9500（+0.0098）。

## 二、两两组合扫描 (C(8,2)=28 对, 降序)

判定：单对 AUC ≥ 0.85 视为高度疑似关键组合。本轮 ≥0.85 的组合数：**18 / 28**。

| 特征对 | AUC | PR-AUC |
|---|---|---|
| (item_hist_count, item_score_var) | 0.9403 ⚠️ | 0.7659 |
| (item_hist_count, item_avg_score) | 0.9398 ⚠️ | 0.7608 |
| (item_avg_score, item_score_var) | 0.9397 ⚠️ | 0.7576 |
| (item_avg_score, itemcf_score) | 0.9379 ⚠️ | 0.8292 |
| (item_score_var, itemcf_score) | 0.9374 ⚠️ | 0.8307 |
| (user_score_var, item_avg_score) | 0.9370 ⚠️ | 0.7552 |
| (user_avg_score, item_hist_count) | 0.9368 ⚠️ | 0.7466 |
| (item_hist_count, itemcf_score) | 0.9349 ⚠️ | 0.7905 |
| (item_avg_score, itemcf_rank) | 0.9345 ⚠️ | 0.7640 |
| (user_score_var, item_hist_count) | 0.9341 ⚠️ | 0.7574 |
| (user_avg_score, item_avg_score) | 0.9330 ⚠️ | 0.7561 |
| (user_score_var, item_score_var) | 0.9330 ⚠️ | 0.7423 |
| (item_score_var, itemcf_rank) | 0.9327 ⚠️ | 0.7711 |
| (item_hist_count, itemcf_rank) | 0.9322 ⚠️ | 0.7498 |
| (user_avg_score, item_score_var) | 0.9296 ⚠️ | 0.7399 |
| (user_hist_count, item_hist_count) | 0.9293 ⚠️ | 0.7420 |
| (user_hist_count, item_avg_score) | 0.9292 ⚠️ | 0.7526 |
| (user_hist_count, item_score_var) | 0.9185 ⚠️ | 0.7400 |
| (user_avg_score, itemcf_score) | 0.7494 | 0.5231 |
| (user_score_var, itemcf_score) | 0.7349 | 0.5045 |
| (user_hist_count, itemcf_score) | 0.7236 | 0.4847 |
| (itemcf_score, itemcf_rank) | 0.7112 | 0.4662 |
| (user_score_var, itemcf_rank) | 0.6796 | 0.3953 |
| (user_avg_score, itemcf_rank) | 0.6673 | 0.3741 |
| (user_hist_count, itemcf_rank) | 0.6172 | 0.2731 |
| (user_hist_count, user_avg_score) | 0.2576 | 0.1293 |
| (user_hist_count, user_score_var) | 0.2387 | 0.1269 |
| (user_avg_score, user_score_var) | 0.2311 | 0.1265 |

**最强单对**：`(item_hist_count, item_score_var)`，AUC=0.9403（对照：8 特征全集 AUC=0.9534）。

**按“是否含物品级统计特征”分组**（item_hist_count / item_avg_score / item_score_var 三者之一）：
- 含 ≥1 个物品级统计特征的组合：18 对，AUC 均值=0.9339（区间 0.9185 ~ 0.9403）
- 不含物品级统计特征的组合（仅 itemcf_score/itemcf_rank/user_* 互相搭配）：10 对，AUC 均值=0.5611（区间 0.2311 ~ 0.7494）

两组均值差距 **0.3728**——是否至少含一个物品级统计特征，几乎完全决定了一对特征能不能冲到 0.85 以上（18 个“高度疑似”组合全部含物品级特征）。

**关键对照（定位“组合”假象的核心证据）**：`item_hist_count` 单独一个特征，用 **hgb** 训练，holdout AUC = **0.9342**；而 `reports/auc_fix.md` 用 **logistic** 对同一特征、同一切分做的单特征扫描给出的是 **0.6464**。同一个特征、同一份数据，换一个有非线性拟合能力的模型，AUC 从 0.6464 跳到 0.9342——本身就已经解释了全 8 特征 hgb AUC （0.9534）的绝大部分。此前“逐特征扫描全部 <0.65，因此泄漏必然在多特征组合层”这个推论本身有方法学漏洞：逐特征扫描用的是线性模型（logistic），线性模型测不出 hgb 能从单个特征里榨取的非线性/高分辨率信号——不是没有单特征信号，而是线性扫描这把尺子量不出来。

## 三、关键特征分布分析 + 采样痕迹检查

取 permutation importance 前 3 作为关键特征：`['item_hist_count', 'item_score_var', 'item_avg_score']`

| 特征 | 正样本 mean/p50/p90 | 负样本 mean/p50/p90 |
|---|---|---|
| item_hist_count | 99.5188/83.0000/123.0000 | 145.7820/135.0000/290.0000 |
| item_score_var | 1.1650/1.2635/1.5131 | 1.1111/1.0340/1.7364 |
| item_avg_score | 3.8430/3.6838/4.4786 | 3.9228/3.9080/4.4804 |

### 8 特征两两相关系数矩阵 (Pearson, 全量 8125 行)

```
                 user_hist_count  user_avg_score  user_score_var  item_hist_count  item_avg_score  item_score_var  itemcf_score  itemcf_rank
user_hist_count           1.0000         -0.0081          0.1482          -0.0224          0.0360         -0.0489        0.4863       0.0218
user_avg_score           -0.0081          1.0000         -0.4819          -0.0531          0.0424          0.0355       -0.1060      -0.0007
user_score_var            0.1482         -0.4819          1.0000           0.0422         -0.0118         -0.0428        0.1609       0.0176
item_hist_count          -0.0224         -0.0531          0.0422           1.0000         -0.2106          0.0577        0.3749      -0.5237
item_avg_score            0.0360          0.0424         -0.0118          -0.2106          1.0000         -0.7147       -0.0858       0.0512
item_score_var           -0.0489          0.0355         -0.0428           0.0577         -0.7147          1.0000       -0.0268      -0.0095
itemcf_score              0.4863         -0.1060          0.1609           0.3749         -0.0858         -0.0268        1.0000      -0.4508
itemcf_rank               0.0218         -0.0007          0.0176          -0.5237          0.0512         -0.0095       -0.4508       1.0000
```

### 物品级目标编码基线（检验是否为“物品身份”本身的基础率在起作用）

逐物品取其在 train_fit 中的历史正样本率（1093 个去重物品，train_fit 整体正样本率=0.2000），直接当作 holdout 的排序分数（holdout 中 217/1625 个物品在 train_fit 未出现过，填全局正样本率；train_fit 与 holdout 严格不重叠，此基线不使用任何 holdout 标签）：

- 仅用“物品历史正样本率”做分数，holdout AUC = **0.9351**
- 对照：hgb 全 8 特征 holdout AUC = **0.9534**

### 物品候选池广度 vs 物品正样本率

物品在本次样本（正+负共 8125 行）中出现的次数，代理“被多少个不同用户的 ItemCF 候选池覆盖”，与该物品自身正样本率的相关系数 = **0.0874**（出现次数分布：min=1, p50=1.0, p90=13.0, max=203）。

## 四、结论

**(a) 0.95 主要由哪个/哪几个特征造成？—— 已基本定位，且结论推翻了此前的“组合层”假说：**

- 不是“8 个弱特征非线性组合出强信号”。真凶是 **3 个纯物品级统计特征** (`item_hist_count`、`item_avg_score`、`item_score_var`) 本身单独就很强，只是此前用 **logistic** 做逐特征扫描（线性模型）测不出来。证据链：
  1. `item_hist_count` 单独用 **hgb** 训练，holdout AUC = **0.9342**（同一特征用 logistic 只有 0.6464，见 auc_fix.md）；
  2. permutation importance 中前 3 名清一色是物品级统计特征，合计贡献远超其余 5 个特征之和（0.258033 + 0.157989 + 0.049499 vs 其余 5 个合计 0.050605）；
  3. 逐步累加曲线：前 3 步（只加物品级特征）AUC 已到 0.9420，第 4-8 步（加入 itemcf_rank/score 和全部用户特征）总共只再贡献 +0.0115；
  4. 两两组合扫描中 18 个 ≥0.85 的组合，**每一个都至少含一个物品级统计特征**；不含物品级特征的组合（itemcf_score/rank 与 user_* 互搭）AUC 最高只有 0.7494，多数在 0.6 以下甚至更低（两个纯 user 特征互搭的组合 AUC 只有 0.23~0.26，接近或低于随机）。
- **结论**：`item_helpfulness_ratio` 之外，真正驱动 AUC≈0.95 的仍是**另外三个物品级统计特征**——和它被剔除前的角色是同一类问题（物品身份/物品质量的强判别力），只是这次不是靠单个特征的线性可分性暴露出来，而是需要非线性模型才看得见。

**(b) 更像“真实模式”还是“伪相关”？—— 证据指向第三种情况：不是用户-物品个性化信号，也不是此前定义下的采样泄漏，而是“物品身份记忆”，是否可泛化存疑：**

- **不是本项目此前定义的“采样伪相关”**（如旧版“是否在候选池”那种构造性泄漏）：物品级统计特征来自 train 期真实历史，计算上不含被预测样本自身、也不含 valid/test 信息（沿用阶段4a已核验的防穿越证据），机制上说不通“构造出来的假信号”。
- **但也不是真正的“用户-物品个性化”信号**：物品级目标编码基线——完全不用任何数值特征，只用“该物品在 train_fit 里的历史正样本率”查表打分——holdout AUC 就有 **0.9351**，几乎等于全 8 特征 hgb 的 0.9534（差距仅 0.0183）。也就是说：**不看任何用户信息，只凭“这是哪个物品”就能几乎复现整个模型的排序能力**。而 8 特征累加曲线里，3 个用户特征（user_hist_count/user_avg_score/user_score_var）合计只贡献 +0.0034 的 AUC——用户侧信息对最终 AUC 的边际贡献很小。
- **物品候选池广度不是解释变量**：物品在样本中出现次数（代理“被多少用户的候选池覆盖”）与该物品正样本率的相关系数只有 0.0874（接近零），排除了“广泛推荐的热门填充物品系统性拉低正样本率”这个具体机制。
- **判定**：这是一个**关于“物品”而非“用户-物品匹配”的强判别信号**——某些物品在被推荐后，无论推荐给谁，历史上被真实购买/评论的比例就是系统性地高于/低于其他物品。这本身可能是真实的物品质量/吸引力差异（合理），但**当前证据不足以判定它能否泛化到训练时未见过的新物品**：train_fit 里只有 1093 个去重物品（对应 6500 行，人均约 5.9 行/物品），物品覆盖面很窄，hgb 的精细分箱（`item_hist_count` 对多数中高热度物品接近唯一取值）很容易变成对训练集里这些具体物品的**记忆式查表**，而不是学到一个能泛化到新物品的连续函数关系。**无法仅凭本次诊断判定“真实模式”还是“记忆”——这两者需要一个当前实验区分不了的额外检验（见下）。**

**(c) 要彻底查清，预计还需多少工作量？**

- **“组合层泄漏”这个假说已被推翻，不需要再往这个方向排查**（两两扫描、累加曲线、物品目标编码三条证据相互印证，一致指向物品级统计特征本身，结论收敛，不模糊）。
- **但“是否可泛化”这一个问题还需 1 轮针对性实验**（轻量，非“需要重构采样”那种量级）：把当前按行随机切分的 train_fit/holdout 换成**按物品切分**（物品集合不相交地分给 train_fit 和 holdout），重新训练 hgb 评估 AUC。若按物品切分后 AUC 大幅下跌（跌回接近 itemcf_rank/score 那个量级，0.5~0.7 附近），就证实是“物品记忆”，物品级统计特征作为排序特征的价值需要打折扣看待；若仍然显著高于随机，则说明物品质量差异是可迁移的真实信号，只是当前按行切分的 holdout 评估把“物品记忆”和“真实泛化能力”混在了一起、互相掩盖，无法区分。
- 按你的要求，本次不做修复、不调参、不换切分方式重跑——如实报告到“已定位到物品级统计特征、泛化性未知”这一步，是否要做按物品切分的验证留给你决定。

