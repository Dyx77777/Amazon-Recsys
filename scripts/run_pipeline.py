"""Stage 6a/6b: orchestration script. Calls the existing per-stage scripts in
sequence via subprocess and reads their already-written report artifacts to
assemble a three-stage comparison (pure ItemCF -> +ranking(hgb) ->
+rerank(MMR)). Does NOT reimplement any recall/ranking/rerank/evaluation
logic itself -- every number here is produced by the existing stage scripts;
this script only calls them in order and reads their output.

--period valid|test (default valid): forwarded to train_ranker.py/
run_rerank.py (the only two stages whose end-to-end evaluation target period
varies; data/recall/feature-building stages are period-independent). When
period=valid, this reproduces the existing 6a check byte-for-byte (same
report paths, same KNOWN_TARGETS cross-validation) -- this IS the "verify
the switch is clean on valid before touching test" step. When period=test,
there are no known targets to compare against (this is the first real look),
so the cross-validation step is skipped in favor of a plain, honest printout
of whatever the pipeline produces; report is written to a separate
reports/pipeline_test_check.md so reports/pipeline_valid_check.md (the
already-approved 6a artifact) is never overwritten.
"""
import argparse
import subprocess
import sys
import time

import yaml

CONFIG_PATH = "config.yaml"
REPORT_PATH_BY_PERIOD = {
    "valid": "reports/pipeline_valid_check.md",
    "test": "reports/pipeline_test_check.md",
}
RANKING_EVAL_PATH_BY_PERIOD = {
    "valid": "reports/ranking_eval.md",
    "test": "reports/ranking_eval_test.md",
}
RERANK_EVAL_PATH_BY_PERIOD = {
    "valid": "reports/rerank_eval.md",
    "test": "reports/rerank_eval_test.md",
}

# 无--period参数、或数据/召回/特征构造阶段：与评估目标期无关，原样调用
STAGES_NO_PERIOD = [
    ("数据管道 (阶段1)", "scripts/build_dataset.py"),
    ("ItemCF召回+热门baseline (阶段2)", "scripts/run_recall.py"),
    ("召回产物只读校验 (阶段2)", "scripts/check_recall_sanity.py"),
    ("排序特征构造 (阶段4a)", "scripts/build_features.py"),
]
# 这两步的端到端评估目标期随 --period 变化，需要转发这个参数
STAGES_WITH_PERIOD = [
    ("排序训练+端到端评估 (阶段4b)", "scripts/train_ranker.py"),
    ("重排MMR评估 (阶段5)", "scripts/run_rerank.py"),
]

# 已核对的官方 valid 数字（来自本对话历次核对通过的 ranking_eval.md / rerank_eval.md，
# 8特征版，方案B修复后）——只用于 period=valid 时的交叉验证，period=test 时没有
# "官方数字"可比对（这就是6b要产出的第一手结果），不做这个比对。
KNOWN_TARGETS = {
    "纯ItemCF 口径① Recall@10": 0.0142,
    "纯ItemCF 口径② Recall@10": 0.0141,
    "+排序(hgb) 口径① Recall@10": 0.1204,
    "+排序(hgb) 口径② Recall@10": 0.1197,
    "+重排(MMR λ=0.7) Recall@10": 0.1243,
    "+重排(MMR λ=0.7) NDCG@10": 0.1129,
    "+重排(MMR λ=0.7) ILD": 0.6103,
    "+重排(MMR λ=0.7) Coverage@10": 0.1512,
}


def fmt(x, digits=4):
    return "n/a" if x is None else f"{x:.{digits}f}"


def run_stage(name, path, extra_args=None):
    extra_args = extra_args or []
    print("=" * 60)
    print(f"调用: {name}  ({path} {' '.join(extra_args)})")
    print("=" * 60)
    t0 = time.time()
    result = subprocess.run([sys.executable, path, *extra_args], capture_output=True)
    dt = time.time() - t0
    stdout_text = result.stdout.decode("cp936", errors="replace")
    stderr_text = result.stderr.decode("cp936", errors="replace")
    print(f"退出码: {result.returncode}  耗时: {dt:.1f}s")
    if result.returncode != 0:
        print("!!! 报错，如实输出，停止编排，不跳过不绕过 !!!")
        print("--- stdout (末尾3000字符) ---")
        print(stdout_text[-3000:])
        print("--- stderr (末尾3000字符) ---")
        print(stderr_text[-3000:])
        raise SystemExit(f"{path} 失败，退出码 {result.returncode}")
    return dt, stdout_text


def parse_pipe_row(line):
    return [p.strip() for p in line.strip().strip("|").split("|")]


def find_row(text, method_prefix, k_str=None):
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = parse_pipe_row(line)
        if not cells:
            continue
        if cells[0] == method_prefix:
            if k_str is None or (len(cells) > 1 and cells[1] == k_str):
                return cells
    return None


def split_by_headers(text, header1, header2):
    """Scope text to the exact segment belonging to each markdown section
    header, instead of a raw substring search across the whole document.
    (原bug根因：text.find("口径②") 会命中§四开头说明段里提前出现的"口径②"
    字样，而不是"### 口径②"这个表格标题本身，导致截出的文本段仍夹带着
    前面完整的口径①表格。这里改为显式按"### 口径①"/"### 口径②"两个
    标题切分成互不重叠的两段，杜绝同类"关键词在别处提前出现"的定位错误。)"""
    i1 = text.find(header1)
    i2 = text.find(header2)
    if i1 < 0 or i2 < 0:
        raise ValueError(f"未找到预期的表格标题: {header1!r}(找到={i1>=0}) 或 {header2!r}(找到={i2>=0})")
    if i2 <= i1:
        raise ValueError(f"{header2!r} 出现在 {header1!r} 之前，文档结构与预期不符，拒绝盲目截取")
    seg1 = text[i1:i2]
    seg2 = text[i2:]
    return seg1, seg2


def extract_ranking_eval_numbers(text):
    """Reads reports/ranking_eval.md's already-written §四 tables. No
    recomputation -- pure text extraction of numbers the stage-4b script
    itself already produced and verified. Both 口径①/② are explicitly
    scoped to their own "### 口径①"/"### 口径②" section (see split_by_headers)
    so extraction never depends on incidental document ordering or on a
    keyword appearing earlier in prose text."""
    out = {}
    seg1, seg2 = split_by_headers(text, "### 口径①", "### 口径②")

    row = find_row(seg1, "排序前(纯ItemCF)", "10")
    if row:
        # 口径① row has 7 cells: 方法,K,n_users,Recall,HitRate,NDCG,Coverage
        out["纯ItemCF_口径①_Recall@10"] = float(row[3])
        out["纯ItemCF_口径①_n_users"] = int(row[2])
    row = find_row(seg1, "排序后(hgb)", "10")
    if row:
        out["hgb_口径①_Recall@10"] = float(row[3])
        out["hgb_口径①_NDCG@10"] = float(row[5])
        out["hgb_口径①_n_users"] = int(row[2])

    # 口径②表：方法,K,n_users,Recall,HitRate,NDCG (6 cells)
    row = find_row(seg2, "排序前(纯ItemCF)", "10")
    if row:
        out["纯ItemCF_口径②_Recall@10"] = float(row[3])
        out["纯ItemCF_口径②_n_users"] = int(row[2])
    row = find_row(seg2, "排序后(hgb)", "10")
    if row:
        out["hgb_口径②_Recall@10"] = float(row[3])
        out["hgb_口径②_n_users"] = int(row[2])
    return out


def extract_rerank_eval_numbers(text):
    """Reads reports/rerank_eval.md's already-written §二 tables (both 口径
    ①② sub-sections, same split_by_headers pattern as ranking_eval.md's
    extraction -- avoids the earlier discovered class of bug where a keyword
    appearing in prose before the real table header gets matched instead)."""
    out = {}
    seg1, seg2 = split_by_headers(text, "### 口径①", "### 口径②")

    row = find_row(seg1, "MMR λ=0.7 (默认)")
    if row:
        # 口径①: 方法,n_users,Recall@10,NDCG@10,Coverage@10,ILD
        out["MMR_口径①_n_users"] = int(row[1])
        out["MMR_口径①_Recall@10"] = float(row[2])
        out["MMR_口径①_NDCG@10"] = float(row[3])
        out["MMR_口径①_Coverage@10"] = float(row[4])
        out["MMR_口径①_ILD"] = float(row[5])

    row = find_row(seg2, "MMR λ=0.7 (默认)")
    if row:
        # 口径②: 方法,n_users,Recall@10,NDCG@10 (无Coverage/ILD)
        out["MMR_口径②_n_users"] = int(row[1])
        out["MMR_口径②_Recall@10"] = float(row[2])
        out["MMR_口径②_NDCG@10"] = float(row[3])
    return out


def extract_feature_line(stdout_text):
    for line in stdout_text.splitlines():
        if "特征列" in line and "已排除" in line:
            return line.strip()
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=["valid", "test"], default="valid",
                         help="端到端评估目标期，转发给 train_ranker.py/run_rerank.py")
    args = parser.parse_args()
    period = args.period
    report_path = REPORT_PATH_BY_PERIOD[period]
    ranking_eval_path = RANKING_EVAL_PATH_BY_PERIOD[period]
    rerank_eval_path = RERANK_EVAL_PATH_BY_PERIOD[period]

    t0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print(f"阶段6{'a' if period=='valid' else 'b'}：编排式 pipeline，评估目标期={period}"
          f"（CLAUDE.md 第10条 / SPEC §2.6）")
    print("=" * 60)
    print(f"seed: {config['seed']}")
    print(f"itemcf: {config['itemcf']}")
    print(f"ranking.ranker: {config['ranking']['ranker']}, "
          f"excluded_features: {config['ranking'].get('excluded_features', [])}")
    print(f"rerank.lambda_mmr: {config['rerank']['lambda_mmr']}, "
          f"top_k_candidates: {config['rerank']['top_k_candidates']}")
    print()
    print("调用链（按序，全部为已有分步脚本，本脚本不重新实现任何计算逻辑）：")
    for name, path in STAGES_NO_PERIOD:
        print(f"  - {name}: {path}")
    for name, path in STAGES_WITH_PERIOD:
        print(f"  - {name}: {path} --period {period}")

    stage_outputs = {}
    for name, path in STAGES_NO_PERIOD:
        dt, stdout_text = run_stage(name, path)
        stage_outputs[name] = stdout_text
    for name, path in STAGES_WITH_PERIOD:
        dt, stdout_text = run_stage(name, path, extra_args=["--period", period])
        stage_outputs[name] = stdout_text

    print()
    print("=" * 60)
    print("汇总：读取各阶段已生成的报告产物，提取三段式对照数字（纯文本提取，不重新计算）")
    print("=" * 60)
    with open(ranking_eval_path, "r", encoding="utf-8") as f:
        ranking_eval_text = f.read()
    with open(rerank_eval_path, "r", encoding="utf-8") as f:
        rerank_eval_text = f.read()

    ranking_numbers = extract_ranking_eval_numbers(ranking_eval_text)
    rerank_numbers = extract_rerank_eval_numbers(rerank_eval_text)
    print(f"从 {ranking_eval_path} 提取：")
    for k, v in ranking_numbers.items():
        print(f"  {k} = {v}")
    print(f"从 {rerank_eval_path} 提取：")
    for k, v in rerank_numbers.items():
        print(f"  {k} = {v}")

    print()
    print("=" * 60)
    print("特征数确认（从 train_ranker.py 本次真实运行的控制台输出中提取，非重新计算）")
    print("=" * 60)
    feature_line = extract_feature_line(stage_outputs["排序训练+端到端评估 (阶段4b)"])
    print(feature_line)
    is_8feat = feature_line is not None and "剩 8" in feature_line and "item_helpfulness_ratio" in feature_line

    three_stage = {
        "纯ItemCF 口径① Recall@10": ranking_numbers.get("纯ItemCF_口径①_Recall@10"),
        "纯ItemCF 口径② Recall@10": ranking_numbers.get("纯ItemCF_口径②_Recall@10"),
        "+排序(hgb) 口径① Recall@10": ranking_numbers.get("hgb_口径①_Recall@10"),
        "+排序(hgb) 口径② Recall@10": ranking_numbers.get("hgb_口径②_Recall@10"),
        "+重排(MMR λ=0.7) Recall@10": rerank_numbers.get("MMR_口径①_Recall@10"),
        "+重排(MMR λ=0.7) NDCG@10": rerank_numbers.get("MMR_口径①_NDCG@10"),
        "+重排(MMR λ=0.7) ILD": rerank_numbers.get("MMR_口径①_ILD"),
        "+重排(MMR λ=0.7) Coverage@10": rerank_numbers.get("MMR_口径①_Coverage@10"),
    }
    # 重排口径②是本次新加的能力（此前rerank_eval.md从未算过），没有"已核对的历史官方数字"
    # 可比对，单独列出、只如实报告数字，不纳入KNOWN_TARGETS一致性检查
    rerank_d2_new = {
        "+重排(MMR λ=0.7) 口径② Recall@10": rerank_numbers.get("MMR_口径②_Recall@10"),
        "+重排(MMR λ=0.7) 口径② NDCG@10": rerank_numbers.get("MMR_口径②_NDCG@10"),
    }

    consistency = None
    all_consistent = None
    if period == "valid":
        print()
        print("=" * 60)
        print("交叉验证：本次编排跑出的三段式数字 vs 已核对的官方 valid 数字")
        print("=" * 60)
        consistency = {}
        for key, target in KNOWN_TARGETS.items():
            actual = three_stage.get(key)
            match = (actual is not None) and (abs(actual - target) < 1e-9)
            consistency[key] = (actual, target, match)
            print(f"  {key}: 本次={fmt(actual)}  官方={fmt(target)}  {'一致' if match else '不一致 !!!'}")
        all_consistent = all(m for _, _, m in consistency.values())
    else:
        print()
        print("=" * 60)
        print("test 期：没有已核对的官方数字可比对——这是第一手结果，如实打印，不掩盖不美化")
        print("=" * 60)
        for key, val in three_stage.items():
            print(f"  {key}: {fmt(val)}")

    print()
    print("=" * 60)
    print("重排口径②（本次新增能力，无历史官方数字可比对，如实报告）")
    print("=" * 60)
    for key, val in rerank_d2_new.items():
        print(f"  {key}: {fmt(val)}")

    all_8feat = is_8feat

    print()
    print("=" * 60)
    print("生成报告")
    print("=" * 60)
    report = build_report(
        config, three_stage, consistency, all_consistent,
        feature_line, all_8feat, ranking_numbers, rerank_numbers, period, rerank_d2_new,
    )
    with open(report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"已写入: {report_path}")
    print(f"总耗时: {time.time() - t0:.1f}s")

    if period == "valid" and not all_consistent:
        print()
        print("!!! 存在不一致项，编排脚本可能有隐藏bug，不建议进入6b，请你判断 !!!")
    if not all_8feat:
        print()
        print("!!! 特征数确认异常，可能未正确应用 excluded_features，不建议进入6b !!!")


def build_report(
    config, three_stage, consistency, all_consistent,
    feature_line, all_8feat, ranking_numbers, rerank_numbers, period="valid",
    rerank_d2_new=None,
):
    rerank_d2_new = rerank_d2_new or {}
    lines = []
    if period == "test":
        lines.append("# 阶段6b 编排pipeline + test 最终评估（唯一一次）")
    else:
        lines.append("# 阶段6a 编排pipeline + valid 验证报告（不碰 test）")
    lines.append("")

    if period == "valid":
        lines.append("## 〇、历史修复说明（文本提取bug + 重排口径②缺口，均已解决）")
        lines.append("")
        lines.append(
            "**文本提取bug**：`extract_ranking_eval_numbers` 曾用 `text.find(\"口径②\")` 定位"
            "口径②表格，但\"口径②\"这个词在 `ranking_eval.md` 里出现两次——第一次在 §四 开头"
            "的说明段落（在口径①表格**之前**），第二次才是真正的\"### 口径②\"表格标题；"
            "`find()` 取第一次出现的位置，导致误抓口径①的行当成口径②数字。**`train_ranker.py`"
            "本身及其产出的报告全程无误**，问题只出在本编排脚本抠数字这一步。已修复为 "
            "`split_by_headers`，显式按 `### 口径①`/`### 口径②` 标题切成互不重叠的两段，"
            "`extract_rerank_eval_numbers` 也复用了同一模式。"
        )
        lines.append(
            "**重排口径②缺口**：`reports/rerank_eval.md` 此前只计算口径①（分母=有候选用户），"
            "未给重排阶段算口径②（分母=全部可评估用户、零候选记0），不满足 SPEC §2.6 对"
            "三段式全部双口径的要求。已在 `scripts/run_rerank.py` 补上（Coverage/ILD 概念上"
            "只对\"有候选用户\"有定义，不重复列为口径②）。"
        )
        lines.append("")

    lines.append(
        f"**运行标识**：`scripts/run_pipeline.py --period {period}`，按序调用阶段1/2/4a/4b/5的"
        "既有脚本（本脚本不重新实现任何计算逻辑，所有数字来自各脚本自身产出的报告文件）。"
        + ("全程只在 valid 上进行，未触碰 test（CLAUDE.md 第10条 / SPEC §2.6）。" if period == "valid"
           else "**本次评估目标期为 test，按 CLAUDE.md 第10条，只此一次，跑出的数字不因结果回调。**")
    )
    lines.append("")

    lines.append("## 一、调用链")
    lines.append("")
    for name, path in STAGES_NO_PERIOD:
        lines.append(f"1. **{name}** — `{path}`")
    for name, path in STAGES_WITH_PERIOD:
        lines.append(f"1. **{name}** — `{path} --period {period}`")
    lines.append("")
    lines.append(
        f"配置读取自 `config.yaml`：seed={config['seed']}；"
        f"itemcf={config['itemcf']}；"
        f"ranking.ranker={config['ranking']['ranker']}, "
        f"excluded_features={config['ranking'].get('excluded_features', [])}；"
        f"rerank.lambda_mmr={config['rerank']['lambda_mmr']}, "
        f"top_k_candidates={config['rerank']['top_k_candidates']}。"
    )
    lines.append("")

    lines.append(f"## 二、{period} 三段式对照（本次编排真实跑出）")
    lines.append("")
    lines.append("| 指标 | 本次编排数值 |")
    lines.append("|---|---|")
    for key, val in three_stage.items():
        lines.append(f"| {key} | {fmt(val)} |")
    lines.append("")
    lines.append("**重排口径②（本次新增能力，无历史官方数字可比对，如实报告数值）：**")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---|")
    for key, val in rerank_d2_new.items():
        lines.append(f"| {key} | {fmt(val)} |")
    lines.append("")

    if period == "valid":
        lines.append("## 三、交叉验证：与阶段4/5已核对官方数字逐项对照")
        lines.append("")
        lines.append("| 指标 | 本次编排数值 | 官方数值（阶段4/5已核对） | 判定 |")
        lines.append("|---|---|---|---|")
        for key, (actual, target, match) in consistency.items():
            lines.append(f"| {key} | {fmt(actual)} | {fmt(target)} | {'**一致**' if match else '**不一致 ⚠️**'} |")
        lines.append("")
        lines.append(
            f"**{len(consistency)} 项交叉验证，{'全部一致' if all_consistent else '存在不一致'}**。"
        )
        lines.append("")
    else:
        lines.append("## 三、交叉验证说明")
        lines.append("")
        lines.append(
            "**test 期没有已核对的\"官方数字\"可比对**——上面§二的三段式数字就是本项目端到端"
            "pipeline 在 test 上的第一手、也是唯一一次真实结果。本节不做（也不应该做）"
            "\"是否符合预期\"式的一致性判定，只如实呈现。"
        )
        lines.append("")

    lines.append("## 四、特征数确认")
    lines.append("")
    lines.append(f"从本次 `train_ranker.py` 真实运行的控制台输出中提取：\n\n```\n{feature_line}\n```\n")
    lines.append(
        f"{'✅ 确认为8特征、不含 item_helpfulness_ratio，正确应用了 excluded_features。' if all_8feat else '⚠️ 特征数确认异常，请人工核查。'}"
    )
    lines.append("")

    lines.append("## 五、判定")
    lines.append("")
    if period == "valid":
        if all_consistent and all_8feat:
            lines.append(
                "**判定：通过。** 本次编排脚本（含 `--period` 开关）从原始数据完整跑通 valid "
                "全链路，三段式（纯ItemCF/+排序/+重排）数字与阶段4/5已核对的官方数字逐项一致，"
                "特征数确认为8特征、正确排除了 `item_helpfulness_ratio`，未发现编排脚本自身"
                "引入的隐藏bug（含新加的 `--period` 开关本身）。**满足进入6b（test，唯一一次）"
                "的前置门槛。**"
            )
        else:
            lines.append(
                "**判定：不通过，存在需要排查的问题（见上方 ⚠️ 标注项）。** 按 CLAUDE.md 铁律，"
                "不掩盖、不强行进入6b，问题需先排查清楚。"
            )
    else:
        lines.append(
            "**本报告为 test 期最终结果的原始数字汇总，不做\"通过/不通过\"判定**"
            "（判定需要结合结果解读，留给 `reports/final_test_eval.md` 做）。特征数确认："
            f"{'✅ 8特征、不含item_helpfulness_ratio，与冻结清单一致。' if all_8feat else '⚠️ 异常，请人工核查。'}"
        )
    lines.append("")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
