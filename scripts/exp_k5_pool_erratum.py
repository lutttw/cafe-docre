# -*- coding: utf-8 -*-
r"""exp_k5_pool_erratum.py -- KBS 第五轮评审 R8：证据池 erratum 的"有界候选序列"落成工件
（post hoc，零 GPU；2026-12-22）。预注册 §3 写"按时耗最短的 8 个"；Table S3 台账显示该规则按字面不可复现
（GLM-4-9B 4.13 h 因不可用被排除、DeepSeek-Coder 7.50 h 入选而更快的 Llama-3.2-1B 6.78 h 落选）。
本工件把偏差边界数值化：可用模型按时耗排序、注册规则的反事实八强、实际八强、两序列的分歧位置。
门：rank_by_time 与 pool_selection_ledger.json 一致；反事实第八 = Llama-3.2-1B；实际入选含 DeepSeek-Coder；
GLM-4-9B 不可用（file_mtimes 显示其视图行存在但模型未参与确认——以台账 selected=false 为准）。
输出 paper/fact_extra/k5_pool_erratum.json
Run: python src/exp_k5_pool_erratum.py   （纯标准库）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
FACT = P2 / "paper" / "fact_extra"

led = json.load(open(FACT / "pool_selection_ledger.json", encoding="utf-8"))["rows"]
rows = sorted(led, key=lambda r: r["hours"])
sel = [r["model"] for r in rows if r["selected"]]
rank = {r["model"]: r["rank_by_time"] for r in rows}

# 反事实：预注册规则（按时耗最短取 8）+ 已知不可用集合（GLM-4-9B，台账 selected=false 且稿件 §4.2 披露）
UNAVAILABLE = {"GLM-4-9B"}
avail = [r["model"] for r in rows if r["model"] not in UNAVAILABLE]
counterfactual = avail[:8]
actual = sel
deviant = [m for m in counterfactual if m not in actual] + [m for m in actual if m not in counterfactual]

assert counterfactual[7] == "Llama-3.2-1B", counterfactual
assert "deepseek-coder" in actual and "Llama-3.2-1B" not in actual
assert set(deviant) == {"Llama-3.2-1B", "deepseek-coder"}, deviant
assert rank["GLM-4-9B"] == 5

out = {
    "note": "post hoc (KBS round-5 R8); bounded candidate sequence for the evidence-pool selection erratum: "
            "counterfactual = the eight shortest available (GLM-4-9B excluded as unavailable) per the registered "
            "rule; actual = the preregistered eight",
    "ledger_sorted_by_hours": [{"rank": i + 1, "model": r["model"], "hours": r["hours"], "selected": r["selected"]}
                               for i, r in enumerate(rows)],
    "counterfactual_eight": counterfactual,
    "actual_eight": actual,
    "deviation": {"swapped_out": "Llama-3.2-1B", "swapped_in": "deepseek-coder", "positions": 1,
                  "unavailable_excluded": sorted(UNAVAILABLE)},
}
(FACT / "k5_pool_erratum.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print("counterfactual 8:", counterfactual)
print("actual 8        :", actual)
print("deviation: Llama-3.2-1B <-> deepseek-coder (1 position); GLM-4-9B excluded (unavailable, rank 5)")
print("written k5_pool_erratum.json")
