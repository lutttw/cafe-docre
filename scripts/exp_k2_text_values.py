# -*- coding: utf-8 -*-
"""exp_k2_text_values.py -- KBS 第二轮评审修订里两句派生文字的取值落盘（post hoc；2026-12-22）
  * §6 盈亏平衡句的两个数：只按人工阅读时间计价时候选路线更便宜所对应的阅读时间上限——
    A / r，A = 每条金标的标注时间（T_doc = 30 / 180 分钟，每篇 34.81 条），r = 每条正确三元组的阅读量（批 2 金标实体：1,804 / 520）；
    一律从原始计数算，不从稿件印刷值二次舍入。
  * §6 部署取舍句：正确三元组减少的比例与条数（部署形态 100 篇：冻结规则 142 条、裸抽取器 159 条）。
输入 cost_arithmetic_inputs.json、deploy100_comparator.json；输出 paper/fact_extra/k2_text_values.json
Run: python -I src/exp_k2_text_values.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
FACT = P2 / "paper" / "fact_extra"
C = json.load(open(FACT / "cost_arithmetic_inputs.json", encoding="utf-8"))
g = C["points"]["CAFE default (gold entities)"]
r = g["kept"] / g["correct"]                         # readings per correct triple (raw counts)
A = C["annotation_cost_per_triple_at_T_doc"]
gpu = g["gpu_minutes_per_correct"]
DEP = json.load(open(FACT / "deploy100_comparator.json", encoding="utf-8"))["systems"]
c_cafe, c_bare = DEP["frozen rule (+mirror)"]["correct"], DEP["GLiDRE@0.3 (B1)"]["correct"]
out = {
    "source": "exp_k2_text_values.py (post hoc arithmetic on reported counts; no new measurement)",
    "readings_per_correct_triple": r,
    "annotation_minutes_per_triple": {k: v / r for k, v in A.items()},
    "break_even_reading_time_reviewer_time_only": {"T_doc=30": A["30"] / r, "T_doc=60": A["60"] / r,
                                                   "T_doc=120": A["120"] / r, "T_doc=180": A["180"] / r},
    "break_even_reading_time_same_clock": {"T_doc=30": (A["30"] - gpu) / r, "T_doc=60": (A["60"] - gpu) / r,
                                           "T_doc=120": (A["120"] - gpu) / r, "T_doc=180": (A["180"] - gpu) / r},
    "deployment_correct_cafe": c_cafe, "deployment_correct_bare_extractor": c_bare,
    "deployment_fewer_correct": c_bare - c_cafe,
    "deployment_fewer_correct_pct": 100 * (1 - c_cafe / c_bare),
    "deployment_reading_saving_pct": 100 * (1 - DEP["frozen rule (+mirror)"]["readings_per_correct"] / DEP["GLiDRE@0.3 (B1)"]["readings_per_correct"]),
}
# ---- §3.3 / §3.5 / 附录 M 的三个模型计数（稿件此前共用 "output" 一词）----
RESULTS = P2 / "results"
_pool = [row["model"] for row in json.load(open(FACT / "pool_selection_ledger.json", encoding="utf-8"))["rows"]]
with_output = []
for m in _pool:
    n = 0
    for line in open(RESULTS / m / "redocred__fsm.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("error") and r["doc"] < 100:
            n += len(r.get("pred_constrained") or [])
    if n > 0:
        with_output.append(m)
_rr = json.load(open(FACT / "rev_rates.json", encoding="utf-8"))["rows"]
out["dev_pool_model_counts"] = {
    "pool": len(_pool), "with_constrained_output_on_dev100": len(with_output),
    "with_computable_confidence": C and json.load(open(FACT / "paper_facts.json", encoding="utf-8"))["dev_confidence_auc"]["RD"]["n_with_output"],
    "with_predictions_on_mirrored_relations": sum(1 for r in _rr if r["rev_cov"] > 0)}
p = FACT / "k2_text_values.json"
json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"reviewer-time-only break-even: {out['break_even_reading_time_reviewer_time_only']['T_doc=30']:.4f} to "
      f"{out['break_even_reading_time_reviewer_time_only']['T_doc=180']:.4f} minutes")
print(f"deployment: {c_bare - c_cafe} fewer correct of {c_bare} = {out['deployment_fewer_correct_pct']:.2f}% "
      f"(reading saving {out['deployment_reading_saving_pct']:.2f}%)")
print(f"written {p}")
