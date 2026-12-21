# -*- coding: utf-8 -*-
"""exp_cost_arithmetic.py -- KA3（KBS R1 评审 R7）：用途—成本兑换算术的输入量。
协议（先于运行定稿）：
  问题   稿件有 GPU 时账与阅读成本，但没有合成"每正确三元组的总成本"，也没有与直接标注比较的成立条件。
  输入   全部为已入稿数字（来自 fact_extra 工件）：批次 2 的 24 视图 GPU 时（30.94 h / 100 篇）、
         CAFE 默认工作点保留/正确数（1,804 / 520）、宽工作点（3,172 / 691）、裸抽取器（4,745 / 673）、
         每篇金标数（3,481 / 100 = 34.8）。
  量     每正确三元组的机器成本（GPU 分钟）；阅读成本（readings/correct）；
         成立条件不等式的系数：CAFE 路线更省 ⟺ kept·t_r + m_gpu < T_doc · (kept / gold_covered) 的变形。
         这里把它写成"每正确三元组"口径：c_cafe = r·t_r + g，c_annotate = T_doc / (gold per doc)，
         其中 g = GPU 分钟 / 正确数，r = readings / 正确数。
  判读   只陈述。给出不等式在 (t_r, T_doc) 平面上的分界线，并明确哪些项有测量、哪些是未知量。
         **不预设结论**：若在合理参数下不等式不成立，如实输出。
  不做   不做实验；不改工件。
输出   paper/fact_extra/cost_arithmetic_inputs.json
Run: python -I src/exp_cost_arithmetic.py
"""
import json, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "paper" / "fact_extra"

pc2 = json.load(open(OUT / "holdout_perdoc_counts.json", encoding="utf-8"))["systems"]


def kept_correct(sysname):
    s = pc2[sysname]
    tp, fp = sum(s["tp"]), sum(s["fp"])
    return {"kept": int(tp + fp), "correct": int(tp)}


rec = json.load(open(OUT / "recall_operating_points.json", encoding="utf-8"))["sets"]["rdhold2"]
dep = json.load(open(OUT / "deploy100_comparator.json", encoding="utf-8"))["systems"]
gpu_total_h, n_docs, gold_triples = 30.94, 100, 3481          # 批次 2：24 视图 30.94 h（稿 31）；金标 3,481
gpu_min_per_doc = gpu_total_h * 60 / n_docs

points = {
    "CAFE default (gold entities)": kept_correct("frozen rule (+mirror)"),
    "CAFE wide (a=0.30, kappa=3)": {"kept": rec["wide (a=0.30, kappa=3)"]["kept"], "correct": rec["wide (a=0.30, kappa=3)"]["correct"]},
    "extractor alone (GLiDRE@0.3)": kept_correct("GLiDRE@0.3 (B1)"),
    "CAFE default (deployment, NER)": {"kept": dep["frozen rule (+mirror)"]["kept"], "correct": dep["frozen rule (+mirror)"]["correct"]},
    "extractor alone (deployment, NER)": {"kept": dep["GLiDRE@0.3 (B1)"]["kept"], "correct": dep["GLiDRE@0.3 (B1)"]["correct"]},
}
res = {"note": "post-hoc arithmetic on already-reported numbers; gold-entity rows use batch 2 (100 docs, 3,481 gold); "
               "deployment rows use the 100-doc predicted-entity measurement; extractor-alone kept count derived from P/R",
       "gpu_minutes_per_doc": round(gpu_min_per_doc, 2), "gold_per_doc": round(gold_triples / n_docs, 2),
       "points": {}}
for name, v in points.items():
    r = v["kept"] / v["correct"]
    g = gpu_min_per_doc * n_docs / v["correct"]       # 全部机器成本摊到该工作点的正确三元组上
    res["points"][name] = {"kept": v["kept"], "correct": v["correct"], "readings_per_correct": round(r, 2),
                           "gpu_minutes_per_correct": round(g, 2),
                           "correct_per_doc": round(v["correct"] / n_docs, 2),
                           "gold_coverage": round(v["correct"] / gold_triples, 4)}
    print("%-38s kept %5d correct %4d | readings/correct %5.2f | GPU-min/correct %6.2f | correct/doc %5.2f | gold covered %.1f%%"
          % (name, v["kept"], v["correct"], r, g, v["correct"] / n_docs, 100 * v["correct"] / gold_triples))

# 成立条件：每正确三元组成本 c_cafe = r·t_r + g  <  c_annot = T_doc / gold_per_doc
#   等价于 t_r < (T_doc / gold_per_doc - g) / r 。给出若干 T_doc 下的 t_r 上限（分钟）。
c_annot_per_triple = {T: round(T / (gold_triples / n_docs), 2) for T in (30, 60, 120, 180)}   # T_doc 分钟/篇
res["annotation_cost_per_triple_at_T_doc"] = c_annot_per_triple
res["break_even_reading_time_min"] = {}
for name, v in res["points"].items():
    row = {}
    for T, c_a in c_annot_per_triple.items():
        rhs = (c_a - v["gpu_minutes_per_correct"]) / v["readings_per_correct"]
        row["T_doc=%d" % T] = round(rhs, 2)
    res["break_even_reading_time_min"][name] = row
print("\n每正确三元组的直接标注成本 c_annot = T_doc / 34.8：", c_annot_per_triple)
print("CAFE 更省 ⟺ t_r < (c_annot - GPU-min/correct) / readings-per-correct  （t_r = 一次阅读的分钟数）")
for name, row in res["break_even_reading_time_min"].items():
    print("  %-38s %s" % (name, row))
json.dump(res, open(OUT / "cost_arithmetic_inputs.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nwritten", OUT / "cost_arithmetic_inputs.json")
