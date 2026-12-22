# -*- coding: utf-8 -*-
r"""exp_k4_deploy_cost.py -- KBS 第四轮评审 R10：部署形态每正确三元组的机器成本改按部署运行自身台账
（post hoc，零 GPU；2026-12-22）。稿件 §6 的 13.1 GPU-min 是金标形态的每文档时耗（18.6 min/doc）除以
部署形态的每篇正确数（1.42）——跨了两次运行的表；本工件用部署运行自己的 wall_s 台账重算，并同式复算旧值。
门：Σwall_s 的小时数 = cost_extra_views.json 的 predicted_entity_regeneration.hours（25.44，2400 行无缺失）；
    正确数 = round(R × 3481) = 142（R 取 holdout_rdhold2p100_linked_result.json）；
    旧值复算 18.6/1.42 = 13.099。
输出 paper/fact_extra/deploy_cost_per_correct.json
Run: python -I src/exp_k4_deploy_cost.py   （纯标准库）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
RES = P2 / "results"
FACT = P2 / "paper" / "fact_extra"

tot = 0.0
rows = 0
files = 0
for f in sorted(RES.glob("*/rdhold2p50*.jsonl")):
    files += 1
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        w = json.loads(line).get("wall_s")
        if isinstance(w, (int, float)):
            tot += w
            rows += 1

hours = tot / 3600
ref = json.load(open(FACT / "cost_extra_views.json", encoding="utf-8"))["predicted_entity_regeneration"]
assert rows == ref["rows"] == 2400 and ref["rows_without_wall_s"] == 0, (rows, ref)
assert abs(hours - ref["hours"]) < 5e-3, (hours, ref["hours"])

lr = json.load(open(FACT / "holdout_rdhold2p100_linked_result.json", encoding="utf-8"))["systems"]["frozen rule (+mirror)"]
N_GOLD = 3481
correct = round(lr["R"] * N_GOLD)
assert correct == 142, correct
correct_per_doc = correct / 100
min_per_doc = hours / 100 * 60
per_correct = min_per_doc / correct_per_doc
old = 18.6 / 1.42
assert abs(old - 13.099) < 5e-3, old

out = {
    "note": "post hoc (KBS round-4 R10); deployment form metered on its own run (predicted-entity view regeneration); "
            "the manuscript's 13.1 divided gold-form minutes/doc by deployment correct/doc (cross-form mixture)",
    "deployment_wall_s_sum": tot, "rows": rows, "view_files": files,
    "gpu_hours": hours,
    "minutes_per_document": min_per_doc,
    "correct_per_document": correct_per_doc,
    "correct_total": correct,
    "gpu_minutes_per_correct_triple": per_correct,
    "old_cross_form_value": {"minutes_per_document": 18.6, "correct_per_document": 1.42, "value": old,
                             "note": "gold-form batch-2 metering divided by deployment yield; no longer used"},
}
(FACT / "deploy_cost_per_correct.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print("wall_s %.1f s over %d rows in %d files -> %.4f h = %.4f min/doc" % (tot, rows, files, hours, min_per_doc))
print("correct/doc %.4f -> GPU-min per correct triple %.4f (old cross-form %.4f)" % (correct_per_doc, per_correct, old))
print("written deploy_cost_per_correct.json")
