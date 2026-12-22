# -*- coding: utf-8 -*-
r"""exp_k4_deploy_envelope.py -- KBS 第四轮评审 S6：部署形态两半各自的 readings-per-correct
（post hoc，零 GPU；2026-12-22）。readings per correct = kept / correct = 1 / P（kept 内按分数序全读）。
系统：冻结规则（+mirror）与默认阈值裸抽取器 GLiDRE@0.3（B1）。
门：合并口径逐位复现稿件已印的 3.7（CAFE，1/0.273）与 6.6（B1，1/0.152）；两半 P 复现 deploy100_halves.json。
输出 paper/fact_extra/deploy_envelope_halves.json
Run: python -I src/exp_k4_deploy_envelope.py   （纯标准库）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
FACT = P2 / "paper" / "fact_extra"

halves = json.load(open(FACT / "deploy100_halves.json", encoding="utf-8"))["halves"]
out = {"note": "post hoc (KBS round-4 S6); readings per correct = 1 / precision of the kept pool (whole-pool reading)",
       "systems": {}}
for sysname, key in (("frozen rule (+mirror)", "cafe"), ("GLiDRE@0.3 (B1)", "plain_extractor")):
    out["systems"][key] = {}
    for half in ("first50", "second50", "all100"):
        p = halves[half][sysname]["P"]
        out["systems"][key][half] = {"precision": p, "readings_per_correct": 1.0 / p}

# ---- 门：合并口径的显示值复现稿件已印的 "about 3.7"（CAFE）与 "6.6"（B1）----
assert round(out["systems"]["cafe"]["all100"]["readings_per_correct"], 1) == 3.7
assert round(out["systems"]["plain_extractor"]["all100"]["readings_per_correct"], 1) == 6.6
for half in ("first50", "second50", "all100"):
    for key, sysname in (("cafe", "frozen rule (+mirror)"), ("plain_extractor", "GLiDRE@0.3 (B1)")):
        assert abs(out["systems"][key][half]["precision"] - halves[half][sysname]["P"]) < 1e-12

(FACT / "deploy_envelope_halves.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
for key in ("cafe", "plain_extractor"):
    s = out["systems"][key]
    print("%-16s readings/correct: first50 %.2f | second50 %.2f | all100 %.2f" % (
        key, s["first50"]["readings_per_correct"], s["second50"]["readings_per_correct"], s["all100"]["readings_per_correct"]))
print("written deploy_envelope_halves.json")
