# -*- coding: utf-8 -*-
r"""exp_k5_worked_example.py -- KBS 第五轮评审 R5：§1 worked example 归因句的漏报分解落成工件
（post hoc，零 GPU；2026-12-22）。方法：与处理编辑裁决脚本同一口径——作者自己的装载函数（docwise_lib.family 的
24 视图 + validate_holdout.CODE_OF 映射的抽取器候选），对开发集第 1 篇逐条分解 41 条漏报。
门（全部满足才写文件）：gold=51、kept=19、found=10、missed=41、views=24、extractor candidates=286；
分解 = 29 无任何来源 + 5 被视图提出但被规则拒绝 + 7 仅被抽取器打分。
输出 paper/fact_extra/k5_worked_example.json
Run: python -I src/exp_k5_worked_example.py   （要 numpy/docwise_lib，用 pytorch 环境）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2 / "src"))
import docwise_lib as DL        # noqa: E402
import validate_holdout as VH   # noqa: E402

FACT = P2 / "paper" / "fact_extra"
DOC = 1
SUB8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini", "Falcon3-7B", "deepseek-coder"]
ex = json.load(open(FACT / "example_material.json", encoding="utf-8"))
assert ex["doc"] == DOC and len(ex["gold"]) == 51
gold = [tuple(x) for x in ex["gold"]]

views = {}
for arm in ("fsm", "prompt-assertion", "few-shot"):
    for mdl, per in DL.family("redocred", arm, SUB8).items():
        if DOC in per:
            views[(arm, mdl)] = set(per[DOC])
assert len(views) == 24, len(views)
any_view = set().union(*views.values())

raw = json.load(open(P2 / "results" / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))[str(DOC)]
scored = {}
for h, t, rel, s in raw:
    code = VH.CODE_OF.get(rel, rel)
    scored[(h, code, t)] = max(s, scored.get((h, code, t), 0.0))
assert len(scored) == 286, len(scored)

kept = {tuple(r["x"]) for r in ex["rows"] if r.get("kept")}
assert len(kept) == 19
found = [g for g in gold if g in kept]
missed = [g for g in gold if g not in kept]
assert len(found) == 10 and len(missed) == 41

no_source = [g for g in missed if g not in any_view and g not in scored]
view_rejected = [g for g in missed if any(g in v for v in views.values())]
extractor_only = [g for g in missed if g not in any_view and g in scored]
assert len(no_source) == 29 and len(view_rejected) == 5 and len(extractor_only) == 7, (
    len(no_source), len(view_rejected), len(extractor_only))
assert len(no_source) + len(view_rejected) + len(extractor_only) == 41

out = {
    "note": "post hoc (KBS round-5 R5); attribution of the 41 missed gold triples on the worked development "
            "document, computed with the authors' own loaders (docwise_lib.family views + CODE_OF-mapped "
            "extractor candidates); gate-verified",
    "doc": DOC, "gold": 51, "kept": 19, "found": 10, "missed": 41,
    "views_loaded": len(views), "extractor_candidates": len(scored),
    "missed_no_source": len(no_source),
    "missed_view_proposed_rejected": len(view_rejected),
    "missed_extractor_only": len(extractor_only),
    "missed_proposed_any_view": len(missed) - len(no_source),
}
(FACT / "k5_worked_example.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({k: out[k] for k in ("gold", "kept", "found", "missed", "views_loaded", "extractor_candidates",
                                      "missed_no_source", "missed_view_proposed_rejected", "missed_extractor_only")}))
print("written k5_worked_example.json")
