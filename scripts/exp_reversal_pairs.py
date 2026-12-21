# -*- coding: utf-8 -*-
"""exp_reversal_pairs.py -- gold 双向标注惯例 per 逆对/对称关系（入文用表）

复用 exp_reversal_class.py 已验证的 rev_of 逻辑；per-pair 分解。
Run: python -I src/exp_reversal_pairs.py
"""
import json, sys
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
RESULTS = Path(__file__).resolve().parent.parent / "results"

SYM = {"P26", "P3373", "P190"}
REV = {frozenset(("P22", "P40")), frozenset(("P25", "P40")),
       frozenset(("P1365", "P1366")), frozenset(("P1376", "P36")),
       frozenset(("P355", "P749")), frozenset(("P150", "P131")),
       frozenset(("P155", "P156")), frozenset(("P361", "P527"))}


def rev_of(t3):
    h, r, t = t3
    if r in SYM:
        return (t, r, h)
    for pair in REV:
        if r in pair:
            other = next(x for x in pair if x != r)
            return (t, other, h)
    return None


def class_key(t3):
    if t3[1] in SYM:
        return t3[1] + " (sym)"
    for pair in REV:
        if t3[1] in pair:
            other = next(x for x in pair if x != t3[1])
            return "P22/P25-P40" if {t3[1], other} == {"P22", "P40"} or {t3[1], other} == {"P25", "P40"} \
                else "/".join(sorted(pair))
    return "?"


g = defaultdict(lambda: [0, 0])
n_docs = 0
for line in open(RESULTS / "GLM-4-9B" / "redocred__fsm.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r.get("error"):
        continue
    n_docs += 1
    golds = {tuple(x[:3]) for x in (r.get("gold") or [])}
    for t3 in golds:
        rv = rev_of(t3)
        if rv is not None:
            k = class_key(t3)
            g[k][0] += 1
            if rv in golds:
                g[k][1] += 1

print(f"gold docs: {n_docs}")
print(f"{'relation pair':16s} {'gold cov':>8s} {'bidirectional':>13s} {'rate':>6s}")
tot_n = tot_f = 0
for k, (n, f) in sorted(g.items()):
    print(f"{k:16s} {n:8d} {f:13d} {f/n:6.2f}")
    tot_n += n; tot_f += f
print(f"{'TOTAL':16s} {tot_n:8d} {tot_f:13d} {tot_f/tot_n:6.2f}")

_out = Path(__file__).resolve().parent.parent / "paper" / "fact_extra"
_out.mkdir(exist_ok=True)
json.dump({"source": "exp_reversal_pairs.py (gold bidirectional convention, Re-DocRED dev 100 docs)",
           "pairs": {k: {"n": n, "f": f, "rate": f / n} for k, (n, f) in g.items()},
           "total_rate": tot_f / tot_n}, open(_out / "rev_pairs.json", "w", encoding="utf-8"), indent=1)
