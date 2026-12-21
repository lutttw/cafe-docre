# -*- coding: utf-8 -*-
"""exp_reversal_class.py -- 方向一致性按关系类分解（SYM 对称 / REV 互逆）

关键问题：
1. gold 在 SYM 类的双向标注惯例是否接近 100%（对称事实标注者几乎总是双向标）？
   若是，模型在 SYM 上的单向预测就是纯错误信号 -> 免费过滤/增补信号。
2. fsm 臂在 SYM 上的双向率 vs gold 惯例：Reversal 盲区量化。
Run: python -I src/exp_reversal_class.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
RESULTS = Path(__file__).resolve().parent.parent / "results"

MODELS = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B",
          "Llama-3.2-1B", "Llama-3.2-3B", "Llama-3.1-8B",
          "Gemma3-1b", "Gemma3-4b", "Falcon3-1B", "Falcon3-3B", "Falcon3-7B",
          "Phi-4-mini", "deepseek-coder", "Qwen3-8B", "GLM-4-9B"]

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


def load(tag, arm="fsm"):
    p = RESULTS / tag / f"redocred__{arm}.jsonl"
    if not p.exists():
        return None
    per = []
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("error"):
            continue
        per.append(({tuple(x[:3]) for x in (r.get("pred_constrained") or [])},
                    {tuple(x[:3]) for x in (r.get("gold") or [])}))
    return per


def class_of(t3):
    if t3[1] in SYM:
        return "SYM"
    if any(t3[1] in pr for pr in REV):
        return "REV"
    return None


print("=== gold 双向标注惯例（per class, 全模型共用 gold）===")
ref = load("GLM-4-9B")
g = defaultdict(lambda: [0, 0])
for preds, golds in ref:
    for t3 in golds:
        c = class_of(t3)
        if c:
            g[c][0] += 1
            rv = rev_of(t3)
            if rv in golds:
                g[c][1] += 1
for c, (n, f) in sorted(g.items()):
    print(f"  gold {c}: cov={n} 双向率={f/n:.3f}")
# per SYM relation 细分
gs = defaultdict(lambda: [0, 0])
for preds, golds in ref:
    for t3 in golds:
        if t3[1] in SYM:
            gs[t3[1]][0] += 1
            if rev_of(t3) in golds:
                gs[t3[1]][1] += 1
for r, (n, f) in sorted(gs.items()):
    print(f"    {r}: cov={n} 双向率={f/n:.3f}")

print("\n=== fsm 臂 per class 双向率 ===")
ROWS = []
print(f"{'model':16s} | SYM cov/full/rate | REV cov/full/rate")
for tag in MODELS:
    d = load(tag)
    if not d:
        continue
    s = defaultdict(lambda: [0, 0]); v = defaultdict(lambda: [0, 0])
    for preds, golds in d:
        for t3 in preds:
            c = class_of(t3)
            tgt = s if c == "SYM" else (v if c == "REV" else None)
            if tgt is not None:
                tgt["cov"][0] += 1
                if rev_of(t3) in preds:
                    tgt["cov"][1] += 1
    sc = s["cov"]; vc = v["cov"]
    sr = sc[1]/sc[0] if sc[0] else float("nan")
    vr = vc[1]/vc[0] if vc[0] else float("nan")
    ROWS.append({"model": tag, "sym_rate": sr, "rev_rate": vr, "sym_cov": sc[0], "rev_cov": vc[0], "rev_full": vc[1]})
    print(f"{tag:16s} | {sc[0]:5d} {sc[1]:5d} {sr:5.3f} | {vc[0]:5d} {vc[1]:5d} {vr:5.3f}")

# SYM 关系上的错误分析：SYM pred 中单向 triple 有多少其实 gold 只标了单向？
print("\n=== SYM 单向预测的命中分析（合并 16 模型）===")
hit = Counter(); miss = Counter()
for tag in MODELS:
    d = load(tag)
    if not d:
        continue
    for preds, golds in d:
        for t3 in preds:
            if t3[1] in SYM:
                rv = rev_of(t3)
                if rv not in preds:      # 单向
                    if t3 in golds or rv in golds:
                        hit[(t3[1], "t3_in_gold" if t3 in golds else "rev_in_gold")] += 1
                    else:
                        miss[t3[1]] += 1
print("  单向 SYM pred 中 gold 命中:", dict(hit))
print("  单向 SYM pred 中 gold 未命中(纯FP):", dict(miss))

_out = Path(__file__).resolve().parent.parent / "paper" / "fact_extra"
_out.mkdir(exist_ok=True)
json.dump({"source": "exp_reversal_class.py (bidirectional rate of predicted triples, fsm arm, Re-DocRED)",
           "rows": ROWS}, open(_out / "rev_rates.json", "w", encoding="utf-8"), indent=1)
