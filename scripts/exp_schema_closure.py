# -*- coding: utf-8 -*-
"""exp_schema_closure.py -- schema 蕴含闭包探针（开发集 100 篇，文档内口径，纯 CPU）。

动机：exp_cafe_headroom.py 显示 62% 的漏报"谁都没提出"，其中 P131 located in / P17 country /
P150 contains 三类占近一半。这些关系之间有确定性蕴含（A 在 B，B 在 C，则 A 在 C），与镜像增补同类：
不看金标、不调参数、只依赖 schema 语义。本探针逐条规则量：由 CAFE 输出做前提能推出多少新三元组、
其中多少是金标、合并后 F1 变多少。只做诊断，不采纳。
Run: python -I src/exp_schema_closure.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explore_harness as H  # noqa: E402
import exp_cafe_headroom as HR  # noqa: E402  (rule_masks / mirror / cnt / f1)

# (premise relation on A->B, premise relation on B->C, conclusion relation on A->C)
CHAIN = [
    ("P131", "P131", "P131", "in district, district in city"),
    ("P131", "P17", "P17", "in place, place in country"),
    ("P131", "P36", "P17", "in capital city of country"),
    ("P131", "P1376", "P17", "in capital city of country"),
    ("P131", "P30", "P30", "in place, place on continent"),
    ("P17", "P30", "P30", "in country, country on continent"),
    ("P17", "P131", "P17", "in country, country located in region"),
    ("P150", "P150", "P150", "contains district, district contains place"),
    ("P17", "P150", "P150", "country contains district, district contains place"),
    ("P36", "P150", "P150", "capital of country containing district"),
    ("P159", "P131", "P159", "HQ in district, district in city"),
    ("P159", "P17", "P159", "HQ in place, place in country"),
    ("P19", "P131", "P19", "born in district, district in city"),
    ("P19", "P17", "P17", "born in place, place in country"),
    ("P20", "P131", "P20", "died in district, district in city"),
    ("P20", "P17", "P17", "died in place, place in country"),
    ("P551", "P131", "P551", "lives in district, district in city"),
    ("P551", "P17", "P17", "lives in place, place in country"),
    ("P937", "P131", "P937", "works in district, district in city"),
    ("P937", "P17", "P17", "works in place, place in country"),
    ("P108", "P159", "P937", "employed by org, HQ location"),
    ("P155", "P155", "P155", "follows chain"),
    ("P156", "P156", "P156", "followed-by chain"),
    ("P361", "P361", "P361", "part of chain"),
    ("P527", "P527", "P527", "has-part chain"),
    ("P361", "P495", "P495", "part of work, work origin"),
    ("P527", "P495", "P495", "contains work, work origin"),
]
# same-parent sibling: (A r X) and (C r X) -> (A P3373 C) and (C P3373 A)
SIB = {"P22": "same father", "P25": "same mother"}
# co-parent via spouse: (A father/mother C) and (A spouse B) -> (B mother/father C)
CO = {"P22": "P25", "P25": "P22"}


def entail(P, valid, chain=CHAIN):
    """one pass of the rules; returns {rule name: set(new triples)} (triples not already in P)"""
    by_head, by_parent = defaultdict(list), defaultdict(list)
    for d, h, r, t in P:
        by_head[(d, h)].append((d, h, r, t))
        if r in SIB:
            by_parent[(d, t)].append((h, r))            # parent t -> (child, parent relation)
    out = defaultdict(set)
    for d, h, r1, b in P:
        for d2, b2, r2, c in by_head[(d, b)]:           # (h r1 b) and (b r2 c) -> (h r3 c)
            if h == c:
                continue
            for p, q, r3, name in chain:
                if r1 == p and r2 == q and r3 in valid:
                    y = (d, h, r3, c)
                    if y not in P:
                        out[name].add(y)
    for (d, x), kids in by_parent.items():              # same father / same mother -> siblings
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                (a, ra), (c, rc) = kids[i], kids[j]
                if a != c and ra == rc:
                    for y in ((d, a, "P3373", c), (d, c, "P3373", a)):
                        if y not in P:
                            out[SIB[ra]].add(y)
    for d, h, r1, b in P:                               # (A parent C) and (A spouse B) -> (B other parent C)
        if r1 in CO:
            for d2, h2, r2, b2 in by_head[(d, h)]:
                if r2 == "P26" and b2 != b:
                    y = (d, b2, CO[r1], b)
                    if y not in P:
                        out["co-parent via spouse"].add(y)
    return out


def run(name, models):
    f = H.build(models)
    top, c1, c2, c3, c4, c5 = HR.rule_masks(f)
    for c in (c1, c2, c3, c4, c5):
        c &= f.valid
    rule = c1 | c2 | c3 | c4 | c5
    final = HR.mirror(f, rule)
    gold_of = {d: set() for d in H.docs}
    for i in np.nonzero(f.gold)[0]:
        gold_of[H.docs[int(f.doc[i])]].add((int(f.h[i]), str(f.rel[i]), int(f.t[i])))
    valid = set(np.unique(f.rel[f.valid]))
    base = HR.cnt(f, final)
    TP, FP, FN = (int(x) for x in base.sum(-1))
    F0 = HR.f1(base.sum(-1))
    print(f"\n=== {name}: CAFE F1 {F0:.4f} (TP {TP}, FP {FP}, FN {FN}) ===")
    for pname, sel in (("CAFE output", final), ("soft: s>=0.3 or v>=3", (f.s >= 0.3) | (f.v >= 3))):
        P = {(H.docs[int(f.doc[i])], int(f.h[i]), str(f.rel[i]), int(f.t[i])) for i in np.nonzero(sel)[0]}
        prec = sum((h, r, t) in gold_of[d] for d, h, r, t in P) / max(len(P), 1)
        got = entail(P, valid)
        rows = []
        for rname, S in got.items():
            tp = sum((h, r, t) in gold_of[d] for d, h, r, t in S)
            if len(S) >= 5:
                rows.append((tp, len(S), rname))
        rows.sort(reverse=True)
        allS = set().union(*got.values()) if got else set()
        tp_all = sum((h, r, t) in gold_of[d] for d, h, r, t in allS)
        fa = HR.f1([TP + tp_all, FP + len(allS) - tp_all, FN - tp_all])
        print(f"[premises: {pname}] {len(P)} triples, precision {prec:.3f}; inferred {len(allS)} new, "
              f"{tp_all} gold (precision {tp_all / max(len(allS), 1):.3f}) -> F1 {fa:.4f} ({fa - F0:+.4f})")
        for tp, n, rname in rows[:12]:
            F1r = HR.f1([TP + tp, FP + n - tp, FN - tp])
            print(f"    {rname:44s} +{n:4d} triples, {tp:4d} gold  (P={tp / n:.2f})  F1 {F1r:.4f}")
    return {"F1": F0}


def main():
    out = {}
    for name, models in (("17 models", H.MODELS), ("8 models", HR.SUB8)):
        out[name] = run(name, models)
    json.dump({"source": "exp_schema_closure.py (dev-100; diagnostic only)", **out},
              open(HERE.parent / "paper" / "fact_extra" / "schema_closure.json", "w", encoding="utf-8"), indent=1)
    print("\nfact_extra/schema_closure.json written")


if __name__ == "__main__":
    main()
