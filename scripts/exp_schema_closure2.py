# -*- coding: utf-8 -*-
"""exp_schema_closure2.py -- schema 蕴含闭包的精确计量（开发集 100 篇，文档内口径，纯 CPU，诊断用）。

exp_schema_closure.py 逐条规则量出：只有语义项在 Re-DocRED 标注惯例下成立的几条有用——
  R1 (A 在区 B) 且 (B 在市 C)      => (A 在 C)                P131 传递
  R2 (A 父亲 X) 且 (C 父亲 X)      => (A、C 是兄妹)            P22 同父
  R3 (A 母亲 X) 且 (C 母亲 X)      => (A、C 是兄妹)            P25 同母
  R4 (A 在 B) 且 (B 是 C 的首都)   => (A 的国家是 C)           P131 + P36/P1376
而 P150 的传递、经配偶推父母等为负或零。规则有帮助的充要条件：新增三元组的精度 > 当前 F1 的一半。
本脚本只保留 R1-R4，对 CAFE 输出做一遍，给开发集上的配对 bootstrap 区间。不采纳、不改冻结规则。
Run: python -I src/exp_schema_closure2.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explore_harness as H  # noqa: E402
import exp_cafe_headroom as HR  # noqa: E402
import exp_schema_closure as SC  # noqa: E402

KEEP = ("in district, district in city", "in capital city of country", "same father", "same mother")


def per_doc(f, sel, extra=()):
    pred = {d: set() for d in H.docs}
    gold = {d: set() for d in H.docs}
    for i in np.nonzero(sel)[0]:
        pred[H.docs[int(f.doc[i])]].add((int(f.h[i]), str(f.rel[i]), int(f.t[i])))
    for i in np.nonzero(f.gold)[0]:
        gold[H.docs[int(f.doc[i])]].add((int(f.h[i]), str(f.rel[i]), int(f.t[i])))
    for d, h, r, t in extra:
        pred[d].add((h, r, t))
    return np.array([[len(pred[d] & gold[d]) for d in H.docs], [len(pred[d] - gold[d]) for d in H.docs],
                     [len(gold[d] - pred[d]) for d in H.docs]], dtype=float)


def boot_delta(a, b, B=2000, seed=0):
    """doc-level bootstrap of F1(b) - F1(a); a, b: (3, ND)"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, H.ND, size=(B, H.ND))
    d = H.f1_vec(b[:, idx].sum(-1).T) - H.f1_vec(a[:, idx].sum(-1).T)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def closure(f, final, passes=1):
    """apply R1-R4 `passes` times to the selected triples; returns the list of added triples"""
    valid = set(np.unique(f.rel[f.valid]))
    P = {(H.docs[int(f.doc[i])], int(f.h[i]), str(f.rel[i]), int(f.t[i])) for i in np.nonzero(final)[0]}
    base, added = set(P), []
    for _ in range(passes):
        got = SC.entail(P, valid)
        new = set().union(*(got[k] for k in KEEP if k in got)) if got else set()
        new -= P
        if not new:
            break
        added += list(new)
        P |= new
    return [x for x in added if x not in base]


def run(name, models):
    f = H.build(models)
    top, c1, c2, c3, c4, c5 = HR.rule_masks(f)
    for c in (c1, c2, c3, c4, c5):
        c &= f.valid
    final = HR.mirror(f, c1 | c2 | c3 | c4 | c5)
    gold = {d: set() for d in H.docs}
    for i in np.nonzero(f.gold)[0]:
        gold[H.docs[int(f.doc[i])]].add((int(f.h[i]), str(f.rel[i]), int(f.t[i])))
    a = per_doc(f, final)
    out = {"F1_cafe": float(H.f1_vec(a.sum(-1)))}
    print(f"\n=== {name}: CAFE F1 {out['F1_cafe']:.4f} ===")
    for passes in (1, 2):
        added = closure(f, final, passes)
        tp = sum((h, r, t) in gold[d] for d, h, r, t in added)
        b = per_doc(f, final, added)
        F = float(H.f1_vec(b.sum(-1)))
        lo, hi = boot_delta(a, b)
        out[f"passes{passes}"] = {"added": len(added), "gold": tp, "precision": tp / max(len(added), 1),
                                  "F1": F, "delta_ci": [lo, hi]}
        print(f"  R1-R4 applied {passes}x: +{len(added)} triples, {tp} gold (P={tp / max(len(added), 1):.3f})  "
              f"F1 {F:.4f}  delta 95% CI [{lo:+.4f}, {hi:+.4f}]")
    return out


def main():
    out = {"source": "exp_schema_closure2.py (dev-100; rules R1-R4; diagnostic only)"}
    for name, models in (("17 models", H.MODELS), ("8 models", HR.SUB8)):
        out[name] = run(name, models)
    json.dump(out, open(HERE.parent / "paper" / "fact_extra" / "schema_closure2.json", "w", encoding="utf-8"), indent=1)
    print("\nfact_extra/schema_closure2.json written")


if __name__ == "__main__":
    main()
