# -*- coding: utf-8 -*-
r"""exp_k3_revpairs_deterministic.py -- KBS 第三轮评审 R13：镜像率测量的确定性工件
（post hoc，零 GPU；2026-12-22）。背景：exp_reversal_pairs.py 在集合上遍历逆对，P40 同属 {P22,P40} 与 {P25,P40}，
对 P40 三元组查哪个逆取决于集合迭代顺序——同脚本同输入两次给出 family 0.79 与 0.69。
本脚本三种口径都算：father 方向（= 现工件）、mother 方向、双向任一；并在 PYTHONHASHSEED=1 与 =2 下自检逐位一致。
门：father 方向逐位复现 rev_pairs.json。输出 paper/fact_extra/rev_pairs_deterministic.json
Run: python -I src/exp_k3_revpairs_deterministic.py   （自带 numpy 不可用故纯标准库）"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
RESULTS = P2 / "results"
FACT = P2 / "paper" / "fact_extra"

SYM = {"P26", "P3373", "P190"}
PAIRS = [("P22", "P40"), ("P25", "P40"), ("P1365", "P1366"), ("P1376", "P36"), ("P355", "P749"),
         ("P150", "P131"), ("P155", "P156"), ("P361", "P527")]
INV = {}
for a, b in PAIRS:
    INV.setdefault(a, []).append(b)
    INV.setdefault(b, []).append(a)


def key(r):
    if r in SYM:
        return r + " (sym)"
    for a, b in PAIRS:
        if r in (a, b):
            return "P22/P25-P40" if {a, b} in ({"P22", "P40"}, {"P25", "P40"}) else "/".join(sorted((a, b)))
    return "?"


def compute(mode):
    g = defaultdict(lambda: [0, 0])
    n_docs = 0
    for line in open(RESULTS / "GLM-4-9B" / "redocred__fsm.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("error"):
            continue
        n_docs += 1
        golds = {tuple(x[:3]) for x in (r.get("gold") or [])}
        for h, rel, t in golds:
            if rel not in INV and rel not in SYM:
                continue
            k = key(rel)
            g[k][0] += 1
            if rel in SYM:
                ok = (t, rel, h) in golds
            else:
                invs = list(INV[rel])
                if rel == "P40" and mode != "any-inverse":
                    invs = ["P22"] if mode == "first-inverse-P22" else ["P25"]
                ok = any((t, o, h) in golds for o in invs)
            g[k][1] += ok
    tot_n = sum(v[0] for v in g.values())
    tot_f = sum(v[1] for v in g.values())
    return {"n_docs": n_docs, "pairs": {k: {"n": v[0], "f": v[1], "rate": v[1] / v[0]} for k, v in sorted(g.items())},
            "total": {"n": tot_n, "f": tot_f, "rate": tot_f / tot_n}}


def main():
    out = {"source": "exp_k3_revpairs_deterministic.py (Re-DocRED dev 100 docs, GLM-4-9B fsm gold field; deterministic)",
           "modes": {}}
    for mode in ("first-inverse-P22", "first-inverse-P25", "any-inverse"):
        out["modes"][mode] = compute(mode)
        fam = out["modes"][mode]["pairs"]["P22/P25-P40"]
        print(f"  {mode:20s} family {fam['f']}/{fam['n']} = {fam['rate']:.4f} | total {out['modes'][mode]['total']['f']}/{out['modes'][mode]['total']['n']} = {out['modes'][mode]['total']['rate']:.4f}")
    # 门：father 方向复现现工件
    art = json.load(open(FACT / "rev_pairs.json", encoding="utf-8"))
    f = out["modes"]["first-inverse-P22"]["pairs"]
    for k, v in art["pairs"].items():
        assert f[k]["n"] == v["n"] and f[k]["f"] == v["f"], (k, f[k], v)
    assert abs(out["modes"]["first-inverse-P22"]["total"]["rate"] - art["total_rate"]) < 1e-9
    # 确定性自检：换哈希种子重跑应逐位一致
    for seed in ("1", "2"):
        os.environ["PYTHONHASHSEED"] = seed
        r = compute("first-inverse-P22")
        assert r["pairs"] == out["modes"]["first-inverse-P22"]["pairs"], seed
    out["hashseed_check"] = "identical under PYTHONHASHSEED=1 and =2"
    p = FACT / "rev_pairs_deterministic.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
