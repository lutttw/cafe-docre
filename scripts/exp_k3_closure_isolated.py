# -*- coding: utf-8 -*-
r"""exp_k3_closure_isolated.py -- KBS 第三轮评审 R8：闭包规则的两种口径并列成工件
（post hoc 复算，零 GPU；2026-12-22）。
口径 (a)  isolated：每条规则单独作用于冻结规则 + 镜像的基座集合（= 修正案 A 第 16–19 行的口径）；
口径 (b)  attributed：exp_closure_branches.close_tagged 的固定顺序归属（R1 > R2a > R2b > R3 > R4）。
门：isolated 逐位复现修正案 A 的表（R1 0.65/0.51、capital 0.31/0.29、father 0.57/0.57、mother 0.55/0.55）；
attributed 合计 131/75（八模型）与 188/92（十七模型）。输出 paper/fact_extra/closure_isolated_vs_attributed.json
Run: python src/exp_k3_closure_isolated.py   （不带 -I：numpy 在用户 site-packages）"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR                  # noqa: E402
import validate_holdout as VH             # noqa: E402
import eval_baselines_holdout as EB       # noqa: E402
from exp_closure_branches import close_tagged, ORD  # noqa: E402
from docwise_lib import RESULTS, load_uncon  # noqa: E402

FACT = P2 / "paper" / "fact_extra"
SCHEMA = set(VH.lab2code.values())
AMEND_A = {"8 models": {"R1": 0.65, "R2 capital (both arms)": 0.31, "R3 shared father": 0.57, "R4 shared mother": 0.55},
           "17 models": {"R1": 0.51, "R2 capital (both arms)": 0.29, "R3 shared father": 0.57, "R4 shared mother": 0.55}}


def chain(P, arms):
    by_head = {}
    for h, r, t in P:
        by_head.setdefault(h, []).append((r, t))
    out = set()
    for h, r, b in P:
        for r2, c in by_head.get(b, ()):
            if (r, r2) in arms:
                r3 = {("P131", "P131"): "P131", ("P131", "P1376"): "P17", ("P131", "P36"): "P17"}[(r, r2)]
                if h != c:
                    out.add((h, r3, c))
    return out


def sib(P, rel):
    kids = {}
    for h, r, t in P:
        if r == rel:
            kids.setdefault(t, []).append(h)
    out = set()
    for x, hs in kids.items():
        hs = sorted(set(hs))
        for i in range(len(hs)):
            for j in range(len(hs)):
                if i != j:
                    out.add((hs[i], "P3373", hs[j]))
    return out


def load_views(models):
    fam = {}
    for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm")):
        for m in models:
            p = RESULTS / m / f"redocred__{arm}.jsonl"
            if arm == "fsm":
                per = {}
                for line in open(p, encoding="utf-8"):
                    r = json.loads(line)
                    if not r.get("error"):
                        per[r["doc"]] = {tuple(x[:3]) for x in (r.get("pred_constrained") or [])}
            else:
                per = load_uncon(p, "redocred")
            fam[(kind, m)] = per
    return fam


def run(name, models):
    raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
    gold = {}
    for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            gold[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
    docs = sorted(gold)
    fam = load_views(models)
    base = {}
    for d in docs:
        scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(k, fam[(k, m)].get(d, set())) for k in ("PA", "FS", "fsm") for m in models]
        base[d] = {x for x in FR.run_document(scores, views) if x[1] in SCHEMA}
    f_base = float(EB.f1(EB.per_doc(base, gold, docs))[2])
    res = {"n_docs": len(docs), "base_F1": round(f_base, 6), "isolated": {}, "attributed": {}}
    rules = {"R1": lambda P: chain(P, {("P131", "P131")}),
             "R2 capital (both arms)": lambda P: chain(P, {("P131", "P1376"), ("P131", "P36")}),
             "R3 shared father": lambda P: sib(P, "P22"),
             "R4 shared mother": lambda P: sib(P, "P25")}
    for rk, fn in rules.items():
        added = correct = 0
        for d in docs:
            new = {x for x in fn(base[d]) if x not in base[d]}
            added += len(new)
            correct += sum(1 for x in new if x in gold[d])
        res["isolated"][rk] = {"added": added, "correct": correct,
                               "precision": round(correct / added, 4) if added else None}
        assert abs(res["isolated"][rk]["precision"] - AMEND_A[name][rk]) < 0.005, (name, rk, res["isolated"][rk], AMEND_A[name][rk])   # 修正案 A 表为两位小数
    tot_a = tot_c = 0
    per = {}
    for d in docs:
        _closed, new_by = close_tagged(base[d], "registered")
        for x, tg in new_by.items():
            per.setdefault(tg, [0, 0])
            per[tg][0] += 1
            per[tg][1] += x in gold[d]
            tot_a += 1
            tot_c += x in gold[d]
    res["attributed"] = {b: {"added": per[b][0], "correct": per[b][1]} for b in ORD if b in per}
    res["attributed_total"] = {"added": tot_a, "correct": tot_c}
    gate = {"8 models": (131, 75), "17 models": (188, 92)}[name]
    assert (tot_a, tot_c) == gate, (name, tot_a, tot_c, gate)
    print(f"=== {name}: base F1 {f_base:.4f}")
    for rk, v in res["isolated"].items():
        print(f"  isolated  {rk:26s} added {v['added']:4d} correct {v['correct']:3d} precision {v['precision']:.3f} (= amendment A)")
    print(f"  attributed total added {tot_a} correct {tot_c} | per arm {res['attributed']}")
    return res


def main():
    out = {"note": "post hoc recomputation; isolated = each rule applied alone to the frozen-rule output (the amendment-A "
                   "protocol); attributed = first-branch attribution under the fixed order of Table J.1",
           "amendment_A": "docs/validation_prereg_amendment_A_20261127.md lines 14-21",
           "sets": {"8 models": run("8 models", list(VH.SUB8)),
                    "17 models": run("17 models", list(VH.SUB8) + ["Llama-3.2-1B", "Gemma3-1b", "Qwen2.5-3B", "Llama-3.2-3B",
                                                                   "Falcon3-3B", "Qwen3-8B", "Llama-3.1-8B", "GLM-4-9B", "Mistral-Nemo"])}}
    p = FACT / "closure_isolated_vs_attributed.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
