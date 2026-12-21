# -*- coding: utf-8 -*-
"""exp_closure_branches_dev17.py -- KBS 第二轮评审 R6：设计时证据（17 模型开发池）上的闭包逐规则准入分解
（post hoc 复算，零 GPU；2026-12-22）

背景  §3.4 写 "Rules were admitted rule by rule, a rule paying for itself only when the precision of what it adds
      exceeds about half the current F1"，而 Table J.1（八模型证据）里 R2b 三集 20 条全错、R4 六条全错；设计时用的是
      17 模型开发集证据，镜像/发布包里只有八模型的逐臂分解与 17 模型的合计（188 条 / 92 正确），没有 17 模型的逐规则分解。
协议（在看任何新结果之前定稿）：
  证据  17 个开发池模型（pool_selection_ledger.json）在开发集 100 篇上的三视图 + redocred100 抽取器分数；冻结规则原样。
  分解  复用 exp_closure_branches.close_tagged（固定顺序归属：R1 > R2a > R2b > R3 > R4；确定性遍历）；三个变体：
        registered / drop_p36 / fix_p36（R2b 结论改为 (h, 国家, 中间实体)）。
  判读  门槛 = 设计时 F1 的一半（约 0.13）。R2（两臂合计）与 R4 在设计证据上的精度都 >= 门槛 -> "准入按设计证据成立，
        两臂在确认批的八模型证据上为 0 是证据池收缩所致"；某条 < 门槛 -> 如实写"规则组的准入成立、单条不成立"。
        两种结果都入稿。
  门    17 模型冻结规则 F1 = 0.2551（paper_facts.dev_ref.v1_17）；registered 变体的合计 added = 188、correct = 92
        （paper_facts.dev_closure["17 models"].passes1）；registered 的闭包集合与 closure_rule.close 逐文档一致。
  不做  不改 closure_rule.py（指纹 84d8676675982c4a）、exp_closure_branches.py；不改任何已入稿数字。
输出 paper/fact_extra/closure_branches_dev17.json
Run: python src/exp_closure_branches_dev17.py   （不带 -I：numpy 在用户 site-packages）
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR                  # noqa: E402
import closure_rule as CR                 # noqa: E402
import validate_holdout as VH             # noqa: E402
import eval_baselines_holdout as EB       # noqa: E402
from exp_closure_branches import close_tagged, ORD  # noqa: E402
from docwise_lib import RESULTS, load_uncon  # noqa: E402

FACT = P2 / "paper" / "fact_extra"
SCHEMA = set(VH.lab2code.values())


def load_views17(models):
    fam = {}
    for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm")):
        for m in models:
            p = RESULTS / m / f"redocred__{arm}.jsonl"
            if not p.exists():
                sys.exit(f"missing view output: {p}")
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


def main():
    facts = json.load(open(FACT / "paper_facts.json", encoding="utf-8"))
    models = [row["model"] for row in json.load(open(FACT / "pool_selection_ledger.json", encoding="utf-8"))["rows"]]
    assert len(models) == 17, models
    raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
    gold = {}
    for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            gold[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
    docs = sorted(gold)
    fam = load_views17(models)
    base = {}
    for d in docs:
        scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(k, fam[(k, m)].get(d, set())) for k in ("PA", "FS", "fsm") for m in models]
        base[d] = {x for x in FR.run_document(scores, views) if x[1] in SCHEMA}
    f_base = float(EB.f1(EB.per_doc(base, gold, docs))[2])
    assert abs(round(f_base, 4) - round(facts["dev_ref"]["v1_17"], 4)) < 5e-5, ("17-model frozen rule", f_base, facts["dev_ref"]["v1_17"])
    threshold = f_base / 2
    out = {"note": "post hoc recomputation of the design-time (17-model) per-rule admission decomposition; "
                   "first-branch attribution under a fixed order; schema-coded triples only",
           "n_docs": len(docs), "n_gold": int(sum(len(g) for g in gold.values())), "models": models,
           "base_F1_17": round(f_base, 6), "admission_threshold_half_F1": round(threshold, 6), "variants": {}}
    idx = EB.boot_idx(len(docs))
    c_v1 = EB.per_doc(base, gold, docs)
    for mode in ("registered", "drop_p36", "fix_p36"):
        preds, tot = {}, {}
        for d in docs:
            closed, new_by = close_tagged(base[d], mode)
            if mode == "registered":
                assert {x for x in CR.close(base[d]) if x[1] in SCHEMA} == closed, f"doc {d}: tagged close != CR.close"
            preds[d] = closed
            for x, tg in new_by.items():
                tot.setdefault(tg, [0, 0])
                tot[tg][0] += 1
                tot[tg][1] += x in gold[d]
        c = EB.per_doc(preds, gold, docs)
        lo, hi = EB.paired(c, c_v1, idx)
        branches = {k: {"added": v[0], "correct": v[1], "precision": round(v[1] / v[0], 4) if v[0] else None,
                        "passes_half_F1": (v[1] / v[0] >= threshold) if v[0] else None}
                    for k, v in sorted(tot.items())}
        added = sum(v[0] for v in tot.values())
        correct = sum(v[1] for v in tot.values())
        if mode == "registered":
            ref = facts["dev_closure"]["17 models"]["passes1"]
            assert added == ref["added"] and correct == ref["gold"], (added, correct, ref["added"], ref["gold"])
        r2a, r2b = tot.get("R2a_p1376", [0, 0]), tot.get("R2b_p36", [0, 0])
        groups = {"R1": tot.get("R1_p131x2", [0, 0]), "R2 (capital rule, both arms)": [r2a[0] + r2b[0], r2a[1] + r2b[1]],
                  "R3": tot.get("R3_p22", [0, 0]), "R4": tot.get("R4_p25", [0, 0])}
        out["variants"][mode] = {
            "F1": round(float(EB.f1(c)[2]), 6), "closure_minus_cafe_ci": [round(float(lo), 6), round(float(hi), 6)],
            "branches": branches, "total_added": added, "total_correct": correct,
            "rule_groups": {k: {"added": v[0], "correct": v[1], "precision": round(v[1] / v[0], 4) if v[0] else None,
                                "passes_half_F1": (v[1] / v[0] >= threshold) if v[0] else None} for k, v in groups.items()}}
        print(f"=== {mode}: closure F1 {out['variants'][mode]['F1']:.4f} (closure-CAFE CI [{lo:+.4f}, {hi:+.4f}]); added {added}, correct {correct}")
        for k, v in groups.items():
            print(f"    {k:34s} added {v[0]:4d}  correct {v[1]:3d}  precision {v[1] / v[0] if v[0] else float('nan'):.3f}  "
                  f"{'passes' if v[0] and v[1] / v[0] >= threshold else 'FAILS'} the half-F1 threshold ({threshold:.3f})")
        for b in ORD:
            if b in branches:
                s = branches[b]
                print(f"      arm {b:9s} added {s['added']:4d}  correct {s['correct']:3d}  precision {s['precision']}")
    p = FACT / "closure_branches_dev17.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
