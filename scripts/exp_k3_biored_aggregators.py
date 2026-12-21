# -*- coding: utf-8 -*-
r"""exp_k3_biored_aggregators.py -- KBS 第三轮评审 R10：BioRED 上纯投票与视图级 Dawid–Skene 两行入表
（post hoc，零 GPU；2026-12-22）。判读规则先于运行写死：区间整体在零上 -> "above"；含零 -> "not separable"；在零下 -> "below"。
门：冻结规则逐位复现 biored_result.json；视图级 DS 复现 ds_model_level.json 的 V 臂；vote>=3 复现 vote_extra_inventories_v2.json。
输出 paper/fact_extra/biored_aggregators.json
Run: python src/exp_k3_biored_aggregators.py   （不带 -I：numpy 在用户 site-packages）"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR                   # noqa: E402
import validate_holdout as VH              # noqa: E402
import eval_baselines_holdout as EB        # noqa: E402
from consensus_lib import dawid_skene      # noqa: E402
from docwise_lib import RESULTS, load_constrained, load_uncon  # noqa: E402

FACT = P2 / "paper" / "fact_extra"
DS_P = (0.5, 0.02, 0.05, 0.05, 0.3, 0.9)


def f1x(c):
    return float(EB.f1(c)[2])


def main():
    DOCS = json.load(open(P2 / "data" / "biored" / "Test_docred.json", encoding="utf-8"))
    ids = list(range(len(DOCS)))
    gold = {i: {(l["h"], l["r"], l["t"]) for l in DOCS[i]["labels"]} for i in ids}
    schema = json.load(open(P2 / "data" / "schema" / "biored_schema.json", encoding="utf-8"))
    RELS = set(schema["relations"].keys()) | set(schema["relations"].values())
    views = []
    for kind, arm in (("fsm", "fsm"), ("PA", "prompt-assertion"), ("FS", "few-shot")):
        for m in VH.SUB8:
            p = RESULTS / m / f"biored__{arm}.jsonl"
            per = ({d: set(t) for d, (t, _c) in load_constrained(p).items()} if kind == "fsm"
                   else {d: set(t) for d, t in load_uncon(p, "biored").items()})
            views.append({d: per.get(d, set()) for d in ids})
    raw = json.load(open(RESULTS / "glidre_zero_shot" / "biored_100_raw.json", encoding="utf-8"))
    scores = {d: [(h, t, VH.CODE_OF.get(rel, rel), s) for h, t, rel, s in raw[str(d)]] for d in ids}
    kinds = [k for k in ("fsm", "PA", "FS") for _ in VH.SUB8]
    cafe = {d: {x for x in FR.select(FR.build_cands(scores[d], [(k, v[d]) for k, v in zip(kinds, views)]), FR.PARAMS) if x[1] in RELS} for d in ids}

    def votes(kmin):
        out = {}
        for d in ids:
            c = {}
            for v in views:
                for x in v[d]:
                    c[x] = c.get(x, 0) + 1
            out[d] = {x for x, n in c.items() if n >= kmin}
        return out

    post, _s, _pi = dawid_skene({("v%d" % i): v for i, v in enumerate(views)}, ids)
    ds = {d: set() for d in ids}
    a, b, mu, mf, ks, ku = DS_P
    for d in ids:
        cands = FR.build_cands(scores[d], [(k, v[d]) for k, v in zip(kinds, views)])
        for x, (s0, t1, _u, _f) in cands.items():
            q = post.get(d, {}).get(x, 0.0)
            if s0 > 0 and s0 >= t1 and (s0 >= a or (s0 >= b and q >= mu) or (s0 >= b and q >= mf)):
                ds[d].add(x)
            elif s0 > 0 and q >= ks:
                ds[d].add(x)
            elif s0 == 0 and q >= ku:
                ds[d].add(x)
    cc = EB.per_doc(cafe, gold, ids)
    ref = json.load(open(FACT / "biored_result.json", encoding="utf-8"))["systems"]["frozen rule"]["F1"]
    assert abs(f1x(cc) - ref) < 5e-7, (f1x(cc), ref)
    dm = json.load(open(FACT / "ds_model_level.json", encoding="utf-8"))["sets"]["biored"]["arms"]["V"]["F1"]
    ve = json.load(open(FACT / "vote_extra_inventories_v2.json", encoding="utf-8"))["biored"]["vote>=3"]["F1"]
    idx = EB.boot_idx(len(ids))
    rows = {}
    for name, pred in (("consensus-only (vote >= 3 of 24 views)", votes(3)),
                       ("view-level Dawid--Skene evidence rule", ds)):
        c = EB.per_doc(pred, gold, ids)
        lo, hi = EB.paired(c, cc, idx)
        rows[name] = {"P": round(float(EB.f1(c)[0]), 6), "R": round(float(EB.f1(c)[1]), 6), "F1": round(f1x(c), 6),
                      "comparator_minus_frozen_point": round(f1x(c) - f1x(cc), 6),
                      "comparator_minus_frozen_ci": [round(float(lo), 6), round(float(hi), 6)]}
    assert abs(rows["consensus-only (vote >= 3 of 24 views)"]["F1"] - ve) < 1e-4
    assert abs(rows["view-level Dawid--Skene evidence rule"]["F1"] - dm) < 1e-4
    for name, r in rows.items():
        lo, hi = r["comparator_minus_frozen_ci"]
        verdict = "above" if lo > 0 else ("below" if hi < 0 else "not separable")
        r["verdict"] = verdict
        print(f"  {name:44s} F1 {r['F1']:.4f}  -frozen {r['comparator_minus_frozen_point']:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {verdict}")
    out = {"note": "post hoc, exploratory; document-level paired percentile bootstrap, 2,000 resamples, seed 0",
           "frozen_rule_F1": round(f1x(cc), 6), "rows": rows}
    p = FACT / "biored_aggregators.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
