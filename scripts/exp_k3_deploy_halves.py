# -*- coding: utf-8 -*-
r"""exp_k3_deploy_halves.py -- KBS 第三轮评审 R14：部署形态按两半分列（前 50 预承诺 / 后 50 事后 / 合并 100）
（post hoc，零 GPU；2026-12-22）。门：前半逐位复现 holdout_rdhold2p50_linked_result.json，合并复现
holdout_rdhold2p100_linked_result.json 与 deploy100_comparator.json。输出 paper/fact_extra/deploy100_halves.json
Run: python src/exp_k3_deploy_halves.py   （不带 -I：numpy 在用户 site-packages）"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import _eval_pred41 as E41            # noqa: E402
import validate_holdout as VH          # noqa: E402
import eval_baselines_holdout as EB    # noqa: E402
import closure_rule as CR              # noqa: E402

FACT = P2 / "paper" / "fact_extra"
KEYS = ["frozen rule (+mirror)", "GLiDRE@0.3 (B1)", "extractor backbone (B0)"]


def f1x(c):
    return float(EB.f1(c)[2])


def run(docs, gold, gold_docs, pred_docs, fam, raw):
    maps, ambiguous, n_linked, n_pred = E41.build_linkmaps(gold_docs, pred_docs)
    post, _, _ = VH.dawid_skene(fam, docs)
    systems = {k: {} for k in KEYS}
    for d in docs:
        scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(kind, fam[(kind, m)].get(d, set())) for kind, m in
                 (("PA", "PA"), ("FS", "FS"), ("fsm", "fsm")) for m in VH.SUB8]
        base = {x for x in VH.FR.run_document(scores, views) if x[1] in VH.lab2code.values()}
        systems["frozen rule (+mirror)"][d] = E41.link_triples(base, d, maps, pred_docs)[0]
        systems["extractor backbone (B0)"][d] = E41.link_triples({x for x in VH.FR.run_document(scores, []) if x[1] in VH.lab2code.values()}, d, maps, pred_docs)[0]
        systems["GLiDRE@0.3 (B1)"][d] = E41.link_triples({(h, r, t) for h, t, r, s in scores if s >= 0.3}, d, maps, pred_docs)[0]
    C = {k: EB.per_doc(v, gold, docs) for k, v in systems.items()}
    idx = EB.boot_idx(len(docs))
    res = {k: {"P": round(float(EB.f1(c)[0]), 6), "R": round(float(EB.f1(c)[1]), 6), "F1": round(f1x(c), 6)} for k, c in C.items()}
    res["_frozen_minus_B1_ci"] = [round(float(x), 6) for x in EB.paired(C[KEYS[0]], C[KEYS[1]], idx)]
    res["_net_evidence_ci"] = [round(float(x), 6) for x in EB.paired(C[KEYS[0]], C[KEYS[2]], idx)]
    return res


def main():
    gold_docs = json.load(open(P2 / "data" / "rdhold" / "val200up_official.json", encoding="utf-8"))[:100]
    pred_docs = (json.load(open(P2 / "data" / "rdhold" / "val200up_pred50.json", encoding="utf-8"))
                 + json.load(open(P2 / "data" / "rdhold" / "val200up_pred50b.json", encoding="utf-8")))
    raw = {}
    for fn, off in (("rdhold2p50_50_raw.json", 0), ("rdhold2p50b_50_raw.json", 50)):
        for k, v in json.load(open(VH.RESULTS / "glidre_zero_shot" / fn, encoding="utf-8")).items():
            raw[str(int(k) + off)] = v
    fam = VH.load_views("rdhold2p50")
    for key, per in VH.load_views("rdhold2p50b").items():
        fam[key].update({int(d) + 50: s for d, s in per.items()})

    gold = {i: {(l["h"], l["r"], l["t"]) for l in gold_docs[i]["labels"]} for i in range(100)}
    ref50 = json.load(open(FACT / "holdout_rdhold2p50_linked_result.json", encoding="utf-8"))["systems"]
    ref100 = json.load(open(FACT / "holdout_rdhold2p100_linked_result.json", encoding="utf-8"))["systems"]
    out = {"note": "post hoc; deployment form (GLiNER predicted entities); half 1 pre-committed, half 2 added post hoc"}
    halves = {}
    for name, docs in (("first50", list(range(50))), ("second50", list(range(50, 100))), ("all100", list(range(100)))):
        halves[name] = run(docs, gold, gold_docs, pred_docs, fam, raw)
        print(f"  {name:9s} " + " | ".join("%s F1 %.4f" % (k, halves[name][k]["F1"]) for k in KEYS)
              + " | frozen-B1 %s | net %s" % (halves[name]["_frozen_minus_B1_ci"], halves[name]["_net_evidence_ci"]))
    for k in KEYS:
        assert abs(halves["first50"][k]["F1"] - ref50[k]["F1"]) < 5e-7, (k, halves["first50"][k], ref50[k]["F1"])
        assert abs(halves["all100"][k]["F1"] - ref100[k]["F1"]) < 5e-7, (k, halves["all100"][k], ref100[k]["F1"])
    assert abs(halves["all100"][KEYS[0]]["P"] - 0.273076923076923) < 5e-7 and abs(halves["first50"][KEYS[0]]["P"] - 0.244360902255639) < 5e-7
    out["halves"] = halves
    p = FACT / "deploy100_halves.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
