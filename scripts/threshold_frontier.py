# -*- coding: utf-8 -*-
"""threshold_frontier.py -- E1：抽取器阈值前沿扫描（模拟评审 DA-C1 / R2-MAJOR 的必答项；零 GPU）

三个文档集（dev 0-99 / rdhold2 100 篇 / rdhold3 145 篇）× 阈值 τ ∈ {0.05..0.95}（步长 0.05）× 两条曲线：
  A. extractor-only：{(h, r, t) : s >= τ}（与 B1/B1b 同构造，阈值扫描）
  B. rule-without-LLM（免 LLM 变体）：top-1 + τ + mirror = FR.run_document(scores, [], params=PARAMS(a=τ))
     （与 B0 同构造，只动 a；回应 DA 的"top-1+mirror 免 LLM 变体"替代路径）
指标：文档内 micro F1（与判决运行同一计数器）。CAFE 参考点从判决值读入。
输出：paper/fact_extra/threshold_frontier.json + 打印表格。
Run（不带 -I：numpy）: python src/threshold_frontier.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
from docwise_lib import RESULTS  # noqa: E402
import frozen_rule as FR  # noqa: E402
import validate_holdout as VH  # noqa: E402
import eval_baselines_holdout as EB  # noqa: E402  (per_doc / f1，与判决同式)

FACT = P2 / "paper" / "fact_extra"
TAUS = [round(0.05 * i, 2) for i in range(1, 20)]
SETS = [("dev", "redocred100_raw.json", None),
        ("rdhold2", "rdhold2_100_raw.json", "rdhold2"),
        ("rdhold3", "rdhold3_145_raw.json", "rdhold3"),
        ("scierc2", "scierc2_100_raw.json", "scierc2")]


def gold_for(label, batch):
    if batch is None:
        g = {}
        for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error"):
                g[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
        return g
    if batch == "scierc2":
        import scierc_score as SC
        docs = SC.docs_of(batch)
        return SC.gold_of(docs, list(range(len(docs))))
    return VH.holdout_gold(batch)


def main():
    cafe = {"dev": 0.2254, "rdhold2": 0.1968, "rdhold3": 0.2043, "scierc2": 0.2098}
    out = {"taus": TAUS, "note": "E1 threshold frontier (review DA-C1/R2); zero GPU; cached extractor scores",
           "sets": {}}
    for label, raw_name, batch in SETS:
        raw = json.load(open(RESULTS / "glidre_zero_shot" / raw_name, encoding="utf-8"))
        gold = gold_for(label, batch)
        docs = sorted(gold)
        if batch == "scierc2":       # SciERC 的关系名即 schema 名，不走 DocRED 码表；镜像表为空
            import scierc_score as SC
            mapped = {d: [(h, t, rel, s) for h, t, rel, s in raw[str(d)]] for d in docs}
            filt = SC.RELS
        else:
            mapped = {d: [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]] for d in docs}
            filt = set(VH.lab2code.values())
        rows_a, rows_b = [], []
        for tau in TAUS:
            pa = {d: {(h, r, t) for h, t, r, s in mapped[d] if s >= tau} for d in docs}
            pb = {d: {x for x in FR.run_document(mapped[d], [], params=dict(FR.PARAMS, a=tau)) if x[1] in filt}
                  for d in docs}
            fa = EB.f1(EB.per_doc(pa, gold, docs))[2]
            fb = EB.f1(EB.per_doc(pb, gold, docs))[2]
            rows_a.append(round(fa, 4))
            rows_b.append(round(fb, 4))
        best_a, tau_a = max(rows_a), TAUS[rows_a.index(max(rows_a))]
        best_b, tau_b = max(rows_b), TAUS[rows_b.index(max(rows_b))]
        out["sets"][label] = {"n_docs": len(docs), "curve_extractor_only": rows_a, "curve_top1_mirror": rows_b,
                              "best_extractor_only": {"tau": tau_a, "F1": best_a},
                              "best_top1_mirror": {"tau": tau_b, "F1": best_b},
                              "cafe_reference": cafe[label]}
        print(f"== {label}: {len(docs)} docs ==")
        print("  tau      :", " ".join(f"{t:5.2f}" for t in TAUS))
        print("  ext-only :", " ".join(f"{v:5.3f}" for v in rows_a), f"| best {best_a:.4f} @ {tau_a}")
        print("  top1+mir :", " ".join(f"{v:5.3f}" for v in rows_b), f"| best {best_b:.4f} @ {tau_b}")
        print(f"  CAFE     : {cafe[label]:.4f} (frozen)")
    json.dump(out, open(FACT / "threshold_frontier.json", "w", encoding="utf-8"), indent=1)
    print(f"{FACT / 'threshold_frontier.json'} written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
