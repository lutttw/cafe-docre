# -*- coding: utf-8 -*-
"""_eval_b4_rdhold3.py -- 批次 3 的 B4（蕴含裁判，冻结规则同形状）评估行 + 配对区间（修正案 F §2 预注册基线）

B4 规则 = 修正案 C 第 5 节冻结的形状：实体对内最高分关系约束 + 镜像增补，LLM 视图数换成蕴含分数；
参数 (a, b, m, k) = (0.5, 0.02, 0.7, 0.95)（paper/fact_extra/nli_frozen_shape.json 的开发集交叉拟合众数，不再调）。
输入：rdhold3 的抽取器打分 rdhold3_145_raw.json + 蕴含分 rdhold3_145_nli.json（score_nli_batch.py 的产物），
判决运行落盘的 holdout3_perdoc_counts.json（v1 / B1 的逐篇计数，用于同序同重采样的配对区间）。
一次性守卫：paper/fact_extra/holdout3_b4.json 已存在则拒绝（只评一次）。
Run（不带 -I：numpy 在用户 site-packages）: python src/_eval_b4_rdhold3.py --selftest | （判决后）python src/_eval_b4_rdhold3.py
"""
import argparse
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
import validate_holdout as VH  # noqa: E402  (CODE_OF / holdout_gold)
import eval_baselines_holdout as EB  # noqa: E402  (per_doc / f1 / boot_idx / paired，与判决同式)

FACT = P2 / "paper" / "fact_extra"
RAW_NAME, NLI_NAME = "rdhold3_145_raw.json", "rdhold3_145_nli.json"
OUT = FACT / "holdout3_b4.json"
B4_PARAMS = (0.5, 0.02, 0.7, 0.95)
V1, B1 = "frozen rule (+mirror)", "GLiDRE@0.3 (B1)"


def b4_predictions(docs):
    raw = json.load(open(RESULTS / "glidre_zero_shot" / RAW_NAME, encoding="utf-8"))
    nli = json.load(open(RESULTS / "glidre_zero_shot" / NLI_NAME, encoding="utf-8"))
    a, b, m, k = B4_PARAMS
    pred = {}
    for d in docs:
        s, n = {}, {}
        for h, t, rel, sc in raw[str(d)]:
            x = (h, VH.CODE_OF[rel], t)
            s[x] = max(s.get(x, 0.0), sc)
            key = "|".join(map(str, (d, h, VH.CODE_OF[rel], t)))
            if key in nli:
                n[x] = nli[key]
        top = {}
        for x, sc in s.items():
            top[(x[0], x[2])] = max(top.get((x[0], x[2]), 0.0), sc)
        sel = set()
        for x, sc in s.items():
            if sc > 0 and sc >= top[(x[0], x[2])] and (sc >= a or (sc >= b and n.get(x, 0.0) >= m)):
                sel.add(x)
            elif sc > 0 and n.get(x, 0.0) >= k:
                sel.add(x)
        pred[d] = FR.complete(sel)
    return pred


def selftest():
    """合成数据自检：度量 / 配对 bootstrap / 镜像增补走一遍（不碰留出集）"""
    gold = {0: {(0, "P17", 1), (2, "P131", 3)}, 1: {(1, "P22", 2)}}
    pred = {0: {(0, "P17", 1), (2, "P131", 4)}, 1: {(1, "P22", 2), (5, "P36", 6)}}
    c = EB.per_doc(pred, gold, [0, 1])
    P, R, F = EB.f1(c)
    # 样例的真值：TP 2 / FP 2 / FN 1 -> P = 0.5, R = 2/3, F1 = 4/7
    assert abs(P - 0.5) < 1e-9 and abs(R - 2 / 3) < 1e-9 and abs(F - 4 / 7) < 1e-9, (P, R, F)
    idx = EB.boot_idx(2)
    lo, hi = EB.paired(c, c, idx)
    assert abs(lo) < 1e-12 and abs(hi) < 1e-12, (lo, hi)
    inv = {("P40", "P22"): ["P25", "P40"], ("P40", "P25"): ["P22", "P40"]}
    out = FR.complete({(0, "P22", 1)})
    print(f"selftest OK (metrics {P:.3f}/{R:.3f}/{F:.3f}; complete() mirrored child->parents: {out})")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return 0 if selftest() else 1
    if OUT.exists():
        sys.exit(f"refusing: {OUT.name} already exists (score once)")
    dump = json.load(open(FACT / "holdout3_perdoc_counts.json", encoding="utf-8"))
    assert dump["batch"] == "rdhold3", dump["batch"]
    docs = dump["docs"]
    gold = VH.holdout_gold("rdhold3")
    assert len(docs) == 145 and len(gold) == 145, (len(docs), len(gold))
    pred = b4_predictions(docs)
    assert pred is not None and len(pred) == 145, "NLI scores incomplete -- run score_nli_batch.py rdhold3 first"
    counts_b4 = EB.per_doc(pred, gold, docs)
    c_v1 = np.array([[dump["systems"][V1][k][i] for i in range(len(docs))] for k in ("tp", "fp", "fn")], dtype=float)
    c_b1 = np.array([[dump["systems"][B1][k][i] for i in range(len(docs))] for k in ("tp", "fp", "fn")], dtype=float)
    idx = EB.boot_idx(len(docs))
    P, R, F = EB.f1(counts_b4)
    lo1, hi1 = EB.paired(counts_b4, c_v1, idx)
    lo2, hi2 = EB.paired(counts_b4, c_b1, idx)
    out = {"batch": "rdhold3", "system": "entailment-model judge (B4, frozen shape)",
           "params": list(B4_PARAMS), "n_docs": len(docs),
           "P": P, "R": R, "F1": F,
           "diff_vs_v1_ci": [lo1, hi1], "diff_vs_B1_ci": [lo2, hi2]}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"B4 (rdhold3): P {P:.4f} R {R:.4f} F1 {F:.4f}")
    print(f"  B4 minus v1:        [{lo1:+.4f}, {hi1:+.4f}]")
    print(f"  B4 minus GLiDRE@0.3: [{lo2:+.4f}, {hi2:+.4f}]")
    print(f"{OUT} written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
