# -*- coding: utf-8 -*-
r"""exp_k3_density_sensitivity.py -- KBS 第三轮评审 R7：剔除 55 篇后的金标密度差（−0.32 SD）对主门的影响
（post hoc，零 GPU；2026-12-22）。两种口径都做，判读先写死：两种下主门下界都 > 0 -> "density adjustments do not
change the direction"；任一含零 -> 如实报告。门：不加权时逐位复现已入稿主门区间。
输出 paper/fact_extra/density_sensitivity.json
Run: python src/exp_k3_density_sensitivity.py   （不带 -I：numpy 在用户 site-packages）"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import eval_baselines_holdout as EB    # noqa: E402
import validate_holdout as VH          # noqa: E402

FACT = P2 / "paper" / "fact_extra"
BATCHES = (("rdhold2", "holdout_perdoc_counts.json"), ("rdhold3", "holdout3_perdoc_counts.json"))
V1 = "frozen rule (+mirror)"
B1 = "GLiDRE@0.3 (B1)"
B0 = "extractor backbone (B0)"


def f1(c):
    tp, fp, fn = c if c.ndim == 1 else c.sum(-1)
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * P * R / (P + R) if P + R else 0.0


def main():
    out = {"note": "post hoc, exploratory; document-level paired percentile bootstrap, 2,000 resamples, seed 0",
           "unweighted_gate_check": {}, "stratified": {}, "reweighted": {}}
    for batch, fn in BATCHES:
        per = json.load(open(FACT / fn, encoding="utf-8"))
        docs = sorted(per[V1] if V1 in per and isinstance(per[V1], dict) else per.keys()) if False else None
        # 逐文档计数结构：{system: {doc: [tp, fp, fn]}} 或 {system: [[tp,fp,fn], ...]}——先探明
        systems = per['systems']
        arr = {k: np.array([systems[k][w] for w in ('tp', 'fp', 'fn')]) for k in systems}
        ndocs = arr[V1].shape[1]
        idx0 = np.random.default_rng(0).integers(0, ndocs, size=(2000, ndocs))
        A, B = arr[V1][:, idx0].sum(-1), arr[B1][:, idx0].sum(-1)
        d = np.array([f1(A[:, i]) - f1(B[:, i]) for i in range(A.shape[1])])
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        hold = json.load(open(FACT / ("holdout_result.json" if batch == "rdhold2" else "holdout_rdhold3_result.json"), encoding="utf-8"))["systems"][V1]["diff_vs_B1_ci"]
        assert abs(lo - hold[0]) < 1e-4 and abs(hi - hold[1]) < 1e-4, (batch, lo, hi, hold)
        out["unweighted_gate_check"][batch] = [round(lo, 6), round(hi, 6)]
        print(f"  {batch}: unweighted frozen-B1 [{lo:+.4f}, {hi:+.4f}] reproduces manuscript")

        gold = VH.holdout_gold(batch)
        dens = np.array([len(gold[d]) for d in sorted(gold)], dtype=float)
        assert len(dens) == ndocs
        # (a) 三层分层：层内重采样、层间按层文档数占比合成
        cuts = np.quantile(dens, [1 / 3, 2 / 3])
        strata = [(dens <= cuts[0]), (dens > cuts[0]) & (dens <= cuts[1]), (dens > cuts[1])]
        rng = np.random.default_rng(0)
        ds = []
        for sel in strata:
            ii = np.nonzero(sel)[0]
            ix = rng.integers(0, len(ii), size=(2000, len(ii)))
            A, B = arr[V1][:, ii][:, ix].sum(-1), arr[B1][:, ii][:, ix].sum(-1)
            ds.append(np.array([f1(A[:, i]) - f1(B[:, i]) for i in range(A.shape[1])]))
        w = np.array([s.mean() if False else (sel.sum() / ndocs) for sel in strata])
        dd = sum(dw * x for dw, x in zip(w, ds))
        lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
        out["stratified"][batch] = {"bounds": [round(lo, 6), round(hi, 6)], "n_strata": [int(s.sum()) for s in strata]}
        print(f"  {batch}: stratified  [{lo:+.4f}, {hi:+.4f}]")
        # (b) 重加权到被剔除组的均值密度（工件只有两组汇总统计，无逐篇清单）：轻文档权重上调
        rr = json.load(open(FACT / "retained_representativeness.json", encoding="utf-8"))
        target = rr["comparison"]["gold_triples"]["removed"]["mean"]
        wts = np.array([max(dv, 0.5) / target for dv in dens])
        ix = rng.integers(0, ndocs, size=(2000, ndocs))
        W = wts[ix]
        A, B = (arr[V1][:, ix] * W).sum(-1), (arr[B1][:, ix] * W).sum(-1)
        dd = np.array([f1(A[:, i]) - f1(B[:, i]) for i in range(A.shape[1])])
        lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
        out["reweighted"][batch] = {"bounds": [round(lo, 6), round(hi, 6)]}
        print(f"  {batch}: reweighted  [{lo:+.4f}, {hi:+.4f}]")
    for batch in out["stratified"]:
        for kind in ("stratified", "reweighted"):
            lo = out[kind][batch]["bounds"][0]
            print(f"  -> {batch} {kind}: lower bound {'>0 (direction unchanged)' if lo > 0 else '<=0 (density-sensitive)'}")
    p = FACT / "density_sensitivity.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
