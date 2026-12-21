# -*- coding: utf-8 -*-
"""exp_pooled_adjusted.py -- EB3（TASLP R9 更强项）：两确认批合并估计 + 门外比较的 Holm 校正 p 值（CPU 分钟级）

协议（在看任何结果之前定稿）：
  目的  (a) 把两个确认批合并（245 篇，按批分层重采样）重估主要比较的配对区间；
        (b) 对批次 3 与 SciERC 的"门外正数"比较族给 Holm 校正的两-sided 自助 p 值
            （族 = 批次 3：v1−B4 蕴含裁判、v1−B6、v1−B1b、v1−B0、v1−B2、v1−B3、v1.1−v1、v1.1−B1；
             SciERC：E-frozen−consensus-only、E-frozen−Dawid-Skene）。
  输入  holdout_perdoc_counts.json / holdout3_perdoc_counts.json（判决时落盘的逐篇 TP/FP/FN，同序同重采样）、
        scierc_holdout_perdoc_counts.json；B4 的逐篇预测由 _eval_b4_rdhold3.b4_predictions 从缓存重建。
  正确性门  ① 逐篇计数重算的 F1 必须逐位复现已入稿工件（holdout_result.json、holdout3_result.json、
            scierc_holdout_result.json）；② B4 重建的 F1 必须复现 holdout3_b4.json 的 0.18456。
            任一不符即停、不写文件。
  判读  合并估计与校正 p 值都标 post-hoc；不替换每批各自读门的主叙事。
Run: python -I src/exp_pooled_adjusted.py   （CPU 约 2-4 分钟）
"""
import json, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import validate_holdout as VH            # noqa: E402
import eval_baselines_holdout as EB      # noqa: E402  (per_doc / f1 / paired 同式机械)
import _eval_b4_rdhold3 as B4M           # noqa: E402  (b4_predictions：缓存重建，只读)

OUT = P2 / "paper" / "fact_extra"
V1, B1, B0 = "frozen rule (+mirror)", "GLiDRE@0.3 (B1)", "extractor backbone (B0)"
CLO = "frozen rule + closure (v1.1)"


def f1s(tp, fp, fn):
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    return 2 * P * R / (P + R) if P + R else 0.0


def boot_ci(cA, cB, idx):
    a = cA[:, idx].sum(-1)
    b = cB[:, idx].sum(-1)
    fa = np.array([f1s(*a[:, i]) for i in range(a.shape[1])])
    fb = np.array([f1s(*b[:, i]) for i in range(b.shape[1])])
    d = fa - fb
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        v = (m - rank) * ps[i]
        run = max(run, v)
        adj[i] = min(run, 1.0)
    return adj


def main():
    pd2 = json.load(open(OUT / "holdout_perdoc_counts.json", encoding="utf-8"))
    pd3 = json.load(open(OUT / "holdout3_perdoc_counts.json", encoding="utf-8"))
    sci = json.load(open(OUT / "scierc_holdout_perdoc_counts.json", encoding="utf-8"))

    def arr(pd, sysname):
        s = pd["systems"][sysname]
        return np.array([s["tp"], s["fp"], s["fn"]], float)

    # 正确性门 ①：逐篇计数 -> F1 与登记工件逐位一致
    for pd, regf, key in ((pd2, "holdout_result.json", V1), (pd3, "holdout_rdhold3_result.json", V1)):
        reg = json.load(open(OUT / regf, encoding="utf-8"))["systems"][key]["F1"]
        c = arr(pd, key)
        assert abs(f1s(c.sum(0)[0] if c.ndim > 1 else 0, 0, 0)) >= 0 and abs(
            f1s(c[0].sum(), c[1].sum(), c[2].sum()) - reg) < 1e-6, f"perdoc F1 mismatch vs {regf}"
    regsci = json.load(open(OUT / "scierc_holdout_result.json", encoding="utf-8"))["systems"]
    csci = arr(sci, "E-frozen (CAFE, a frozen)")
    assert abs(f1s(csci[0].sum(), csci[1].sum(), csci[2].sum()) - regsci["E-frozen (CAFE, a frozen)"]["F1"]) < 1e-6
    print("gate 1 PASS: perdoc counts reproduce all three registered artifacts")

    # 正确性门 ②：B4 重建
    docs3 = pd3["docs"]
    gold3 = VH.holdout_gold("rdhold3")
    pred_b4 = B4M.b4_predictions(docs3)
    b4c = np.zeros((3, len(docs3)))
    for i, d in enumerate(docs3):
        p, g = pred_b4[d], gold3[d]
        tp = len(p & g)
        b4c[:, i] = (tp, len(p) - tp, len(g) - tp)
    regb4 = json.load(open(OUT / "holdout3_b4.json", encoding="utf-8"))["F1"]
    assert abs(f1s(b4c[0].sum(), b4c[1].sum(), b4c[2].sum()) - regb4) < 1e-6, "B4 reconstruction mismatch"
    print(f"gate 2 PASS: B4 reconstructed F1 matches registered {regb4:.4f}")

    rng = np.random.default_rng(0)
    idx2 = rng.integers(0, len(pd2["docs"]), size=(2000, len(pd2["docs"])))
    idx3 = rng.integers(0, len(pd3["docs"]), size=(2000, len(pd3["docs"])))
    res = {"pooled": {}, "holm_batch3": {}, "holm_scierc": {},
           "note": "post-hoc; stratified pooled bootstrap (100 + 145 docs, 2000 replicates, seed 0); "
                   "does not replace per-batch gate reading"}

    # (a) 合并估计
    print("\npooled (245 docs, stratified):  system pair -> 95% CI")
    for ka, kb in ((V1, B1), (V1, B0), (CLO, V1), (CLO, B1), (CLO, B0),
                   ("frozen rule, no mirror (B6)", B1), (V1, "LLM-only vote>=3 (B2)"),
                   (V1, "Dawid-Skene evidence rule (B3)")):
        a = arr(pd2, ka)[:, idx2].sum(-1) + arr(pd3, ka)[:, idx3].sum(-1)
        b = arr(pd2, kb)[:, idx2].sum(-1) + arr(pd3, kb)[:, idx3].sum(-1)
        fa = np.array([f1s(*a[:, i]) for i in range(2000)])
        fb = np.array([f1s(*b[:, i]) for i in range(2000)])
        d = fa - fb
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        ta = arr(pd2, ka).sum(-1) + arr(pd3, ka).sum(-1)
        tb = arr(pd2, kb).sum(-1) + arr(pd3, kb).sum(-1)
        pt = f1s(*ta) - f1s(*tb)
        res["pooled"][f"{ka} minus {kb}"] = {"point": round(pt, 4), "ci": [round(lo, 4), round(hi, 4)]}
        print(f"  {ka[:34]:34s} - {kb[:30]:30s} {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # (b) 批次 3 门外族：Holm 校正 p
    C = {k: arr(pd3, k) for k in (V1, B1, B0, "frozen rule, no mirror (B6)", "GLiDRE@0.4 (B1b)",
                                  "LLM-only vote>=3 (B2)", "Dawid-Skene evidence rule (B3)", CLO)}
    C["B4 (entailment judge)"] = b4c
    fam3 = [(V1, "B4 (entailment judge)"), (V1, "frozen rule, no mirror (B6)"), (V1, "GLiDRE@0.4 (B1b)"),
            (V1, B0), (V1, "LLM-only vote>=3 (B2)"), (V1, "Dawid-Skene evidence rule (B3)"),
            (CLO, V1), (CLO, B1)]
    print("\nbatch-3 gate-external family, Holm-adjusted two-sided bootstrap p:")
    ps = []
    for ka, kb in fam3:
        idx = rng2 = None  # 批次 3 单独用 seed 0 的 idx3（与判决同式）
        a = C[ka][:, idx3].sum(-1)
        b = C[kb][:, idx3].sum(-1)
        fa = np.array([f1s(*a[:, i]) for i in range(2000)])
        fb = np.array([f1s(*b[:, i]) for i in range(2000)])
        d = fa - fb
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        p = max(2 * min(float((d <= 0).mean()), float((d >= 0).mean())), 1 / 2001)
        ps.append(p)
        res["holm_batch3"][f"{ka} minus {kb}"] = {"ci": [round(lo, 4), round(hi, 4)], "p_raw": round(p, 5)}
    adj = holm(np.array(ps))
    for (ka, kb), p, a_ in zip(fam3, ps, adj):
        res["holm_batch3"][f"{ka} minus {kb}"]["p_holm"] = round(float(a_), 5)
        print(f"  {ka[:30]:30s} - {kb[:30]:30s} p_raw={p:.4f} p_holm={a_:.4f}")

    # (c) SciERC 两项
    famS = [("E-frozen (CAFE, a frozen)", "LLM-only vote>=3"),
            ("E-frozen (CAFE, a frozen)", "Dawid-Skene evidence rule")]
    rngS = np.random.default_rng(0)
    idxS = rngS.integers(0, 100, size=(2000, 100))
    print("\nSciERC gate-external family (registered secondary items, exploratory):")
    ps = []
    for ka, kb in famS:
        a = arr(sci, ka)[:, idxS].sum(-1)
        b = arr(sci, kb)[:, idxS].sum(-1)
        fa = np.array([f1s(*a[:, i]) for i in range(2000)])
        fb = np.array([f1s(*b[:, i]) for i in range(2000)])
        d = fa - fb
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        p = max(2 * min(float((d <= 0).mean()), float((d >= 0).mean())), 1 / 2001)
        ps.append(p)
        res["holm_scierc"][f"{ka} minus {kb}"] = {"ci": [round(lo, 4), round(hi, 4)], "p_raw": round(p, 5)}
    adj = holm(np.array(ps))
    for (ka, kb), p, a_ in zip(famS, ps, adj):
        res["holm_scierc"][f"{ka} minus {kb}"]["p_holm"] = round(float(a_), 5)
        print(f"  {ka[:30]:30s} - {kb[:30]:30s} p_raw={p:.4f} p_holm={a_:.4f}")

    out = OUT / "pooled_and_adjusted.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nwritten {out}  ALL GATES PASS")


if __name__ == "__main__":
    main()
