# -*- coding: utf-8 -*-
"""frontier_cis_extra.py -- KBS 第二轮评审 R1：归因链第三腿（对最强无 LLM 变体）在开发集与 SciERC 上的配对区间
（post hoc，零 GPU；2026-12-22）

协议（在看任何新结果之前定稿）：
  目的  Table B.1 只给批 2、批 3 印了 "CAFE 减变体" 的配对区间；开发集与 SciERC 两列没有区间，
        而 §5.1 以它们为据写了 "reliable margin" 与 "three of the four document sets"。
  构造  与 frontier_cis.py 逐行同式：文档级配对 percentile bootstrap，2,000 次，default_rng(0)，
        EB.per_doc / EB.paired。变体 = 冻结规则喂给空的 LLM 证据、a 换成 tau（抽取器逐对最高分 + 逆向补全）。
        开发集走 validate_holdout.py --dev 的路径；SciERC 走 validate_scierc.py 的路径（修正案 E 预注册的
        实体名别名回退解析；本 schema 无镜像表，变体 = FR.select(FR.build_cands(scores, []), params)）。
        tau ∈ {0.25 … 0.55}。
  判读  对每个文档集，只在变体最优阈值（变体 F1 最大者）处看区间：下界 > 0 记 "above"；否则记 "not separable"。
        下界满足 0 < 下界 < 0.001 的阈值不作分离依据（bootstrap 种子噪声级）。
  门    先复现已入稿数字才写文件：开发集冻结规则 0.2254 / B0 0.1952 / 变体 0.215·0.218·0.215·0.215；
        SciERC 冻结规则 0.210 / 变体 0.145·0.151·0.153·0.153（tau=0.50：0.164）；批 2、批 3 的区间与
        frontier_cis.json 逐位一致（回归）。
  不做  不改 frontier_cis.py、不覆盖 frontier_cis.json；不改任何已入稿数字。
输出 paper/fact_extra/frontier_cis_extra.json
Run: python src/frontier_cis_extra.py   （不带 -I：numpy 在用户 site-packages）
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
import validate_holdout as VH    # noqa: E402
import frozen_rule as FR         # noqa: E402
import eval_baselines_holdout as EB  # noqa: E402
import scierc_common as S       # noqa: E402
import scierc_score as SC       # noqa: E402

FACT = P2 / "paper" / "fact_extra"
TAUS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
GATE = {
    "dev": {"v1": 0.2254, "backbone": 0.1952, "mir": {0.25: 0.215, 0.30: 0.218, 0.35: 0.215, 0.40: 0.215}},
    "scierc": {"v1": 0.2097, "mir": {0.25: 0.145, 0.30: 0.151, 0.35: 0.153, 0.40: 0.153, 0.50: 0.164}},
}


def f1x(c):
    return float(EB.f1(c)[2])


def leg(name, docs, gold, v1, mir_of, idx, gate, backbone=None):
    c_v1 = EB.per_doc(v1, gold, docs)
    f_v1 = round(f1x(c_v1), 4)
    assert abs(f_v1 - gate["v1"]) < 5e-5, (name, "frozen rule", f_v1, gate["v1"])
    out = {"n_docs": len(docs), "n_gold": int(sum(len(g) for g in gold.values())),
           "v1_F1": round(f1x(c_v1), 6), "by_tau": {}}
    if backbone is not None:
        c0 = EB.per_doc(backbone, gold, docs)
        assert abs(round(f1x(c0), 4) - gate["backbone"]) < 5e-5, (name, "backbone", f1x(c0))
        out["backbone_F1"] = round(f1x(c0), 6)
    rows = {}
    for tau in TAUS:
        c_m = EB.per_doc(mir_of(tau), gold, docs)
        fm = round(f1x(c_m), 3)          # Table B.1 prints three decimals
        if tau in gate["mir"]:
            assert abs(fm - gate["mir"][tau]) < 5e-5, (name, tau, fm, gate["mir"][tau])
        lo, hi = EB.paired(c_v1, c_m, idx)
        rows[tau] = {"variant_F1": round(f1x(c_m), 6),
                     "v1_minus_variant_ci": [round(float(lo), 6), round(float(hi), 6)],
                     "v1_minus_variant_point": round(f1x(c_v1) - f1x(c_m), 6)}
    best = max(rows, key=lambda t: rows[t]["variant_F1"])
    lo, hi = rows[best]["v1_minus_variant_ci"]
    out["variant_best_tau"] = best
    out["verdict_at_variant_best"] = "above zero" if lo > 0 else "not separable"
    out["by_tau"] = {f"tau={t:.2f}": r for t, r in rows.items()}
    for t in TAUS:
        r = rows[t]
        print(f"  {name:7s} CAFE {f_v1:.3f} - variant@{t:.2f} ({r['variant_F1']:.4f}): "
              f"{r['v1_minus_variant_point']:+.4f}  CI [{r['v1_minus_variant_ci'][0]:+.4f}, {r['v1_minus_variant_ci'][1]:+.4f}]")
    print(f"  {name:7s} variant best tau={best:.2f} -> {out['verdict_at_variant_best']}")
    return out


def main():
    out = {"note": "post hoc, exploratory; same construction as frontier_cis.py; "
                   "verdict read at the variant's best threshold only",
           "taus": TAUS}

    # ---- 开发集（validate_holdout.py --dev 路径）----
    raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
    gold = {}
    for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            gold[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
    docs = sorted(gold)
    fam = VH.load_views("redocred")
    sc = {d: [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]] for d in docs}

    def keep(pred):
        return {d: {x for x in pred[d] if x[1] in VH.lab2code.values()} for d in pred}

    v1 = keep({d: FR.run_document(sc[d], [(k, fam[(k, m)].get(d, set())) for k in ("PA", "FS", "fsm") for m in VH.SUB8]) for d in docs})
    b0 = keep({d: FR.run_document(sc[d], []) for d in docs})
    idx = EB.boot_idx(len(docs))
    out["dev"] = leg("dev", docs, gold, v1, lambda tau: keep({d: FR.run_document(sc[d], [], params=dict(FR.PARAMS, a=tau)) for d in docs}), idx, GATE["dev"], backbone=b0)

    # ---- SciERC（validate_scierc.py 路径）----
    doc_ids = list(range(S.LIMIT))
    sdocs = SC.docs_of(S.TEST)
    sgold = SC.gold_of(sdocs, doc_ids)
    sfam = SC.load_family(S.TEST, [t for t, _, _ in S.MODELS8], doc_ids, SC.aliases(sdocs, doc_ids))
    sraw = json.load(open(RESULTS / "glidre_zero_shot" / SC.RAW[S.TEST], encoding="utf-8"))
    tags = [t for t, _, _ in S.MODELS8]

    def skeep(pred):
        return {d: {x for x in pred[d] if x[1] in SC.RELS} for d in doc_ids}

    v1s = {d: set(FR.select(FR.build_cands([(h, t, r, s) for h, t, r, s in sraw[str(d)]],
                                        [(k, sfam[(k, tag)].get(d, set())) for k in ("PA", "FS", "fsm") for tag in tags]),
                           FR.PARAMS)) for d in doc_ids}
    idx = EB.boot_idx(len(doc_ids))
    # 冻结规则门值取自已入稿工件（scierc_holdout_result.json 的 E-frozen 行），不手写
    GATE["scierc"]["v1"] = round(json.load(open(FACT / "scierc_holdout_result.json", encoding="utf-8"))
                                 ["systems"]["E-frozen (CAFE, a frozen)"]["F1"], 4)
    out["scierc"] = leg("scierc", doc_ids, sgold, skeep(v1s),
                        lambda tau: skeep({d: set(FR.select(FR.build_cands([(h, t, r, s) for h, t, r, s in sraw[str(d)]], []),
                                                          dict(FR.PARAMS, a=tau))) for d in doc_ids}), idx, GATE["scierc"])

    # ---- 回归：批 2 / 批 3 与已入稿的 frontier_cis.json 逐位一致 ----
    ref = json.load(open(FACT / "frontier_cis.json", encoding="utf-8"))["cafe_minus_mirror"]
    for batch in ("rdhold2", "rdhold3"):
        braw = json.load(open(RESULTS / "glidre_zero_shot" / VH.HOLDOUTS[batch]["raw"], encoding="utf-8"))
        bgold = VH.holdout_gold(batch)
        bdocs = sorted(bgold)
        mapped = {d: [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in braw[str(d)]] for d in bdocs}
        bfam = VH.load_views(batch)
        bv1 = keep({d: FR.run_document(mapped[d], [(k, bfam[(k, m)].get(d, set())) for k in ("PA", "FS", "fsm") for m in VH.SUB8]) for d in bdocs})
        assert abs(round(f1x(EB.per_doc(bv1, bgold, bdocs)), 4) - round(ref[batch]["v1_F1"], 4)) < 5e-5, batch
        bidx = EB.boot_idx(len(bdocs))
        for tau in (0.25, 0.30, 0.35, 0.40):
            cm = EB.per_doc(keep({d: FR.run_document(mapped[d], [], params=dict(FR.PARAMS, a=tau)) for d in bdocs}), bgold, bdocs)
            lo, hi = EB.paired(EB.per_doc(bv1, bgold, bdocs), cm, bidx)
            r = ref[batch][f"tau={tau}"]["v1_minus_mirror_ci"]
            assert abs(lo - r[0]) < 1e-4 and abs(hi - r[1]) < 1e-4, (batch, tau, lo, hi, r)
    print("  regression: batch 2 / batch 3 intervals reproduce frontier_cis.json")

    p = FACT / "frontier_cis_extra.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nwritten {p}")


if __name__ == "__main__":
    main()
