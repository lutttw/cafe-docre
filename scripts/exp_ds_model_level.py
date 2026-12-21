# -*- coding: utf-8 -*-
"""exp_ds_model_level.py -- KBS 第二轮评审 R5：以模型为 voter 的 Dawid-Skene 臂（post hoc，零 GPU；2026-12-22）

背景  注册基线 B3 的 EM voter 是 24 个（视图, 模型）键（consensus_lib.dawid_skene：voters = sorted(fam)），即把同一
      模型的三个视图当独立标注者——与论文自己的原则 (i)（独立单位是模型）相悖；§6 的总结句又丢了 §2 的两解释限定。
协议（在看任何新结果之前定稿）：
  臂   (V)  view-level：24 个（视图, 模型）voter —— 即注册的 B3，只作正确性门与对照；
       (M)  model-level：8 个模型 voter，模型对三元组投票 ⟺ 其三个视图之一提出该三元组（主变体）；
       (M-fsm) model-level，仅约束视图提出才算（敏感性变体）。
  规则  与 validate_holdout.ds_rule / scierc_score.ds_rule 同构：后验 q 取代 u、f 两个计数，其余不动；Re-DocRED 三集
        做镜像补全，SciERC / BioRED 不做（无镜像表）。阈值 DS_P=(0.5,0.02,0.05,0.05,0.3,0.9) 原样冻结（它们是对 24 voter
        的后验交叉拟合出来的）。
  再拟合  另报 (M-refit)：在开发集上从 DS_P 出发做坐标下降（3 轮）得到的一组阈值，再用于全部文档集——没有交叉拟合，
        是偏乐观的上界，只作参考。
  判读  (a) M 仍低于 CAFE 且配对区间整体在零上 -> "beats … at either voter granularity"；
       (b) 区间含零 -> "与 Dawid-Skene 替代（模型粒度）不可分"，§2 两解释之一（同模型视图相关）得到支持；
       (c) M 高于 CAFE 且区间在零上 -> §6 该从句删除、结论段同步。三种情况都如实入稿，§2 两解释句保留。
  门    (V) 必须逐位复现已入稿的 B3：dev 0.1367 / 批 2 0.1468 / 批 3 0.1612 / SciERC 0.1974；CAFE 冻结规则复现各集主行。
  不做  不改 consensus_lib.py / validate_holdout.py；B3 的已入稿数字不动。
输出 paper/fact_extra/ds_model_level.json
Run: python src/exp_ds_model_level.py   （不带 -I：numpy 在用户 site-packages）
"""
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
import scierc_common as S                  # noqa: E402
import scierc_score as SC                  # noqa: E402
import eval_baselines_holdout as EB        # noqa: E402
from consensus_lib import dawid_skene      # noqa: E402
from docwise_lib import RESULTS, load_constrained, load_uncon  # noqa: E402

FACT = P2 / "paper" / "fact_extra"
DS_P = (0.5, 0.02, 0.05, 0.05, 0.3, 0.9)
SUB8 = VH.SUB8
KINDS = ("PA", "FS", "fsm")
B3_GATE = {"dev": 0.1367, "rdhold2": 0.1468, "rdhold3": 0.1612, "scierc": 0.1974}
CAFE_GATE = {"dev": 0.2254, "rdhold2": 0.1968, "rdhold3": 0.2043,
             "scierc": round(json.load(open(FACT / "scierc_holdout_result.json", encoding="utf-8"))["systems"]["E-frozen (CAFE, a frozen)"]["F1"], 4),
             "biored": round(json.load(open(FACT / "biored_result.json", encoding="utf-8"))["systems"]["frozen rule"]["F1"], 4)}


def ds_predict(cands, q_doc, P, mirror):
    a, b, mu, mf, ks, ku = P
    out = set()
    for x, (s, t1, _u, _f) in cands.items():
        q = q_doc.get(x, 0.0)
        if s > 0 and s >= t1 and (s >= a or (s >= b and q >= mu) or (s >= b and q >= mf)):
            out.add(x)
        elif s > 0 and q >= ks:
            out.add(x)
        elif s == 0 and q >= ku:
            out.add(x)
    return FR.complete(out) if mirror else out


def f1x(c):
    return float(EB.f1(c)[2])


def load(name):
    """-> (docs, gold, scores{doc}, fam24, mirror, keep)"""
    if name in ("dev", "rdhold2", "rdhold3"):
        if name == "dev":
            raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
            gold = {}
            for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
                r = json.loads(line)
                if not r.get("error"):
                    gold[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
            fam = VH.load_views("redocred")
        else:
            raw = json.load(open(RESULTS / "glidre_zero_shot" / VH.HOLDOUTS[name]["raw"], encoding="utf-8"))
            gold = VH.holdout_gold(name)
            fam = VH.load_views(name)
        docs = sorted(gold)
        scores = {d: [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]] for d in docs}
        keep = lambda pred: {d: {x for x in pred[d] if x[1] in VH.lab2code.values()} for d in pred}  # noqa: E731
        return docs, gold, scores, fam, True, keep
    if name == "scierc":
        docs = list(range(S.LIMIT))
        sdocs = SC.docs_of(S.TEST)
        gold = SC.gold_of(sdocs, docs)
        fam = SC.load_family(S.TEST, [t for t, _, _ in S.MODELS8], docs, SC.aliases(sdocs, docs))
        raw = json.load(open(RESULTS / "glidre_zero_shot" / SC.RAW[S.TEST], encoding="utf-8"))
        scores = {d: [(h, t, r, s) for h, t, r, s in raw[str(d)]] for d in docs}
        keep = lambda pred: {d: {x for x in pred[d] if x[1] in SC.RELS} for d in pred}  # noqa: E731
        return docs, gold, scores, fam, False, keep
    if name == "biored":
        DOCS = json.load(open(P2 / "data" / "biored" / "Test_docred.json", encoding="utf-8"))
        docs = list(range(len(DOCS)))
        gold = {i: {(l["h"], l["r"], l["t"]) for l in DOCS[i]["labels"]} for i in docs}
        schema = json.load(open(P2 / "data" / "schema" / "biored_schema.json", encoding="utf-8"))
        RELS = set(schema["relations"].keys()) | set(schema["relations"].values())
        fam = {}
        for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm")):
            for m in SUB8:
                p = RESULTS / m / f"biored__{arm}.jsonl"
                fam[(kind, m)] = ({d: set(t) for d, (t, _c) in load_constrained(p).items()} if arm == "fsm"
                                  else {d: set(t) for d, t in load_uncon(p, "biored").items()})
        raw = json.load(open(RESULTS / "glidre_zero_shot" / "biored_100_raw.json", encoding="utf-8"))
        scores = {d: [(h, t, VH.CODE_OF.get(rel, rel), s) for h, t, rel, s in raw[str(d)]] for d in docs}
        keep = lambda pred: {d: {x for x in pred[d] if x[1] in RELS} for d in pred}  # noqa: E731
        return docs, gold, scores, fam, False, keep
    raise ValueError(name)


def views24(fam, d, models):
    return [(k, fam[(k, m)].get(d, set())) for k in KINDS for m in models]


def run(name, refit_P=None):
    docs, gold, scores, fam, mirror, keep = load(name)
    models = sorted({m for _k, m in fam})
    v24 = {d: views24(fam, d, models) for d in docs}
    cands = {d: FR.build_cands(scores[d], v24[d]) for d in docs}
    cafe = keep({d: (FR.run_document(scores[d], v24[d]) if mirror else FR.select(cands[d], FR.PARAMS)) for d in docs})
    # voter families
    fam_V = fam
    fam_M = {m: {d: set().union(*(fam[(k, m)].get(d, set()) for k in KINDS)) for d in docs} for m in models}
    fam_F = {m: {d: set(fam[("fsm", m)].get(d, set())) for d in docs} for m in models}
    post = {}
    for tag, f in (("V", fam_V), ("M", fam_M), ("M-fsm", fam_F)):
        post[tag], _s, _pi = dawid_skene(f, docs)
    res = {"n_docs": len(docs), "cafe_F1": round(f1x(EB.per_doc(cafe, gold, docs)), 6), "arms": {}}
    c_cafe = EB.per_doc(cafe, gold, docs)
    idx = EB.boot_idx(len(docs))
    preds = {}
    for tag in ("V", "M", "M-fsm"):
        # 与注册的 B3 同构造：ds_rule 的输出不做 schema 过滤（词表外关系计为 FP），只有冻结规则过滤
        preds[tag] = {d: ds_predict(cands[d], post[tag].get(d, {}), DS_P, mirror) for d in docs}
    if refit_P is not None:
        preds["M-refit"] = {d: ds_predict(cands[d], post["M"].get(d, {}), refit_P, mirror) for d in docs}
    for tag, pr in preds.items():
        c = EB.per_doc(pr, gold, docs)
        row = {"F1": round(f1x(c), 6)}
        lo, hi = EB.paired(c_cafe, c, idx)
        row["cafe_minus_arm_ci"] = [round(float(lo), 6), round(float(hi), 6)]
        if tag != "V":
            cv = EB.per_doc(preds["V"], gold, docs)
            lo, hi = EB.paired(c, cv, idx)
            row["arm_minus_view_level_ci"] = [round(float(lo), 6), round(float(hi), 6)]
        res["arms"][tag] = row
    return res, (docs, gold, cands, post["M"], mirror, keep)


def dev_refit(docs, gold, cands, post, mirror, keep):
    """开发集上的坐标下降（3 轮），从 DS_P 出发。"""
    GRID = {0: [0.4, 0.5, 0.6, 0.7, 0.8], 1: [0.01, 0.02, 0.05, 0.1], 2: [0.02, 0.05, 0.1, 0.2, 0.3, 0.4],
            4: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], 5: [0.5, 0.6, 0.7, 0.8, 0.9]}

    def score(P):
        pr = {d: ds_predict(cands[d], post.get(d, {}), P, mirror) for d in docs}
        return f1x(EB.per_doc(pr, gold, docs))

    P = list(DS_P)
    cur = score(tuple(P))
    for _sweep in range(3):
        for i, vals in GRID.items():
            for v in vals:
                if i in (2, 3):
                    Q = list(P); Q[2] = v; Q[3] = v
                else:
                    Q = list(P); Q[i] = v
                f = score(tuple(Q))
                if f > cur + 1e-12:
                    cur, P = f, Q
    return tuple(P), cur


def main():
    out = {"note": "post hoc, exploratory; DS_P frozen for V / M / M-fsm; M-refit = coordinate descent on the development "
                   "documents from DS_P (not cross-fitted; optimistic bound); document-level paired bootstrap 2,000 seed 0",
           "DS_P": list(DS_P), "sets": {}}
    dev_ctx = None
    for name in ("dev", "rdhold2", "rdhold3", "scierc", "biored"):
        res, ctx = run(name)
        if name == "dev":
            dev_ctx = ctx
        fV = round(res["arms"]["V"]["F1"], 4)
        if name in B3_GATE:
            assert abs(fV - B3_GATE[name]) < 5e-5, (name, "view-level DS must reproduce B3", fV, B3_GATE[name])
        assert abs(round(res["cafe_F1"], 4) - CAFE_GATE[name]) < 5e-5, (name, "CAFE frozen rule", res["cafe_F1"], CAFE_GATE[name])
        out["sets"][name] = res
        print(f"[{name:8s}] CAFE {res['cafe_F1']:.4f} | DS view-level {fV:.4f} | DS model-level {res['arms']['M']['F1']:.4f} "
              f"CAFE-M [{res['arms']['M']['cafe_minus_arm_ci'][0]:+.4f}, {res['arms']['M']['cafe_minus_arm_ci'][1]:+.4f}] "
              f"M-V [{res['arms']['M']['arm_minus_view_level_ci'][0]:+.4f}, {res['arms']['M']['arm_minus_view_level_ci'][1]:+.4f}] | "
              f"M-fsm {res['arms']['M-fsm']['F1']:.4f}")
    P, fdev = dev_refit(*dev_ctx)
    out["refit_DS_P"] = list(P)
    out["refit_dev_F1"] = round(fdev, 6)
    for name in ("dev", "rdhold2", "rdhold3", "scierc", "biored"):
        res, _ctx = run(name, refit_P=P)
        out["sets"][name]["arms"]["M-refit"] = res["arms"]["M-refit"]
        r = res["arms"]["M-refit"]
        print(f"[{name:8s}] M-refit {r['F1']:.4f} CAFE-M-refit [{r['cafe_minus_arm_ci'][0]:+.4f}, {r['cafe_minus_arm_ci'][1]:+.4f}]")
    print("refit DS_P =", P, "| dev F1", round(fdev, 4))
    p = FACT / "ds_model_level.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
