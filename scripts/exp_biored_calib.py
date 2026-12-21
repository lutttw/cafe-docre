# -*- coding: utf-8 -*-
r"""exp_biored_calib.py -- KBS 第二轮评审 R4 完整修复：BioRED 的 dev-optimal 基线 B1' 与 a 重拟合诊断臂
（post hoc，CPU；2026-12-22。与 SciERC 的区别：SciERC 的三项数值准备在测试视图生成之前完成并落盘，
本脚本在 BioRED 测试集结果已知之后才运行，是诊断不是确认。）

协议（在看任何新结果之前定稿；照 scierc_calib.py 与 validate_scierc.py 的做法）：
  B1'    抽取器在 BioRED 验证集（100 篇）上的最优固定阈值，网格 0.10..0.90 步长 0.05；并列取较小的阈值。
         只用验证集金标（验证集是开发用的），不读测试集。
  a 重拟合  q = Re-DocRED 开发集全部候选分数中 <= 0.6 的比例；a_recal = BioRED 训练集候选分数中使
         "<= v 的比例 >= q" 成立的最小分数 v。不用任何金标。
  测试集臂  B1'（抽取器单独在 B1' 阈值）、CAFE with a re-fitted（冻结规则、a = a_recal、冻结八模型视图）、
         其 backbone（同一规则喂空证据、a = a_recal）。配对区间：文档级 percentile bootstrap 2,000 次、种子 0。
  判读  无论方向如实入稿：冻结规则对 B1' 的区间在零上 -> "不是弱默认阈值的产物" 在 BioRED 上也成立；
         重拟合臂高于冻结规则且区间在零上 -> 报告零适配代价。
  门    冻结规则 / GLiDRE@0.3 / backbone 的 F1 必须逐位复现 biored_result.json。
输入 results/glidre_zero_shot/{biored_dev_100_raw,biored_train_400_raw,biored_100_raw,redocred100_raw}.json
输出 paper/fact_extra/biored_calibration.json、biored_result_extra.json
Run: python src/exp_biored_calib.py   （不带 -I：numpy 在用户 site-packages）"""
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
from docwise_lib import RESULTS, load_constrained, load_uncon  # noqa: E402

FACT = P2 / "paper" / "fact_extra"
R = RESULTS / "glidre_zero_shot"
SUB8 = VH.SUB8
A_FROZEN = 0.6
schema = json.load(open(P2 / "data" / "schema" / "biored_schema.json", encoding="utf-8"))
RELS = set(schema["relations"].keys()) | set(schema["relations"].values())


def f1x(c):
    return float(EB.f1(c)[2])


def gold_of(docs):
    return {i: {(l["h"], l["r"], l["t"]) for l in d["labels"]} for i, d in enumerate(docs)}


def main():
    dev = json.load(open(P2 / "data" / "biored" / "Dev_docred.json", encoding="utf-8"))
    test = json.load(open(P2 / "data" / "biored" / "Test_docred.json", encoding="utf-8"))
    raw_dev = json.load(open(R / "biored_dev_100_raw.json", encoding="utf-8"))
    raw_train = json.load(open(R / "biored_train_400_raw.json", encoding="utf-8"))
    raw_test = json.load(open(R / "biored_100_raw.json", encoding="utf-8"))
    raw_rd = json.load(open(R / "redocred100_raw.json", encoding="utf-8"))
    assert len(dev) == 100 and len(test) == 100 and len(raw_train) == 400

    # ---- B1'：验证集最优固定阈值 ----
    dev_ids = list(range(len(dev)))
    dg = gold_of(dev)
    curve = {}
    for k in range(17):
        tau = round(0.10 + 0.05 * k, 2)
        pred = {i: {(h, r, t) for h, t, r, s in raw_dev[str(i)] if s >= tau} for i in dev_ids}
        curve[tau] = round(f1x(EB.per_doc(pred, dg, dev_ids)), 6)
    best_f = max(curve.values())
    tau_b1p = min(t for t, f in curve.items() if abs(f - best_f) < 1e-12)

    # ---- a 重拟合 ----
    rd_scores = sorted(x[3] for v in raw_rd.values() for x in v)
    tr_scores = sorted(x[3] for v in raw_train.values() for x in v)
    q = sum(1 for s in rd_scores if s <= A_FROZEN) / len(rd_scores)
    k_need = next(i for i, s in enumerate(tr_scores) if (i + 1) / len(tr_scores) >= q)
    a_recal = tr_scores[k_need]

    # ---- 测试集臂 ----
    ids = list(range(len(test)))
    gold = gold_of(test)
    scores = {d: [(h, t, VH.CODE_OF.get(rel, rel), s) for h, t, rel, s in raw_test[str(d)]] for d in ids}
    fam = {}
    for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm")):
        for m in SUB8:
            p = RESULTS / m / f"biored__{arm}.jsonl"
            fam[(kind, m)] = ({d: set(t) for d, (t, _c) in load_constrained(p).items()} if arm == "fsm"
                              else {d: set(t) for d, t in load_uncon(p, "biored").items()})
    views = {d: [(k, fam[(k, m)].get(d, set())) for k in ("PA", "FS", "fsm") for m in SUB8] for d in ids}
    keep = lambda pred: {d: {x for x in pred[d] if x[1] in RELS} for d in ids}  # noqa: E731
    P_REC = dict(FR.PARAMS, a=a_recal)
    S = {
        "frozen rule": keep({d: FR.select(FR.build_cands(scores[d], views[d]), FR.PARAMS) for d in ids}),
        "GLiDRE@0.3 (default threshold)": {d: {(h, r, t) for h, t, r, s in scores[d] if s >= 0.3} for d in ids},
        "GLiDRE@B1prime (dev-optimal threshold)": {d: {(h, r, t) for h, t, r, s in scores[d] if s >= tau_b1p} for d in ids},
        "extractor backbone (no model evidence)": keep({d: FR.select(FR.build_cands(scores[d], []), FR.PARAMS) for d in ids}),
        "frozen rule, a re-fitted": keep({d: FR.select(FR.build_cands(scores[d], views[d]), P_REC) for d in ids}),
        "extractor backbone, a re-fitted": keep({d: FR.select(FR.build_cands(scores[d], []), P_REC) for d in ids}),
    }
    C = {k: EB.per_doc(v, gold, ids) for k, v in S.items()}
    ref = json.load(open(FACT / "biored_result.json", encoding="utf-8"))["systems"]
    for k_ref, k in (("frozen rule", "frozen rule"), ("GLiDRE@0.3 (B1)", "GLiDRE@0.3 (default threshold)"),
                     ("extractor backbone (B0)", "extractor backbone (no model evidence)")):
        assert abs(f1x(C[k]) - ref[k_ref]["F1"]) < 5e-7, (k, f1x(C[k]), ref[k_ref]["F1"])   # 工件存 6 位小数
    idx = EB.boot_idx(len(ids))
    res = {k: {"P": round(float(EB.f1(c)[0]), 6), "R": round(float(EB.f1(c)[1]), 6), "F1": round(f1x(c), 6)} for k, c in C.items()}
    PAIRS = (("frozen rule", "GLiDRE@B1prime (dev-optimal threshold)"), ("frozen rule", "GLiDRE@0.3 (default threshold)"),
             ("frozen rule, a re-fitted", "frozen rule"), ("frozen rule, a re-fitted", "GLiDRE@B1prime (dev-optimal threshold)"),
             ("frozen rule, a re-fitted", "extractor backbone, a re-fitted"), ("frozen rule, a re-fitted", "frozen rule, a re-fitted"),
             ("extractor backbone, a re-fitted", "GLiDRE@B1prime (dev-optimal threshold)"),
             ("frozen rule", "extractor backbone (no model evidence)"))
    cis = {}
    for a, b in PAIRS:
        if a == b:
            continue
        lo, hi = EB.paired(C[a], C[b], idx)
        cis[f"{a} minus {b}"] = {"point": round(f1x(C[a]) - f1x(C[b]), 6), "ci": [round(float(lo), 6), round(float(hi), 6)]}
    cal = {"note": "post hoc diagnostic, run after the BioRED test-set result was known (unlike SciERC, where the calibration preceded the test views)",
           "B1prime": {"dev_documents": 100, "threshold": tau_b1p, "dev_micro_F1": curve[tau_b1p], "grid": {str(k): v for k, v in curve.items()},
                       "rule": "best fixed threshold on the development documents, grid 0.10-0.90 step 0.05, ties to the smaller threshold; development gold only"},
           "recalibration": {"a_frozen": A_FROZEN, "q_at_a_frozen_in_redocred_dev": round(q, 6), "a_recal": a_recal,
                             "redocred_dev_candidates": len(rd_scores), "biored_train_candidates": len(tr_scores),
                             "share_of_scores_at_or_below_0.6": {"redocred_dev": round(q, 4),
                                                                 "biored_train": round(sum(1 for s in tr_scores if s <= A_FROZEN) / len(tr_scores), 4)},
                             "definition": "q = share of Re-DocRED dev candidate scores <= 0.6; a_recal = smallest BioRED-train candidate score v with share(scores <= v) >= q; no gold read"}}
    out = {"systems": res, "paired_differences": cis, "calibration": {"B1prime_threshold": tau_b1p, "a_recal": a_recal},
           "note": "post hoc, exploratory; document-level paired percentile bootstrap, 2,000 resamples, seed 0"}
    json.dump(cal, open(FACT / "biored_calibration.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(out, open(FACT / "biored_result_extra.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for k, v in res.items():
        print(f"  {k:42s} P {v['P']:.4f} R {v['R']:.4f} F1 {v['F1']:.4f}")
    for k, v in cis.items():
        print(f"  {k:80s} {v['point']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
    print(f"B1' threshold {tau_b1p} (dev F1 {curve[tau_b1p]:.4f}); a_recal {a_recal:.4f} (q {q:.4f})")
    print("written biored_calibration.json, biored_result_extra.json")


if __name__ == "__main__":
    main()
