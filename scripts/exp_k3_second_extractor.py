# -*- coding: utf-8 -*-
r"""exp_k3_second_extractor.py -- KBS 第三轮评审 S2（作者令执行）：选择层在第二个打分器上的演示
（post hoc demo，零 GPU；2026-12-22）。这不是门，不影响任何已报告数字。

打分器  = B4 蕴含裁判（mDeBERTa-v3 NLI，逐候选三元组概率，单一阈值——与 GLiDRE 相互独立的打分器）。
候选池  = 抽取器 raw 三元组（与 GLiDRE 设置同池）；分数 s(x) = NLI 蕴含概率。
视图    = 已缓存的八模型三视图（redocred 开发集 / rdhold2 批次 2），零新生成。
协议    （demo，简化并在稿中如实标注）：
  阈值  投票阈值 (mu,phi,kappa,kappa0)=(1,2,6,10) 原样继承（视图规模不变）；分数刻度阈值按适配清单在开发集上重推导：
        a = 0.05..0.95 步长 0.05 中 dev micro F1 最大者（设计集内选择，偏乐观——如实标注），b=0.02 不变。
  评测  批次 2（rdhold2，留出文档）一次计分：裁判单独（对内 top-1 且 s >= a_opt）vs CAFE-on-judge（同一 a_opt），
        另报冻结 a=0.6 的 CAFE-on-judge 以显示刻度失配。配对区间 2,000 次、种子 0。
门  ①  裁判分数键覆盖两集合的全部 raw 三元组（缺一键即停）；
    ②  用裁判分数复现注册的 B4 行（B4_PARAMS=(0.5,0.02,0.7,0.95)，batch2 F1 0.1931）——验证装载无误；
    ③  开发集 GLiDRE 分数的冻结规则复现 0.2254（确认视图装载无误）。
输出 paper/fact_extra/second_extractor_demo.json
Run: python src/exp_k3_second_extractor.py   （不带 -I：numpy 在用户 site-packages）"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR                  # noqa: E402
import validate_holdout as VH             # noqa: E402
import eval_baselines_holdout as EB       # noqa: E402
from docwise_lib import RESULTS           # noqa: E402

FACT = P2 / "paper" / "fact_extra"
R = RESULTS / "glidre_zero_shot"
B4_PARAMS = (0.5, 0.02, 0.7, 0.95)


def f1x(c):
    return float(EB.f1(c)[2])


def load(name, raw_fn, nli_fn):
    raw = json.load(open(R / raw_fn, encoding="utf-8"))
    nli = json.load(open(R / nli_fn, encoding="utf-8"))
    gold = (VH.holdout_gold(name) if name in ("rdhold2", "rdhold3") else None)
    if gold is None:
        gold = {}
        for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error"):
                gold[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
    docs = sorted(gold)
    scores = {}
    for d in docs:
        ss = []
        for h, t, rel, sc in raw[str(d)]:
            x = (h, VH.CODE_OF[rel], t)
            key = "|".join(map(str, (d, x[0], x[1], x[2])))
            assert key in nli, (name, d, key)
            ss.append((x[0], x[2], x[1], float(nli[key])))
        scores[d] = ss
    return docs, gold, scores


def views_of(dataset, docs):
    fam = VH.load_views(dataset)
    return {d: [(k, fam[(k, m)].get(d, set())) for k in ("PA", "FS", "fsm") for m in VH.SUB8] for d in docs}


def b4_row(docs, raw, nli):
    """装载正确性门：B4_PARAMS 公式应复现注册的 B4 行。"""
    a, b, m, k = B4_PARAMS
    out = {}
    for d in docs:
        s, n = {}, {}
        for h, t, rel, sc in raw[str(d)]:
            x = (h, VH.CODE_OF[rel], t)
            s[x] = max(s.get(x, 0.0), sc)
            n[x] = nli["|".join(map(str, (d, x[0], x[1], x[2])))]
        top = {}
        for x, sc in s.items():
            top[(x[0], x[2])] = max(top.get((x[0], x[2]), 0.0), sc)
        sel = set()
        for x, sc in s.items():
            if sc > 0 and sc >= top[(x[0], x[2])] and (sc >= a or (sc >= b and n[x] >= m)):
                sel.add(x)
            elif sc > 0 and n[x] >= k:
                sel.add(x)
        out[d] = FR.complete(sel)
    return out


def main():
    # ---- 开发集：阈值重推导 ----
    dev_docs, dev_gold, dev_scores = load("redocred", "redocred100_raw.json", "redocred100_nli.json")
    dev_raw = json.load(open(R / "redocred100_raw.json", encoding="utf-8"))
    dev_nli = json.load(open(R / "redocred100_nli.json", encoding="utf-8"))
    dev_views = views_of("redocred", dev_docs)
    # 视图装载门：GLiDRE 分数的冻结规则应复现 0.2254
    dev_scores_g = {d: [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in dev_raw[str(d)]] for d in dev_docs}
    f_dev_g = f1x(EB.per_doc({d: FR.run_document(dev_scores_g[d], dev_views[d]) for d in dev_docs}, dev_gold, dev_docs))
    assert abs(round(f_dev_g, 4) - 0.2254) < 5e-5, f_dev_g
    keep = lambda pred: {d: {x for x in pred[d] if x[1] in VH.lab2code.values()} for d in dev_docs}  # noqa: E731
    curve = {}
    for k in range(19):
        a = round(0.05 + 0.05 * k, 2)
        P = dict(FR.PARAMS, a=a)
        pred = keep({d: FR.run_document(dev_scores[d], dev_views[d], params=P) for d in dev_docs})
        curve[a] = round(f1x(EB.per_doc(pred, dev_gold, dev_docs)), 6)
    a_opt = max(curve, key=lambda a: (curve[a], -a))
    print("dev curve (judge as scorer):", curve)
    print("a_opt =", a_opt, "dev F1 =", curve[a_opt])

    # ---- 批次 2：一次计分 ----
    b2_docs, b2_gold, b2_scores = load("rdhold2", "rdhold2_100_raw.json", "rdhold2_100_nli.json")
    b2_raw = json.load(open(R / "rdhold2_100_raw.json", encoding="utf-8"))
    b2_nli = json.load(open(R / "rdhold2_100_nli.json", encoding="utf-8"))
    b2_views = views_of("rdhold2", b2_docs)
    # 装载正确性门：B4 公式复现注册行
    b4 = b4_row(b2_docs, b2_raw, b2_nli)
    f_b4 = f1x(EB.per_doc(b4, b2_gold, b2_docs))
    ref_b4 = json.load(open(FACT / "holdout_baselines_extra.json", encoding="utf-8"))
    ref = ref_b4["systems"]["B4 (entailment judge)"]["F1"] if "B4 (entailment judge)" in ref_b4.get("systems", {}) else 0.1931
    assert abs(round(f_b4, 4) - round(ref, 4)) < 5e-5, (f_b4, ref)
    keepb = lambda pred: {d: {x for x in pred[d] if x[1] in VH.lab2code.values()} for d in b2_docs}  # noqa: E731

    def alone(a):
        P = dict(FR.PARAMS, a=a)
        return keepb({d: FR.run_document(b2_scores[d], [], params=P) for d in b2_docs})

    def cafej(a):
        P = dict(FR.PARAMS, a=a)
        return keepb({d: FR.run_document(b2_scores[d], b2_views[d], params=P) for d in b2_docs})

    A0, Aopt, AF = alone(a_opt), cafej(a_opt), cafej(0.6)
    c0, co, cf = (EB.per_doc(x, b2_gold, b2_docs) for x in (A0, Aopt, AF))
    idx = EB.boot_idx(len(b2_docs))
    rows = {"judge_alone_dev_optimal": {"P": round(float(EB.f1(c0)[0]), 6), "R": round(float(EB.f1(c0)[1]), 6), "F1": round(f1x(c0), 6)},
            "cafe_on_judge_a_opt": {"P": round(float(EB.f1(co)[0]), 6), "R": round(float(EB.f1(co)[1]), 6), "F1": round(f1x(co), 6)},
            "cafe_on_judge_a_frozen_0.6": {"P": round(float(EB.f1(cf)[0]), 6), "R": round(float(EB.f1(cf)[1]), 6), "F1": round(f1x(cf), 6)}}
    for tgt, c in (("judge_alone_dev_optimal", c0), ("cafe_on_judge_a_opt", co), ("cafe_on_judge_a_frozen_0.6", cf)):
        lo, hi = EB.paired(c, c0, idx)
        rows[tgt]["minus_judge_alone_point"] = round(f1x(c) - f1x(c0), 6)
        rows[tgt]["minus_judge_alone_ci"] = [round(float(lo), 6), round(float(hi), 6)]
    for k, r in rows.items():
        print(f"  {k:30s} P {r['P']:.4f} R {r['R']:.4f} F1 {r['F1']:.4f} | vs judge-alone {r['minus_judge_alone_point']:+.4f} {r['minus_judge_alone_ci']}")
    out = {"note": "post-hoc demo (author-ordered, not a gate); scorer = the B4 entailment judge (mDeBERTa-v3 NLI) as a second "
                   "single-threshold scorer; candidate pool = the extractor's raw triples; views = the cached eight-model views "
                   "(no new generation); vote thresholds inherited; the score-scale threshold a re-derived on the development "
                   "documents by grid (design-set choice, optimistic, labelled); batch 2 scored once; paired bootstrap 2,000 seed 0",
           "dev_curve_a": {str(k): v for k, v in curve.items()}, "a_opt": a_opt,
           "dev_gate_frozen_rule_glidre": round(f_dev_g, 6), "b4_loading_gate_F1": round(f_b4, 6),
           "rows": rows}
    p = FACT / "second_extractor_demo.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
