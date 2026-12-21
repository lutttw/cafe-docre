# -*- coding: utf-8 -*-
"""exp_pool7_curve.py -- EA2(c)（TASLP R7）：七模型数曲线（开发集，post-hoc，CPU）

协议（在看任何结果之前定稿）：
  目的  图 2(b) 的模型数曲线目前是八模型池（k=1/2/4/8，全部 C(8,k) 组合）；Falcon3-1B 近零产出把
        小 k 端拉低。计算七模型池（去 Falcon3-1B）的同口径曲线 k=1/2/4/7 全组合，与八模型曲线并列，
        供"图 2(b) 改用七模型池、八模型降为补充材料"的决策与题注改写。
  机械  与 exp_ablation_pack.f1_of 完全同口径（frozen_rule + 镜像，开发集 100 篇，文档内 micro F1）；
        本脚本自带实现，不 import exp_ablation_pack（它是脚本、import 即全量执行）。
  正确性门  七模型全集 F1 与八模型 k=7 去掉 Falcon3-1B 的含义一致——用冻结配置复现开发参考数
        v1(8)=0.2254 与 v1.1(8)=0.2470 后再算曲线；不符即停。
  不做  不改冻结实现；不覆盖 ablation_pack.json。
Run: python -I src/exp_pool7_curve.py   （CPU 约 2-3 分钟）
"""
import itertools, json, sys, time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR           # noqa: E402
import validate_holdout as VH      # noqa: E402
from docwise_lib import RESULTS, family, gold_of   # noqa: E402

OUT = HERE.parent / "paper" / "fact_extra"
CANON8 = list(VH.SUB8)
CANON7 = [m for m in CANON8 if m != "Falcon3-1B"]
KINDS = ("PA", "FS", "fsm")

raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
gold = gold_of("redocred", "Qwen2.5-3B")
docs = sorted(gold)
scores = {d: [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]] for d in docs}
fam = {k: family("redocred", arm, CANON8) for k, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm"))}
SCHEMA = set(VH.lab2code.values())


def f1_of(models):
    tp = fp = fn = 0
    for d in docs:
        views = [(k, fam[k][m].get(d, set())) for k in KINDS for m in models]
        pred = FR.select(FR.build_cands(scores[d], views), FR.PARAMS)
        pred = FR.complete(pred)
        pred = {x for x in pred if x[1] in SCHEMA}
        g = gold[d]
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return round(2 * P * R / (P + R) if P + R else 0.0, 4)


t0 = time.time()
gate8, gate7 = f1_of(CANON8), f1_of(CANON7)
print(f"gate: v1(8 models)={gate8:.4f} (expect 0.2254)   v1(7 models, no Falcon3-1B)={gate7:.4f}")
assert abs(gate8 - 0.2254) < 5e-4, "frozen config does not reproduce 0.2254 -- abort"
res = {"pool8_full": gate8, "pool7_full": gate7, "model_curve7": {}, "singles7": {}}
for k in (1, 2, 4, 7):
    vals = sorted(f1_of(list(c)) for c in itertools.combinations(CANON7, k))
    res["model_curve7"][f"k={k} (C(7,{k})={len(vals)})"] = {
        "mean": round(sum(vals) / len(vals), 4), "min": vals[0], "max": vals[-1]}
    print(f"  7-pool k={k}: mean {res['model_curve7'][f'k={k} (C(7,{k})={len(vals)})']['mean']:.4f}  "
          f"min {vals[0]:.4f}  max {vals[-1]:.4f}  over {len(vals)} combos")
for m in CANON7:
    res["singles7"][m] = f1_of([m])
print("  singles:", {k: v for k, v in res["singles7"].items()})
res["meta"] = {"note": "post-hoc companion to ablation_pack.json model_curve; dev docs 0-99; frozen rule + mirror",
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
out = OUT / "pool7_model_curve.json"
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"written {out}  ({time.time() - t0:.0f} s)")
