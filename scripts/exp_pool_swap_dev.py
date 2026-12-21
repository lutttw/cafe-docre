# -*- coding: utf-8 -*-
"""exp_pool_swap_dev.py -- 换池臂的开发集预览（post-hoc，零 GPU）：
EB2 的换池（deepseek-coder -> Llama-3.2-1B）先在 100 篇开发文档上算一遍（两个模型的开发视图都在缓存里）。
这是设计集上的方向性读数，不是确认批的结果；EB2 的确认批结果另由 _eb2_reeval.py 产出。

协议（先于运行定稿）：
  口径   与 exp_ablation_pack / exp_pool7_curve 完全一致（冻结规则 + 镜像，文档内 micro F1；另报 + 闭包）。
  正确性门  登记 8 模型池必须复现开发参考数 v1 = 0.2254 与 v1.1 = 0.2470，不符即停、不写文件。
  判读   只陈述五个池的 F1：登记池 / 去 deepseek-coder / 换池（7 + Llama-3.2-1B） / 去 Falcon3-1B /
         活换池（去 Falcon3-1B 与 deepseek-coder，+ Llama-3.2-1B）。
  不做   不改冻结实现；不覆盖已入稿工件。
输出   paper/fact_extra/pool_swap_dev_preview.json
Run: python -I src/exp_pool_swap_dev.py   （CPU 约 10 秒）
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR          # noqa: E402
import closure_rule as CR         # noqa: E402
import validate_holdout as VH     # noqa: E402
from docwise_lib import RESULTS, family, gold_of   # noqa: E402

OUT = HERE.parent / "paper" / "fact_extra"
FULL = list(VH.SUB8)
NO_DS = [m for m in FULL if m != "deepseek-coder"]
NO_FAL = [m for m in FULL if m != "Falcon3-1B"]
POOLS = {
    "registered (8)": FULL,
    "minus deepseek-coder (7)": NO_DS,
    "swap: 7 + Llama-3.2-1B (8)": NO_DS + ["Llama-3.2-1B"],
    "minus Falcon3-1B (7)": NO_FAL,
    "live swap: 6 + Llama-3.2-1B (7)": [m for m in FULL if m not in ("Falcon3-1B", "deepseek-coder")] + ["Llama-3.2-1B"],
}
raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
gold = gold_of("redocred", "Qwen2.5-3B")
docs = sorted(gold)
scores = {d: [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]] for d in docs}
SCHEMA = set(VH.lab2code.values())
ALLM = sorted({m for p in POOLS.values() for m in p})
fam = {k: family("redocred", arm, ALLM) for k, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm"))}


def prf(models, closure=False):
    tp = fp = fn = 0
    for d in docs:
        views = [(k, fam[k][m].get(d, set())) for k in ("PA", "FS", "fsm") for m in models]
        pred = FR.complete(FR.select(FR.build_cands(scores[d], views), FR.PARAMS))
        if closure:
            pred = CR.close(pred)
        pred = {x for x in pred if x[1] in SCHEMA}
        g = gold[d]
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"P": round(P, 4), "R": round(R, 4), "F1": round(2 * P * R / (P + R) if P + R else 0.0, 4)}


reg, reg_c = prf(FULL), prf(FULL, closure=True)
assert abs(reg["F1"] - 0.2254) < 5e-5 and abs(reg_c["F1"] - 0.2470) < 5e-5, (reg, reg_c)
print(f"reproduction gate PASS: registered pool v1={reg['F1']} v1.1={reg_c['F1']}")
res = {"note": "development-set (100 design documents) preview of the pool swap; post-hoc, exploratory; "
               "not a confirmation-batch result", "pools": {}}
for name, pool in POOLS.items():
    a, c = prf(pool), prf(pool, closure=True)
    res["pools"][name] = {"n_models": len(pool), "v1": a, "v1_1_closure": c,
                          "dF1_vs_registered": round(a["F1"] - reg["F1"], 4)}
    print(f"{name:34s} n={len(pool)}  F1 {a['F1']:.4f} (d {a['F1'] - reg['F1']:+.4f})  +closure {c['F1']:.4f}")
json.dump(res, open(OUT / "pool_swap_dev_preview.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"written {OUT / 'pool_swap_dev_preview.json'}")
