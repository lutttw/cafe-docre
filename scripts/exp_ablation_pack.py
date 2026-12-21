# -*- coding: utf-8 -*-
"""exp_ablation_pack.py -- 消融包（判决通过后的预注册第 8 节消融；全部在开发集上、全部零 GPU）

对象：CAFE 冻结规则（src/frozen_rule.py，6 阈值）+ 镜像 + 闭包（src/closure_rule.py）。
证据：开发集 100 篇，17 个模型 x 3 视图（全部已在盘）；抽取器打分 redocred100_raw.json。
口径：与 validate_holdout.py 完全一致（文档内 micro F1；关系码映射 CODE_OF；只保留 schema 内关系）。

消融项：
  A. 模型数曲线：在 8 个留出集模型（正文证据集）上取全部 C(8,k) 组合，k=1/2/4/8（报均值/最差/最好）；
     另报 17 个模型的全集与全部单模型（上限与“最好的单个模型”）。
  B. 视角消融：只 PA / 只 FS / 只 fsm / 两两组合 / 全部（8 模型）。
  C. 阈值敏感性：6 个阈值逐个扰动（连续参数 x0.5/x0.8/x1.25/x2；票数参数取相邻整数值），报告 F1 变化。
  D. 准入分支消融：三条准入分支逐个关闭（经参数极限实现，不改 frozen_rule.py）；镜像开/关；闭包开/关。
自检：全套冻结配置必须复现开发集参考数 0.2254（v1）与 0.2470（v1.1），否则退出码 1。
输出：打印表格 + paper/fact_extra/ablation_pack.json。
Run: python -I src/exp_ablation_pack.py     （CPU 几分钟）
"""
import itertools
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR  # noqa: E402
import closure_rule as CR  # noqa: E402
import validate_holdout as VH  # noqa: E402  (CODE_OF / lab2code)
from docwise_lib import RESULTS, family, gold_of  # noqa: E402

MODELS17 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini",
            "Falcon3-7B", "deepseek-coder", "Llama-3.2-1B", "Gemma3-1b", "Qwen2.5-3B", "Llama-3.2-3B",
            "Falcon3-3B", "Qwen3-8B", "Llama-3.1-8B", "GLM-4-9B", "Mistral-Nemo"]
CANON8 = list(VH.SUB8)
KINDS = ("PA", "FS", "fsm")

raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
gold = gold_of("redocred", "Qwen2.5-3B")
docs = sorted(gold)
scores = {d: [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]] for d in docs}
fam = {k: family("redocred", arm, MODELS17) for k, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm"))}
SCHEMA = set(VH.lab2code.values())


def f1_of(models, view_kinds=KINDS, params=None, mirror=True, closure=False):
    """给定模型集合与视角集合的 CAFE 文档内 micro F1（与 validate_holdout 同口径）"""
    tp = fp = fn = 0
    for d in docs:
        views = [(k, fam[k][m].get(d, set())) for k in view_kinds for m in models]
        pred = FR.select(FR.build_cands(scores[d], views), FR.PARAMS if params is None else params)
        if mirror:
            pred = FR.complete(pred)
        pred = {x for x in pred if x[1] in SCHEMA}
        if closure:
            pred = {x for x in CR.close(pred) if x[1] in SCHEMA}
        g = gold[d]
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    F = 2 * P * R / (P + R) if P + R else 0.0
    return round(F, 4), {"P": round(P, 4), "R": round(R, 4), "tp": tp, "fp": fp, "fn": fn}


res = {}
t0 = time.time()

print("== sanity: frozen config must reproduce the dev references ==")
f_all, det = f1_of(CANON8)
f_all17, _ = f1_of(MODELS17)
f_clo, _ = f1_of(CANON8, closure=True)
print(f"  v1 (8 models)  = {f_all:.4f}  (expect 0.2254)")
print(f"  v1 (17 models) = {f_all17:.4f}  (expect 0.2551)")
print(f"  v1.1 (8 models, closure) = {f_clo:.4f}  (expect 0.2470)")
ok = abs(f_all - 0.2254) < 5e-4 and abs(f_all17 - 0.2551) < 5e-4 and abs(f_clo - 0.2470) < 5e-4
print("  SANITY", "PASS" if ok else "FAIL")
if not ok:
    sys.exit("frozen config does not reproduce the references -- aborting (no output written)")
res["sanity"] = {"v1_8": f_all, "v1_17": f_all17, "v1_1_8": f_clo}

print("\n== A. model-count curve (canonical 8: all C(8,k) combos; 17-model set as the upper line) ==")
res["model_curve"] = {}
for k in (1, 2, 4, 8):
    vals = []
    for combo in itertools.combinations(CANON8, k):
        f, _ = f1_of(list(combo))
        vals.append(f)
    vals.sort()
    res["model_curve"][f"k={k} (C(8,{k})={len(vals)})"] = {
        "mean": round(sum(vals) / len(vals), 4), "min": vals[0], "max": vals[-1]}
    print(f"  k={k}: mean {res['model_curve'][f'k={k} (C(8,{k})={len(vals)})']['mean']:.4f}  "
          f"min {vals[0]:.4f}  max {vals[-1]:.4f}  over {len(vals)} combos")
f17, _ = f1_of(MODELS17)
res["model_curve"]["k=17 (all)"] = {"mean": f17, "min": f17, "max": f17}
print(f"  k=17 (all): {f17:.4f}")
singles17 = {m: f1_of([m])[0] for m in MODELS17}
best17 = max(singles17, key=singles17.get)
res["model_curve"]["best single of 17"] = {"model": best17, "F1": singles17[best17]}
worst8 = min(singles17[m] for m in CANON8)
print(f"  best single of 17: {best17} = {singles17[best17]:.4f}   (worst canonical single = {worst8:.4f})")

print("\n== B. view ablation (canonical 8) ==")
res["views"] = {}
for kinds in (KINDS, ("PA",), ("FS",), ("fsm",), ("PA", "FS"), ("PA", "fsm"), ("FS", "fsm")):
    f, _ = f1_of(CANON8, view_kinds=kinds)
    res["views"]["+".join(kinds)] = f
    print(f"  {'+'.join(kinds):12s} = {f:.4f}")

print("\n== C. threshold sensitivity (canonical 8; one parameter at a time) ==")
res["thresholds"] = {}
for p in ("a", "b", "v_scored", "v_unscored"):
    base = FR.PARAMS[p]
    for mult in (0.5, 0.8, 1.25, 2.0):
        params = dict(FR.PARAMS)
        params[p] = base * mult
        f, _ = f1_of(CANON8, params=params)
        res["thresholds"][f"{p}: {base} x{mult} -> {round(params[p], 4)}"] = f
        print(f"  {p}: {base} x{mult} -> {round(params[p], 4)}  F1 = {f:.4f}  (delta {f - f_all:+.4f})")
for p, vals in (("u_min", (0, 2, 3)), ("f_min", (1, 3, 4))):
    base = FR.PARAMS[p]
    for v in vals:
        params = dict(FR.PARAMS)
        params[p] = v
        f, _ = f1_of(CANON8, params=params)
        res["thresholds"][f"{p}: {base} -> {v}"] = f
        print(f"  {p}: {base} -> {v}  F1 = {f:.4f}  (delta {f - f_all:+.4f})")

print("\n== D. admission-branch ablation (canonical 8) ==")
res["branches"] = {}
dead = {"(i) score-anchored": {"a": 99.0, "u_min": 99, "f_min": 99},
        "(ii) scored + >=v_scored": {"v_scored": 99},
        "(iii) unscored + >=v_unscored": {"v_unscored": 99}}
for name, over in dead.items():
    params = dict(FR.PARAMS)
    params.update(over)
    f, _ = f1_of(CANON8, params=params)
    res["branches"][f"disable {name}"] = f
    print(f"  disable {name:30s} F1 = {f:.4f}  (delta {f - f_all:+.4f})")
f_nom, _ = f1_of(CANON8, mirror=False)
res["branches"]["disable mirror"] = f_nom
print(f"  disable mirror                     F1 = {f_nom:.4f}  (delta {f_nom - f_all:+.4f})")
res["branches"]["enable closure (v1.1)"] = f_clo
print(f"  enable closure (v1.1)              F1 = {f_clo:.4f}  (delta {f_clo - f_all:+.4f})")

res["meta"] = {"dataset": "redocred dev docs 0-99", "models17": MODELS17, "canonical8": CANON8,
               "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "minutes": round((time.time() - t0) / 60, 1)}
out = HERE.parent / "paper" / "fact_extra" / "ablation_pack.json"
json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
print(f"\nwritten {out}  ({(time.time() - t0) / 60:.1f} min)")
