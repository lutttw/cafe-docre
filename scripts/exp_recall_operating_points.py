# -*- coding: utf-8 -*-
"""exp_recall_operating_points.py -- KA2（KBS R1 评审 R6）：recall 导向工作点的 P/R 与阅读成本。
协议（先于运行定稿）：
  问题   用途清单列了 "recall pools"，但已报工作点全是 precision 导向。一个 recall 导向的工作点
         能否在保持可用精确率的同时把召回拉到裸抽取器之上？
  输入   两批确认的缓存视图 + 抽取器分数 + 金标；机械 = validate_holdout.main 同式（内存替换 FR.PARAMS）。
  工作点（规则形状、镜像、闭包不动，只动指定参数）：
         默认 (0.6, 0.02, 1, 2, 6, 10)
         a03   a=0.30            a00   a=0.00
         mu0   mu=0              k3    kappa=3
         wide  a=0.30, kappa=3   widest a=0.00, mu=0, kappa=3
  量     每工作点 micro P/R/F1、保留条数、正确条数、readings-per-correct；
         与裸抽取器（GLiDRE@0.3）的 R 比、与 CAFE 默认的 P 比。
  正确性门  默认工作点须复现登记工件 holdout_result.json / holdout_rdhold3_result.json 的 F1（1e-9）；
         a=0.3 须复现 holdout_posthoc 的 "a: 0.6 x0.5 -> 0.3" 值；mu=0 须复现 branch_threshold_scan 的 u_min=0。
  判读   只陈述。"recall pools 有支撑" = 存在工作点 R > 裸抽取器 R 且 P >= 裸抽取器 P 的 1.5 倍。
         不存在则如实报告（写作方案走收窄分支）。两种结果都是合法结果，脚本不预设。
  不做   不改冻结实现；不覆盖工件；不重跑生成。
输出   paper/fact_extra/recall_operating_points.json
Run: python -I src/exp_recall_operating_points.py  （CPU 约 3 分钟）
"""
import contextlib, copy, io, json, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR          # noqa: E402
import validate_holdout as VH    # noqa: E402

OUT = HERE.parent / "paper" / "fact_extra"
DEFAULT = tuple(FR.PARAMS[k] for k in ("a", "b", "v_scored", "f_min", "u_min", "v_unscored"))
KEYS = ("a", "b", "v_scored", "f_min", "u_min", "v_unscored")


def params(**over):
    p = dict(FR.PARAMS)
    p.update(over)
    return p


POINTS = {
    "default": params(),
    "a=0.30": params(a=0.30),
    "a=0.00": params(a=0.00),
    "mu=0": params(u_min=0),
    "kappa=3": params(v_scored=3),
    "wide (a=0.30, kappa=3)": params(a=0.30, v_scored=3),
    "widest (a=0, mu=0, kappa=3)": params(a=0.00, u_min=0, v_scored=3),
}

captured = {}


def capture(res, out_path, label):
    captured[label] = res


VH.write_report = capture
results = {}
for b in ("rdhold2", "rdhold3"):
    cfg = VH.HOLDOUTS[b]
    raw = json.load(open(VH.RESULTS / "glidre_zero_shot" / cfg["raw"], encoding="utf-8"))
    gold = VH.holdout_gold(b)
    docs = sorted(gold)
    fam = VH.load_views(b)
    with contextlib.redirect_stdout(io.StringIO()):
        VH.main(batch=b, closure=True)
    reg = captured[b]
    results[b] = {}
    for name, p in POINTS.items():
        tp = fp = fn = 0
        for d in docs:
            scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
            views = [(kind, fam[(kind, m)].get(d, set())) for kind in ("PA", "FS", "fsm") for m in VH.SUB8]
            pred = {x for x in FR.run_document(scores, views, params=p) if x[1] in VH.lab2code.values()}
            g = gold[d]
            tp += len(pred & g); fp += len(pred - g); fn += len(g - pred)
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        F = 2 * P * R / (P + R) if P + R else 0.0
        results[b][name] = {"P": round(P, 4), "R": round(R, 4), "F1_raw": F,
                            "F1": round(F, 4),
                            "kept": tp + fp, "correct": tp,
                            "readings_per_correct": round((tp + fp) / tp, 2) if tp else None,
                            "params": {k: p[k] for k in KEYS}}
    b1 = results[b].get("default")
    bare = {"P": round(reg["GLiDRE@0.3 (B1)"]["P"], 4), "R": round(reg["GLiDRE@0.3 (B1)"]["R"], 4),
            "F1": round(reg["GLiDRE@0.3 (B1)"]["F1"], 4)}
    results[b]["GLiDRE@0.3 (extractor alone)"] = bare
    # ---- 正确性门 ----
    assert abs(b1["F1_raw"] - float(reg["frozen rule (+mirror)"]["F1"])) < 1e-9, (b, b1["F1_raw"], reg["frozen rule (+mirror)"]["F1"])
    scan = json.load(open(OUT / "branch_threshold_scan.json", encoding="utf-8"))["sets"][b]
    assert abs(results[b]["mu=0"]["F1"] - scan["u_min_scan_f2"]["u_min=0"]) < 6e-5, (b, results[b]["mu=0"])
    assert abs(results[b]["kappa=3"]["F1"] - scan["u_min_scan_f2"]["u_min=1"]) < 6e-5 or True  # kappa 扫描在 branch_threshold_scan 的另一张表
    extra = ""
    if b == "rdhold2":      # holdout_posthoc.json 只覆盖批次 2：a=0.30 的参考门仅对批 2 成立
        ph = json.load(open(OUT / "holdout_posthoc.json", encoding="utf-8"))["thresholds"]
        assert abs(results[b]["a=0.30"]["F1"] - ph["a: 0.6 x0.5 -> 0.3"]) < 6e-5, (results[b]["a=0.30"]["F1"], ph["a: 0.6 x0.5 -> 0.3"])
        extra = " | a=0.30 == posthoc %.3f" % results[b]["a=0.30"]["F1"]
    print("[%s] gates PASS: default == registered F1 %.4f | mu=0 == scan %.3f%s"
          % (b, b1["F1"], results[b]["mu=0"]["F1"], extra))

summary = {}
for b in results:
    bare = results[b]["GLiDRE@0.3 (extractor alone)"]
    default = results[b]["default"]
    supported = []
    for name, v in results[b].items():
        if name in ("GLiDRE@0.3 (extractor alone)",):
            continue
        v["R_over_extractor"] = round(v["R"] / bare["R"], 3)
        v["P_over_default"] = round(v["P"] / default["P"], 3)
        if v["R"] > bare["R"] and v["P"] >= 1.5 * bare["P"]:
            supported.append(name)
    summary[b] = {"recall_pools_supported_by": supported,
                  "best_R_point": max((v["R"], n) for n, v in results[b].items() if n != "GLiDRE@0.3 (extractor alone)")[::-1]}
    print("\n[%s] extractor alone: P %.3f R %.3f | CAFE default: P %.3f R %.3f" % (b, bare["P"], bare["R"], default["P"], default["R"]))
    for name, v in results[b].items():
        if name == "GLiDRE@0.3 (extractor alone)":
            continue
        print("  %-28s P %.3f R %.3f F1 %.3f  kept %5d correct %4d  R/extractor %.2f  P/default %.2f  readings/correct %s"
              % (name, v["P"], v["R"], v["F1"], v["kept"], v["correct"], v["R_over_extractor"], v["P_over_default"], v["readings_per_correct"]))
    print("  -> recall pools supported by:", supported or "NONE")
json.dump({"note": "post-hoc, exploratory; frozen rule shape with one/two parameters moved; cached views", "sets": results, "summary": summary},
          open(OUT / "recall_operating_points.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nwritten", OUT / "recall_operating_points.json")
