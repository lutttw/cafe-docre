# -*- coding: utf-8 -*-
"""exp_deploy_comparator.py -- KA1（KBS R1 评审 R5）：部署形态下三个系统的对照数字。
协议（先于运行定稿）：
  输入   `_eval_pred41.py --full100` 的逐文档计数（冻结文件一字不动：用 sys.setprofile 在 main() 返回帧上
         截取其局部变量 counts = {系统: [tp, fp, fn] × 文档}），与 triage_precision_at_k_pred100.json 交叉核对。
  量     每系统 P/R/F1、保留条数（tp+fp）、正确条数（tp）、readings-per-correct = 保留 / 正确；
         CAFE 相对裸抽取器的阅读成本比；保留条数差的配对 bootstrap 95% 区间（seed 0 / 2000 次，与判决同式）。
  正确性门  汇总 P/R/F1 须与已入稿工件 holdout_rdhold2p100_linked_result.json 逐值一致（1e-9）；
         裸抽取器保留条数须与评审席读出的 1,048 一致、CAFE 与 triage 工件的 n_kept 520 / n_correct 142 一致。
  判读   只陈述，post-hoc descriptive。
  不做   不改任何冻结实现；不覆盖工件；不重跑生成；OUT 被重定向到临时文件以免触碰已入稿工件。
输出   paper/fact_extra/deploy100_comparator.json
Run: python -I src/exp_deploy_comparator.py
"""
import contextlib, io, json, sys, tempfile
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE.parent / "paper" / "fact_extra"
import _eval_pred41 as E41  # noqa: E402

grabbed = {}


def profile(frame, event, arg):
    if event == "return" and frame.f_code is E41.main.__code__ and "counts" in frame.f_locals:
        grabbed.update({k: v.copy() for k, v in frame.f_locals["counts"].items()})


tmp = Path(tempfile.mkdtemp(prefix="ka1_")) / "sink.json"
E41.OUT = tmp                                   # 汇总写到临时 sinks，不碰已入稿工件
sys.argv = ["_eval_pred41.py", "--full100"]
with contextlib.redirect_stdout(io.StringIO()):
    sys.setprofile(profile)
    try:
        E41.main()
    finally:
        sys.setprofile(None)
assert grabbed, "failed to capture per-document counts"
tmp.unlink(missing_ok=True)


def f1s(tp, fp, fn):
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * P * R / (P + R) if P + R else 0.0


reg = json.load(open(OUT / "holdout_rdhold2p100_linked_result.json", encoding="utf-8"))["systems"]
tri = json.load(open(OUT / "triage_precision_at_k_pred100.json", encoding="utf-8"))["deployment"]
n = len(next(iter(grabbed.values()))[0])
res = {"note": "deployment form (100 docs, GLiNER predicted entities); readings-per-correct = kept / correct; "
               "post-hoc descriptive; per-document counts captured from _eval_pred41.main --full100",
       "n_docs": int(n), "systems": {}}
for k, c in grabbed.items():
    TP, FP, FN = int(c[0].sum()), int(c[1].sum()), int(c[2].sum())
    kept, corr = TP + FP, TP
    P, R, F = TP / max(kept, 1), TP / max(TP + FN, 1), f1s(TP, FP, FN)
    assert abs(P - reg[k]["P"]) < 1e-9 and abs(R - reg[k]["R"]) < 1e-9 and abs(F - reg[k]["F1"]) < 1e-9, (k, P, reg[k])
    res["systems"][k] = {"P": round(P, 4), "R": round(R, 4), "F1": round(F, 4), "kept": kept, "correct": corr,
                         "readings_per_correct": round(kept / corr, 2) if corr else None}
print("gate 1 PASS: all 8 systems reproduce the registered deployment artifact (P/R/F1 within 1e-9)")

CAFE, BARE = "frozen rule (+mirror)", "GLiDRE@0.3 (B1)"
c, b = res["systems"][CAFE], res["systems"][BARE]
assert c["kept"] == tri["n_kept"] == 520 and c["correct"] == tri["n_correct"] == 142, (c, tri["n_kept"], tri["n_correct"])
assert b["kept"] == 1048, b
print("gate 2 PASS: CAFE kept/correct match the triage artifact (520/142); bare extractor keeps 1,048")

res["reading_cost_ratio_cafe_over_bare"] = round(c["readings_per_correct"] / b["readings_per_correct"], 3)
res["precision_ratio_cafe_over_bare"] = round(c["P"] / b["P"], 3)
res["kept_ratio_cafe_over_bare"] = round(c["kept"] / b["kept"], 3)
rng = np.random.default_rng(0)
idx = rng.integers(0, n, size=(2000, n))
kc = (grabbed[CAFE][0] + grabbed[CAFE][1])[idx].sum(-1)
kb = (grabbed[BARE][0] + grabbed[BARE][1])[idx].sum(-1)
res["kept_cafe_minus_bare_ci"] = [round(float(np.percentile(kc - kb, 2.5)), 1), round(float(np.percentile(kc - kb, 97.5)), 1)]
res["correct_cafe_minus_bare"] = c["correct"] - b["correct"]
json.dump(res, open(OUT / "deploy100_comparator.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k, v in res["systems"].items():
    print("%-32s P %.3f  kept %5d  correct %4d  readings/correct %s" % (k, v["P"], v["kept"], v["correct"], v["readings_per_correct"]))
print("\nCAFE vs bare extractor: reading cost ratio %.3f | precision ratio %.3f | kept ratio %.3f | correct %d vs %d"
      % (res["reading_cost_ratio_cafe_over_bare"], res["precision_ratio_cafe_over_bare"],
         res["kept_ratio_cafe_over_bare"], c["correct"], b["correct"]))
print("kept (CAFE - bare) 95% CI:", res["kept_cafe_minus_bare_ci"])
print("written", OUT / "deploy100_comparator.json")
