# -*- coding: utf-8 -*-
"""exp_pool_loo.py -- 留一法（TASLP R7/R10 的补充敏感性；post-hoc，零 GPU）：
对确认证据池的 8 个成员逐个去掉，用缓存视图重评两个确认批（阈值、规则、闭包、对照臂全部不变），
回答"结果对池的组成有多敏感"。

协议（先于运行定稿）：
  输入   缓存视图 results/<m>/{rdhold2,rdhold3}__*.jsonl；机械 = validate_holdout.main 原样，
         只在内存替换 VH.SUB8（去一成员）与 VH.write_report（只捕获、不写任何路径）。
  正确性门  每个批次先用完整 8 模型池重算，F1 与各区间必须与已入稿工件逐位一致（1e-6），不符即停、不写文件。
  判读   只陈述：每个被去成员对应的 CAFE F1、相对登记值的差、主门区间、净贡献区间、闭包两道门；门是否翻转。
  不做   不改冻结实现；不覆盖已入稿工件；不重跑登记证据。
输出   paper/fact_extra/pool_loo.json
Run: python -I src/exp_pool_loo.py   （CPU 约 10 分钟）
"""
import contextlib
import io
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_holdout as VH   # noqa: E402

OUT = HERE.parent / "paper" / "fact_extra"
FULL = list(VH.SUB8)
V1, B0, V11 = "frozen rule (+mirror)", "extractor backbone (B0)", "frozen rule + closure (v1.1)"
KEYS = [V1, B0, "GLiDRE@0.3 (B1)", V11]
CIS = ["diff_vs_B1_ci", "diff_vs_B0_ci", "diff_vs_B2_ci", "diff_vs_B3_ci", "diff_vs_v1_ci"]

captured = {}


def capture(res, out_path, label):
    captured[label] = {k: dict(v) for k, v in res.items()}


VH.write_report = capture            # 不写任何登记路径


def run(batch, pool):
    VH.SUB8 = list(pool)
    with contextlib.redirect_stdout(io.StringIO()):
        VH.main(batch=batch, closure=True)
    return captured[batch]


res = {"note": "leave-one-model-out on both confirmation batches; cached views; post-hoc, exploratory; "
               "scoring code identical to the registered run (validate_holdout.main), only the pool shortened",
       "batches": {}}
for b in ("rdhold2", "rdhold3"):
    reg = json.load(open(OUT / ("holdout_result.json" if b == "rdhold2" else f"holdout_{b}_result.json"),
                         encoding="utf-8"))["systems"]
    full = run(b, FULL)
    for k in KEYS:
        assert abs(full[k]["F1"] - reg[k]["F1"]) < 1e-6, f"{b} {k}: full-pool F1 {full[k]['F1']} != registered"
        for ci in CIS:
            if ci in reg[k]:
                assert max(abs(x - y) for x, y in zip(full[k][ci], reg[k][ci])) < 1e-6, f"{b} {k} {ci}"
    print(f"[{b}] reproduction gate PASS (full pool == registered artefact)")
    out = {"full_pool": {k: {"F1": round(full[k]["F1"], 6), **{ci: [round(x, 6) for x in full[k][ci]]
                                                 for ci in CIS if ci in full[k]}} for k in KEYS}, "loo": {}}
    for m in FULL:
        r = run(b, [x for x in FULL if x != m])
        v1, v11, b0 = r[V1], r[V11], r[B0]
        out["loo"][m] = {
            "F1": round(v1["F1"], 6), "P": round(v1["P"], 6), "R": round(v1["R"], 6),
            "dF1_vs_full": round(v1["F1"] - full[V1]["F1"], 6),
            "diff_vs_B1_ci": [round(x, 6) for x in v1["diff_vs_B1_ci"]],
            "diff_vs_B0_ci": [round(x, 6) for x in v1["diff_vs_B0_ci"]],
            "closure_vs_v1_ci": [round(x, 6) for x in v11["diff_vs_v1_ci"]],
            "closure_vs_B1_ci": [round(x, 6) for x in v11["diff_vs_B1_ci"]],
            "backbone_F1": round(b0["F1"], 6),
            "primary_gate_pass": v1["diff_vs_B1_ci"][0] > 0,
            "closure_gates_pass": v11["diff_vs_v1_ci"][0] > 0 and v11["diff_vs_B1_ci"][0] > 0,
        }
        L = out["loo"][m]
        print(f"[{b}] -{m:15s} F1 {L['F1']:.4f} (d {L['dF1_vs_full']:+.4f})  "
              f"primary [{L['diff_vs_B1_ci'][0]:+.4f},{L['diff_vs_B1_ci'][1]:+.4f}]  "
              f"net [{L['diff_vs_B0_ci'][0]:+.4f},{L['diff_vs_B0_ci'][1]:+.4f}]  "
              f"closure [{L['closure_vs_v1_ci'][0]:+.4f},{L['closure_vs_v1_ci'][1]:+.4f}] "
              f"{'OK' if L['primary_gate_pass'] and L['closure_gates_pass'] else 'GATE FLIP'}")
    res["batches"][b] = out
json.dump(res, open(OUT / "pool_loo.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"written {OUT / 'pool_loo.json'}")
