# -*- coding: utf-8 -*-
"""exp_pool_seven.py -- EA2(b)（TASLP R7）：把 Falcon3-1B 从证据池去掉后的七模型重评（post-hoc，CPU）

协议（在看任何结果之前定稿）：
  目的  "八模型 24 视图"里 Falcon3-1B 在 Re-DocRED 两个确认批近乎零产出（EA2(a)：fsm 0 条）。
        去掉它重评两个确认批（阈值、规则、闭包、全部对照臂不动），回答"已报数字会不会变"。
  机械  validate_holdout.main 的同一套代码，只在内存替换 VH.SUB8（7 模型）与 VH.write_report
        （结果写 fact_extra 新文件，绝不触碰已入稿工件）；seed 0 同口径。
  判读  与登记八模型工件逐项对照：v1/v1.1/B0/B1/B2/B3/B6 F1、主门 CI、净贡献 CI、闭包两道门；
        方向变化如实写进 JSON 与附录 N；主门区间若因此变号须在正文写明。
  不做  不改冻结实现；不覆盖已入稿工件；SciERC/BioRED 的七模型重评不在本脚本（另行处理）。
Run: python -I src/exp_pool_seven.py   （CPU 约 3-5 分钟）
"""
import json, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_holdout as VH   # noqa: E402

OUT = HERE.parent / "paper" / "fact_extra"
captured = {}


def my_report(res, out_path, label):
    captured[label] = res   # 不写任何登记路径


VH.write_report = my_report
VH.SUB8 = [m for m in VH.SUB8 if m != "Falcon3-1B"]
assert len(VH.SUB8) == 7 and "Falcon3-1B" not in VH.SUB8

for b in ("rdhold2", "rdhold3"):
    VH.main(batch=b, closure=True)
    reg = json.load(open(OUT / ("holdout_result.json" if b == "rdhold2" else f"holdout_{b}_result.json"),
                         encoding="utf-8"))["systems"]
    now = captured[b]
    cmp = {}
    for k in reg:
        a, c = now[k], reg[k]
        cmp[k] = {"F1_7pool": round(a["F1"], 4), "F1_8pool": round(c["F1"], 4),
                  "delta_F1": round(a["F1"] - c["F1"], 4)}
        for ci in ("diff_vs_B1_ci", "diff_vs_B0_ci", "diff_vs_B2_ci", "diff_vs_B3_ci", "diff_vs_v1_ci"):
            if ci in a and ci in c:
                changed = (a[ci][0] > 0) != (c[ci][0] > 0) or (a[ci][1] > 0) != (c[ci][1] > 0)
                cmp[k][ci] = {"7pool": [round(x, 4) for x in a[ci]],
                              "8pool": [round(x, 4) for x in c[ci]],
                              "sign_flip": changed}
    key = "frozen rule (+mirror)"
    print(f"\n[{b}] v1: {cmp[key]['F1_8pool']} -> {cmp[key]['F1_7pool']}  primary-gate CI "
          f"{cmp[key]['diff_vs_B1_ci']['8pool']} -> {cmp[key]['diff_vs_B1_ci']['7pool']}  "
          f"sign_flip={cmp[key]['diff_vs_B1_ci']['sign_flip']}")
    flips = [f"{k}.{ci}" for k in cmp for ci, v in cmp[k].items()
             if isinstance(v, dict) and v.get("sign_flip")]
    print(f"[{b}] sign flips anywhere: {flips if flips else 'none'}")
    json.dump({"batch": b, "pool": "seven models (Falcon3-1B removed, post-hoc)",
               "systems": {k: {kk: (round(vv, 6) if isinstance(vv, float) else vv)
                               for kk, vv in v.items()} for k, v in now.items()},
               "comparison_vs_registered": cmp}, open(OUT / f"pool7_{b}.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"  written pool7_{b}.json")
print("\ndone")
