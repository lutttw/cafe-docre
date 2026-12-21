# -*- coding: utf-8 -*-
r"""exp_k3_cost_extra.py -- KBS 第三轮评审 R17：预测实体视图再生成与 BioRED 视图的生成时间
（post hoc，零 GPU；2026-12-22）。对视图文件 wall_s 求和，算法与 §6 已印口径（holdout_gpu_hours）同式。
输出 paper/fact_extra/cost_extra_views.json
Run: python -I src/exp_k3_cost_extra.py   （纯标准库）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
RES = P2 / "results"
FACT = P2 / "paper" / "fact_extra"
SUB8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini", "Falcon3-7B", "deepseek-coder"]


def hours(files):
    tot = 0.0
    rows = 0
    missing = 0
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            w = r.get("wall_s")
            if isinstance(w, (int, float)):
                tot += w
                rows += 1
            else:
                missing += 1
    return {"hours": round(tot / 3600, 2), "rows": rows, "rows_without_wall_s": missing}


def main():
    pred = [RES / m / f"{d}__{a}.jsonl" for m in SUB8 for d in ("rdhold2p50", "rdhold2p50b") for a in ("fsm", "prompt-assertion", "few-shot")]
    bio = [RES / m / f"biored__{a}.jsonl" for m in SUB8 for a in ("fsm", "prompt-assertion", "few-shot")]
    out = {"note": "post hoc; wall_s sums over the view files, same metering as the holdout_gpu_hours table",
           "predicted_entity_regeneration": hours(pred), "biored_views": hours(bio)}
    for k, v in out.items():
        if k == "note":
            continue
        print(f"  {k:34s} {v['hours']:.2f} h over {v['rows']} rows ({v['rows_without_wall_s']} rows without wall_s)")
    p = FACT / "cost_extra_views.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
