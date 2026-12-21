# -*- coding: utf-8 -*-
"""exp_pool_ledger.py -- EA3（TASLP R10）：选池成本台账（只读开发集视图文件，零 GPU）

协议（在看任何结果之前定稿）：
  目的  可发布的逐模型开发集生成成本台账：三视图 wall_s 合计、排序、是否入选（SUB8）、文件时间。
        台账只陈述事实，不解释动机。附两种口径的复现检查：
        (i) "17 选最短 8"是否复现现池；(ii) 剔除 GLM-4-9B（作者 2026-12-21 说明：该模型在本项目不可用）
        后"16 选最短 8"是否复现现池。
  判读  两种口径都不能复现的差值如实写进 JSON（swaps 字段），供 R10 披露句引用。
  不做  不改任何冻结实现；不覆盖已入稿工件。
Run: python -I src/exp_pool_ledger.py   （CPU 数秒）
"""
import io, json, sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "paper" / "fact_extra"
SUB8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini",
        "Falcon3-7B", "deepseek-coder"]
MODELS17 = SUB8 + ["Llama-3.2-1B", "Gemma3-1b", "Qwen2.5-3B", "Llama-3.2-3B", "Falcon3-3B",
                   "Qwen3-8B", "Llama-3.1-8B", "GLM-4-9B", "Mistral-Nemo"]
ARMS = ("redocred__fsm.jsonl", "redocred__prompt-assertion.jsonl", "redocred__few-shot.jsonl")


def main():
    rows = []
    for name in MODELS17:
        d = RESULTS_DIR / name
        if not d.is_dir():
            print(f"  !! missing dir {d}")
            continue
        secs, n, per = 0.0, 0, []
        mtimes = []
        for a in ARMS:
            f = d / a
            if not f.is_file():
                per.append(None)
                continue
            s = k = 0
            for line in io.open(f, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("error") or not isinstance(r.get("wall_s"), (int, float)):
                    continue
                s += r["wall_s"]
                k += 1
            secs += s
            n += k
            per.append(round(s / 3600, 2))
            mtimes.append(datetime.fromtimestamp(f.stat().st_mtime).strftime("%m-%d %H:%M"))
        rows.append({"model": name, "hours": round(secs / 3600, 2), "rows": n,
                     "per_view_hours": per, "file_mtimes": mtimes})
    rows.sort(key=lambda r: r["hours"])
    for i, r in enumerate(rows, 1):
        r["rank_by_time"] = i
        r["selected"] = r["model"] in SUB8
    tot = sum(r["hours"] for r in rows)
    sub = [r for r in rows if r["selected"]]
    shortest8 = [r["model"] for r in rows[:8]]
    usable16 = [r for r in rows if r["model"] != "GLM-4-9B"]
    shortest8_usable = [r["model"] for r in usable16[:8]]
    swaps_all = {"in_pool_not_shortest8": sorted(set(SUB8) - set(shortest8)),
                 "shortest8_not_in_pool": sorted(set(shortest8) - set(SUB8))}
    swaps_glm = {"in_pool_not_shortest8_of_16": sorted(set(SUB8) - set(shortest8_usable)),
                 "shortest8_of_16_not_in_pool": sorted(set(shortest8_usable) - set(SUB8))}
    res = {"rows": rows, "total_hours_all17": round(tot, 2),
           "pool8_hours": round(sum(r["hours"] for r in sub), 2),
           "shortest8_hours": round(sum(r["hours"] for r in rows[:8]), 2),
           "rule_17to8_reproduces": not any(swaps_all.values()),
           "rule_16to8_reproduces_given_glm_excluded": not any(swaps_glm.values()),
           "swaps_17to8": swaps_all, "swaps_16to8_given_glm_excluded": swaps_glm,
           "author_ruling_2026_12_21": "GLM-4-9B cannot be used in this project (author statement, 2026-12-21)",
           "preregistered_shorthand": "the eight with the shortest generation time (~32 GPU h vs ~119 h for all seventeen)"}
    for i, r in enumerate(rows, 1):
        print("%2d %-15s %7.2f h  rows %4d  per-view %s  %s"
              % (i, r["model"], r["hours"], r["rows"],
                 "/".join("NA" if x is None else "%.2f" % x for x in r["per_view_hours"]),
                 "<-- POOL" if r["selected"] else ""))
    print("\ntotal %.2f h | pool8 %.2f h | eight-shortest %.2f h" % (tot, res["pool8_hours"], res["shortest8_hours"]))
    print("rule '17->8 shortest' reproduces pool:", res["rule_17to8_reproduces"], swaps_all)
    print("rule '16->8 shortest' given GLM-4-9B excluded reproduces pool:",
          res["rule_16to8_reproduces_given_glm_excluded"], swaps_glm)
    out = OUT / "pool_selection_ledger.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {out}")


RESULTS_DIR = HERE.parent / "results"

if __name__ == "__main__":
    main()
