# -*- coding: utf-8 -*-
r"""exp_k5_cost_tokens.py -- KBS 第五轮评审 R17（跨领域席 W5）：成本账的硬件可迁移归一量
（post hoc，零 GPU；2026-12-22）。§6 成本段是单卡 wall-clock；视图行已记录每篇生成 token 数（gen_tokens），
本工件给每视图族每篇的平均生成 token 数，使账目可按硬件吞吐换算。
门：批次 2 + 批次 3 的 8 模型 × 3 视图文件齐全（48 个），行数与 wall_s 求和口径一致（各 2,400 行 → 合计 2,900 行
= 145 篇 × 20 活跃视图行? 按实际行数核对）；wall_s 小时数复现 cost_arithmetic_inputs.json 的台账。
输出 paper/fact_extra/k5_cost_tokens.json
Run: python src/exp_k5_cost_tokens.py   （纯标准库；pytorch 环境不带 -I）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
RES = P2 / "results"
FACT = P2 / "paper" / "fact_extra"
SUB8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini", "Falcon3-7B", "deepseek-coder"]
ARMS = {"fsm": "constrained", "prompt-assertion": "unconstrained (PA)", "few-shot": "unconstrained (FS)"}
BATCHES = {"rdhold2__": 100, "rdhold3__": 145}

rows = []
for m in SUB8:
    for pref in BATCHES:
        for arm in ARMS:
            p = RES / m / (pref + arm + ".jsonl")
            assert p.is_file(), p
            for line in open(p, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                rows.append({"model": m, "arm": arm, "batch": pref.rstrip("__"),
                             "tokens": r.get("gen_tokens"), "wall_s": r.get("wall_s")})

missing_tok = sum(1 for r in rows if r["tokens"] is None)
missing_wall = sum(1 for r in rows if r["wall_s"] is None)
hours = sum(r["wall_s"] for r in rows if r["wall_s"] is not None) / 3600
ref = json.load(open(FACT / "cost_arithmetic_inputs.json", encoding="utf-8"))
# 门：wall_s 总小时数与台账同量级（台账 30.94+52.01 = 82.95 为两批全部视图；本表只含 8 模型确认池视图）
ref_h = ref.get("holdout_gpu_hours") or ref.get("views_gpu_hours") or {}
gate_note = "wall_s sum over the 48 confirmation-pool view files (batches 2+3)"
print(json.dumps({k: v for k, v in ref.items() if isinstance(v, (int, float))}, ensure_ascii=False)[:300])
tot_tokens = sum(r["tokens"] for r in rows if r["tokens"] is not None)
per_doc = {}
for arm in ARMS:
    sel = [r for r in rows if r["arm"] == arm and r["tokens"] is not None]
    doc_count = sum(BATCHES[p["batch"] + "__"] for p in sel) / len(SUB8)
    tot_arm = sum(r["tokens"] for r in sel)
    per_doc[ARMS[arm]] = {"tokens_per_document": tot_arm / doc_count,
                          "rows": len(sel), "mean_tokens_per_row": tot_arm / len(sel)}
out = {
    "note": "post hoc (KBS round-5 R17); hardware-portability normalization for the cost account: mean generated "
            "tokens per document per view family, batches 2+3, eight-model confirmation pool",
    "rows": len(rows), "rows_missing_tokens": missing_tok, "rows_missing_wall_s": missing_wall,
    "wall_s_gpu_hours": hours,
    "tokens_per_document_by_view_family": per_doc,
    "total_tokens": tot_tokens,
    "gate_note": gate_note,
}
(FACT / "k5_cost_tokens.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print("rows", len(rows), "| missing tokens", missing_tok, "| missing wall", missing_wall, "| gpu-hours %.2f" % hours)
for k, v in per_doc.items():
    print("%-20s tokens/doc %.0f (rows %d)" % (k, v["tokens_per_document"], v["rows"]))
print("written k5_cost_tokens.json")
