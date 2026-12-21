# -*- coding: utf-8 -*-
"""exp_vote_extra_inventories.py -- EA6（TASLP S11）：原则 (ii) 的第三、第四个清单（SciERC 与 BioRED，CPU 秒级）

协议（在看任何结果之前定稿）：
  目的  原则 (ii)（"共识只在弱模型区有信息"）的校准表现有两个清单（Re-DocRED、HacRED）。
        补第三、第四个读数：SciERC 测试集与 BioRED 测试集上，24 个单视图（8 模型 x 3 视图）各自的
        单独输出 F1、每模型最佳视图、以及投票规则（>=2 票、>=3 票）的 F1。
  判读  若最佳单视图 F1 < 投票 F1 → 支持原则 (ii) 的读法；若 >= → 原则 (ii) 边界改写。
        两种结果都如实写入 JSON 与附录 G 的扩展表；不改任何判据。
  金标  来自缓存 fsm 行的 gold 字段（与各计分器同源）；正确性门：文档数与
        scierc_holdout_perdoc_counts.json (100) / biored 计分文件 (100) 一致。
Run: python -I src/exp_vote_extra_inventories.py
"""
import json, sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
from docwise_lib import RESULTS, load_constrained, load_uncon   # noqa: E402

OUT = P2 / "paper" / "fact_extra"
SUB8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini",
        "Falcon3-7B", "deepseek-coder"]
ARMS = (("fsm", "fsm"), ("PA", "prompt-assertion"), ("FS", "few-shot"))
REF = "Qwen2.5-7B"


def gold_of(ds):
    gold = {}
    for line in open(RESULTS / REF / f"{ds}__fsm.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            gold[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
    return gold


def prf(pred, gold):
    tp = len(pred & gold)
    fp, fn = len(pred) - tp, len(gold) - tp
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"P": round(P, 4), "R": round(R, 4), "F1": round(F, 4)}


def main():
    res = {}
    for ds, uncon in (("scierc2", "scierc"), ("biored", "biored")):
        gold = gold_of(ds)
        docs = sorted(gold)
        assert len(docs) in (100,), f"{ds}: unexpected doc count {len(docs)}"
        views = {}
        for m in SUB8:
            for kind, arm in ARMS:
                p = RESULTS / m / f"{ds}__{arm}.jsonl"
                if kind == "fsm":
                    per = {d: set(t) for d, (t, _c) in load_constrained(p).items()}
                else:
                    per = {d: set(t) for d, t in load_uncon(p, uncon).items()}
                views[(m, kind)] = {d: per.get(d, set()) for d in docs}
        single = {}
        for (m, kind), per in views.items():
            tp = fp = fn = 0
            for d in docs:
                p, g = per[d], gold[d]
                tp += len(p & g)
                fp += len(p - g)
                fn += len(g - p)
            P = tp / max(tp + fp, 1)
            R = tp / max(tp + fn, 1)
            single[f"{m}|{kind}"] = {"P": round(P, 4), "R": round(R, 4),
                                     "F1": round(2 * P * R / (P + R) if P + R else 0.0, 4)}
        best_key = max(single, key=lambda k: single[k]["F1"])
        votes = {}
        for kmin in (2, 3):
            cnt = Counter()
            for per in views.values():
                for d in docs:
                    for x in per[d]:
                        cnt[(d, x)] += 1
            tp = fp = fn = 0
            for d in docs:
                pred = {x for (dd, x), c in cnt.items() if dd == d and c >= kmin}
                g = gold[d]
                tp += len(pred & g)
                fp += len(pred - g)
                fn += len(g - pred)
            P = tp / max(tp + fp, 1)
            R = tp / max(tp + fn, 1)
            votes[f"vote>={kmin}"] = {"P": round(P, 4), "R": round(R, 4),
                                      "F1": round(2 * P * R / (P + R) if P + R else 0.0, 4)}
        by_model = {}
        for m in SUB8:
            f = max(single[f"{m}|{k}"]["F1"] for k in ("fsm", "PA", "FS"))
            by_model[m] = f
        res[ds] = {"n_docs": len(docs), "n_gold": int(sum(len(g) for g in gold.values())),
                   "single_views": single, "best_single_view": {"key": best_key, **single[best_key]},
                   "best_single_per_model": by_model, "vote_rules": votes,
                   "verdict": ("vote >= best single: principle (ii) reading supported"
                               if max(v["F1"] for v in votes.values()) >= single[best_key]["F1"]
                               else "best single >= vote: principle (ii) boundary needs rewrite")}
        print(f"\n[{ds}] {len(docs)} docs, {res[ds]['n_gold']} gold")
        print(f"  best single view: {best_key} F1={single[best_key]['F1']}")
        print(f"  vote>=2 F1={votes['vote>=2']['F1']}  vote>=3 F1={votes['vote>=3']['F1']}  -> {res[ds]['verdict']}")
    out = OUT / "vote_extra_inventories.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
