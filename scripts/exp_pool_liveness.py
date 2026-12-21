# -*- coding: utf-8 -*-
"""exp_pool_liveness.py -- EA2(a)（TASLP R7）：证据池逐模型逐视图活性表（零 GPU，只读缓存）

协议（在看任何结果之前定稿）：
  目的  8 个证据模型 x 3 视图 x 5 个文档集（redocred 开发集、rdhold2、rdhold3、scierc2、biored）的
        活性：非空输出文档比例、三元组总数、每篇均值；开发集上另报每模型每视图的 P/R/F1（对开发金标）。
  口径  与计分器同口径的装载函数（docwise_lib.load_constrained / load_uncon）；空输出 = 解析后集合为空；
        raw_output 为 [] 或空串且无 error 行另计（视图"沉默"的定义）。
  判读  只陈述，不改任何判据；写入 fact_extra/pool_liveness.json，进附录 N。
  不做  不改任何冻结实现；不覆盖任何已入稿工件。
Run: python -I src/exp_pool_liveness.py   （CPU 约 1 分钟）
"""
import io, json, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from docwise_lib import RESULTS, load_constrained, load_uncon   # noqa: E402

SUB8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini",
        "Falcon3-7B", "deepseek-coder"]
SETS = {"redocred": None, "rdhold2": None, "rdhold3": None, "scierc2": "scierc", "biored": "biored"}
ARMS = (("fsm", "fsm"), ("PA", "prompt-assertion"), ("FS", "few-shot"))


def dev_gold():
    gold = {}
    for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            gold[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
    return gold


def micro(pred_by_doc, gold, docs):
    tp = fp = fn = 0
    for d in docs:
        p, g = pred_by_doc.get(d, set()), gold.get(d, set())
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"P": round(P, 4), "R": round(R, 4), "F1": round(F, 4)}


def main():
    gold_dev = dev_gold()
    dev_docs = sorted(gold_dev)
    res = {"sets": {}, "dev_prf": {}}
    for ds, uncon_name in SETS.items():
        res["sets"][ds] = {}
        for m in SUB8:
            row = {}
            for kind, arm in ARMS:
                p = RESULTS / m / f"{ds}__{arm}.jsonl"
                if not p.exists():
                    row[kind] = {"missing": True}
                    continue
                if kind == "fsm":
                    per = load_constrained(p)
                    n_empty_raw = sum(1 for line in io.open(p, encoding="utf-8")
                                      if line.strip() and (json.loads(line).get("raw_output") or "").strip() in ("[]", "")
                                      and not json.loads(line).get("error"))
                else:
                    per = load_uncon(p, uncon_name or "redocred")
                    n_empty_raw = sum(1 for line in io.open(p, encoding="utf-8")
                                      if line.strip() and (json.loads(line).get("raw_output") or "").strip() in ("[]", "")
                                      and not json.loads(line).get("error"))
                n_docs = len(per)
                n_tr = sum(len(s) for s, *_ in per.values()) if kind == "fsm" else sum(len(s) for s in per.values())
                n_err = sum(1 for line in io.open(p, encoding="utf-8")
                            if line.strip() and json.loads(line).get("error"))
                row[kind] = {"docs_with_output": n_docs, "triples": n_tr,
                             "mean_per_doc": round(n_tr / n_docs, 2) if n_docs else 0.0,
                             "empty_raw_outputs": n_empty_raw, "error_rows": n_err}
                if ds == "redocred":
                    if kind == "fsm":
                        preds = {d: set(t) for d, (t, _c) in per.items()}
                    else:
                        preds = {d: set(t) for d, t in per.items()}
                    row[kind]["dev_vs_gold"] = micro(preds, gold_dev, dev_docs)
            res["sets"][ds][m] = row
            cells = ["%s:%s" % (k, row[k].get("triples", "NA")) for k, _a in ARMS]
            print(f"{ds:9s} {m:15s} " + "  ".join(cells))
    out = HERE.parent / "paper" / "fact_extra" / "pool_liveness.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
