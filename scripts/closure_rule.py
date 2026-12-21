# -*- coding: utf-8 -*-
"""closure_rule.py -- schema 蕴含闭包（候选扩展 v1.1；独立于探索工具；不读取任何金标）

与镜像增补同一类：只依赖 schema 语义的确定性规则，零参数。作用在 CAFE 的输出上，做一遍：
  R1  (A 在行政区划 B) 且 (B 在行政区划 C)        => (A 在行政区划 C)        P131 传递
  R4  (A 在 B) 且 (B 是 C 的首都 或 B 的首都是 C)  => (A 的国家是 C)          P131 + P36 / P1376
  R2  (A 的父亲是 X) 且 (C 的父亲是 X)            => (A、C 是兄妹)，两个方向   P22 同父
  R3  (A 的母亲是 X) 且 (C 的母亲是 X)            => (A、C 是兄妹)，两个方向   P25 同母
规则集在开发集上逐条量过（exp_schema_closure.py）后定下；P150 的传递、经配偶推父母等为负或零，不收。
自检（开发集 100 篇，文档内口径；基座=含镜像 v1，修正案 B 已撤销 2026-11-27）：
17 模型 CAFE 0.2551 -> +闭包 0.2766；8 模型 0.2254 -> +闭包 0.2470
（B 案窗口期的无镜像基座数字留档：0.2349 -> 0.2510 / 0.2005 -> 0.2155）。
Run (self-test):  python -I src/closure_rule.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent

CHAIN = {("P131", "P131"): "P131", ("P131", "P36"): "P17", ("P131", "P1376"): "P17"}
SAME_PARENT = {"P22", "P25"}
SIBLING = "P3373"


def close(triples, passes=1):
    """triples: iterable of (head, relation_code, tail) for one document -> set with the inferred triples"""
    P = set(triples)
    for _ in range(passes):
        by_head, by_parent = {}, {}
        for h, r, t in P:
            by_head.setdefault(h, []).append((r, t))
            if r in SAME_PARENT:
                by_parent.setdefault(t, []).append((h, r))
        new = set()
        for h, r, b in P:
            for r2, c in by_head.get(b, ()):
                r3 = CHAIN.get((r, r2))
                if r3 and h != c:
                    new.add((h, r3, c))
        for kids in by_parent.values():
            for i in range(len(kids)):
                for j in range(i + 1, len(kids)):
                    (a, ra), (c, rc) = kids[i], kids[j]
                    if a != c and ra == rc:
                        new.add((a, SIBLING, c))
                        new.add((c, SIBLING, a))
        new -= P
        if not new:
            break
        P |= new
    return P


# ---------------- self-test on the development set (expected 0.2766 with 17 models, 0.2470 with 8) ----------------
def _self_test():
    sys.path.insert(0, str(HERE))
    from docwise_lib import RESULTS, SCHEMA_DIR, family, gold_of
    import frozen_rule as FR
    raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
    lab2code = {v: k for k, v in json.load(open(SCHEMA_DIR / "docred_rel_labels.json", encoding="utf-8")).items()}
    relmap = {"dissolved, abolished or demolished": "dissolved, abolished or demolished date",
              "located on terrain feature": "located in/on physical feature",
              "original language of work": "original language of film or TV show",
              "original network": "original broadcaster", "participant of": "participant in",
              "series": "part of the series", "sister city": "twinned administrative body"}
    code_of = dict(lab2code)
    code_of.update({k: lab2code[v] for k, v in relmap.items()})
    m17 = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Llama-3.2-1B", "Gemma3-1b", "Falcon3-1B", "Qwen2.5-3B",
           "Llama-3.2-3B", "Falcon3-3B", "Phi-4-mini", "Gemma3-4b", "deepseek-coder", "Qwen2.5-7B",
           "Falcon3-7B", "Qwen3-8B", "Llama-3.1-8B", "GLM-4-9B", "Mistral-Nemo"]
    m8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini", "Falcon3-7B", "deepseek-coder"]
    gold = gold_of("redocred", "Qwen2.5-3B")
    for name, models in (("17 models", m17), ("8 models", m8)):
        views = {kind: family("redocred", arm, models) for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm"))}
        tot = {}
        for d in gold:
            sc = [(h, t, code_of[rel], s) for h, t, rel, s in raw[str(d)]]
            vs = [(kind, views[kind].get(t, {}).get(d, set())) for kind in ("PA", "FS", "fsm") for t in models]
            base = {x for x in FR.run_document(sc, vs) if x[1] in lab2code.values()}
            for key, pred in (("CAFE", base), ("CAFE+closure", {x for x in close(base) if x[1] in lab2code.values()})):
                tp, fp, fn = len(pred & gold[d]), len(pred - gold[d]), len(gold[d] - pred)
                a = tot.setdefault(key, [0, 0, 0])
                a[0] += tp
                a[1] += fp
                a[2] += fn
        for key, (tp, fp, fn) in tot.items():
            P, R = tp / (tp + fp), tp / (tp + fn)
            print(f"{name:9s} {key:14s} P={P:.4f} R={R:.4f} F1={2 * P * R / (P + R):.4f}")


if __name__ == "__main__":
    _self_test()
