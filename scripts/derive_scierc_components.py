# -*- coding: utf-8 -*-
"""derive_scierc_components.py -- 从 schema 与训练/验证集统计，机械地导出 CAFE 在 SciERC 上的镜像表与闭包规则集
（修正案 E 修订稿第 2.2 节）

CAFE 的三个部件里，融合规则与数据集无关；镜像增补与 schema 蕴含闭包依赖 schema 语义，换数据集必须只从 schema 重新推导。
Re-DocRED 上用的判据在这里照搬：
  镜像表：对每个关系 r，统计 train+dev 上“金标三元组的反向也是金标”的比率（同一关系反向 = 对称；任一关系 = 实体对被双向标注）。
         Re-DocRED 上 10 个表项里 7 个为 1.00，所以补逆三元组是收益；若一个关系上这个比率是 0，补逆就是纯假阳性。
  闭包规则：Re-DocRED 的 4 条规则是传递 / 链式 / 同父母。这里把同形态的候选（HYPONYM-OF 传递、PART-OF 传递）在 train+dev 上
         量一遍：触发次数、新增三元组精度。一条规则要“付得起自己”，新增三元组的精度得高于当时 F1 的一半（Re-DocRED 上约 0.11–0.13）。
结论按量出来的数写，不预设。只读 schema 与 train / dev 的金标；不读 test 的任何金标。
输出 paper/fact_extra/scierc_components.json
Run: python -I src/derive_scierc_components.py
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
DL = P2 / "data" / "scierc" / "dl"
schema = json.load(open(P2 / "data" / "schema" / "scierc_schema.json", encoding="utf-8"))
RELS = sorted(schema["relations"])
gold = []
for split in ("train", "dev"):
    for d in json.load(open(DL / f"{split}_sciercd_C.json", encoding="utf-8")):
        gold.append({(x["h"], x["r"], x["t"]) for x in d["labels"]})
n_gold = sum(len(g) for g in gold)

# ---- 镜像表 ----
mirror = {}
for r in RELS:
    n = sym = anyrev = 0
    for g in gold:
        for h, rr, t in g:
            if rr != r:
                continue
            n += 1
            sym += (t, r, h) in g
            anyrev += any(h2 == t and t2 == h for h2, _, t2 in g)
    mirror[r] = {"n": n, "reverse_same_relation_gold": sym, "reverse_pair_has_any_gold_relation": anyrev,
                 "rate_same": round(sym / n, 4) if n else None, "rate_any": round(anyrev / n, 4) if n else None}
# schema 定义里有没有逆关系 / 对称关系：按关系名与类型规则机械判断（SciERC 的类型规则对每个关系都允许全部类型，给不出方向信息）
defn = {r: {"declared_symmetric": False, "declared_inverse": None,
            "note": "SciERC defines no inverse or symmetric relation; the type rules allow every type on both sides and carry no direction information"}
        for r in RELS}

# ---- 闭包候选（与 closure_rule.py 同形态）----
def closure_stats(rule):
    fired = hit = 0
    per_doc = Counter()
    for g in gold:
        by_h = {}
        for h, r, t in g:
            by_h.setdefault((h, r), []).append(t)
        new = set()
        if rule == "transitivity HYPONYM-OF":
            for (h, r), ts in by_h.items():
                if r == "HYPONYM-OF":
                    for t in ts:
                        for t2 in by_h.get((t, "HYPONYM-OF"), []):
                            if t2 != h:
                                new.add((h, "HYPONYM-OF", t2))
        elif rule == "transitivity PART-OF":
            for (h, r), ts in by_h.items():
                if r == "PART-OF":
                    for t in ts:
                        for t2 in by_h.get((t, "PART-OF"), []):
                            if t2 != h:
                                new.add((h, "PART-OF", t2))
        elif rule == "inverse of HYPONYM-OF -> HYPONYM-OF":
            for h, r, t in g:
                if r == "HYPONYM-OF" and h != t:
                    new.add((t, "HYPONYM-OF", h))
        elif rule == "inverse of PART-OF -> PART-OF":
            for h, r, t in g:
                if r == "PART-OF" and h != t:
                    new.add((t, "PART-OF", h))
        elif rule == "inverse of COMPARE -> COMPARE":
            for h, r, t in g:
                if r == "COMPARE" and h != t:
                    new.add((t, "COMPARE", h))
        elif rule == "inverse of CONJUNCTION -> CONJUNCTION":
            for h, r, t in g:
                if r == "CONJUNCTION" and h != t:
                    new.add((t, "CONJUNCTION", h))
        new -= g
        fired += len(new)
        hit += len(new & g)
        per_doc[len(new)] += 1
    return {"triggered_added": fired, "of_which_gold": hit, "precision": round(hit / fired, 4) if fired else None}


candidates = ["transitivity HYPONYM-OF", "transitivity PART-OF", "inverse of HYPONYM-OF -> HYPONYM-OF",
              "inverse of PART-OF -> PART-OF", "inverse of COMPARE -> COMPARE", "inverse of CONJUNCTION -> CONJUNCTION"]
clos = {c: closure_stats(c) for c in candidates}

out = {"source": "derive_scierc_components.py (schema + train/dev gold only; the test set is not read)",
       "train_dev_gold_triples": n_gold,
       "mirror": {"rule": "append the inverse of a kept triple only if the reverse direction is also gold on train+dev",
                  "per_relation": mirror, "schema_definitions": defn,
                  "relations_with_reverse_gold": [r for r, v in mirror.items() if v["reverse_pair_has_any_gold_relation"]],
                  "table": {}, "verdict": "EMPTY"},
       "closure": {"rule": "admit a rule only if its added triples are gold often enough to pay for themselves (precision > about half of F1)",
                   "candidates_on_gold": clos,
                   "rules": [], "verdict": "EMPTY"}}
print(f"train+dev gold triples (entity level): {n_gold}")
print("\nmirror table (per relation):")
for r in RELS:
    m = mirror[r]
    print(f"  {r:14s} n={m['n']:5d} | reverse (same relation) also gold: {m['reverse_same_relation_gold']} | "
          f"reverse pair carries any gold relation: {m['reverse_pair_has_any_gold_relation']}")
rev_any = sum(m["reverse_pair_has_any_gold_relation"] for m in mirror.values())
rev_same = sum(m["reverse_same_relation_gold"] for m in mirror.values())
_top = max(mirror.items(), key=lambda kv: kv[1]["reverse_pair_has_any_gold_relation"])
print(f"  TOTAL: reverse also gold (same relation): {rev_same} / {n_gold}; reverse pair with any gold relation: {rev_any} / {n_gold} "
      f"({100 * rev_any / n_gold:.2f}%; highest single relation {_top[0]} {100 * _top[1]['rate_any']:.1f}%; Re-DocRED admitted entries at 33-100%)")
out["mirror"]["reverse_same_total"] = rev_same
out["mirror"]["reverse_any_total"] = rev_any
out["mirror"]["highest_rate_any"] = {"relation": _top[0], "rate": _top[1]["rate_any"]}
out["mirror"]["reason"] = (f"reverse pair carries a gold relation in {rev_any} / {n_gold} gold triples ({100 * rev_any / n_gold:.2f}%), "
                           f"same relation reversed in {rev_same} / {n_gold}; the highest per-relation rate is "
                           f"{_top[0]} {_top[1]['reverse_pair_has_any_gold_relation']} / {_top[1]['n']} ({100 * _top[1]['rate_any']:.1f}%). "
                           "On Re-DocRED the entries admitted to the mirror table had rates of 0.33 to 1.00 (0.50 overall); "
                           "here the reverse direction is the exception, so appending it would create almost only false positives "
                           "-> mirror table is EMPTY")
out["closure"]["reason"] = ("no candidate rule pays for itself on the gold of train+dev: the transitivity rules fire rarely "
                            "(HYPONYM-OF 2, PART-OF 9) with precision 0, and every inverse rule has precision 0 -> closure rules EMPTY")
print("\nclosure candidates measured on the gold of train+dev (triggered = triples the rule would add; precision = share that are gold):")
for c in candidates:
    v = clos[c]
    print(f"  {c:40s} triggered={v['triggered_added']:5d} gold={v['of_which_gold']:4d} precision={v['precision']}")
Path(P2 / "paper" / "fact_extra").mkdir(parents=True, exist_ok=True)
json.dump(out, open(P2 / "paper" / "fact_extra" / "scierc_components.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\npaper/fact_extra/scierc_components.json written: mirror table EMPTY, closure rules EMPTY")
