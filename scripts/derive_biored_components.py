# -*- coding: utf-8 -*-
"""derive_biored_components.py -- KBS 第二轮评审 R4：BioRED 的镜像表与闭包规则集按 SciERC 的同一口径实测
（修正案 E 模板；只读 schema 与 train / dev 的金标，不读 test 的任何金标；2026-12-22）

背景  稿件对 SciERC 写 "empty by measurement"（derive_scierc_components.py），对 BioRED 写 "empty by construction"
      （只凭 schema 声明）。本脚本把同一测量搬到 BioRED 重建后的文档级金标上，使两个迁移语料同构。
口径  镜像表：对每个关系 r，统计 train+dev 上金标三元组的反向 (t, r, h) 也是金标的比率（同一关系反向 = 对称），
      以及实体对被任一关系反向标注的比率。比率约为 0 时补逆只会产生假阳性，镜像表为空。
      闭包规则：BioRED 的 8 个关系里没有 Re-DocRED 形态的传递 / 链式 / 同父母候选，不推导。
输出 paper/fact_extra/biored_components.json
Run: python -I src/derive_biored_components.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
schema = json.load(open(P2 / "data" / "schema" / "biored_schema.json", encoding="utf-8"))
RELS = sorted(schema["relations"].keys())
gold = []
for split in ("Train", "Dev"):
    for d in json.load(open(P2 / "data" / "biored" / f"{split}_docred.json", encoding="utf-8")):
        gold.append({(x["h"], x["r"], x["t"]) for x in d["labels"]})
n_gold = sum(len(g) for g in gold)

per = {}
tot_same = tot_any = 0
for r in RELS:
    n = same = anyrev = 0
    for g in gold:
        for h, rr, t in g:
            if rr != r:
                continue
            n += 1
            same += (t, r, h) in g
            anyrev += any(h2 == t and t2 == h for h2, _, t2 in g)
    per[r] = {"n": n, "reverse_same_relation_gold": same, "reverse_pair_has_any_gold_relation": anyrev,
              "rate_same": round(same / n, 4) if n else None, "rate_any": round(anyrev / n, 4) if n else None}
    tot_same += same
    tot_any += anyrev
out = {
    "source": "derive_biored_components.py (schema + train/dev gold only; the test set is not read)",
    "n_documents_train_dev": len(gold), "train_dev_gold_triples": n_gold,
    "mirror": {"rule": "append the inverse of a kept triple only if the reverse direction is also gold on train+dev",
               "per_relation": per, "total_reverse_same_relation_gold": tot_same,
               "total_reverse_pair_has_any_gold_relation": tot_any,
               "rate_same_overall": round(tot_same / n_gold, 6), "rate_any_overall": round(tot_any / n_gold, 6),
               "verdict": "empty by measurement" if tot_same / n_gold < 0.01 else "non-empty: inspect per-relation rates"},
    "closure": {"verdict": "empty: none of the eight relations has a transitive, chain or shared-parent form "
                           "from which a Re-DocRED-style rule could be derived", "rules": []},
}
p = P2 / "paper" / "fact_extra" / "biored_components.json"
json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"BioRED train+dev: {len(gold)} documents, {n_gold} gold triples")
for r in RELS:
    v = per[r]
    print(f"  {r:22s} n={v['n']:5d}  same-relation reverse {v['reverse_same_relation_gold']:3d}  any-relation reverse {v['reverse_pair_has_any_gold_relation']:3d}")
print(f"  total reverse (same relation) {tot_same}, (any relation) {tot_any} -> mirror {out['mirror']['verdict']}")
print(f"written {p}")
