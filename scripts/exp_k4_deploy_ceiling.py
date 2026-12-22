# -*- coding: utf-8 -*-
r"""exp_k4_deploy_ceiling.py -- KBS 第四轮评审 R9：部署形态的召回上限按"首尾都链接"的三元组级口径落成工件
（post hoc，零 GPU；2026-12-22）。稿件 §5.2 原句把实体级覆盖 40.9% 当三元组级上限；本工件给出三元组级
真值（both-endpoint covered / gold triples）与两半读数，供两处改写。
口径：链接实现原样复用 _eval_pred41.build_linkmaps（normalized-exact、同名多义保守跳过），不改其一行。
门（全部满足才写文件）：
  pred_entities=1251, linked=981（= holdout_rdhold2p100_linked_result.json 的 linking 字段）；
  实体级覆盖 = 780/1909 = 0.4086（= 稿件 40.9%）；金标三元组合计 = 3481。
输出 paper/fact_extra/deploy_ceiling.json
Run: python -I src/exp_k4_deploy_ceiling.py   （纯标准库）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
DATA = P2 / "data" / "rdhold"
FACT = P2 / "paper" / "fact_extra"


def norm(s):
    return " ".join(s.lower().split())


def one_half(pred_f, gold_f):
    gold = json.load(open(DATA / gold_f, encoding="utf-8"))
    pred = json.load(open(DATA / pred_f, encoding="utf-8"))
    assert len(gold) == len(pred) == 50, (gold_f, len(gold), len(pred))
    n_ent = n_cov = n_tri = n_both = 0
    seen_names = set()
    for g, p in zip(gold, pred):
        gnames = [norm(v[0]["name"]) for v in g["vertexSet"]]
        n_ent += len(gnames)
        seen_names.update(gnames)
        by_name, dup = {}, set()
        for gi, gn in enumerate(gnames):
            if gn in by_name:
                dup.add(gn)
            by_name.setdefault(gn, gi)
        covered = set()
        for v in p["vertexSet"]:
            pn = norm(v[0]["name"])
            if pn in dup:
                continue
            if pn in by_name:
                covered.add(by_name[pn])
        n_cov += len(covered)
        seen = set()
        for tri in g.get("labels", []):
            key = (tri["h"], tri["r"], tri["t"])
            if key in seen:
                continue
            seen.add(key)
            n_tri += 1
            if tri["h"] in covered and tri["t"] in covered:
                n_both += 1
    return {"entities_total": n_ent, "entities_covered": n_cov,
            "entities_distinct_names": len(seen_names),
            "gold_triples": n_tri, "both_endpoint_covered": n_both}


ref = json.load(open(FACT / "holdout_rdhold2p100_linked_result.json", encoding="utf-8"))["systems"]["linking"]
first = one_half("val200up_pred50.json", "rdhold2p50_gold.json")
second = one_half("val200up_pred50b.json", "rdhold2p50b_gold.json")
total = {k: first[k] + second[k] for k in first}

fr = json.load(open(FACT / "holdout_rdhold2p100_linked_result.json", encoding="utf-8"))["systems"]["frozen rule (+mirror)"]
N_GOLD = total["gold_triples"]
achieved_recall = fr["R"]
correct = round(achieved_recall * N_GOLD)
ceiling = total["both_endpoint_covered"] / total["gold_triples"]

# ---- 门 ----
assert total["entities_total"] == 1909 and total["entities_covered"] == 780, total
assert abs(total["entities_covered"] / total["entities_total"] - 0.4086) < 5e-5
assert N_GOLD == 3481, N_GOLD
assert ref["pred_entities"] == 1251 and ref["linkable_pred_entities"] == 981, ref

out = {
    "note": "post hoc (KBS round-4 R9); linking = _eval_pred41.build_linkmaps verbatim (normalized-exact, ambiguous names skipped); "
            "ceiling = share of gold triples whose head AND tail link; entity-level coverage is the manuscript's 40.9%",
    "halves": {"first50": first, "second50": second, "all100": total},
    "entity_coverage": total["entities_covered"] / total["entities_total"],
    "ceiling_triple_level": ceiling,
    "achieved_recall": achieved_recall,
    "fraction_of_ceiling": achieved_recall / ceiling,
    "two_factor": {"coverage": ceiling, "recovery_among_covered": correct / total["both_endpoint_covered"],
                   "correct": correct, "product": (correct / total["both_endpoint_covered"]) * ceiling},
    "gates": {"pred_entities": ref["pred_entities"], "linked": ref["linkable_pred_entities"],
              "entity_coverage_rounds_to": "40.9%", "gold_triples": N_GOLD},
}
(FACT / "deploy_ceiling.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print("all100:", json.dumps({k: total[k] for k in ("entities_total", "entities_covered", "gold_triples", "both_endpoint_covered")}))
print("entity coverage %.6f | triple-level ceiling %.6f | achieved %.6f | fraction %.4f" % (
    out["entity_coverage"], ceiling, achieved_recall, out["fraction_of_ceiling"]))
print("first50 ceiling %.6f | second50 ceiling %.6f" % (
    first["both_endpoint_covered"] / first["gold_triples"], second["both_endpoint_covered"] / second["gold_triples"]))
print("two-factor: recovery among covered %.4f x coverage %.4f = %.4f (achieved %.4f)" % (
    out["two_factor"]["recovery_among_covered"], ceiling, out["two_factor"]["product"], achieved_recall))
print("written deploy_ceiling.json")
