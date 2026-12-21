# -*- coding: utf-8 -*-
"""exp_link_bookkeeping.py -- KBS 第二轮评审 S2①：部署形态（预测实体）链接映射的逐系统簿记落盘
（post hoc，零 GPU；2026-12-22）

背景  §5.2 写 "the frozen rule drops 373 of 1,090 kept triples in mapping" 与 "keeps 520"；读者做减法得 717。
      _eval_pred41.py 的 link_triples 返回集合、按（金标头, 关系, 金标尾）归并：1,090 -> 丢弃 373 -> 717 -> 去重归并 197 -> 520。
      这些中间数只存在于脚本的标准输出里，没有工件。
协议  复用 _eval_pred41 的装载与系统构造（逐行同式），对每个系统记 before / dropped_in_mapping / after_mapping /
      merged_as_duplicates / kept；kept 必须逐系统等于 deploy100_comparator.json 的 kept（正确性门）。
Run: python src/exp_link_bookkeeping.py   （不带 -I：numpy 在用户 site-packages）
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import _eval_pred41 as E41            # noqa: E402  (link_triples / build_linkmaps / norm；只读其函数)
import validate_holdout as VH          # noqa: E402
import closure_rule as CR              # noqa: E402

FACT = P2 / "paper" / "fact_extra"


def main():
    gold_docs = json.load(open(P2 / "data" / "rdhold" / "val200up_official.json", encoding="utf-8"))[:100]
    pred_docs = (json.load(open(P2 / "data" / "rdhold" / "val200up_pred50.json", encoding="utf-8"))
                 + json.load(open(P2 / "data" / "rdhold" / "val200up_pred50b.json", encoding="utf-8")))
    maps, ambiguous, n_linked, n_pred = E41.build_linkmaps(gold_docs, pred_docs)
    raw = {}
    for fn, off in (("rdhold2p50_50_raw.json", 0), ("rdhold2p50b_50_raw.json", 50)):
        for k, v in json.load(open(VH.RESULTS / "glidre_zero_shot" / fn, encoding="utf-8")).items():
            raw[str(int(k) + off)] = v
    fam = VH.load_views("rdhold2p50")
    for key, per in VH.load_views("rdhold2p50b").items():
        fam[key].update({int(d) + 50: s for d, s in per.items()})
    docs = sorted(range(100))
    post, _, _ = VH.dawid_skene(fam, docs)
    before, dropped, mapped, kept = Counter(), Counter(), Counter(), Counter()
    for d in docs:
        scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(kind, fam[(kind, m)].get(d, set())) for kind, m in
                 (("PA", "PA"), ("FS", "FS"), ("fsm", "fsm")) for m in VH.SUB8]
        base = {x for x in VH.FR.run_document(scores, views) if x[1] in VH.lab2code.values()}
        systems = {
            "frozen rule (+mirror)": base,
            "frozen rule + closure (v1.1)": {x for x in CR.close(base) if x[1] in VH.lab2code.values()},
            "frozen rule, no mirror (B6)": VH.count_rule_no_mirror(scores, views),
            "extractor backbone (B0)": {x for x in VH.FR.run_document(scores, []) if x[1] in VH.lab2code.values()},
            "GLiDRE@0.3 (B1)": {(h, r, t) for h, t, r, s in scores if s >= 0.3},
            "GLiDRE@0.4 (B1b)": {(h, r, t) for h, t, r, s in scores if s >= 0.4},
            "LLM-only vote>=3 (B2)": VH.llm_only(views),
            "Dawid-Skene evidence rule (B3)": VH.ds_rule(scores, views, post.get(d, {})),
        }
        for name, S in systems.items():
            out, n_drop = E41.link_triples(S, d, maps, pred_docs)
            before[name] += len(S)
            dropped[name] += n_drop
            mapped[name] += len(S) - n_drop
            kept[name] += len(out)
    ref = json.load(open(FACT / "deploy100_comparator.json", encoding="utf-8"))["systems"]
    rows = {}
    print(f"{'system':32s} {'before':>7s} {'dropped':>8s} {'mapped':>7s} {'merged':>7s} {'kept':>6s}")
    for name in before:
        merged = mapped[name] - kept[name]
        assert kept[name] == ref[name]["kept"], (name, kept[name], ref[name]["kept"])
        rows[name] = {"before_mapping": before[name], "dropped_unlinkable": dropped[name],
                      "after_mapping": mapped[name], "merged_as_duplicates": merged, "kept": kept[name]}
        print(f"{name:32s} {before[name]:7d} {dropped[name]:8d} {mapped[name]:7d} {merged:7d} {kept[name]:6d}")
    out = {"note": "post hoc; deployment form (100 documents, GLiNER predicted entities); link = normalised-exact name match "
                   "to a gold entity; after mapping to the gold namespace, triples that resolve to the same "
                   "(gold head, relation, gold tail) merge",
           "linking": {"predicted_mentions": n_pred, "linked": n_linked, "ambiguous_names_dropped": sum(ambiguous.values())},
           "systems": rows}
    p = FACT / "pred100_link_bookkeeping.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
