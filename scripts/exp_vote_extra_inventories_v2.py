# -*- coding: utf-8 -*-
"""exp_vote_extra_inventories_v2.py -- KBS 第二轮评审 R2：SciERC / BioRED 的"最佳单视图对投票"在统一口径下重算 + 配对区间
（post hoc，零 GPU；2026-12-22）。取代 exp_vote_extra_inventories.py 的 SciERC 行（原脚本用 docwise_lib.load_uncon，
只认清单名；Table 4 的 consensus-only 走 scierc_score.load_view 的别名回退——修正案 E 预注册的解析——同一稿件因此有两个值）。

协议（在看任何新结果之前定稿）：
  口径  SciERC 行改用注册解析（scierc_score.load_family：无约束视图的实体名对不上清单首名时按该实体的任一提及文本回退）；
        保留 strict 开关（关闭别名回退）只为复现旧工件的 0.1993 / 0.1943（正确性门），不再入稿。
        BioRED 行不变：eval_biored.py 与原脚本本来都走 docwise_lib.load_uncon。
  量    24 个单视图各自的 micro F1；最佳单视图；投票 >=2 / >=3（每视图一票）；配对区间（文档级 percentile bootstrap，
        2,000 次，default_rng(0)）：vote>=k 减最佳单视图；单视图中 F1 高于 vote>=k 的个数（不受"取最大值"的选择影响）。
  判读  区间含零 -> 该 schema 记 "not separable"，稿件只报点估计方向与区间，不下"强单体区 / 弱单体区"的定性。
  门    SciERC 注册口径 vote>=3 = scierc_holdout_result.json 的 B2 行（0.2126）；strict 口径复现 0.1993 / 0.1943；
        BioRED 复现 vote_extra_inventories.json 的 0.1287 / 0.1535 / 0.1622。
  不做  不改原脚本、不覆盖 vote_extra_inventories.json；Table 4 / Table 5 的数字不动。
输出 paper/fact_extra/vote_extra_inventories_v2.json
Run: python src/exp_vote_extra_inventories_v2.py   （不带 -I：numpy 在用户 site-packages）
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import evaluate as ev                      # noqa: E402
import scierc_common as S                  # noqa: E402
import scierc_score as SC                  # noqa: E402
import eval_baselines_holdout as EB        # noqa: E402
from docwise_lib import RESULTS, cfg, load_constrained, load_uncon  # noqa: E402

FACT = P2 / "paper" / "fact_extra"
SUB8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini", "Falcon3-7B", "deepseek-coder"]
ARMS = (("fsm", "fsm"), ("PA", "prompt-assertion"), ("FS", "few-shot"))
NOTE = ("best single view = the maximum over the 24 views on the test documents (post hoc selection, "
        "which favours the single-view side); n_single_views_above_vote counts every view and is free of that selection")


def counts(pred_of_doc, gold, docs):
    c = []
    for d in docs:
        p, g = pred_of_doc(d), gold[d]
        tp = len(p & g)
        c.append((tp, len(p) - tp, len(g) - tp))
    return np.array(c).T


def f1x(c):
    return float(EB.f1(c)[2])


def load_scierc_strict(alias_by_doc):
    """复现旧工件用的口径：只认清单名（关闭别名回退），关系名归一化在 SciERC 上是空操作。"""
    views = []
    for tag in [t for t, _, _ in S.MODELS8]:
        for kind, arm in ARMS:
            path = S.view_file(tag, arm, S.TEST)
            per = {}
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("error") or r["doc"] not in alias_by_doc:
                    continue
                if arm == "fsm":
                    per[r["doc"]] = {tuple(x[:3]) for x in (r.get("pred_constrained") or [])}
                    continue
                name2ids = {}
                for i, name in enumerate(r["entities"]):
                    name2ids.setdefault(name, []).append(i)
                pred = set()
                for hn, rel, tn in ev.parse_unconstrained(r.get("raw_output") or ""):
                    if not rel or rel.lower() == "na":
                        continue
                    hids, tids = name2ids.get(hn, []), name2ids.get(tn, [])
                    if not hids or not tids or hids[0] == tids[0]:
                        continue
                    pred.add((hids[0], rel, tids[0]))
                per[r["doc"]] = pred
            views.append({d: per.get(d, set()) for d in alias_by_doc})
    return views


def analyse(name, docs, gold, views):
    single = {i: counts(lambda d, v=v: v[d], gold, docs) for i, v in enumerate(views)}
    f_single = {i: f1x(c) for i, c in single.items()}
    best = max(f_single, key=lambda i: f_single[i])
    res = {"n_docs": len(docs), "n_gold": int(sum(len(g) for g in gold.values())),
           "single_view_F1": [round(x, 6) for x in f_single.values()], "best_single_view": round(f_single[best], 6)}
    idx = EB.boot_idx(len(docs))

    def votes(kmin):
        def pred(d):
            cnt = {}
            for v in views:
                for x in v[d]:
                    cnt[x] = cnt.get(x, 0) + 1
            return {x for x, n in cnt.items() if n >= kmin}
        return pred

    for k in (2, 3):
        cv = counts(votes(k), gold, docs)
        lo, hi = EB.paired(cv, single[best], idx)
        res[f"vote>={k}"] = {"F1": round(f1x(cv), 6),
                             "vote_minus_best_single_ci": [round(float(lo), 6), round(float(hi), 6)],
                             "vote_minus_best_single_point": round(f1x(cv) - f_single[best], 6),
                             "n_single_views_above": int(sum(1 for i in f_single if f_single[i] > f1x(cv))),
                             "n_docs_with_predictions": int(sum(1 for d in docs if votes(k)(d)))}
    c3 = counts(votes(3), gold, docs)
    res["verdict"] = ("not separable at 95%" if res["vote>=3"]["vote_minus_best_single_ci"][0] <= 0 <= res["vote>=3"]["vote_minus_best_single_ci"][1]
                      else "separable")
    print(f"[{name}] best single {f_single[best]:.4f} | vote>=2 {res['vote>=2']['F1']:.4f} | vote>=3 {res['vote>=3']['F1']:.4f} | "
          f"vote>=3 - best single {res['vote>=3']['vote_minus_best_single_point']:+.4f} "
          f"[{res['vote>=3']['vote_minus_best_single_ci'][0]:+.4f}, {res['vote>=3']['vote_minus_best_single_ci'][1]:+.4f}] | "
          f"single views above vote>=3: {res['vote>=3']['n_single_views_above']}/24 -> {res['verdict']}")
    return res


def main():
    out = {"note": "post hoc, exploratory; document-level paired percentile bootstrap, 2,000 resamples, seed 0", "selection_note": NOTE}
    # ---- SciERC：注册口径 ----
    doc_ids = list(range(S.LIMIT))
    docs_of = SC.docs_of(S.TEST)
    gold = SC.gold_of(docs_of, doc_ids)
    fam = SC.load_family(S.TEST, [t for t, _, _ in S.MODELS8], doc_ids, SC.aliases(docs_of, doc_ids))
    views = [{d: fam[(kind, tag)].get(d, set()) for d in doc_ids} for tag in [t for t, _, _ in S.MODELS8] for kind, _ in ARMS]
    out["scierc_registered"] = analyse("scierc registered]", doc_ids, gold, views)
    b2 = json.load(open(FACT / "scierc_holdout_result.json", encoding="utf-8"))["systems"]["LLM-only vote>=3"]["F1"]
    assert abs(out["scierc_registered"]["vote>=3"]["F1"] - b2) < 1e-4, ("registered vote>=3 vs Table 4 B2", out["scierc_registered"]["vote>=3"]["F1"], b2)
    # ---- SciERC：strict 口径只为复现旧工件 ----
    alias_by_doc = SC.aliases(docs_of, doc_ids)
    sv = load_scierc_strict(alias_by_doc)
    strict = analyse("scierc strict (gate only)", doc_ids, gold, sv)
    old = json.load(open(FACT / "vote_extra_inventories.json", encoding="utf-8"))["scierc2"]
    assert abs(strict["best_single_view"] - old["best_single_view"]["F1"]) < 1e-4, strict["best_single_view"]
    assert abs(strict["vote>=3"]["F1"] - old["vote_rules"]["vote>=3"]["F1"]) < 1e-4, strict["vote>=3"]["F1"]
    out["scierc_strict_gate_only"] = {k: strict[k] for k in ("best_single_view", "vote>=2", "vote>=3")}
    # ---- BioRED：原口径不变 ----
    DOCS = json.load(open(P2 / "data" / "biored" / "Test_docred.json", encoding="utf-8"))
    bdocs = list(range(len(DOCS)))
    bgold = {i: {(l["h"], l["r"], l["t"]) for l in DOCS[i]["labels"]} for i in bdocs}
    bviews = []
    for m in SUB8:
        for kind, arm in ARMS:
            p = RESULTS / m / f"biored__{arm}.jsonl"
            per = ({d: set(t) for d, (t, _c) in load_constrained(p).items()} if kind == "fsm"
                   else {d: set(t) for d, t in load_uncon(p, "biored").items()})
            bviews.append({d: per.get(d, set()) for d in bdocs})
    out["biored"] = analyse("biored]", bdocs, bgold, bviews)
    oldb = json.load(open(FACT / "vote_extra_inventories.json", encoding="utf-8"))["biored"]
    assert abs(out["biored"]["best_single_view"] - oldb["best_single_view"]["F1"]) < 1e-4
    assert abs(out["biored"]["vote>=3"]["F1"] - oldb["vote_rules"]["vote>=3"]["F1"]) < 1e-4
    assert abs(out["biored"]["vote>=2"]["F1"] - oldb["vote_rules"]["vote>=2"]["F1"]) < 1e-4
    p = FACT / "vote_extra_inventories_v2.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {p}")


if __name__ == "__main__":
    main()
