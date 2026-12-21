# -*- coding: utf-8 -*-
"""_eval_pred41.py -- #41 预测实体端到端：协议保真的链接-名字空间评估。

背景（2026-12-18 诊断）：validate_holdout --batch rdhold2p50 把「预测实体表索引空间」的预测
三元组与「金标 vertexSet 索引空间」的金标三元组直接求交——两套索引空间不同
（'Peru' 在预测表是 0 号、在金标 vertexSet 是 11 号），得 F1≈0.007 的索引错位伪像。
本脚本实现 pred_entity_pipeline.py 协议预定口径：
  * 链接 = 预测面与金标实体名正规化（norm：小写+压空白）后精确相等；
  * 只对头尾都可链接的三元组计分，映射到金标索引空间后与金标求交；
  * 链接失败率如实报告（逐侧 + 三元组级）。
其余机械（视图装载、冻结规则、B0-B6、闭包、配对自助 95% CI，种子 0、2000 重采样）与
validate_holdout 完全一致，全部经 VH 复用。事后探索性，非预注册；结果不升级主结论。
Run: python -I src/_eval_pred41.py
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
import validate_holdout as VH  # noqa: E402
from docwise_lib import RESULTS  # noqa: E402

BATCH = "rdhold2p50"
OUT = P2 / "paper" / "fact_extra" / "holdout_rdhold2p50_linked_result.json"

norm = lambda s: " ".join(str(s).lower().split())  # noqa: E731


def load_pred_dataset():
    return json.load(open(P2 / "data" / "rdhold" / "val200up_pred50.json", encoding="utf-8"))


def build_linkmaps(gold_docs, pred_docs):
    """每篇 {norm(预测名): gold_idx}；返回 (maps, n_ambiguous, n_linked, n_pred)。
    同名多义（一个预测名 norm 命中多个金标 vertex）按保守原则视为未链接并单独计数。"""
    maps, ambiguous, n_linked, n_pred = [], Counter(), 0, 0
    for i, g in enumerate(gold_docs):
        gnames = [norm(v[0]["name"]) for v in g["vertexSet"]]
        by_name = {}
        dup = set()
        for gi, gn in enumerate(gnames):
            if gn in by_name:
                dup.add(gn)
            by_name.setdefault(gn, gi)
        m = {}
        for v in pred_docs[i]["vertexSet"]:
            pn = norm(v[0]["name"])
            n_pred += 1
            if pn in dup:
                ambiguous[pn] += 1
                continue
            if pn in by_name:
                m[pn] = by_name[pn]
                n_linked += 1
        maps.append(m)
    return maps, ambiguous, n_linked, n_pred


def link_triples(S, d, maps, pred_docs):
    """预测索引空间 -> 金标索引空间（名字空间链接）；返回 (linked_set, n_dropped)。
    供 _eval_pred41.main 与 triage_precision_at_k.py 的部署口径臂共用（单一实现）。"""
    lm = maps[d]
    pv = pred_docs[d]["vertexSet"]
    out, dropped = set(), 0
    for h, r, t in S:
        gh = lm.get(norm(pv[h][0]["name"])) if h < len(pv) else None
        gt = lm.get(norm(pv[t][0]["name"])) if t < len(pv) else None
        if gh is None or gt is None:
            dropped += 1
        else:
            out.add((gh, r, gt))
    return out, dropped


def main():
    global BATCH, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--full100", action="store_true",
                    help="E5：两半合并（rdhold2p50 + rdhold2p50b）→ 批次 2 前 100 篇的部署形态链接评估")
    args = ap.parse_args()
    if args.full100:
        BATCH = "rdhold2p100"
        OUT = P2 / "paper" / "fact_extra" / "holdout_rdhold2p100_linked_result.json"
        gold_docs = json.load(open(P2 / "data" / "rdhold" / "val200up_official.json", encoding="utf-8"))[:100]
        pred_docs = (json.load(open(P2 / "data" / "rdhold" / "val200up_pred50.json", encoding="utf-8"))
                     + json.load(open(P2 / "data" / "rdhold" / "val200up_pred50b.json", encoding="utf-8")))
    else:
        gold_docs = json.load(open(P2 / "data" / "rdhold" / "rdhold2p50_gold.json", encoding="utf-8"))
        pred_docs = load_pred_dataset()
    assert len(gold_docs) == len(pred_docs) == (100 if args.full100 else 50)
    gold = ({i: {(l["h"], l["r"], l["t"]) for l in d["labels"]} for i, d in enumerate(gold_docs)}
            if args.full100 else VH.holdout_gold(BATCH))
    maps, ambiguous, n_linked, n_pred = build_linkmaps(gold_docs, pred_docs)
    n_amb = sum(ambiguous.values())
    # 协议链接率复核（与两半管线 fact 的加权 linked_share 对账）
    fact_tags = ("", "b") if args.full100 else ("",)
    facts = [json.load(open(P2 / "paper" / "fact_extra" / f"pred_entity_ner{t}.json", encoding="utf-8"))
             for t in fact_tags]
    exp_share = (sum(f["predicted_mentions"] * f["predicted_linked_share"] for f in facts)
                 / sum(f["predicted_mentions"] for f in facts))
    print(f"linking: 可链接预测实体 {n_linked}/{n_pred} ({n_linked/max(n_pred,1):.4f}；"
          f"管线 fact 加权={exp_share:.4f}) | 同名多义丢弃 {n_amb} | 未链接 {n_pred - n_linked - n_amb}")

    raw = {}
    for fn, off in ([("rdhold2p50_50_raw.json", 0)] + ([("rdhold2p50b_50_raw.json", 50)] if args.full100 else [])):
        for k, v in json.load(open(RESULTS / "glidre_zero_shot" / fn, encoding="utf-8")).items():
            raw[str(int(k) + off)] = v
    fam = VH.load_views("rdhold2p50")
    if args.full100:
        for key, per in VH.load_views("rdhold2p50b").items():
            fam[key].update({int(d) + 50: s for d, s in per.items()})
    docs = sorted(gold)
    post, _, _ = VH.dawid_skene(fam, docs)

    systems = {"frozen rule (+mirror)": {}, "frozen rule, no mirror (B6)": {}, "extractor backbone (B0)": {},
               "GLiDRE@0.3 (B1)": {}, "GLiDRE@0.4 (B1b)": {}, "LLM-only vote>=3 (B2)": {},
               "Dawid-Skene evidence rule (B3)": {}, "frozen rule + closure (v1.1)": {}}
    drop = Counter()
    tot_before = Counter()
    for d in docs:
        scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(kind, fam[(kind, m)].get(d, set())) for kind, m in
                 (("PA", "PA"), ("FS", "FS"), ("fsm", "fsm")) for m in VH.SUB8]

        def link_set(S, key):
            tot_before[key] += len(S)
            out, n_drop = link_triples(S, d, maps, pred_docs)
            drop[key] += n_drop
            return out

        base = {x for x in VH.FR.run_document(scores, views) if x[1] in VH.lab2code.values()}
        systems["frozen rule (+mirror)"][d] = link_set(base, "frozen rule (+mirror)")
        systems["frozen rule + closure (v1.1)"][d] = link_set(
            {x for x in VH.CR.close(base) if x[1] in VH.lab2code.values()}, "frozen rule + closure (v1.1)")
        systems["frozen rule, no mirror (B6)"][d] = link_set(VH.count_rule_no_mirror(scores, views), "B6")
        systems["extractor backbone (B0)"][d] = link_set(
            {x for x in VH.FR.run_document(scores, []) if x[1] in VH.lab2code.values()}, "B0")
        systems["GLiDRE@0.3 (B1)"][d] = link_set({(h, r, t) for h, t, r, s in scores if s >= 0.3}, "B1")
        systems["GLiDRE@0.4 (B1b)"][d] = link_set({(h, r, t) for h, t, r, s in scores if s >= 0.4}, "B1b")
        systems["LLM-only vote>=3 (B2)"][d] = link_set(VH.llm_only(views), "B2")
        systems["Dawid-Skene evidence rule (B3)"][d] = link_set(
            VH.ds_rule(scores, views, post.get(d, {})), "B3")

    print("\n链接丢弃率（映射前 -> 映射后保留；保留数为去重后的金标空间三元组）：")
    key_of = {"frozen rule (+mirror)": "frozen rule (+mirror)", "frozen rule + closure (v1.1)": "frozen rule + closure (v1.1)",
              "frozen rule, no mirror (B6)": "B6", "extractor backbone (B0)": "B0",
              "GLiDRE@0.3 (B1)": "B1", "GLiDRE@0.4 (B1b)": "B1b",
              "LLM-only vote>=3 (B2)": "B2", "Dawid-Skene evidence rule (B3)": "B3"}
    for k in systems:
        kk = key_of[k]
        print(f"  {k:32s} {tot_before.get(kk, 0):5d} -> {sum(len(v) for v in systems[k].values()):5d} "
              f"(丢弃 {drop.get(kk, 0)})")

    counts = {}
    for k, v in systems.items():
        c = np.zeros((3, len(docs)))
        for i, d in enumerate(docs):
            p, g = v[d], gold[d]
            tp = len(p & g)
            c[:, i] = (tp, len(p) - tp, len(g) - tp)
        counts[k] = c

    def f1(c):
        tp, fp, fn = c if c.ndim == 1 else c.sum(-1)
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return P, R, (2 * P * R / (P + R) if P + R else 0.0)

    print(f"\n=== #41 linked-name-space (protocol pred_entity_pipeline): {len(docs)} docs, "
          f"{sum(len(g) for g in gold.values())} gold triples ===")
    print(f"{'system':32s} {'P':>7s} {'R':>7s} {'F1':>8s} {'n_pred':>7s}")
    res = {}
    for k, c in counts.items():
        P, R, F = f1(c)
        print(f"{k:32s} {P:7.4f} {R:7.4f} {F:8.4f} {int(c[0].sum() + c[1].sum()):7d}")
        res[k] = {"P": P, "R": R, "F1": F}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(docs), size=(2000, len(docs)))

    def paired(k, ref_key):
        # 点估计 = 全量计数上的 F1 之差（评审 REV-12：此前只落区间，区间下界被误当点估计入稿）
        obs = f1(counts[k])[2] - f1(counts[ref_key])[2]
        a = counts[k][:, idx].sum(-1)
        b = counts[ref_key][:, idx].sum(-1)
        fa = np.array([f1(a[:, i])[2] for i in range(a.shape[1])])
        fb = np.array([f1(b[:, i])[2] for i in range(b.shape[1])])
        d = fa - fb
        assert abs(d.mean() - obs) < 0.01, f"bootstrap center {d.mean():+.4f} far from observed {obs:+.4f}"
        assert not (abs(obs - float(np.percentile(d, 2.5))) < 1e-9), "point estimate coincides with CI lower bound"
        return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    for k in ("frozen rule (+mirror)", "frozen rule, no mirror (B6)", "LLM-only vote>=3 (B2)",
              "Dawid-Skene evidence rule (B3)"):
        obs, lo, hi = paired(k, "GLiDRE@0.3 (B1)")
        print(f"  {k:32s} minus GLiDRE@0.3: observed {obs:+.4f}, paired diff 95% [{lo:+.4f}, {hi:+.4f}]")
        res[k]["diff_vs_B1_observed"] = round(obs, 4)
        res[k]["diff_vs_B1_ci"] = [lo, hi]
    B0 = "extractor backbone (B0)"
    obs, lo, hi = paired("frozen rule (+mirror)", B0)
    print(f"  frozen rule (+mirror) minus extractor backbone (net gain of LLM evidence): "
          f"observed {obs:+.4f}, paired diff 95% [{lo:+.4f}, {hi:+.4f}]")
    res["frozen rule (+mirror)"]["diff_vs_B0_observed"] = round(obs, 4)
    res["frozen rule (+mirror)"]["diff_vs_B0_ci"] = [lo, hi]
    v = "frozen rule + closure (v1.1)"
    obs1, lo1, hi1 = paired(v, "frozen rule (+mirror)")
    obs2, lo2, hi2 = paired(v, "GLiDRE@0.3 (B1)")
    res[v].update({"diff_vs_v1_observed": round(obs1, 4), "diff_vs_v1_ci": [lo1, hi1],
                   "diff_vs_B1_observed": round(obs2, 4), "diff_vs_B1_ci": [lo2, hi2]})
    print(f"  {v:32s} minus frozen rule:  observed {obs1:+.4f}, paired diff 95% [{lo1:+.4f}, {hi1:+.4f}]")

    res["metric"] = ("linked-name-space per pred_entity_pipeline protocol: predictions mapped to gold "
                     "vertex indices via normalized-exact name equality; unlinked triples dropped and "
                     "reported. Index-space artifact run archived as holdout_rdhold2p50_result_indexspace_artifact.json")
    res["linking"] = {"linkable_pred_entities": n_linked, "pred_entities": n_pred,
                      "linked_share": round(n_linked / max(n_pred, 1), 4),
                      "ambiguous_dropped": n_amb, "triple_drops": dict(drop),
                      "triples_before_mapping": dict(tot_before)}
    json.dump({"batch": BATCH, "systems": res}, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"\n{OUT} written")


if __name__ == "__main__":
    main()
