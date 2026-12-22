# -*- coding: utf-8 -*-
"""triage_precision_at_k.py -- 路线图 #42：top-scored 优先复核排序下的 precision@k（零 GPU；只读缓存输出）

协议（写进论文前先固定在此）：
  * 对三个计分集（批次 2 / 批次 3 / SciERC 测试集），重建冻结规则的逐篇保留集——
    重建路径与计分器逐行一致（validate_holdout.run_document / scierc_score.select+RELS 过滤），
    正确性门 = 逐篇 TP/FP 合计必须与已存台账（holdout_perdoc_counts.json /
    holdout3_perdoc_counts.json / scierc_holdout_perdoc_counts.json）逐位相等，不等即退出。
  * 复核排序 = 抽取器分数降序（build_cands 的 s(x)；镜像追加与分支 (iii) 的未打分三元组 s=0，
    自然排在队尾，同分按 (doc, triple) 字典序定稳定顺序）。
  * k = 保留池的前 {5,10,25,50,75,100}%（n = ceil(k*N)），报 P@n、捕获的正确条占比、复核负担 n/TP@n。
  * 事后探索性分析，非预注册项；不改变任何门与结论，只翻译 triage 负担。
Run: python -I src/triage_precision_at_k.py
"""
import json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
import frozen_rule as FR  # noqa: E402
import validate_holdout as VH  # noqa: E402
import validate_scierc as VS  # noqa: E402
import scierc_common as S  # noqa: E402
import scierc_score as SC  # noqa: E402

FE = HERE.parent / "paper" / "fact_extra"
KS = (0.05, 0.10, 0.25, 0.50, 0.75, 1.00)


def rebuild_reddoc(batch):
    """批次 2/3：与 validate_holdout.main 逐行同路径重建冻结规则保留集与分数图。"""
    raw = json.load(open(VH.RESULTS / "glidre_zero_shot" / VH.HOLDOUTS[batch]["raw"], encoding="utf-8"))
    gold = VH.holdout_gold(batch)
    docs = sorted(gold)
    fam = VH.load_views(batch)
    per, scores_map = {}, {}
    for d in docs:
        scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(kind, fam[(kind, m)].get(d, set())) for kind in ("PA", "FS", "fsm") for m in VH.SUB8]
        cands = FR.build_cands(scores, views)
        kept = {x for x in FR.run_document(scores, views) if x[1] in VH.lab2code.values()}
        per[d] = kept
        scores_map[d] = {x: cands.get(x, (0.0,))[0] for x in kept}
    return docs, gold, per, scores_map


def rebuild_scierc():
    """SciERC：与 validate_scierc.compute('score') 逐行同路径重建 E-frozen 保留集与分数图。"""
    cal = S.calibration()
    a_recal, thr = float(cal["recalibration"]["a_recal"]), float(cal["B1prime"]["threshold"])
    dataset, doc_ids = S.TEST, list(range(S.LIMIT))
    tags = [t for t, _, _ in S.MODELS8]
    docs = SC.docs_of(dataset)
    gold = SC.gold_of(docs, doc_ids)
    raw = json.load(open(S.RESULTS / "glidre_zero_shot" / SC.RAW[dataset], encoding="utf-8"))
    fam = SC.load_family(dataset, tags, doc_ids, SC.aliases(docs, doc_ids))
    per, scores_map = {}, {}
    for d in doc_ids:
        scores = [(h, t, r, s) for h, t, r, s in raw[str(d)]]
        views = [(kind, fam[(kind, tag)].get(d, set())) for kind in ("PA", "FS", "fsm") for tag in tags]
        cands = FR.build_cands(scores, views)
        kept = {x for x in FR.select(cands, FR.PARAMS) if x[1] in SC.RELS}
        per[d] = kept
        scores_map[d] = {x: cands.get(x, (0.0,))[0] for x in kept}
    return doc_ids, gold, per, scores_map


def verify(batch, per, store, key):
    """正确性门：逐篇 tp/fp 与已存台账逐位相等。"""
    stored = json.load(open(FE / store, encoding="utf-8"))["systems"][key]
    tp_s, fp_s = stored["tp"], stored["fp"]
    assert len(tp_s) == len(per), (batch, len(tp_s), len(per))
    for i, d in enumerate(sorted(per)):
        g_d = None
    # gold 由调用方传入后逐一核对（在 main 里做，这里只对齐长度）
    return tp_s, fp_s


def rebuild_pred41(full100=False):
    """#41 部署形态（预测实体 → 链接金标空间）：与 _eval_pred41 同路径重建冻结规则链接后保留集。
    链接循环复用 _eval_pred41.link_triples（单一实现，不复制代码）；正确性门 = 映射前三元组数、
    合并精确率与链接结果工件逐位一致。full100=False → 前 50 篇（rdhold2p50）；True → 全 100 篇
    （rdhold2p100，两半合并，E5）。同分聚合：同名多预测索引映射到同一金标三元组时取最大抽取器分数。"""
    import _eval_pred41 as EP
    if full100:
        gold_docs = json.load(open(EP.P2 / "data" / "rdhold" / "val200up_official.json", encoding="utf-8"))[:100]
        pred_docs = (json.load(open(EP.P2 / "data" / "rdhold" / "val200up_pred50.json", encoding="utf-8"))
                     + json.load(open(EP.P2 / "data" / "rdhold" / "val200up_pred50b.json", encoding="utf-8")))
        raw = {}
        for fn, off in (("rdhold2p50_50_raw.json", 0), ("rdhold2p50b_50_raw.json", 50)):
            for k, v in json.load(open(VH.RESULTS / "glidre_zero_shot" / fn, encoding="utf-8")).items():
                raw[str(int(k) + off)] = v
        fam = VH.load_views("rdhold2p50")
        for key, per_ in VH.load_views("rdhold2p50b").items():
            fam[key].update({int(d) + 50: s for d, s in per_.items()})
        art_path = FE / "holdout_rdhold2p100_linked_result.json"
    else:
        batch = EP.BATCH
        gold_docs = json.load(open(EP.P2 / "data" / "rdhold" / VH.HOLDOUTS[batch]["gold"], encoding="utf-8"))
        pred_docs = EP.load_pred_dataset()
        raw = json.load(open(VH.RESULTS / "glidre_zero_shot" / VH.HOLDOUTS[batch]["raw"], encoding="utf-8"))
        fam = VH.load_views(batch)
        art_path = FE / "holdout_rdhold2p50_linked_result.json"
    assert len(gold_docs) == len(pred_docs) == (100 if full100 else 50)
    gold = ({i: {(l["h"], l["r"], l["t"]) for l in d["labels"]} for i, d in enumerate(gold_docs)}
            if full100 else VH.holdout_gold(EP.BATCH))
    docs = sorted(gold)
    maps, ambiguous, n_linked, n_pred = EP.build_linkmaps(gold_docs, pred_docs)
    per, scores_map, tot_before = {}, {}, 0
    for d in docs:
        scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(kind, fam[(kind, m)].get(d, set())) for kind in ("PA", "FS", "fsm") for m in VH.SUB8]
        cands = FR.build_cands(scores, views)
        kept = {x for x in FR.run_document(scores, views) if x[1] in VH.lab2code.values()}
        tot_before += len(kept)
        agg = {}
        for x in kept:
            out, nd = EP.link_triples([x], d, maps, pred_docs)
            if out:
                gx = next(iter(out))
                agg[gx] = max(agg.get(gx, 0.0), cands.get(x, (0.0,))[0])
        per[d] = set(agg)
        scores_map[d] = agg
    art = json.load(open(art_path, encoding="utf-8"))
    st = art["systems"]["frozen rule (+mirror)"]
    N = sum(len(per[d]) for d in docs)
    T = sum(len(per[d] & gold[d]) for d in docs)
    assert tot_before == art["systems"]["linking"]["triples_before_mapping"]["frozen rule (+mirror)"], \
        (tot_before, art["systems"]["linking"]["triples_before_mapping"])
    assert abs(T / N - st["P"]) < 1e-9, (T / N, st["P"])
    print(f"pred41 gate(full100={full100}): kept={N} correct={T} P={T/N:.4f} (artifact P={st['P']:.4f})")
    return docs, gold, per, scores_map


def curve(label, docs, gold, per, scores_map, tp_ref, fp_ref, doc_order):
    """排序曲线；先过正确性门（与已存台账逐位相等；tp_ref=None 时由调用方另行把门）。"""
    tp_s, fp_s = tp_ref, fp_ref
    gate = tp_ref is not None
    for i, d in enumerate(doc_order):
        if not gate:
            break
        p, g = per[d], gold[d]
        tp_d = len(p & g)
        fp_d = len(p) - tp_d
        assert tp_d == tp_s[i] and fp_d == fp_s[i], f"{label} doc {d}: rebuilt ({tp_d},{fp_d}) != ledger ({tp_s[i]},{fp_s[i]})"
    pool = []
    for d in doc_order:
        for x in per[d]:
            pool.append((scores_map[d][x], d, x))
    # 稳定排序：分数降序，s=0 的（镜像/未打分）自然沉底；同分按 (doc, x)
    pool.sort(key=lambda r: (-r[0], r[1], r[2]))
    N, T = len(pool), sum(len(per[d] & gold[d]) for d in doc_order)
    rows, tp_cum = [], 0
    for k in KS:
        n = math.ceil(k * N)
        tp_n = sum(1 for s, d, x in pool[:n] if x in gold[d])
        rows.append({"k_frac": k, "n": n, "precision": round(tp_n / n, 4) if n else 0.0,
                     "tp_share": round(tp_n / T, 4) if T else 0.0,
                     "reviews_per_correct": round(n / tp_n, 2) if tp_n else None})
    full_tp = sum(1 for s, d, x in pool if x in gold[d])
    assert full_tp == T
    print(f"{label:14s} kept={N} correct={T} overall P={T/N:.4f}")
    for r in rows:
        rpc = r["reviews_per_correct"]
        print(f"  k={r['k_frac']:5.0%}  n={r['n']:5d}  P@n={r['precision']:.4f}  "
              f"TP share={r['tp_share']:5.1%}  reviews/correct={'-' if rpc is None else f'{rpc:.2f}'}")
    return {"set": label, "n_kept": N, "n_correct": T, "overall_P": round(T / N, 4), "curve": rows}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred41", action="store_true",
                    help="只算 #41 部署形态臂（预测实体→链接金标空间），写 triage_precision_at_k_pred41.json")
    ap.add_argument("--pred100", action="store_true",
                    help="E5：部署形态臂扩到批次 2 全 100 篇，写 triage_precision_at_k_pred100.json")
    args = ap.parse_args()
    if args.pred41 or args.pred100:
        full100 = args.pred100
        docs, gold, per, sm = rebuild_pred41(full100=full100)
        label = "pred41 deployment (100 docs)" if full100 else "pred41 deployment (50 docs)"
        out = {"deployment": curve(label, docs, gold, per, sm, None, None, docs),
               "protocol": ("deployment-form arm: frozen rule keep-set built on predicted (GLiNER) entity inventories, "
                            "linked to the gold namespace by normalized-exact name match (_eval_pred41.link_triples); "
                            "kept triples ordered by extractor score desc (s=0 mirror/unscored last; ties by (doc,triple), "
                            "max score when several predicted mentions map to one gold triple); "
                            "k = ceil(k * kept); post-hoc exploratory, not preregistered")}
        out_name = "triage_precision_at_k_pred100.json" if full100 else "triage_precision_at_k_pred41.json"
        json.dump(out, open(FE / out_name, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print("written:", FE / out_name)
        return
    out = {}
    # 批次 2
    docs, gold, per, sm = rebuild_reddoc("rdhold2")
    st = json.load(open(FE / "holdout_perdoc_counts.json", encoding="utf-8"))["systems"]["frozen rule (+mirror)"]
    out["batch2"] = curve("batch2 (100 docs)", docs, gold, per, sm, st["tp"], st["fp"], docs)
    # 批次 3
    docs3, gold3, per3, sm3 = rebuild_reddoc("rdhold3")
    st3 = json.load(open(FE / "holdout3_perdoc_counts.json", encoding="utf-8"))["systems"]["frozen rule (+mirror)"]
    out["batch3"] = curve("batch3 (145 docs)", docs3, gold3, per3, sm3, st3["tp"], st3["fp"], docs3)
    # SciERC
    ids, golds, pers, sms = rebuild_scierc()
    sts = json.load(open(FE / "scierc_holdout_perdoc_counts.json", encoding="utf-8"))["systems"]["E-frozen (CAFE, a frozen)"]
    out["scierc"] = curve("scierc (100 docs)", ids, golds, pers, sms, sts["tp"], sts["fp"], ids)
    out["protocol"] = ("kept triples ordered by extractor score desc (s=0 mirror/unscored last; ties by (doc,triple)); "
                       "k = ceil(k * kept); post-hoc exploratory, not preregistered")
    json.dump(out, open(FE / "triage_precision_at_k.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("written:", FE / "triage_precision_at_k.json")


if __name__ == "__main__":
    main()
