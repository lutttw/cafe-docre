# -*- coding: utf-8 -*-
"""Evaluation v2 (prereg_v2 §3): unified fallback semantics, Ign F1,
stratified buckets, truncation accounting, omission metric.

Fallback semantics (prereg_v2 §3.1, frozen):
  (a) unparseable/refusal/empty output -> empty pred set for that doc
      (+ parse_fail counter); NO no_relation compensation
  (b) OOV-relation or unmappable-entity predictions stay in the pred set
      whenever entity ids are mappable -- they can never equal a gold code,
      so they count as FP through the ordinary set difference (no dropping)
  (c) NA predictions are abstentions: skipped from F1, counted separately
  (d) violation rate and F1 share the same denominator events

Usage:  python -I evaluate.py --model-tag Qwen2.5-7B [--datasets hacred]
Writes: ../statistics/eval_<tag>.json + prints a table.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
P2 = Path(__file__).resolve().parent.parent
RESULTS = P2 / "results"
STATS = P2 / "statistics"
SCHEMA_DIR = P2 / "data" / "schema"
ROOT4 = Path(r"E:\WorkBuddy\参考文献解读\04_文档级IE")   # read-only

TRAIN_FILES = {
    "docred": ROOT4 / "data" / "docred_local" / "train_annotated.json",
    "redocred": ROOT4 / "data" / "redocred_official_repo" / "data" / "train_revised.json",
}
_IGN_CACHE = {}


def train_facts(dataset):
    """(h_name, t_name, rel) facts appearing in the train split (Ign F1)."""
    if dataset not in TRAIN_FILES or not TRAIN_FILES[dataset].exists():
        return set()
    if dataset in _IGN_CACHE:
        return _IGN_CACHE[dataset]
    facts = set()
    docs = json.load(open(TRAIN_FILES[dataset], encoding="utf-8"))
    for d in docs:
        names = [m[0]["name"] for m in d["vertexSet"]]
        for lab in d.get("labels", []):
            facts.add((names[lab["h"]], names[lab["t"]], lab["r"]))
    _IGN_CACHE[dataset] = facts
    return facts


def parse_unconstrained(raw):
    if not raw:
        return []
    s = raw.strip()
    m = re.search(r"\[.*\]", s, re.S)
    if m:
        s = m.group(0)
    def _flat(v):
        # models occasionally emit list/dict/int values for h/r/t -- coerce
        # to hashable strings so downstream dict lookups and .strip() calls
        # never crash (list seen 2026-11-03, int seen 2026-11-05)
        if isinstance(v, (list, dict)):
            return json.dumps(v, ensure_ascii=False)
        if isinstance(v, str):
            return v
        return str(v) if v is not None else ""
    for attempt in (s, s.rstrip(",") + "]"):
        try:
            d = json.loads(attempt)
            if isinstance(d, list):
                return [(_flat(x.get("h")), _flat(x.get("r")), _flat(x.get("t")))
                        for x in d if isinstance(x, dict)]
        except Exception:
            pass
    objs = re.findall(r"\{[^{}]*\"h\"[^{}]*\}", raw, re.S)
    out = []
    for o in objs:
        try:
            x = json.loads(o)
            out.append((_flat(x.get("h")), _flat(x.get("r")),
                        _flat(x.get("t"))))
        except Exception:
            hm = re.search(r"\"h\"\s*:\s*\"([^\"]*)\"", o)
            rm = re.search(r"\"r\"\s*:\s*\"([^\"]*)\"", o)
            tm = re.search(r"\"t\"\s*:\s*\"([^\"]*)\"", o)
            if hm and rm and tm:
                out.append((hm.group(1), rm.group(1), tm.group(1)))
    return out


def gold_bucket(n_gold):
    if n_gold == 0:
        return "0"
    if n_gold <= 3:
        return "1-3"
    if n_gold <= 10:
        return "4-10"
    return "11+"


def f1_of(tp, fp, fn):
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F


def evaluate_run(path, dataset, arm, conf_threshold=None):
    # conf_threshold=None -> no confidence filtering (raw predictions).
    # NOTE: under the fixed D16-B confidence semantics (mean pre-mask lp of
    # emitted tokens, normally NEGATIVE), a default of 0.0 would silently
    # drop nearly every triple -- filtering is an explicit sweep choice.
    schema = json.load(open(SCHEMA_DIR / f"{dataset}_schema.json", encoding="utf-8"))
    relations = schema["relations"]
    real_rels = set(schema.get("type_rules") or relations) - {"Na", "NA"}
    type_rules = schema.get("type_rules")
    has_types = bool(type_rules) and schema.get("L3_ready", False)
    label2code = {}
    if dataset in ("docred", "redocred"):
        for code, lab in json.load(open(SCHEMA_DIR / "docred_rel_labels.json",
                                        encoding="utf-8")).items():
            label2code[lab.strip().lower()] = code
    ign = train_facts(dataset)

    n_docs = 0
    g_all, p_all = {}, {}
    g_ign, p_ign = {}, {}
    # 2026-11-26 fix: pooled keys carry the record number (n_docs). Entity ids
    # are per-document, so a bare (h, r, t) key matched triples across different
    # documents (phantom TPs: median 69% on Re-DocRED, 24% on HacRED).
    v = {"rel_ooo": 0, "head_ungrounded": 0, "tail_ungrounded": 0,
         "type_h": 0, "type_t": 0, "self_loop": 0, "parse_fail": 0,
         "na_pred": 0}
    n_pred_raw = n_bad_triples = finished = truncated = 0
    buckets = {}

    def accum(gold, pred, bucket, trunc):
        tp = len(gold & pred)
        fp = len(pred - gold)
        fn = len(gold - pred)
        b = buckets.setdefault(bucket, {"n": 0, "tp": 0, "fp": 0, "fn": 0})
        b["n"] += 1; b["tp"] += tp; b["fp"] += fp; b["fn"] += fn

    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("error"):
            continue
        n_docs += 1
        ents = rec["entities"]
        gold = {(g[0], g[1], g[2]) for g in rec["gold"]}
        trunc = rec.get("fsm_finished") is False
        truncated += trunc
        bucket = gold_bucket(len(gold))

        if arm in ("unconstrained", "prompt-assertion", "few-shot"):
            parsed = parse_unconstrained(rec.get("raw_output") or "")
            if not parsed and (rec.get("raw_output") or "").strip():
                v["parse_fail"] += 1
            name2ids = {}
            for i, name in enumerate(ents):
                name2ids.setdefault(name, []).append(i)
            types = rec.get("types")
            pred = set()
            for hn, r, tn in parsed:
                n_pred_raw += 1
                bad = 0
                if r not in real_rels:
                    r2 = label2code.get((r or "").strip().lower(), r)
                    if r2 in real_rels:
                        r = r2
                if r not in real_rels:
                    v["rel_ooo"] += 1; bad += 1
                if r and r.lower() == "na":
                    v["na_pred"] += 1          # abstention: not FP, not scored
                    continue
                hids = name2ids.get(hn, [])
                tids = name2ids.get(tn, [])
                if not hids:
                    v["head_ungrounded"] += 1; bad += 1
                if not tids:
                    v["tail_ungrounded"] += 1; bad += 1
                if not hids or not tids:
                    n_bad_triples += 1
                    continue
                hid, tid = hids[0], tids[0]
                if hid == tid:
                    v["self_loop"] += 1; bad += 1
                    n_bad_triples += 1
                    continue
                if has_types and types and r in (type_rules or {}):
                    if types[hid] not in type_rules[r]["h"]:
                        v["type_h"] += 1; bad += 1
                    if types[tid] not in type_rules[r]["t"]:
                        v["type_t"] += 1; bad += 1
                if bad:
                    n_bad_triples += 1
                pred.add((hid, r, tid))       # OOV rels kept -> natural FP
        else:
            pc = rec.get("pred_constrained") or []
            confs = rec.get("triple_confidences") or []
            finished += bool(rec.get("fsm_finished"))
            types = rec.get("types")
            pred = set()
            per_rel = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
            for ti, (h, r, t, hn, tn) in enumerate(pc):
                n_pred_raw += 1
                bad = 0
                if not (0 <= h < len(ents)):
                    v["head_ungrounded"] += 1; bad += 1
                if not (0 <= t < len(ents)):
                    v["tail_ungrounded"] += 1; bad += 1
                if r not in real_rels:
                    v["rel_ooo"] += 1; bad += 1
                if h == t:
                    v["self_loop"] += 1; bad += 1
                if has_types and types and r in (type_rules or {}):
                    if types[h] not in type_rules[r]["h"]:
                        v["type_h"] += 1; bad += 1
                    if types[t] not in type_rules[r]["t"]:
                        v["type_t"] += 1; bad += 1
                if bad:
                    n_bad_triples += 1
                # confidence filter (D16-B): keep only triples above threshold
                if conf_threshold is not None and confs and ti < len(confs) \
                        and confs[ti] < conf_threshold:
                    continue
                pred.add((h, r, t))
                pr = per_rel[r]
                if (h, r, t) in gold:
                    pr["tp"] += 1
                else:
                    pr["fp"] += 1
            for g in gold:
                if g[1] in per_rel:
                    per_rel[g[1]]["fn"] += 1

        for k in gold:
            g_all[(n_docs, k)] = g_all.get((n_docs, k), 0) + 1
        for k in pred:
            p_all[(n_docs, k)] = p_all.get((n_docs, k), 0) + 1
        accum(gold, pred, bucket, trunc)
        # Ign F1 (docred family): remove facts seen in train from both sides
        if ign:
            def fact_triple(t):
                return (ents[t[0]], ents[t[2]], t[1])
            gold_i = {t for t in gold if fact_triple(t) not in ign}
            pred_i = {t for t in pred if fact_triple(t) not in ign}
        else:
            gold_i, pred_i = gold, pred
        for k in gold_i:
            g_ign[(n_docs, k)] = g_ign.get((n_docs, k), 0) + 1
        for k in pred_i:
            p_ign[(n_docs, k)] = p_ign.get((n_docs, k), 0) + 1

    tp = sum(min(c, p_all.get(k, 0)) for k, c in g_all.items())
    fp = sum(p_all.values()) - tp
    fn = sum(g_all.values()) - tp
    P, R, F = f1_of(tp, fp, fn)
    tp_i = sum(min(c, p_ign.get(k, 0)) for k, c in g_ign.items())
    Pi, Ri, Fi = f1_of(tp_i, sum(p_ign.values()) - tp_i,
                       sum(g_ign.values()) - tp_i)
    bstats = {}
    for b, d in buckets.items():
        Pj, Rj, Fj = f1_of(d["tp"], d["fp"], d["fn"])
        bstats[b] = {"n_docs": d["n"], "F1": round(Fj, 4), "P": round(Pj, 4),
                     "R": round(Rj, 4)}
    return {
        "n_docs": n_docs, "n_gold_triples": sum(g_all.values()),
        "n_pred_triples": sum(p_all.values()), "tp": tp, "fp": fp, "fn": fn,
        "micro_P": round(P, 4), "micro_R": round(R, 4), "micro_F1": round(F, 4),
        "ign_F1": round(Fi, 4) if ign else None,
        "macro_note": "macro-F1/per-relation computed in analyze layer",
        "violations": v,
        "violation_rate": round(n_bad_triples / max(n_pred_raw, 1), 4),
        "omission_rate": round(fn / max(fn + tp, 1), 4),
        "truncation_rate": round(truncated / max(n_docs, 1), 3),
        "fsm_finished_rate": round(finished / max(n_docs, 1), 3)
                             if arm in ("fsm", "trie", "oracle-rel") else None,
        "buckets": bstats,
    }


ARMS_CHOICE = ["fsm", "trie", "unconstrained", "prompt-assertion",
               "oracle-rel", "post-hoc-filter", "cascade-mcqa", "xgrammar"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--datasets", nargs="+", default=["hacred"])
    ap.add_argument("--arms", nargs="+", default=["fsm", "trie", "unconstrained"])
    args = ap.parse_args()

    out = {}
    print(f"== {args.model_tag} ==")
    for ds in args.datasets:
        for arm in args.arms:
            path = RESULTS / args.model_tag / f"{ds}__{arm}.jsonl"
            if not path.exists():
                print(f"  [{ds}/{arm}] no results file")
                continue
            m = evaluate_run(path, ds, arm)
            out[f"{ds}/{arm}"] = m
            v = m["violations"]
            ign = f" ignF1={m['ign_F1']:.4f}" if m["ign_F1"] is not None else ""
            print(f"  [{ds:9s}/{arm:17s}] F1={m['micro_F1']:.4f} "
                  f"P={m['micro_P']:.4f} R={m['micro_R']:.4f}{ign} | "
                  f"viol={m['violation_rate']:.2%} "
                  f"(rel={v['rel_ooo']} h={v['head_ungrounded']} "
                  f"t={v['tail_ungrounded']} self={v['self_loop']} "
                  f"na={v['na_pred']}) | trunc={m['truncation_rate']:.0%} "
                  f"pred={m['n_pred_triples']} gold={m['n_gold_triples']}")

    STATS.mkdir(exist_ok=True)
    outp = STATS / f"eval_{args.model_tag}.json"
    existing = json.loads(outp.read_text(encoding="utf-8")) if outp.exists() else {}
    existing.update(out)
    outp.write_text(json.dumps(existing, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten: {outp}")


if __name__ == "__main__":
    main()
