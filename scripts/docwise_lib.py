# -*- coding: utf-8 -*-
"""docwise_lib.py -- 文档内口径的加载与打分

主表口径（evaluate_run 的跨文档汇总）有下标碰撞 bug，见 exp_metric_audit.py。
本模块的 counts/prf 是逐篇求 tp/fp/fn 再相加；load_uncon 的预测集构造与
evaluate_run 的无约束分支一致（保留词表外关系为 FP）。
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402

P2 = HERE.parent
RESULTS = P2 / "results"
SCHEMA_DIR = P2 / "data" / "schema"
COMBO_DIR = {"redocred": "_p4_combo_final", "hacred": "_p2_combo_final"}
_CFG = {}


def cfg(dataset):
    if dataset not in _CFG:
        schema = json.load(open(SCHEMA_DIR / f"{dataset}_schema.json", encoding="utf-8"))
        real = set(schema.get("type_rules") or schema["relations"]) - {"Na", "NA"}
        l2c = {}
        if dataset in ("docred", "redocred"):
            l2c = {lab.strip().lower(): code for code, lab in json.load(
                open(SCHEMA_DIR / "docred_rel_labels.json", encoding="utf-8")).items()}
        _CFG[dataset] = (real, l2c)
    return _CFG[dataset]


def load_constrained(path):
    """-> {doc: (pred_set, gold_set)}"""
    per = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("error"):
            continue
        per[r["doc"]] = ({tuple(x[:3]) for x in (r.get("pred_constrained") or [])},
                         {tuple(x[:3]) for x in (r.get("gold") or [])})
    return per


def load_uncon(path, dataset):
    """-> {doc: pred_set}; same construction as evaluate_run's unconstrained branch"""
    real, l2c = cfg(dataset)
    per = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("error"):
            continue
        name2ids = {}
        for i, name in enumerate(r["entities"]):
            name2ids.setdefault(name, []).append(i)
        pred = set()
        for hn, rel, tn in ev.parse_unconstrained(r.get("raw_output") or ""):
            if rel not in real:
                rel = l2c.get((rel or "").strip().lower(), rel)
            if rel and rel.lower() == "na":
                continue
            hids, tids = name2ids.get(hn, []), name2ids.get(tn, [])
            if not hids or not tids or hids[0] == tids[0]:
                continue
            pred.add((hids[0], rel, tids[0]))
        per[r["doc"]] = pred
    return per


def family(dataset, arm, models):
    """-> {model: {doc: pred_set}} for arm in PA / FS / unc / fsm / stack"""
    fam = {}
    for t in models:
        if arm == "stack":
            p = RESULTS / f"{t}{COMBO_DIR[dataset]}" / f"{dataset}__fsm.jsonl"
            if p.exists():
                fam[t] = {d: s for d, (s, g) in load_constrained(p).items()}
        elif arm == "fsm":
            fam[t] = {d: s for d, (s, g) in load_constrained(RESULTS / t / f"{dataset}__fsm.jsonl").items()}
        else:
            p = RESULTS / t / f"{dataset}__{arm}.jsonl"
            if p.exists():
                fam[t] = load_uncon(p, dataset)
    return fam


def gold_of(dataset, model):
    return {d: g for d, (s, g) in load_constrained(RESULTS / model / f"{dataset}__fsm.jsonl").items()}


def counts(pred_by_doc, gold_by_doc, docs=None):
    tp = fp = fn = 0
    for d in (docs if docs is not None else gold_by_doc):
        g = gold_by_doc[d]
        p = pred_by_doc.get(d, set())
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    return tp, fp, fn


def f1_of(tp, fp, fn):
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return 2 * P * R / (P + R) if P + R else 0.0


def prf(pred_by_doc, gold_by_doc, docs=None):
    tp, fp, fn = counts(pred_by_doc, gold_by_doc, docs)
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)
