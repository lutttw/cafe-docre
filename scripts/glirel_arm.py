# -*- coding: utf-8 -*-
"""glirel_arm.py -- 修正案 G §3 的 GLiREL 第二打分器臂：校准（开发集）与批次打分（CPU/GPU 轻量）

协议（修正案 G §3，在任何 GLiREL 推理之前冻结）：
  * 打分器 = GLiREL（jackboyla/GLiREL，Apache-2.0），检查点 jackboyla/glirel-large-v0
    钉版修订 40a523e12a8432d6da364cf2a195a28755ff04d3（bin sha16 840aa21bb68a676e）。
  * 原始推理阈值 0.02（GLiDRE 原始分同款口径），输出全部 (实体对, 关系名, score)。
  * 校准（设计侧资源，允许）：在 100 篇设计文档上网格扫 τ 取开发微 F1 最优 = GLiREL@τ*（B1′ 同法）；
    置信门 a 在 GLiREL 尺度按开发交叉拟合重推（五折、多数票，与设计协议同式）；b = 0.02（原始发射下限，
    每条已发射候选都满足，与 GLiDRE 的 b 同语义）；μφκκ0 不动（视图侧）。
  * 候选域 = GLiREL 候选 ∪ 24 视图提案；未计分分支照旧（s=0 ∧ v≥κ0，s 为 GLiREL 分数）。
  * 门：G1 = (GLiREL+冻结规则) − (GLiREL 单独) 配对 95% 区间 > 0（每集各判，注册次级臂）。

子命令：
  calibrate   --dev 上扫 τ + 交叉拟合 a_g，写 paper/fact_extra/glirel_calibration.json
  score       对 rdhold2/rdhold3/rdhold4 做原始推理（rdhold4 只推理不读标签），写 results/glirel/<ds>_raw.json
  evaluate    用冻结规则 + 缓存视图对某批次算 GLiREL@τ* 单独 / GLiREL+冻结规则 + 配对区间（只许批 2/3；
              批 4 的 evaluate 在其一次性计分守卫放行后才可用）
Run: HF_HOME=D:/ModelWeights/hf_cache_main HF_HUB_OFFLINE=1 python src/glirel_arm.py calibrate|score|evaluate ...
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import constrained_generate as CG  # noqa: E402
import validate_holdout as VH  # noqa: E402
from trie_constrained import DocSchema  # noqa: E402
from docwise_lib import RESULTS  # noqa: E402

GLIREL_REPO = P2 / "docs" / "glirel_repo"
CKPT = r"E:/hf_cache/glirel-large-v0"
PINNED_SHA = "40a523e12a8432d6da364cf2a195a28755ff04d3"
BIN_SHA16 = "840aa21bb68a676e"
RAW_FLOOR = 0.02
FACT = P2 / "paper" / "fact_extra"
CAL = FACT / "glirel_calibration.json"


def load_model():
    import hashlib
    h = hashlib.sha256(open(Path(CKPT) / "pytorch_model.bin", "rb").read()).hexdigest()[:16]
    assert h == BIN_SHA16, f"checkpoint sha {h} != pinned {BIN_SHA16}"
    sys.path.insert(0, str(GLIREL_REPO))
    from glirel import GLiREL
    return GLiREL.from_pretrained(CKPT)


def rel_names():
    """提示清单里的 96 个自然语言关系名（与开发集提示 "- P17 (country)" 的括号名逐字节同源；
    GLiREL 需要自然名而非 P 码）。附一次与真实开发提示的对账断言。"""
    import re as _re
    from trie_constrained import DocSchema
    code2name = {v: k for k, v in VH.lab2code.items()}
    schema = json.load(open(CG.SCHEMA_DIR / CG.DATA["redocred"][1], encoding="utf-8"))
    rules = schema["type_rules"] if schema.get("L3_ready") else None
    codes = list(DocSchema(["E1"], ["PER"], schema["relations"], rules).relations.keys())
    names = [code2name[c] for c in codes]
    # 对账：与开发文档 0 的真实提示清单逐条一致（括号内的名字）
    doc, entities, types, text, gold = CG.load_doc("redocred", 0)
    rels = DocSchema(entities, types, schema["relations"], rules).relations
    prompt = CG.build_prompt(text, entities, dataset="redocred", relations=rels,
                             include_relations=True, fmt="v2")
    inv = _re.findall(r"- (P\d+) \(([^)]+)\)", prompt)
    assert [c for c, _n in inv] == codes, "prompt inventory codes differ from DocSchema order"
    assert [n_ for _c, n_ in inv] == names, "prompt inventory names differ from lab2code inverse"
    return names


def doc_inputs(ds, idx):
    """-> (tokens, ner, gold_code_set)；ner=[[gstart,gend,type,name],...]（句内 pos → 全局含端点对）
    只读 vertexSet/sents（与视图生成同口径）；gold 仅 calibrate/evaluate（设计侧或已授权计分）使用。"""
    doc, entities, types, text, gold = CG.load_doc(ds, idx)
    raw = json.load(open(CG.DATA[ds][0], encoding="utf-8"))[idx]
    toks = [t for s in raw["sents"] for t in s]
    offs, c = [], 0
    for s in raw["sents"]:
        offs.append(c)
        c += len(s)
    ner = []
    for k, group in enumerate(raw["vertexSet"]):
        for m in group:
            g0 = offs[m["sent_id"]] + m["pos"][0]
            g1 = offs[m["sent_id"]] + m["pos"][1] - 1
            ner.append([g0, g1, m.get("type") or "ENT", m["name"], k])
    return toks, ner, set(gold), entities


def predict_batch(model, docs_inputs, names, device="cpu"):
    """-> {idx: {(h_id, P码, t_id): max_score}}；GLiREL 输出 span→entity id 经 mention 归属表"""
    out = {}
    t0 = time.time()
    for i, (toks, ner, _gold, _ents) in enumerate(docs_inputs):
        ner_in = [[s, e, t] for s, e, t, _n, _k in ner]
        span2ent = {(s, e): k for s, e, _t, _n, k in ner}
        items = model.predict_relations(toks, names, threshold=RAW_FLOOR, ner=ner_in, top_k=-1)
        cand = {}
        for it in items:
            hs = tuple(it["head_pos"]); ts = tuple(it["tail_pos"])
            h = span2ent.get((hs[0], hs[1] - 1))
            t = span2ent.get((ts[0], ts[1] - 1))
            if h is None or t is None or h == t:
                continue
            code = VH.CODE_OF.get(it["label"])
            if code is None:
                continue
            key = (h, code, t)
            sc = float(it["score"])
            if sc > cand.get(key, -1):
                cand[key] = sc
        out[i] = cand
        if (i + 1) % 20 == 0:
            print(f"  glirel scored {i + 1}/{len(docs_inputs)} in {time.time() - t0:.0f}s", flush=True)
    return out


def micro_f1(pred_by_doc, gold_by_doc):
    tp = sum(len(pred_by_doc[d] & gold_by_doc[d]) for d in gold_by_doc)
    n = sum(len(pred_by_doc[d]) for d in gold_by_doc)
    g = sum(len(gold_by_doc[d]) for d in gold_by_doc)
    p = tp / max(n, 1)
    r = tp / max(g, 1)
    return 2 * p * r / max(p + r, 1e-12)


def cross_fit_a(raw, golds, views, folds=5, grid=None):
    """设计协议同式：五折 × 每折在四折上选 a、记录 argmax；a_g = 25 次的众数"""
    import random
    from frozen_rule import run_document, PARAMS
    grid = grid or [round(0.1 + 0.05 * k, 2) for k in range(13)]   # 0.10..0.70
    n = len(golds)
    rng = random.Random(0)
    choices = []
    for assignment in range(folds):
        order = list(range(n))
        rng.shuffle(order)
        parts = [order[i::folds] for i in range(folds)]
        for fi in range(folds):
            train = [d for k, part in enumerate(parts) if k != fi for d in part]
            best_a, best_f1 = None, -1
            for a_ in grid:
                f1s = []
                for d in train:
                    scores = [(h, t, r, s) for (h, r, t), s in raw[d].items()]
                    vs = [(kind, per[d]) for (kind, _m), per in views.items() if d in per]
                    keep = run_document(scores, vs, {**PARAMS, "a": a_})
                    tp = len(keep & golds[d])
                    f1s.append((tp, len(keep), len(golds[d])))
                tp = sum(x[0] for x in f1s); npred = sum(x[1] for x in f1s); ng = sum(x[2] for x in f1s)
                pr = tp / max(npred, 1); re_ = tp / max(ng, 1)
                f1 = 2 * pr * re_ / max(pr + re_, 1e-12)
                if f1 > best_f1 + 1e-12:
                    best_f1, best_a = f1, a_
            choices.append(best_a)
    mode = max(set(choices), key=choices.count)
    return mode, choices


def cmd_calibrate(args):
    """开发集（设计侧）：扫 τ*；交叉拟合 a_g（五折多数票，冻结其它阈值）"""
    names = rel_names()
    model = load_model()
    docs = [doc_inputs("redocred", i) for i in range(100)]
    golds = {i: g for i, (_t, _n, g, _e) in enumerate(docs)}
    print(f"calibration: 100 design docs, {len(names)} relation names")
    raw = predict_batch(model, docs, names, args.device)
    grid = [round(0.05 + 0.05 * k, 2) for k in range(13)]   # 0.05..0.65
    sweep = {}
    for tau in grid:
        pred = {i: {k for k, s in raw[i].items() if s >= tau} for i in raw}
        sweep[str(tau)] = round(micro_f1(pred, golds), 4)
    tau_star = max(sweep, key=sweep.get)
    print("tau sweep:", sweep, "-> tau* =", tau_star)
    views = VH.load_views("redocred")
    a_g, choices = cross_fit_a(raw, golds, views)
    print("cross-fit a choices:", choices, "-> a_g =", a_g)
    out = {"pinned_sha": PINNED_SHA, "bin_sha16": BIN_SHA16, "raw_floor": RAW_FLOOR,
           "tau_sweep": sweep, "tau_star": float(tau_star),
           "dev_micro_f1_at_tau": sweep[tau_star],
           "a_refit": float(a_g), "a_crossfit_choices": [float(c) for c in choices],
           "note": "b = raw emission floor 0.02 (same convention as the GLiDRE raw scores); "
                   "mu/phi/kappa/kappa0 frozen at their development values"}
    CAL.parent.mkdir(parents=True, exist_ok=True)
    CAL.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", CAL)


def cmd_score(args):
    names = rel_names()
    model = load_model()
    for ds in args.datasets:
        outp = RESULTS / "glirel" / f"{ds}_raw.json"
        if outp.exists():
            print(f"already scored: {outp}")
            continue
        n = len(json.load(open(CG.DATA[ds][0], encoding="utf-8")))
        docs = [doc_inputs(ds, i) for i in range(n)]
        raw = predict_batch(model, docs, names, args.device)
        outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump({str(k): [[h, r, t, s] for (h, r, t), s in v.items()] for k, v in raw.items()},
                  open(outp, "w", encoding="utf-8"), ensure_ascii=False)
        n_items = sum(len(v) for v in raw.values())
        print(f"written {outp.name}: {len(raw)} docs, {n_items} (pair, code, score) items")
    print("NOTE: rdhold4 raw scores carry no labels and no metrics (scoring waits for the batch-4 gate)")


def cmd_evaluate(args):
    cal = json.load(open(CAL, encoding="utf-8"))
    tau = cal["tau_star"]
    a_g = cal.get("a_refit") or args.a
    ds = args.batch
    if ds == "rdhold4" and not ((FACT / "holdout4_result.json").exists() or (FACT / "holdout_rdhold4_result.json").exists()):
        sys.exit("batch-4 evaluate is gated: holdout4_result.json must exist first (one-shot scoring)")
    raw = {int(k): {(h, r, t): s for h, r, t, s in v}
           for k, v in json.load(open(RESULTS / "glirel" / f"{ds}_raw.json", encoding="utf-8")).items()}
    gold = VH.holdout_gold(ds)
    model = load_model()          # 只为钉版断言（sha 校验）；本子命令不再做推理
    del model
    n = len(gold)
    views = VH.load_views(ds)
    print(f"evaluate {ds}: n={n}, tau*={tau}, a_g={a_g}")

    from frozen_rule import run_document, PARAMS

    def fused_pred(i):
        scores = [(h, t, r, s) for (h, r, t), s in raw[i].items()]
        vs = [(kind, per[i]) for (kind, _m), per in views.items() if i in per]
        return run_document(scores, vs, {**PARAMS, "a": a_g})

    alone = {i: {k for k, s in raw[i].items() if s >= tau} for i in range(n)}
    fused = {i: fused_pred(i) for i in range(n)}
    f1_alone = micro_f1(alone, gold)
    f1_fused = micro_f1(fused, gold)
    print(f"GLiREL@{tau} alone: F1 = {f1_alone:.4f}")
    print(f"GLiREL + frozen rule (a={a_g}): F1 = {f1_fused:.4f}")

    # 配对文档级百分位 bootstrap（与 validate_holdout 同式：2000 次、种子 0）
    import random
    rng = random.Random(0)
    diffs = []
    for _ in range(2000):
        sample = [rng.randrange(n) for _ in range(n)]
        fa = micro_f1({i: alone[i] for i in sample}, {i: gold[i] for i in sample})
        ff = micro_f1({i: fused[i] for i in sample}, {i: gold[i] for i in sample})
        diffs.append(ff - fa)
    diffs.sort()
    lo, hi = diffs[49], diffs[1949]
    print(f"paired (fused - alone) 95% CI = [{lo:+.4f}, {hi:+.4f}]  -> G1 "
          f"{'PASS' if lo > 0 else 'FAIL'} (registered secondary, amendment G section 3)")
    out = {"batch": ds, "n": n, "tau_star": tau, "a_refit": a_g,
           "glirel_alone_F1": round(f1_alone, 4), "glirel_fused_F1": round(f1_fused, 4),
           "paired_ci": [round(lo, 4), round(hi, 4)], "gate_G1": "PASS" if lo > 0 else "FAIL"}
    dst = FACT / f"glirel_arm_{ds}.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("calibrate", "score", "evaluate"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--datasets", nargs="+", default=["rdhold2", "rdhold3"])
    ap.add_argument("--batch", default=None)
    ap.add_argument("--a", type=float, default=0.5, help="a on the GLiREL scale if not cross-fitted yet")
    a = ap.parse_args()
    if a.command == "calibrate":
        cmd_calibrate(a)
    elif a.command == "score":
        cmd_score(a)
    elif a.command == "evaluate":
        cmd_evaluate(a)


if __name__ == "__main__":
    main()
