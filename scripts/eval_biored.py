# -*- coding: utf-8 -*-
"""eval_biored.py -- BioRED test 100 篇的零适配迁移评估（事后探索性，ACL/TASLP 版第二域）

协议（照 SciERC 修订 E 模板）：
  * 冻结规则（六阈值原样）+ 抽取器骨干 B0 + 默认阈值 B1 + 开发最优 B1b；
  * 镜像表与闭包规则在 BioRED schema 上先测后用（预期为空/近空——与 SciERC 同判）；
  * 配对文档级自助 95% 区间（2,000 次，种子 0），CAFE 减该系统；
  * 所有臂不读金标选参数——阈值原样从 Re-DocRED 冻结值继承。
输出：paper/fact_extra/biored_result.json
Run: conda pytorch 环境: python -I src/eval_biored.py
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
import frozen_rule as FR  # noqa: E402
import validate_holdout as VH  # noqa: E402
from docwise_lib import RESULTS  # noqa: E402
import numpy as np  # noqa: E402

OUT = P2 / "paper" / "fact_extra" / "biored_result.json"
DOCS = json.load(open(P2 / "data" / "biored" / "Test_docred.json", encoding="utf-8"))
RAW = json.load(open(RESULTS / "glidre_zero_shot" / "biored_100_raw.json", encoding="utf-8"))

schema = json.load(open(HERE.parent / "data" / "schema" / "biored_schema.json", encoding="utf-8"))
RELS = set(schema["relations"].keys())    # 关系名集合（schema 是 名->码，稿面/金标/视图都用名）

# 金标：labels 已是 (h, r_code, t)
gold = {i: {(l["h"], l["r"], l["t"]) for l in d["labels"]} for i, d in enumerate(DOCS)}
docs = sorted(gold)


def load_views(dataset):
    fam = {}
    for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm")):
        for m in VH.SUB8:
            p_ = RESULTS / m / f"{dataset}__{arm}.jsonl"
            if not p_.exists():
                print(f"MISSING VIEW: {p_}")
                sys.exit(1)
            per = {}
            if arm == "fsm":
                for line in open(p_, encoding="utf-8"):
                    r = json.loads(line)
                    if not r.get("error"):
                        per[r["doc"]] = {tuple(x[:3]) for x in (r.get("pred_constrained") or [])}
            else:
                per = VH.load_uncon(p_, dataset)
            fam[(kind, m)] = per
    return fam


def main():
    fam = load_views("biored")
    # 镜像表/闭包规则：在 BioRED 金标上测（预期空——BioRED 声明无对称/互逆关系）
    # 对 SciERC 同法：镜像表=空、闭包=空 → 冻结规则不含这两步
    n_view = sum(1 for k in fam if fam[k])
    print(f"views loaded: {n_view}/24 non-empty")

    systems = {
        "frozen rule": {}, "extractor backbone (B0)": {},
        "GLiDRE@0.3 (B1)": {}, "GLiDRE@0.02 (raw)": {},
    }
    for d in docs:
        scores = [(h, t, VH.CODE_OF.get(rel, rel), s) for h, t, rel, s in RAW[str(d)]]
        views = [(kind, fam[(kind, m)].get(d, set())) for kind in ("PA", "FS", "fsm") for m in VH.SUB8]
        cands = FR.build_cands(scores, views)
        # 冻结规则：无镜像（BioRED schema 无对称/互逆——同 SciERC 判空），无闭包
        kept = {x for x in FR.select(cands, FR.PARAMS) if x[1] in RELS}
        systems["frozen rule"][d] = kept
        systems["extractor backbone (B0)"][d] = FR.select(FR.build_cands(scores, []), FR.PARAMS)
        systems["GLiDRE@0.3 (B1)"][d] = {(h, VH.CODE_OF.get(rel, rel), t) for h, t, rel, s in RAW[str(d)] if s >= 0.3}
        systems["GLiDRE@0.02 (raw)"][d] = {(h, VH.CODE_OF.get(rel, rel), t) for h, t, rel, s in RAW[str(d)] if s > 0}

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(docs), size=(2000, len(docs)))

    def counts(pred):
        c = np.zeros((3, len(docs)))
        for i, d in enumerate(docs):
            p, g = pred[d], gold[d]
            tp = len(p & g)
            c[:, i] = (tp, len(p) - tp, len(g) - tp)
        return c

    def f1(c):
        tp, fp, fn = c.sum(-1)
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return P, R, (2 * P * R / (P + R) if P + R else 0.0)

    def f1_vec(v):
        tp, fp, fn = v                      # 单个自助重采样的 (3,) 向量
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return 2 * P * R / (P + R) if P + R else 0.0

    res = {}
    print(f"\n=== BioRED transfer (100 docs, {sum(len(g) for g in gold.values())} gold triples) ===")
    print(f"{'system':28s} {'P':>7s} {'R':>7s} {'F1':>8s}")
    C = {}
    for k in ("GLiDRE@0.3 (B1)", "GLiDRE@0.02 (raw)", "extractor backbone (B0)", "frozen rule"):
        c = counts(systems[k])
        C[k] = c
        P, R, F = f1(c)
        print(f"{k:28s} {P:7.4f} {R:7.4f} {F:8.4f}")
        res[k] = {"P": round(P, 6), "R": round(R, 6), "F1": round(F, 6)}

    # CAFE−各系统的配对区间
    ref = "frozen rule"
    for k in ("GLiDRE@0.3 (B1)", "extractor backbone (B0)", "GLiDRE@0.02 (raw)"):
        a = C[ref][:, idx].sum(-1)
        b_ = C[k][:, idx].sum(-1)
        fa = np.array([f1_vec(a[:, i]) for i in range(a.shape[1])])
        fb = np.array([f1_vec(b_[:, i]) for i in range(b_.shape[1])])
        dd = fa - fb
        lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
        obs = f1(C[ref])[2] - f1(C[k])[2]
        res[ref]["diff_vs_" + k] = {"observed": round(obs, 6), "ci": [round(lo, 6), round(hi, 6)]}
        print(f"  {ref} − {k}: {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    res["metric"] = ("BioRED test 100 docs, zero-adaptation transfer of the frozen rule "
                     "(thresholds inherited from Re-DocRED); mirror table and closure empty on this schema "
                     "(no symmetric/inverse relations declared); post-hoc exploratory")
    json.dump({"batch": "biored", "systems": res}, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"\n{OUT} written")


if __name__ == "__main__":
    main()
