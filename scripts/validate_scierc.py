# -*- coding: utf-8 -*-
"""validate_scierc.py -- SciERC 迁移线的计分入口（修正案 E 修订稿第 5 节）。开发集彩排与测试集计分走同一个函数 compute()。

  --rehearsal   验证集第 0–19 篇（参考集；验证集是开发用的，金标可读），读各模型参考集输出与验证集抽取器分数。
                写 paper/fact_extra/_scierc_rehearsal_result.json。任何时候都可跑；计分前自检会在进程内把它跑两遍比结果。
  --score       测试集 100 篇。只在同时满足以下三条时运行，否则拒绝、什么都不写：
                  (1) 显式给出 --authorised（作者对这一次计分的授权）；
                  (2) results/_scierc_selfcheck.json 记录“计分前自检通过”，且其代码指纹与现在一致；
                  (3) 结果文件 paper/fact_extra/scierc_holdout_result.json 还不存在（只计分一次）。
                写 scierc_holdout_result.json 与 scierc_holdout_perdoc_counts.json。
判据（修正案 E 第 5 节，先于运行写定）：E 主门 = E-frozen 高于 GLiDRE@0.3 且配对差 95% 区间整体 > 0。
Run: python src/validate_scierc.py --rehearsal | --score --authorised       （不带 -I：numpy 在用户 site-packages）
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
import scierc_common as S  # noqa: E402
import scierc_score as SC  # noqa: E402

TAGS = [t for t, _, _ in S.MODELS8]


def compute(which):
    """which = 'rehearsal'（验证集第 0–19 篇）或 'score'（测试集 100 篇）-> 结果字典（不写任何文件）"""
    cal = S.calibration()
    a_recal, thr = float(cal["recalibration"]["a_recal"]), float(cal["B1prime"]["threshold"])
    dataset = S.DEV if which == "rehearsal" else S.TEST
    doc_ids = list(range(S.REF_DOCS if which == "rehearsal" else S.LIMIT))
    tag_of = (lambda t: S.ref_tag(t)) if which == "rehearsal" else (lambda t: t)
    docs = SC.docs_of(dataset)
    gold = SC.gold_of(docs, doc_ids)
    raw = json.load(open(S.RESULTS / "glidre_zero_shot" / SC.RAW[dataset], encoding="utf-8"))
    fam = SC.load_family(dataset, [tag_of(t) for t in TAGS], doc_ids, SC.aliases(docs, doc_ids))
    missing = [f"{k}/{t}" for (k, t), v in fam.items() if not v]
    if missing:
        sys.exit(f"refusing: no outputs for {missing}")
    tags7 = [tag_of(t) for t in TAGS if t != "Phi-4-mini"]      # 修正案 F 2026-12-08 预注册的敏感性臂（去 Phi）
    systems = SC.build_systems(doc_ids, raw, fam, [tag_of(t) for t in TAGS], a_recal, thr, tags_sens=tags7)
    res, counts = SC.score(systems, gold, doc_ids)
    n_gold = sum(len(g) for g in gold.values())
    return {"set": "SciERC dev docs 0-19 (rehearsal on development data)" if which == "rehearsal" else "SciERC TEST SET (100 docs)",
            "dataset": dataset, "n_docs": len(doc_ids), "n_gold": n_gold, "a_recal": a_recal, "b1prime_threshold": thr,
            "systems": res}, counts


def show(out, counts, scored):
    print(f"\n=== {out['set']}: {out['n_docs']} docs, {out['n_gold']} gold triples; evidence = 8 models x 3 views; "
          f"a_recal = {out['a_recal']:.4f}; B1prime threshold = {out['b1prime_threshold']:.2f} ===")
    print(f"{'system':50s} {'P':>7s} {'R':>7s} {'F1':>8s} {'n_pred':>7s}")
    for k in SC.NAMES:
        r = out["systems"][k]
        print(f"{k:50s} {r['P']:7.4f} {r['R']:7.4f} {r['F1']:8.4f} {int(counts[k][0].sum() + counts[k][1].sum()):7d}")
    print("paired differences (document-level bootstrap, 2000 resamples):")
    for x, y, what in SC.COMPARISONS:
        lo, hi = out["systems"][x][f"diff_vs_{y}_ci"]
        mark = ""
        if scored and what == "E main gate":
            mark = "  -> E MAIN GATE " + ("PASS" if lo > 0 else "FAIL")
        print(f"  {what:52s} {x[:30]:30s} minus {y[:34]:34s} [{lo:+.4f}, {hi:+.4f}]{mark}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--authorised", action="store_true")
    a = ap.parse_args()
    if a.rehearsal == a.score:
        sys.exit("give exactly one of --rehearsal / --score")
    if a.score:
        if not a.authorised:
            sys.exit("refusing: --score needs --authorised (the author's authorisation for this one scoring run)")
        rec = S.read_json(S.SELFCHECK)
        if not (rec and rec.get("passed") and not S.hash_differences(rec.get("code_sha256"))):
            sys.exit("refusing: no valid pre-scoring self-check record (results/_scierc_selfcheck.json must say passed for the current code)")
        if S.RESULT_FILE.exists():
            sys.exit(f"refusing: {S.RESULT_FILE.name} already exists -- the test set is scored once")
    out, counts = compute("score" if a.score else "rehearsal")
    show(out, counts, a.score)
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if a.score:
        perdoc = S.P2 / "paper" / "fact_extra" / "scierc_holdout_perdoc_counts.json"
        json.dump({"dataset": out["dataset"], "n_docs": out["n_docs"],
                   "systems": {k: {"tp": c[0].tolist(), "fp": c[1].tolist(), "fn": c[2].tolist()} for k, c in counts.items()}},
                  open(perdoc, "w", encoding="utf-8"))
        out["code_sha256_pipeline"] = S.code_hashes()
        out["code_sha256_frozen_rule"] = __import__("hashlib").sha256((HERE / "frozen_rule.py").read_bytes()).hexdigest()[:16]
        print(f"per-document counts written: {perdoc.name}")
        path = S.RESULT_FILE
    else:
        path = S.P2 / "paper" / "fact_extra" / "_scierc_rehearsal_result.json"
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"written {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
