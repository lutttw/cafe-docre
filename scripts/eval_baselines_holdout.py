# -*- coding: utf-8 -*-
"""eval_baselines_holdout.py -- 留出集上 B4（裁判式过滤）与 B5（单模型自一致）的评估

规则来源：docs/validation_prereg_amendment_C_20261205.md（计分之前落盘）。B4、B5 不参与主门与次级门。
批次：跟随 validate_holdout.BATCH（修正案 D：现行批次 rdhold2；批次 1 的全部样本作废）。

金标评估只能在判决之后进行：需要 paper/fact_extra/holdout_result.json（validate_holdout.py 的判决运行已出，
且其 batch 字段必须等于现行批次）和同一次运行落盘的 paper/fact_extra/holdout_perdoc_counts.json
（逐篇 TP/FP/FN，用于同序、同重采样的配对区间）。没有判决结果文件时，本脚本拒绝读取金标。

B5：Qwen2.5-7B few-shot，温度 0.7，种子 1001–1010，示例取自开发集（--fewshot-from redocred）；
    解析同 CAFE 的 FS 视图（docwise_lib.load_uncon）；c(x) = 提出 x 的种子数，B5@tau = {x : c(x) >= tau}；
    主行 tau = ceil(n/2)，不加镜像；透明项：tau = 1..n 整条曲线（最大值 = 事后上限，不是工作点）
    与主行加镜像（frozen_rule.complete）。只计入 100 篇全部有效的种子，n 如实报告。
B4：冻结规则同形状（实体对内最高分关系约束 + 镜像增补），LLM 视图数换成蕴含分数；
    参数 (a, b, m, k) = (0.5, 0.02, 0.7, 0.95)（开发集交叉拟合众数，paper/fact_extra/nli_frozen_shape.json）；
    需要 results/glidre_zero_shot/ 下该批次的抽取器打分文件与同名的 _nli.json，后者的键为 "doc|h|关系码|t"。

Run（不带 -I：本机 numpy 装在用户 site-packages，隔离模式会跳过它）:
      python src/eval_baselines_holdout.py --no-gold    只看种子间投票结构，不读金标，任何时候可跑
      python src/eval_baselines_holdout.py --selftest   合成数据自检（度量、配对 bootstrap、投票、镜像），不碰留出集
      python src/eval_baselines_holdout.py               判决之后：B4 + B5 的 P/R/F1 与配对区间
"""
import json, math, sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from docwise_lib import RESULTS, load_uncon  # noqa: E402
import frozen_rule as FR  # noqa: E402
import validate_holdout as VH  # noqa: E402  (批次配置、关系码映射、金标构造；导入时不读任何金标)

FACT = HERE.parent / "paper" / "fact_extra"
BATCH = VH.BATCH
RAW_NAME = VH.HOLDOUTS[BATCH]["raw"]                 # 例：rdhold2_100_raw.json
NLI_NAME = RAW_NAME.replace("_raw.json", "_nli.json")
N_DOCS = 100
V1, B1 = "frozen rule (+mirror)", "GLiDRE@0.3 (B1)"
B4_PARAMS = (0.5, 0.02, 0.7, 0.95)
CODE_OF = VH.CODE_OF


# ---------- B5 的构造 ----------
def load_seeds(t_tag="t0.7"):
    """-> (完整种子, 不完整种子)，各为 {种子标签: {doc: pred_set}}。完整 = 恰好覆盖 0..N_DOCS-1。
    E6：--t-tag t0.2 读低温臂目录（run_selfcons2.py --temp 0.2 的输出）。"""
    seeds, partial = {}, {}
    for d in sorted(RESULTS.glob(f"Qwen2.5-7B_{t_tag}_s*")):
        p = d / f"{BATCH}__few-shot.jsonl"
        if not p.exists():
            continue
        per = load_uncon(p, "redocred")
        tag = "s" + d.name.split("_s")[-1]
        (seeds if set(per) == set(range(N_DOCS)) else partial)[tag] = per
    return seeds, partial


def votes(seeds, docs):
    """-> {doc: {triple: 提出它的种子数}}"""
    out = {d: {} for d in docs}
    for per in seeds.values():
        for d in docs:
            for x in per[d]:
                out[d][x] = out[d].get(x, 0) + 1
    return out


def at_threshold(v, tau):
    return {d: {x for x, c in vc.items() if c >= tau} for d, vc in v.items()}


def vote_histogram(v):
    """-> (并集三元组数, {票数: 个数})；不涉及金标"""
    hist, n = {}, 0
    for vc in v.values():
        for c in vc.values():
            hist[c] = hist.get(c, 0) + 1
            n += 1
    return n, hist


# ---------- 度量（与 validate_holdout.py 同式）----------
def per_doc(pred, gold, docs):
    c = np.zeros((3, len(docs)))
    for i, d in enumerate(docs):
        p, g = pred[d], gold[d]
        tp = len(p & g)
        c[:, i] = (tp, len(p) - tp, len(g) - tp)
    return c


def f1(c):
    """c 为 (tp, fp, fn) 或 (3, n_docs)；返回 (P, R, F1)"""
    tp, fp, fn = c if c.ndim == 1 else c.sum(-1)
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def boot_idx(n_docs):
    """与 validate_holdout.py 同种子、同形状 -> 同一组 2000 次文档级重采样"""
    return np.random.default_rng(0).integers(0, n_docs, size=(2000, n_docs))


def paired(a, b, idx):
    """a 减 b 的文档级 bootstrap 配对差 95% 区间；a、b 为逐篇计数，形状 (3, n_docs)"""
    A, B = a[:, idx].sum(-1), b[:, idx].sum(-1)
    d = np.array([f1(A[:, i])[2] - f1(B[:, i])[2] for i in range(A.shape[1])])
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ---------- B4 的构造（与 src/exp_baseline_nli_eval.py 的 predict 逐行一致）----------
def b4_predictions(docs):
    raw_p = RESULTS / "glidre_zero_shot" / RAW_NAME
    nli_p = RESULTS / "glidre_zero_shot" / NLI_NAME
    if not (raw_p.exists() and nli_p.exists()):
        return None
    raw = json.load(open(raw_p, encoding="utf-8"))
    nli = json.load(open(nli_p, encoding="utf-8"))
    a, b, m, k = B4_PARAMS
    pred = {}
    for d in docs:
        s, n = {}, {}
        for h, t, rel, sc in raw[str(d)]:
            x = (h, CODE_OF[rel], t)
            s[x] = max(s.get(x, 0.0), sc)
            n[x] = nli["|".join(map(str, (d, h, CODE_OF[rel], t)))]
        top = {}
        for x, sc in s.items():                          # x = (h, 关系码, t)；“实体对内最高分”按 (h, t) 归并
            top[(x[0], x[2])] = max(top.get((x[0], x[2]), 0.0), sc)
        sel = set()
        for x, sc in s.items():
            if sc > 0 and sc >= top[(x[0], x[2])] and (sc >= a or (sc >= b and n[x] >= m)):
                sel.add(x)
            elif sc > 0 and n[x] >= k:
                sel.add(x)
        pred[d] = FR.complete(sel)
    return pred


def main(no_gold=False, selftest=False, t_tag="t0.7", out_name="holdout_baselines_extra.json"):
    if selftest:
        return selftest_all()
    seeds, partial = load_seeds(t_tag)
    n = len(seeds)
    print(f"batch {BATCH} | temp tag {t_tag} | complete seeds (n={n}): {sorted(seeds)}")
    if partial:
        print("excluded, not all 100 docs valid: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(partial.items())))
    if n == 0:
        # 2026-12-07：B5 的样本尚未生成（判决后由作者决定是否跑）；B4 与 B5 都不是门，
        # 没有 B5 不影响 B4 的评估——继续走 B4 分支，跳过所有 B5 行。
        print("B5: no seeds yet (post-verdict, author decides) -- evaluating B4 only")
    else:
        v = votes(seeds, sorted(range(N_DOCS)))
        n_union, hist = vote_histogram(v)
        print(f"vote structure over {n} seeds (no gold involved): {n_union} distinct triples in the union")
        for c in sorted(hist, reverse=True):
            print(f"   appears in {c}/{n} seeds: {hist[c]:5d} ({100 * hist[c] / n_union:.1f}%)")
    if no_gold:
        return 0

    res_p = FACT / "holdout_result.json"
    if not res_p.exists():
        sys.exit("refusing to read gold: paper/fact_extra/holdout_result.json is missing (verdict run not done yet)")
    verdict = json.load(open(res_p, encoding="utf-8"))
    if verdict.get("batch") != BATCH:
        sys.exit(f"refusing to read gold: holdout_result.json is for batch {verdict.get('batch')!r}, current batch is {BATCH!r}")
    dump_p = FACT / "holdout_perdoc_counts.json"
    if not dump_p.exists():
        sys.exit(f"missing {dump_p} -- the verdict run must be started with --dump-perdoc")
    gold = VH.holdout_gold(BATCH)                      # 与判决运行同一个金标构造
    dump = json.load(open(dump_p, encoding="utf-8"))
    docs = dump["docs"]
    if docs != sorted(gold):
        sys.exit("document order differs between the per-doc dump and the gold")
    ref = {k: np.array([x["tp"], x["fp"], x["fn"]], dtype=float) for k, x in dump["systems"].items()}
    idx = boot_idx(len(docs))

    half = math.ceil(n / 2) if n else 0
    systems = {}
    if n:
        for tau in range(1, n + 1):
            systems[f"B5@{tau} (n={n})"] = per_doc(at_threshold(v, tau), gold, docs)
        systems[f"B5@{half} + mirror (n={n})"] = per_doc(
            {d: FR.complete(p) for d, p in at_threshold(v, half).items()}, gold, docs)
    b4 = b4_predictions(docs)
    if b4 is not None:
        systems["NLI judge rule (B4)"] = per_doc(b4, gold, docs)
    else:
        print(f"note: B4 skipped -- hold-out NLI scores {NLI_NAME} not produced yet")

    print(f"\n=== HOLD-OUT batch {BATCH}, extra baselines: {len(docs)} docs, B5 n = {n}, "
          f"main row B5@{half} ===")
    print(f"{'system':26s} {'P':>7s} {'R':>7s} {'F1':>8s} {'n_pred':>7s}  {'minus v1 95% CI':>20s}  {'minus B1 95% CI':>20s}")
    res = {"batch": BATCH, "temp_tag": t_tag, "n_seeds": n, "seeds": sorted(seeds),
           "excluded_partial": {k: len(x) for k, x in sorted(partial.items())},
           "vote_histogram": {str(c): hist[c] for c in sorted(hist, reverse=True)} if n else {},
           "union_triples": n_union if n else 0,
           "main_threshold": half, "systems": {}}
    for k, c in systems.items():
        P, R, F = f1(c)
        lo1, hi1 = paired(c, ref[V1], idx)
        lo2, hi2 = paired(c, ref[B1], idx)
        mark = "  <- main row" if k == f"B5@{half} (n={n})" else ""
        print(f"{k:26s} {P:7.4f} {R:7.4f} {F:8.4f} {int(c[0].sum() + c[1].sum()):7d}  "
              f"[{lo1:+.4f}, {hi1:+.4f}]      [{lo2:+.4f}, {hi2:+.4f}]{mark}")
        res["systems"][k] = {"P": P, "R": R, "F1": F, "diff_vs_v1_ci": [lo1, hi1], "diff_vs_B1_ci": [lo2, hi2]}
    if n:
        curve = {tau: f1(systems[f"B5@{tau} (n={n})"])[2] for tau in range(1, n + 1)}
        best = max(curve, key=curve.get)
        print("B5 threshold curve F1: " + "  ".join(f"@{tau}={curve[tau]:.4f}" for tau in curve))
        print(f"oracle maximum over thresholds: @{best} = {curve[best]:.4f}  (post-hoc upper bound, NOT an operating point)")
        res["oracle_max"] = {"tau": best, "F1": curve[best], "note": "post-hoc upper bound, not an operating point"}
    json.dump(res, open(FACT / out_name, "w", encoding="utf-8"), indent=1)
    print(f"fact_extra/{out_name} written")
    return 0


def selftest_all():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")

    c = np.array([[1, 0, 2, 1], [1, 2, 0, 1], [0, 1, 0, 1]], dtype=float)
    P, R, F = f1(c)
    check("f1 of totals tp4 fp4 fn2 = P .5, R 2/3, F 4/7",
          abs(P - 0.5) < 1e-12 and abs(R - 2 / 3) < 1e-12 and abs(F - 4 / 7) < 1e-12)
    idx = boot_idx(4)
    check("paired diff of a system with itself is [0, 0]", paired(c, c, idx) == (0.0, 0.0))
    gold = {0: {(0, "P17", 1), (0, "P131", 2)}, 1: {(3, "P40", 4)}}
    pred = {0: {(0, "P17", 1), (9, "P17", 9)}, 1: set()}
    pd = per_doc(pred, gold, [0, 1])
    check("per-doc counts", pd.tolist() == [[1, 0], [1, 0], [1, 1]])
    seeds = {"s1": {0: {(0, "P17", 1), (0, "P131", 2)}, 1: {(3, "P40", 4)}},
             "s2": {0: {(0, "P17", 1)}, 1: {(3, "P40", 4), (1, "P26", 2)}},
             "s3": {0: {(0, "P17", 1)}, 1: {(1, "P26", 2)}}}
    v = votes(seeds, [0, 1])
    n_u, hist = vote_histogram(v)
    check("vote histogram: union 4, counts {3:1, 2:2, 1:1}", n_u == 4 and hist == {3: 1, 2: 2, 1: 1})
    check("B5@3 keeps only the unanimous triple",
          at_threshold(v, 3) == {0: {(0, "P17", 1)}, 1: set()})
    check("B5@2", at_threshold(v, 2) == {0: {(0, "P17", 1)}, 1: {(3, "P40", 4), (1, "P26", 2)}})
    m = FR.complete({(3, "P40", 4)})
    check("mirror: child completes to father and mother",
          m == {(3, "P40", 4), (4, "P22", 3), (4, "P25", 3)})
    d = {"tp": pd[0].tolist(), "fp": pd[1].tolist(), "fn": pd[2].tolist()}
    check("per-doc dump round trip", np.array_equal(np.array([d["tp"], d["fp"], d["fn"]], dtype=float), pd))
    check("main threshold ceil(n/2): 10 -> 5, 3 -> 2", math.ceil(10 / 2) == 5 and math.ceil(3 / 2) == 2)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse as _ap
    _p = _ap.ArgumentParser()
    _p.add_argument("--no-gold", action="store_true")
    _p.add_argument("--selftest", action="store_true")
    _p.add_argument("--t-tag", default="t0.7", help="种子目录温度标签（E6 低温臂 = t0.2）")
    _p.add_argument("--out", default="holdout_baselines_extra.json")
    _a = _p.parse_args()
    sys.exit(main(no_gold=_a.no_gold, selftest=_a.selftest, t_tag=_a.t_tag, out_name=_a.out))
