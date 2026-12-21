# -*- coding: utf-8 -*-
"""validate_holdout.py -- 冻结规则（CAFE）的留出集确认评分（预注册：docs/validation_prereg_20261126.md）

在留出集上评分（评分前不显示任何留出集结果）：
  冻结规则 + 镜像     src/frozen_rule.py，PARAMS 冻结
  B1  GLiDRE@0.3      B1b GLiDRE@0.4
  B2  只用 LLM 投票 ≥3
  B3  Dawid-Skene 后验当证据的同构规则，阈值冻结 (0.5, 0.02, 0.05, 0.05, 0.3, 0.9)
  B6  冻结规则不加镜像
区间：文档级 bootstrap 2000 次，与 GLiDRE@0.3 的配对差。主门：配对差 95% 区间整体 > 0。
可选的次级分析（只在加 --closure 时启用；依据 docs/validation_prereg_amendment_A_20261127.md，
须在查看任何留出集指标之前启用）：
  v1.1 = 冻结规则 + 镜像 + schema 蕴含闭包（src/closure_rule.py，R1-R4，做一遍）。
  次级门：v1.1 高于 v1 且配对差 95% 区间整体 > 0；同时 v1.1 高于 GLiDRE@0.3 且区间整体 > 0。
Run:  python src/validate_holdout.py              （留出集；需要 8 个模型的 rdhold 输出都已生成）
      python src/validate_holdout.py --dev        （自检：同一脚本跑开发集，应为 冻结规则 0.2254 / GLiDRE@0.3 0.1768；
                                                   加 --closure 时 v1.1 应为 0.2470）
修正案 C（docs/validation_prereg_amendment_C_20261205.md，2026-12-05）新增，只增输出、不改任何判据：
  --dump-perdoc <path>   逐篇 TP/FP/FN 落盘，供判决之后的 B4/B5 评估做同序、同重采样的配对区间；
  另打印预注册第 6 节副门的两项配对区间（冻结规则减 B2、减 B3）与对开发集参考数的缩水幅度。
  改后开发集自检复现原 7 个参考数与两条区间（2026-12-05）。命令不带 -I：本机 numpy 装在用户 site-packages。
  --dev --rehearsal   开发集彩排：把正式计分才执行的收尾代码（缩水幅度表 + 结果文件）在开发集上走一遍，
                      写到 fact_extra/_rehearsal_result.json；不带 --dev 时拒绝运行。
  计分前自检门：python src/_dev_selfcheck.py（每次跑留出集计分之前先过这一道）。
【勘误 2026-12-05】首次留出集计分无效：留出集金标带的是关系名而预测是 P 码，全部系统 F1=0。
  金标现在由 holdout_gold() 用抽取器同一个 CODE_OF 映射转码（该映射在开发集上验证 100/100 篇）。
  无效运行的产物归档在 paper/fact_extra/_invalid_run1_20261205/，记录见修正案 C 第 8 节。
【修正案 D 2026-12-05】留出集换批：现行批次 BATCH = "rdhold2"（data/rdhold/val200up_noq1val.json，标签已是 P 码）。
  批次 1 "rdhold"（第 100–199 篇）已作废：其 LLM 视图是在逐字符加空格的文本上生成的（修正案 C 第 9 节）；
  --batch rdhold 只用于复核归档产物。结果文件与逐篇计数文件都带 "batch" 字段。
  同日新增透明报告行 "extractor backbone (B0)"（修正案 D 第 9 节，作者令）= 同一条冻结规则喂给空的 LLM 证据；
  另打印三项配对区间：完整规则减 B0（LLM 证据的净贡献）、B0 减 GLiDRE@0.3、v1.1 减 B0。B0 不是门。

【变更史 2026-11-27】修正案 B（主系统曾改无镜像 B6 形态）当日撤销，作者改选 A 案：主系统恢复为
冻结规则+镜像（原状态）；B6（无镜像）臂保留作 transparency 对照臂；发表边界以 companion 引用处理
（P2 引平行分析稿 P7）。记录见 docs/validation_prereg_amendment_B_20261127.md 与
docs/validation_prereg_amendment_B_revocation_20261127.md。
"""
import json, sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from consensus_lib import dawid_skene  # noqa: E402
from docwise_lib import RESULTS, SCHEMA_DIR, load_uncon  # noqa: E402
import frozen_rule as FR  # noqa: E402
import closure_rule as CR  # noqa: E402

SUB8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini", "Falcon3-7B", "deepseek-coder"]
DS_P = (0.5, 0.02, 0.05, 0.05, 0.3, 0.9)
RELMAP = {"dissolved, abolished or demolished": "dissolved, abolished or demolished date",
          "located on terrain feature": "located in/on physical feature",
          "original language of work": "original language of film or TV show",
          "original network": "original broadcaster", "participant of": "participant in",
          "series": "part of the series", "sister city": "twinned administrative body"}
lab2code = {v: k for k, v in json.load(open(SCHEMA_DIR / "docred_rel_labels.json", encoding="utf-8")).items()}
CODE_OF = dict(lab2code)
CODE_OF.update({k: lab2code[v] for k, v in RELMAP.items()})


def load_views(dataset):
    fam = {}
    for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm")):
        for m in SUB8:
            p = RESULTS / m / f"{dataset}__{arm}.jsonl"
            if not p.exists():
                sys.exit(f"missing view output: {p}")
            per = {}
            if arm == "fsm":
                for line in open(p, encoding="utf-8"):
                    r = json.loads(line)
                    if not r.get("error"):
                        per[r["doc"]] = {tuple(x[:3]) for x in (r.get("pred_constrained") or [])}
            else:
                per = load_uncon(p, "redocred")
            n_err = sum(1 for line in open(p, encoding="utf-8") if json.loads(line).get("error"))
            fam[(kind, m)] = per
            if n_err:
                print(f"  note: {p.name} ({m}) has {n_err} error rows")
    return fam


def ds_rule(scores, views_by_doc, q_doc):
    cands = FR.build_cands(scores, views_by_doc)
    out = set()
    a, b, mu, mf, ks, ku = DS_P
    for x, (s, t1, _u, _f) in cands.items():
        q = q_doc.get(x, 0.0)
        v = q
        if s > 0 and s >= t1 and (s >= a or (s >= b and q >= mu) or (s >= b and q >= mf)):
            out.add(x)
        elif s > 0 and v >= ks:
            out.add(x)
        elif s == 0 and v >= ku:
            out.add(x)
    return FR.complete(out)


def count_rule_no_mirror(scores, views):
    return FR.select(FR.build_cands(scores, views))


def llm_only(views):
    c = {}
    for _, vs in views:
        for x in vs:
            c[x] = c.get(x, 0) + 1
    return {x for x, n in c.items() if n >= 3}


# 留出集批次。批次 1（"rdhold"，GLiDRE 验证文件第 100–199 篇）已于 2026-12-05 作废——两次计分均无效
# （修正案 C 第 8、9 节），条目保留只为复核归档产物。现行批次 "rdhold2"（修正案 D）。
HOLDOUTS = {
    "rdhold": {"gold": "val100_199.json", "labels_are_codes": False, "raw": "rdhold100_raw.json"},
    "rdhold2": {"gold": "val200up_official.json", "labels_are_codes": True, "raw": "rdhold2_100_raw.json"},
    # batch 3 (amendment F, 2026-12-08): official docs >= 318 minus the q1val sample, 145 docs, verbatim copy
    "rdhold3": {"gold": "val318up_official.json", "labels_are_codes": True, "raw": "rdhold3_145_raw.json"},
    # #41 predicted-entity mini-test (post-hoc exploratory; first 50 docs of batch 2 with GLiNER inventories)
    "rdhold2p50": {"gold": "rdhold2p50_gold.json", "labels_are_codes": True, "raw": "rdhold2p50_50_raw.json"},
    # the three few-shot exemplar docs themselves (E3 of the KBS-review plan): threshold selection on 3 docs only
    "rdex3": {"gold": "exemplars190_202_204_official.json", "labels_are_codes": True, "raw": "rdex3_raw.json"},
}
BATCH = "rdhold2"


def holdout_gold(batch=None):
    """留出集金标 -> {doc: {(h, 关系码, t)}}。

    批次 2 的文件按开发集文件的约定书写，标签已是 P 码（src/make_holdout_split.py，修正案 D）。
    批次 1 的文件带的是关系名，用与抽取器输出相同的映射 CODE_OF 转码——首次计分漏了这一步，全部系统
    F1=0（修正案 C 第 8 节）；该映射已在开发集上验证 100/100 篇（src/_verify_gold_fix.py）。"""
    cfg = HOLDOUTS[batch or BATCH]
    data = json.load(open(HERE.parent / "data" / "rdhold" / cfg["gold"], encoding="utf-8"))
    if cfg["labels_are_codes"]:
        return {i: {(l["h"], l["r"], l["t"]) for l in d["labels"]} for i, d in enumerate(data)}
    return {i: {(l["h"], CODE_OF[l["r"]], l["t"]) for l in d["labels"]} for i, d in enumerate(data)}


def write_report(res, out_path, label):
    """预注册第 6 节副门第三项（与开发集参考数相比的缩水幅度）+ 结果文件 {"batch": 批次, "systems": {...}}。
    留出集计分与开发集彩排（--dev --rehearsal）走的是同一个函数：正式计分之前，这段代码必须已经在开发集上跑通过。"""
    dev_ref = {"GLiDRE@0.3 (B1)": 0.1768, "GLiDRE@0.4 (B1b)": 0.1796, "LLM-only vote>=3 (B2)": 0.1062,
               "Dawid-Skene evidence rule (B3)": 0.1367, "frozen rule, no mirror (B6)": 0.2005,
               "extractor backbone (B0)": 0.1952, "frozen rule (+mirror)": 0.2254}
    print(f"  {'system':32s} {'this run':>8s} {'dev ref':>8s} {'diff':>8s}")
    for k, ref in dev_ref.items():
        print(f"  {k:32s} {res[k]['F1']:8.4f} {ref:8.4f} {res[k]['F1'] - ref:+8.4f}")
        res[k]["dev_ref"] = ref
    json.dump({"batch": label, "systems": res}, open(out_path, "w", encoding="utf-8"), indent=1)
    print(f"{out_path} written")


def main(dev=False, closure=False, dump_perdoc=None, rehearsal=False, batch=None):
    if rehearsal and not dev:
        sys.exit("--rehearsal is for the dev set only")
    batch = batch or BATCH
    if batch not in HOLDOUTS:
        sys.exit(f"unknown hold-out batch {batch!r}; known: {sorted(HOLDOUTS)}")
    dataset = "redocred" if dev else batch
    raw = json.load(open(RESULTS / "glidre_zero_shot" /
                         ("redocred100_raw.json" if dev else HOLDOUTS[batch]["raw"]), encoding="utf-8"))
    if dev:
        g = {}
        for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error"):
                g[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
        gold = g
    else:
        gold = holdout_gold(batch)
    docs = sorted(gold)
    fam = load_views(dataset)
    post, sf, pi = dawid_skene(fam, docs)
    systems = {"frozen rule (+mirror)": {}, "frozen rule, no mirror (B6)": {}, "extractor backbone (B0)": {},
               "GLiDRE@0.3 (B1)": {}, "GLiDRE@0.4 (B1b)": {}, "LLM-only vote>=3 (B2)": {},
               "Dawid-Skene evidence rule (B3)": {}}
    if closure:
        systems["frozen rule + closure (v1.1)"] = {}
    for d in docs:
        scores = [(h, t, CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(kind, fam[(kind, m)].get(d, set())) for kind in ("PA", "FS", "fsm") for m in SUB8]
        base = {x for x in FR.run_document(scores, views) if x[1] in lab2code.values()}
        systems["frozen rule (+mirror)"][d] = base
        if closure:
            systems["frozen rule + closure (v1.1)"][d] = {x for x in CR.close(base) if x[1] in lab2code.values()}
        systems["frozen rule, no mirror (B6)"][d] = count_rule_no_mirror(scores, views)
        # 修正案 D 第 9 节（透明报告行，作者令 2026-12-05）：同一条冻结规则喂给空的 LLM 证据。
        # 证据为空时规则只剩“抽取器分数 > 0、是该实体对上分数最高的关系、且分数 >= 0.6”这一条，再做镜像。
        # 完整规则减去它 = LLM 证据的净贡献；它减去 GLiDRE@0.3 = 不用任何 LLM 的后处理单独的成绩。
        systems["extractor backbone (B0)"][d] = {x for x in FR.run_document(scores, []) if x[1] in lab2code.values()}
        systems["GLiDRE@0.3 (B1)"][d] = {(h, r, t) for h, t, r, s in scores if s >= 0.3}
        systems["GLiDRE@0.4 (B1b)"][d] = {(h, r, t) for h, t, r, s in scores if s >= 0.4}
        systems["LLM-only vote>=3 (B2)"][d] = llm_only(views)
        systems["Dawid-Skene evidence rule (B3)"][d] = ds_rule(scores, views, post.get(d, {}))

    def per_doc(pred):
        c = np.zeros((3, len(docs)))
        for i, d in enumerate(docs):
            p, g = pred[d], gold[d]
            tp = len(p & g)
            c[:, i] = (tp, len(p) - tp, len(g) - tp)
        return c

    def f1(c):
        tp, fp, fn = c if c.ndim == 1 else c.sum(-1)
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return P, R, (2 * P * R / (P + R) if P + R else 0.0)

    counts = {k: per_doc(v) for k, v in systems.items()}
    if dump_perdoc:
        # 修正案 C（2026-12-05）：把已经算出的逐篇 TP/FP/FN 落盘，供判决之后的 B4/B5 评估
        # 用同一文档顺序、同一组重采样做配对区间。只导出，不改变任何判据。
        dump_path = Path(dump_perdoc)
        if not dump_path.is_absolute():
            dump_path = HERE.parent / dump_path
        json.dump({"batch": "dev" if dev else batch, "docs": docs,
                   "systems": {k: {"tp": c[0].tolist(), "fp": c[1].tolist(), "fn": c[2].tolist()}
                               for k, c in counts.items()}},
                  open(dump_path, "w", encoding="utf-8"))
        print(f"per-doc counts written to {dump_path}")
    print(f"\n=== {'DEV self-check' if dev else 'HOLD-OUT batch ' + batch}: {len(docs)} docs, "
          f"{sum(len(g) for g in gold.values())} gold triples; evidence = 8 models x 3 views ===")
    print(f"{'system':32s} {'P':>7s} {'R':>7s} {'F1':>8s} {'n_pred':>7s}")
    res = {}
    for k, c in counts.items():
        P, R, F = f1(c)
        print(f"{k:32s} {P:7.4f} {R:7.4f} {F:8.4f} {int(c[0].sum() + c[1].sum()):7d}")
        res[k] = {"P": P, "R": R, "F1": F}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(docs), size=(2000, len(docs)))

    def paired(k, ref_key):
        a = counts[k][:, idx].sum(-1)
        b = counts[ref_key][:, idx].sum(-1)
        fa = np.array([f1(a[:, i])[2] for i in range(a.shape[1])])
        fb = np.array([f1(b[:, i])[2] for i in range(b.shape[1])])
        d = fa - fb
        return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    for k in ("frozen rule (+mirror)", "frozen rule, no mirror (B6)", "LLM-only vote>=3 (B2)", "Dawid-Skene evidence rule (B3)"):
        lo, hi = paired(k, "GLiDRE@0.3 (B1)")
        print(f"  {k:32s} minus GLiDRE@0.3: paired diff 95% [{lo:+.4f}, {hi:+.4f}]  "
              f"{'PASS (primary gate)' if (k == 'frozen rule (+mirror)' and lo > 0) else ''}")
        res[k]["diff_vs_B1_ci"] = [lo, hi]
    # 修正案 C（2026-12-05）：预注册第 6 节副门的两项（如实报告，不决定通过与否）
    for ref, tag in (("LLM-only vote>=3 (B2)", "B2"), ("Dawid-Skene evidence rule (B3)", "B3")):
        lo, hi = paired("frozen rule (+mirror)", ref)
        print(f"  frozen rule (+mirror) minus {tag}: paired diff 95% [{lo:+.4f}, {hi:+.4f}]")
        res["frozen rule (+mirror)"][f"diff_vs_{tag}_ci"] = [lo, hi]
    # 修正案 D 第 9 节：透明报告项（不决定通过与否）。LLM 证据的净贡献 = 完整规则减去不含证据的骨架。
    B0 = "extractor backbone (B0)"
    lo, hi = paired("frozen rule (+mirror)", B0)
    print(f"  frozen rule (+mirror) minus extractor backbone (net gain of the LLM evidence): "
          f"paired diff 95% [{lo:+.4f}, {hi:+.4f}]")
    res["frozen rule (+mirror)"]["diff_vs_B0_ci"] = [lo, hi]
    lo, hi = paired(B0, "GLiDRE@0.3 (B1)")
    print(f"  extractor backbone (B0) minus GLiDRE@0.3 (no LLM at all): paired diff 95% [{lo:+.4f}, {hi:+.4f}]")
    res[B0]["diff_vs_B1_ci"] = [lo, hi]
    if closure:
        v = "frozen rule + closure (v1.1)"
        lo1, hi1 = paired(v, "frozen rule (+mirror)")
        lo2, hi2 = paired(v, "GLiDRE@0.3 (B1)")
        lo3, hi3 = paired(v, B0)
        res[v] = {"P": f1(counts[v])[0], "R": f1(counts[v])[1], "F1": f1(counts[v])[2],
                  "diff_vs_v1_ci": [lo1, hi1], "diff_vs_B1_ci": [lo2, hi2], "diff_vs_B0_ci": [lo3, hi3]}
        print(f"  {v:32s} minus frozen rule:  paired diff 95% [{lo1:+.4f}, {hi1:+.4f}]")
        print(f"  {v:32s} minus GLiDRE@0.3:  paired diff 95% [{lo2:+.4f}, {hi2:+.4f}]  "
              f"{'PASS (secondary gate)' if (lo1 > 0 and lo2 > 0) else 'FAIL (secondary gate)'}")
        print(f"  {v:32s} minus extractor backbone: paired diff 95% [{lo3:+.4f}, {hi3:+.4f}]")
    if not dev:
        # 批次感知的落盘路径（修正案 F 2026-12-11）：批次 2 的判决文件 holdout_result.json 是已入稿的工件，不得覆盖；
        # 其他批次写 holdout_<batch>_result.json
        out_name = "holdout_result.json" if batch == "rdhold2" else f"holdout_{batch}_result.json"
        write_report(res, HERE.parent / "paper" / "fact_extra" / out_name, batch)
    elif rehearsal:
        # 彩排：同一段收尾代码，输出到另一个文件，不触碰留出集结果文件
        write_report(res, HERE.parent / "paper" / "fact_extra" / "_rehearsal_result.json", "dev")


if __name__ == "__main__":
    _argv = sys.argv[1:]
    if "--rehearsal" in _argv and "--dev" not in _argv:
        sys.exit("--rehearsal is for the dev set only (use: --dev --rehearsal)")
    _opt = {}
    for _flag in ("--dump-perdoc", "--batch"):
        if _flag in _argv:
            _i = _argv.index(_flag)
            if _i + 1 >= len(_argv) or _argv[_i + 1].startswith("--"):
                sys.exit(f"{_flag} needs a value")
            _opt[_flag] = _argv[_i + 1]
    main(dev="--dev" in _argv, closure="--closure" in _argv, dump_perdoc=_opt.get("--dump-perdoc"),
         rehearsal="--rehearsal" in _argv, batch=_opt.get("--batch"))
