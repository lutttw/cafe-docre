# -*- coding: utf-8 -*-
"""exp_closure_branches.py -- EA1（TASLP R5）：闭包规则分支分解 + 更正规则重评（post-hoc，零 GPU）

协议（在看任何结果之前定稿）：
  目的  回答登记闭包规则 R2 的 P36 臂方向错之后：(a) 每分支在 kept 集上新增多少条、多少条正确；
        (b) 去掉 P36 臂（drop_p36）或改对方向（fix_p36，结论改为 (h, P17, b)）后，闭包的两道门如何。
  输入  缓存视图 results/<m>/{rdhold2,rdhold3,redocred}__*.jsonl、抽取器分数、金标；
        机械 = validate_holdout.py 逐行复制（同 seed 0、同 2000 次自助、同文档顺序）。
  判读  ① 正确性门：registered 变体必须逐位复现已入稿工件 holdout_result.json / holdout3_result.json
          里 v1.1 的 F1 与 diff_vs_v1_ci（1e-6 内），以及开发集 v1.1 = 0.2470；不符即停、不写文件。
        ② 登记规则的数字原样进稿不改；更正规则无论方向如实报告，写入 fact_extra 新文件。
  不做  不改 closure_rule.py（带指纹 84d8676675982c4a）一字节；不覆盖任何已入稿工件；不重跑登记证据。
Run: python -I src/exp_closure_branches.py   （CPU 约 2-3 分钟）
"""
import json, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frozen_rule as FR          # noqa: E402
import closure_rule as CR         # noqa: E402（只读其常量；close 用本文件的 tagged 版本）
import validate_holdout as VH     # noqa: E402
from docwise_lib import RESULTS   # noqa: E402

OUT = HERE.parent / "paper" / "fact_extra"
SCHEMA = set(VH.lab2code.values())
BRANCH = {("P131", "P131"): "R1_p131x2", ("P131", "P1376"): "R2a_p1376", ("P131", "P36"): "R2b_p36"}
ORD = ["R1_p131x2", "R2a_p1376", "R2b_p36", "R3_p22", "R4_p25"]


def close_tagged(triples, mode):
    """复刻 closure_rule.close(passes=1) 并给每条新增三元组记首个生成分支；mode 见协议。
    归属确定性（2026-12-21 评审轮冒烟复算抓出）：closed 集合本身与遍历顺序无关（门的数字不受影响），
    但"首个生成分支"的计数依赖遍历顺序——集合 P 的哈希序跨进程不同（同一条三元组被两条链式规则同时推出时
    记在谁头上会变）。因此所有遍历一律走排序后的列表：链式规则按规则优先级（R1 > R2a > R2b）再按字典序取首个，
    兄弟规则按关系、实体字典序。"""
    P = set(triples)
    new_by = {}
    by_head, by_parent = {}, {}
    for h, r, t in P:
        by_head.setdefault(h, []).append((r, t))
        if r in CR.SAME_PARENT:
            by_parent.setdefault(t, []).append((h, r))
    def add(tag, x):
        if x not in P and x not in new_by:
            new_by[x] = tag
    # 链式规则：收集全部命中后按 (规则优先级 R1>R2a>R2b, h, b, c) 排序再归属——与哈希种子无关
    chain_hits = []                       # (priority, h, b, c, consequent, tag)
    PRIO = {("P131", "P131"): 0, ("P131", "P1376"): 1, ("P131", "P36"): 2}
    for h, r, b in sorted(P):
        for r2, c in sorted(by_head.get(b, ())):
            if mode == "drop_p36" and (r, r2) == ("P131", "P36"):
                continue
            r3 = CR.CHAIN.get((r, r2))
            if not r3:
                continue
            if (r, r2) == ("P131", "P36") and mode == "fix_p36":
                if h != b:
                    chain_hits.append((PRIO[(r, r2)], h, b, b, r3, "R2b_p36"))   # 改对方向：h 的国家是中间实体 b
            elif h != c:
                chain_hits.append((PRIO[(r, r2)], h, b, c, r3, BRANCH[(r, r2)]))
    for _prio, h, b, c, r3, tag in sorted(chain_hits):
        add(tag, (h, r3, c))
    # 兄弟规则按关系分两轮、实体字典序扫描（closed 集本身不受哈希序影响；归属在此确定）
    for rel, tg in (("P22", "R3_p22"), ("P25", "R4_p25")):
        kids_r = {}
        for h, r, t in P:
            if r == rel:
                kids_r.setdefault(t, []).append(h)
        for parent in sorted(kids_r):                      # 外层也按字典序：同父/同母双推出的兄弟对归属确定
            hs = sorted(set(kids_r[parent]))
            for i in range(len(hs)):
                for j in range(i + 1, len(hs)):
                    add(tg, (hs[i], CR.SIBLING, hs[j]))
                    add(tg, (hs[j], CR.SIBLING, hs[i]))
    closed = P | set(new_by)
    return closed, new_by


def load_batch(batch, dev):
    dataset = "redocred" if dev else batch
    if dev:
        raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
        gold = {}
        for line in open(RESULTS / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error"):
                gold[r["doc"]] = {tuple(x[:3]) for x in r["gold"]}
    else:
        raw = json.load(open(RESULTS / "glidre_zero_shot" / VH.HOLDOUTS[batch]["raw"], encoding="utf-8"))
        gold = VH.holdout_gold(batch)
    docs = sorted(gold)
    fam = VH.load_views(dataset)
    per = {}
    b1, b0 = {}, {}
    for d in docs:
        scores = [(h, t, VH.CODE_OF[rel], s) for h, t, rel, s in raw[str(d)]]
        views = [(kind, fam[(kind, m)].get(d, set())) for kind in ("PA", "FS", "fsm") for m in VH.SUB8]
        base = {x for x in FR.run_document(scores, views) if x[1] in VH.lab2code.values()}
        per[d] = base
        b1[d] = {(h, r, t) for h, t, r, s in scores if s >= 0.3}
        b0[d] = {x for x in FR.run_document(scores, []) if x[1] in VH.lab2code.values()}
    return docs, gold, per, b1, b0


def counts(pred_by_doc, docs, gold):
    c = np.zeros((3, len(docs)))
    for i, d in enumerate(docs):
        p, g = pred_by_doc[d], gold[d]
        tp = len(p & g)
        c[:, i] = (tp, len(p) - tp, len(g) - tp)
    return c


def f1_of_c(c):
    tp, fp, fn = c if c.ndim == 1 else c.sum(-1)
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return (P, R, 2 * P * R / (P + R) if P + R else 0.0)


def paired(ka, kb, C, idx):
    a = C[ka][:, idx].sum(-1)
    b = C[kb][:, idx].sum(-1)
    fa = np.array([f1_of_c(a[:, i])[2] for i in range(a.shape[1])])
    fb = np.array([f1_of_c(b[:, i])[2] for i in range(b.shape[1])])
    d = fa - fb
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def run(batch, dev):
    tag = "dev" if dev else batch
    print(f"\n=== {tag}: base set (registered pool) ===")
    docs, gold, per, b1, b0 = load_batch(batch, dev)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(docs), size=(2000, len(docs)))
    C = {"v1": counts(per, docs, gold), "B1": counts(b1, docs, gold), "B0": counts(b0, docs, gold)}
    variants = {"registered": {}, "drop_p36": {}, "fix_p36": {}}
    branch_stat = {}
    for mode in variants:
        preds, addtags = {}, {}
        tot = {}
        for d in docs:
            closed, new_by = close_tagged(per[d], mode)
            preds[d] = {x for x in closed if x[1] in SCHEMA}
            for x, tg in new_by.items():
                tot.setdefault(tg, [0, 0])
                tot[tg][0] += 1
                if x in gold[d]:
                    tot[tg][1] += 1
        variants[mode] = preds
        branch_stat[mode] = {k: {"added": v[0], "correct": v[1],
                                 "precision": round(v[1] / v[0], 4) if v[0] else None}
                             for k, v in sorted(tot.items())}
        C[mode] = counts(preds, docs, gold)
    # 正确性门 1：registered 与 CR.close 逐位一致
    for d in docs:
        reg = {x for x in CR.close(per[d]) if x[1] in SCHEMA}
        assert reg == variants["registered"][d], f"{tag} doc {d}: registered variant != CR.close"
    f_v11 = f1_of_c(C["registered"])
    print(f"  v1.1 (registered)  P={f_v11[0]:.4f} R={f_v11[1]:.4f} F1={f_v11[2]:.4f}")
    print("  branch decomposition (first-branch attribution, schema-coded only):")
    for b in ORD:
        s = branch_stat["registered"].get(b)
        if s:
            print(f"    {b:9s} added {s['added']:5d}  correct {s['correct']:5d}  precision {s['precision']}")
    tot_new = sum(s["added"] for s in branch_stat["registered"].values())
    tot_ok = sum(s["correct"] for s in branch_stat["registered"].values())
    print(f"    total    added {tot_new:5d}  correct {tot_ok:5d}")
    print("  variants: closure-v1 paired diff 95% [+ vs B1, + vs B0]")
    res = {"batch": tag, "n_docs": len(docs),
           "n_gold": int(sum(len(g) for g in gold.values())),
           "registered": {"P": round(f_v11[0], 6), "R": round(f_v11[1], 6), "F1": round(f_v11[2], 6)},
           "branches_registered": branch_stat["registered"],
           "branches_drop_p36": branch_stat["drop_p36"],
           "branches_fix_p36": branch_stat["fix_p36"],
           "variants": {}}
    for mode in ("registered", "drop_p36", "fix_p36"):
        fv = f1_of_c(C[mode])
        d_v1 = paired(mode, "v1", C, idx)
        d_b1 = paired(mode, "B1", C, idx)
        d_b0 = paired(mode, "B0", C, idx)
        res["variants"][mode] = {"F1": round(fv[2], 6), "diff_vs_v1_ci": list(d_v1),
                                 "diff_vs_B1_ci": list(d_b1), "diff_vs_B0_ci": list(d_b0)}
        print(f"    {mode:10s} F1={fv[2]:.4f}  v1[{d_v1[0]:+.4f},{d_v1[1]:+.4f}]  "
              f"B1[{d_b1[0]:+.4f},{d_b1[1]:+.4f}]  B0[{d_b0[0]:+.4f},{d_b0[1]:+.4f}]")
    return res, f_v11


def main():
    print("protocol gate: reproduce registered artifacts before anything else")
    outs = {}
    # dev（正确性门 2：v1.1 = 0.2470）
    r_dev, f_dev = run("rdhold2", dev=True)
    assert abs(f_dev[2] - 0.2470) < 5e-5, f"dev v1.1 {f_dev[2]:.4f} != 0.2470"
    outs["dev"] = r_dev
    # 两个确认批（正确性门 3：与已入稿工件的 F1 与 diff_vs_v1_ci 逐位对上）
    for b in ("rdhold2", "rdhold3"):
        r, f = run(b, dev=False)
        reg_file = HERE.parent / "paper" / "fact_extra" / ("holdout_result.json" if b == "rdhold2" else f"holdout_{b}_result.json")
        reg = json.load(open(reg_file, encoding="utf-8"))["systems"]["frozen rule + closure (v1.1)"]
        assert abs(reg["F1"] - f[2]) < 1e-6, f"{b}: F1 {f[2]} != registered {reg['F1']}"
        for key in ("diff_vs_v1_ci", "diff_vs_B1_ci", "diff_vs_B0_ci"):
            mine = r["variants"]["registered"][key]
            assert max(abs(a - c) for a, c in zip(mine, reg[key])) < 1e-6, f"{b}: {key} {mine} != {reg[key]}"
        print(f"  reproduction gate {b}: F1 + 3 CIs match registered artifact within 1e-6  PASS")
        outs[b] = r
    for tag, r in outs.items():
        json.dump(r, open(OUT / ("closure_variants_%s.json" % ("dev" if tag == "dev" else tag)), "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)
    # 汇总一份分支总表
    summary = {tag: {"branches_registered": r["branches_registered"], "n_docs": r["n_docs"]}
               for tag, r in outs.items()}
    json.dump(summary, open(OUT / "closure_branches.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nwritten closure_variants_dev/rdhold2/rdhold3.json + closure_branches.json under {OUT}")
    print("ALL GATES PASS")


if __name__ == "__main__":
    main()
