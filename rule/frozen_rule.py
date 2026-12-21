# -*- coding: utf-8 -*-
"""frozen_rule.py -- 冻结规则的参考实现（独立于探索工具；不读取任何金标来选输出）

方法名（工作名）：CAFE  Candidate-Aware Evidence Fusion（候选-证据融合）
输入（每篇文档）：
  * 一个判别式抽取器对 (实体对, 关系) 全部的打分  s(x)（这里用 GLiDRE 零样本；没打分记 0）
  * N 个小模型的无约束输出（提示断言 PA、few-shot FS）与约束单 pass（fsm），每个 (模型, 视图) 一票
规则（6 个固定阈值，全部在开发集上按文档交叉拟合选定后冻结）：
  保留 x 若
   (i)  s(x)>0 且 x 是该有序实体对上分数最高的关系，
        且 [ s(x)>=0.6 或 (u(x)>=1) 或 (f(x)>=2) ]；或        （b=0.02 即"被打过分"）
   (ii) s(x)>0 且 v(x)>=6；或
   (iii) s(x)=0 且 v(x)>=10。
  其中 u = 提出该三元组的无约束视图数，f = 约束单 pass 视图数，v = u + f。
  然后镜像增补：有唯一逆关系的补逆三元组；child(P40) 补 father(P22) 与 mother(P25) 两条。
输出只含 schema 内关系的三元组（候选本就取自 schema 内的 P 码）。
Run (self-test on the dev set):  python -I src/frozen_rule.py

【变更史 2026-11-27】修正案 B（本文件曾改为无镜像纯选择）当日撤销：作者改选 A 案——保留镜像组件，
发表边界以 companion 引用处理（P2 引平行分析稿 P7/论文7），主门余量优先（dev [+0.0335,+0.0635]）。
本文件=含镜像 v1 原实现；变更全记录见 docs/validation_prereg_amendment_B_20261127.md 与
docs/validation_prereg_amendment_B_revocation_20261127.md。
"""
import json, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent

PARAMS = {"a": 0.6, "b": 0.02, "u_min": 1, "f_min": 2, "v_scored": 6, "v_unscored": 10}
SYM = {"P26", "P3373", "P190"}
TWO_WAY = {"P22": "P40", "P25": "P40", "P40": ("P22", "P25"),
           "P1365": "P1366", "P1366": "P1365", "P1376": "P36", "P36": "P1376",
           "P355": "P749", "P749": "P355", "P131": "P150", "P150": "P131",
           "P155": "P156", "P156": "P155", "P361": "P527", "P527": "P361"}


def inverses(x):
    """deterministic list of inverse triples (possibly empty, one, or two for P40)"""
    h, r, t = x
    if r in SYM:
        return [(t, r, h)]
    if r == "P40":
        return [(t, "P22", h), (t, "P25", h)]
    o = TWO_WAY.get(r)
    return [(t, o, h)] if o else []


def select(cands, params=PARAMS):
    """cands: {triple: (score, top_pair_score, n_unconstrained_views, n_constrained_views)} -> set of triples"""
    a, b, um, fm, ks, ku = (params[k] for k in ("a", "b", "u_min", "f_min", "v_scored", "v_unscored"))
    out = set()
    for x, (s, t1, u, f) in cands.items():
        v = u + f
        if s > 0 and s >= t1 and (s >= a or (s >= b and u >= um) or (s >= b and f >= fm)):
            out.add(x)
        elif s > 0 and v >= ks:
            out.add(x)
        elif s == 0 and v >= ku:
            out.add(x)
    return out


def complete(selected):
    out = set(selected)
    for x in selected:
        for y in inverses(x):
            out.add(y)
    return out


def build_cands(scores, views):
    """scores: [(h, t, relation_code, score)] extractor output for one document
       views:   [set(triple), ...] one set per (model, view)
       -> {triple: (score, top_pair_score, n_unconstrained, n_constrained)} where views is a list of
          (kind, set) with kind in {'PA','FS','fsm'}"""
    smax = {}
    for h, t, r, s in scores:
        x = (h, r, t)
        smax[x] = max(smax.get(x, 0.0), s)
    best = {}
    for (h, r, t), s in smax.items():
        best[(h, t)] = max(best.get((h, t), 0.0), s)
    cands = {}
    for x in smax:
        cands[x] = [smax[x], best[(x[0], x[2])], 0, 0]
    for kind, vs in views:
        for x in vs:
            cands.setdefault(x, [0.0, 0.0, 0, 0])       # top_pair_score = 0: GLiDRE scored nothing on this pair
            if kind in ("PA", "FS"):
                cands[x][2] += 1
            else:
                cands[x][3] += 1
    return {x: tuple(v) for x, v in cands.items()}


def run_document(scores, views, params=PARAMS):
    return complete(select(build_cands(scores, views), params))


# ---------------- self-test on the development set (should reproduce 0.2551) ----------------
def _self_test():
    sys.path.insert(0, str(HERE))
    from docwise_lib import RESULTS, SCHEMA_DIR, family, gold_of
    raw = json.load(open(RESULTS / "glidre_zero_shot" / "redocred100_raw.json", encoding="utf-8"))
    lab2code = {v: k for k, v in json.load(open(SCHEMA_DIR / "docred_rel_labels.json", encoding="utf-8")).items()}
    relmap = {"dissolved, abolished or demolished": "dissolved, abolished or demolished date",
              "located on terrain feature": "located in/on physical feature",
              "original language of work": "original language of film or TV show",
              "original network": "original broadcaster", "participant of": "participant in",
              "series": "part of the series", "sister city": "twinned administrative body"}
    code_of = dict(lab2code)
    code_of.update({k: lab2code[v] for k, v in relmap.items()})
    models = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Llama-3.2-1B", "Gemma3-1b", "Falcon3-1B", "Qwen2.5-3B",
              "Llama-3.2-3B", "Falcon3-3B", "Phi-4-mini", "Gemma3-4b", "deepseek-coder", "Qwen2.5-7B",
              "Falcon3-7B", "Qwen3-8B", "Llama-3.1-8B", "GLM-4-9B", "Mistral-Nemo"]
    views = {kind: family("redocred", arm, models) for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm"))}
    gold = gold_of("redocred", "Qwen2.5-3B")
    tp = fp = fn = 0
    for d in gold:
        sc = [(h, t, code_of[rel], s) for h, t, rel, s in raw[str(d)]]
        vs = [(kind, views[kind].get(t, {}).get(d, set())) for kind in ("PA", "FS", "fsm") for t in models]
        pred = run_document(sc, vs)
        pred = {x for x in pred}                               # all relations are schema codes by construction
        tp += len(pred & gold[d]); fp += len(pred - gold[d]); fn += len(gold[d] - pred)
    P, R = tp / (tp + fp), tp / (tp + fn)
    print(f"reference implementation on the dev set: P={P:.4f} R={R:.4f} F1={2 * P * R / (P + R):.4f}  (expected 0.2551)")


if __name__ == "__main__":
    _self_test()
