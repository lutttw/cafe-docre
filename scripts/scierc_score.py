# -*- coding: utf-8 -*-
"""scierc_score.py -- SciERC 迁移线的视图加载、系统构造与打分（修正案 E 修订稿第 5 节）

与 Re-DocRED 留出集计分（src/validate_holdout.py）逐项对应，差别只有 schema 相关的两处：
  * 镜像增补与 schema 闭包在 SciERC 上为空（paper/fact_extra/scierc_components.json），所以 E 臂 = FR.select(...)（不做 complete），
    v1.1 与 v1 相同，不另列；
  * 输出只保留 schema 内的 7 个关系名。

系统：
  E-frozen            冻结规则，6 个阈值原样（a = 0.6），无镜像                       ← E 主门
  E-recalibrated      同一条规则，只把 a 换成训练集分位数映射 a_recal（scierc_calibration.json）
  backbone-frozen     同一条规则喂给空的 LLM 证据（a = 0.6）                        ← 净贡献 = E-frozen 减它
  backbone-recal      同上，a = a_recal
  GLiDRE@0.3          抽取器单独，默认阈值                                         ← 主门基线
  GLiDRE@B1prime      抽取器单独，验证集选出的最优固定阈值
  LLM-only vote>=3    只用 LLM 投票（24 个视图里 >= 3 票），与批次 2 的 B2 同构造
  Dawid-Skene evidence rule  Dawid-Skene 后验当证据的同构规则，阈值照搬批次 2 冻结的 (0.5, 0.02, 0.05, 0.05, 0.3, 0.9)
无约束视图（PA / FS）的实体解析：输出里的实体名先按提示里的实体名对第一个同号实体，对不上再按“该实体的任一提及文本”对
（方案 C 的实体可能有多提及；别名表取自数据文件）。关系名不做任何归一化，词表外关系保留为 FP——与 Re-DocRED 的加载相同。
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import frozen_rule as FR  # noqa: E402
import constrained_generate as CG  # noqa: E402
import scierc_common as S  # noqa: E402
import eval_baselines_holdout as EB  # noqa: E402  (per_doc / f1 / boot_idx / paired：与判决运行同式的度量与区间)
from consensus_lib import dawid_skene  # noqa: E402

RELS = set(json.load(open(CG.SCHEMA_DIR / "scierc_schema.json", encoding="utf-8"))["relations"])
DS_P = (0.5, 0.02, 0.05, 0.05, 0.3, 0.9)
E_FROZEN, E_RECAL = "E-frozen (CAFE, a frozen)", "E-recalibrated (a from train quantile)"
B0_FROZEN, B0_RECAL = "backbone (no LLM evidence, a frozen)", "backbone (no LLM evidence, a recalibrated)"
B1, B1P, B2, B3 = "GLiDRE@0.3 (extractor, default threshold)", "GLiDRE@B1prime (dev-optimal threshold)", "LLM-only vote>=3", "Dawid-Skene evidence rule"
E_FROZEN7 = "E-frozen minus Phi-4-mini (7 models)"
NAMES = (E_FROZEN, E_FROZEN7, E_RECAL, B0_FROZEN, B0_RECAL, B1, B1P, B2, B3)
# 配对区间：主门 + 修正案 E 第 5 节列出的各项 + 修正案 F（2026-12-08，Phi-4-mini 裁定）预注册的敏感性臂：
# "去 Phi 的 7 模型、阈值冻结"对 GLiDRE@0.3 与 B1′——写于任何 Phi 测试集视图生成之前
COMPARISONS = ((E_FROZEN, B1, "E main gate"), (E_RECAL, B1, "E recalibrated vs default extractor"),
               (E_FROZEN, B1P, "E-frozen vs dev-optimal extractor"), (E_RECAL, B1P, "E-recal vs dev-optimal extractor"),
               (E_FROZEN7, B1, "E-frozen-7 vs default extractor"), (E_FROZEN7, B1P, "E-frozen-7 vs dev-optimal extractor"),
               (E_FROZEN, B0_FROZEN, "net contribution of the LLM evidence (frozen a)"),
               (E_RECAL, B0_RECAL, "net contribution of the LLM evidence (recalibrated a)"),
               (E_FROZEN, B2, "E-frozen vs LLM-only vote"), (E_FROZEN, B3, "E-frozen vs Dawid-Skene evidence rule"),
               (E_RECAL, E_FROZEN, "recalibrated minus frozen"), (B0_FROZEN, B1, "backbone (no LLM) vs default extractor"),
               (B0_FROZEN, B1P, "backbone (no LLM) vs dev-optimal extractor"), (B1P, B1, "dev-optimal vs default threshold"))
RAW = {"scierc2": "scierc2_100_raw.json", "sciercdev": "sciercdev_50_raw.json", "scierctrain": "scierctrain_350_raw.json"}


def docs_of(dataset):
    return json.load(open(CG.DATA[dataset][0], encoding="utf-8"))


def gold_of(docs, doc_ids):
    return {i: {(x["h"], x["r"], x["t"]) for x in docs[i]["labels"]} for i in doc_ids}


def aliases(docs, doc_ids):
    """{doc: {提及文本: 第一个拥有该文本的实体号}}"""
    out = {}
    for i in doc_ids:
        a = {}
        for eid, ent in enumerate(docs[i]["vertexSet"]):
            for m in ent:
                a.setdefault(m["name"], eid)
        out[i] = a
    return out


def load_view(path, arm, alias_by_doc, doc_ids=None):
    """-> {doc: pred_set}。fsm 读 pred_constrained（实体号）；PA/FS 用评分同一个解析器读原始输出。只要 doc_ids 内的行。"""
    if not Path(path).exists():
        return None
    per = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error") or (doc_ids is not None and r["doc"] not in doc_ids):
            continue
        if arm == "fsm":
            per[r["doc"]] = {tuple(x[:3]) for x in (r.get("pred_constrained") or [])}
            continue
        name2ids = {}
        for i, name in enumerate(r["entities"]):
            name2ids.setdefault(name, []).append(i)
        al = alias_by_doc.get(r["doc"], {})
        pred = set()
        for hn, rel, tn in ev.parse_unconstrained(r.get("raw_output") or ""):
            if rel.lower() == "na":
                continue
            hids = name2ids.get(hn) or ([al[hn]] if hn in al else [])
            tids = name2ids.get(tn) or ([al[tn]] if tn in al else [])
            if not hids or not tids or hids[0] == tids[0]:
                continue
            pred.add((hids[0], rel, tids[0]))
        per[r["doc"]] = pred
    return per


def load_family(dataset, tags, doc_ids, alias_by_doc):
    """-> {(kind, tag): {doc: pred_set}}，kind 取 PA / FS / fsm"""
    fam = {}
    for kind, arm in (("PA", "prompt-assertion"), ("FS", "few-shot"), ("fsm", "fsm")):
        for tag in tags:
            fam[(kind, tag)] = load_view(S.view_file(tag, arm, dataset), arm, alias_by_doc, doc_ids) or {}
    return fam


def ds_rule(cands, q_doc):
    """Dawid-Skene 后验当证据的同构规则（validate_holdout.ds_rule 去掉镜像）"""
    a, b, mu, mf, ks, ku = DS_P
    out = set()
    for x, (s, t1, _u, _f) in cands.items():
        q = q_doc.get(x, 0.0)
        if s > 0 and s >= t1 and (s >= a or (s >= b and q >= mu) or (s >= b and q >= mf)):
            out.add(x)
        elif s > 0 and q >= ks:
            out.add(x)
        elif s == 0 and q >= ku:
            out.add(x)
    return out


def build_systems(doc_ids, raw, fam, tags, a_recal, thr_b1p, tags_sens=None):
    """-> {系统名: {doc: pred_set}}。tags_sens 给出时额外计算敏感性臂 E_FROZEN7（修正案 F 2026-12-08 预注册：
    去掉 tags_sens 里没有的模型——调用方传"保留的 7 个模型"——阈值冻结，与 8 模型主行同一构造）"""
    post, _, _ = dawid_skene(fam, doc_ids)
    out = {n: {} for n in NAMES}
    pf = dict(FR.PARAMS, a=a_recal)
    for d in doc_ids:
        scores = [(h, t, r, s) for h, t, r, s in raw[str(d)]]
        views = [(kind, fam[(kind, tag)].get(d, set())) for kind in ("PA", "FS", "fsm") for tag in tags]
        cands = FR.build_cands(scores, views)
        out[E_FROZEN][d] = {x for x in FR.select(cands, FR.PARAMS) if x[1] in RELS}
        out[E_RECAL][d] = {x for x in FR.select(cands, pf) if x[1] in RELS}
        if tags_sens is not None:
            views7 = [(kind, fam[(kind, tag)].get(d, set())) for kind in ("PA", "FS", "fsm") for tag in tags_sens]
            c7 = FR.build_cands(scores, views7)
            out[E_FROZEN7][d] = {x for x in FR.select(c7, FR.PARAMS) if x[1] in RELS}
        c0 = FR.build_cands(scores, [])
        out[B0_FROZEN][d] = {x for x in FR.select(c0, FR.PARAMS) if x[1] in RELS}
        out[B0_RECAL][d] = {x for x in FR.select(c0, pf) if x[1] in RELS}
        out[B1][d] = {(h, r, t) for h, t, r, s in scores if s >= 0.3}
        out[B1P][d] = {(h, r, t) for h, t, r, s in scores if s >= thr_b1p}
        c = {}
        for _, vs in views:
            for x in vs:
                c[x] = c.get(x, 0) + 1
        out[B2][d] = {x for x, n in c.items() if n >= 3}
        out[B3][d] = ds_rule(cands, post.get(d, {}))
    return out


def score(systems, gold, doc_ids, n_boot=2000):
    """-> {系统: {P, R, F1, <ci keys>}}；文档内 micro F1，文档级配对 bootstrap 2000 次（随机数种子 0，与判决运行同式）"""
    counts = {k: EB.per_doc(v, gold, doc_ids) for k, v in systems.items()}
    res = {}
    for k, c in counts.items():
        P, R, F = EB.f1(c)
        res[k] = {"P": P, "R": R, "F1": F}
    idx = EB.boot_idx(len(doc_ids))
    for a, b, _ in COMPARISONS:
        lo, hi = EB.paired(counts[a], counts[b], idx)
        res[a][f"diff_vs_{b}_ci"] = [lo, hi]
    return res, counts
