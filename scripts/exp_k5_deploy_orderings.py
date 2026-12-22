# -*- coding: utf-8 -*-
r"""exp_k5_deploy_orderings.py -- KBS 第五轮评审 R19（魔鬼代言人席 M2）：部署形态 kept 池按"规则自带信号"的排序
（post hoc，零 GPU；2026-12-22）。现有 triage 全按抽取器分数排；本工件补两条规则可用排序的 precision-at-k：
① v(x)（票数）降序；② 提出模型数降序（同票按票数、再按抽取器分数稳定排序）。
池与抽取器分数图复用 triage_precision_at_k.rebuild_pred41（与 _eval_pred41 同路径，自带 520/142/0.2731 门）；
票数与提出模型数从 validate_holdout.load_views 的 24 视图逐 kept 三元组重算（预测索引→金标索引经 link_triples）。
判读（先写死）：取 top-10% 精度最高的排序；若 v(x) 或模型数排序的 top-10% 精度 > extractor 排序的 top-10% 精度
→ §6 intended-use 句改为引用该排序；否则 → 收窄到 gold-entity regime。
输出 paper/fact_extra/deploy_orderings.json
Run: python src/exp_k5_deploy_orderings.py   （pytorch 环境，不带 -I）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2 / "src"))
import validate_holdout as VH              # noqa: E402
import _eval_pred41 as E41                 # noqa: E402
import triage_precision_at_k as TP         # noqa: E402

FACT = P2 / "paper" / "fact_extra"
KS = (0.05, 0.10, 0.25, 0.50, 0.75, 1.00)

docs, gold, per, scores_map = TP.rebuild_pred41(full100=True)
N = sum(len(per[d]) for d in docs)
T = sum(len(per[d] & gold[d]) for d in docs)
assert N == 520 and T == 142 and abs(T / N - 0.2731) < 1e-3, (N, T)

# 每条 kept 三元组的票数与提出模型数（预测索引空间重算，再链接到金标索引空间）
pred_docs = (json.load(open(P2 / "data" / "rdhold" / "val200up_pred50.json", encoding="utf-8"))
             + json.load(open(P2 / "data" / "rdhold" / "val200up_pred50b.json", encoding="utf-8")))
fam = VH.load_views("rdhold2p50")
for key, per_ in VH.load_views("rdhold2p50b").items():
    fam[key].update({int(d) + 50: s for d, s in per_.items()})
maps, _amb, _nl, _np = E41.build_linkmaps(
    json.load(open(P2 / "data" / "rdhold" / "val200up_official.json", encoding="utf-8"))[:100], pred_docs)

votes_map, models_map = {}, {}
for d in docs:
    votes, props = {}, {}
    for (kind, m), per_ in fam.items():
        for tri in per_.get(d, set()):
            votes[tri] = votes.get(tri, 0) + 1
    for model in VH.SUB8:
        ms = set()
        for (kind, m), per_ in fam.items():
            if m == model:
                ms |= per_.get(d, set())
        for tri in ms:
            props[tri] = props.get(tri, 0) + 1
    lm = maps[d]
    pv = pred_docs[d]["vertexSet"]
    for tri in votes:
        gh = lm.get(E41.norm(pv[tri[0]][0]["name"])) if tri[0] < len(pv) else None
        gt = lm.get(E41.norm(pv[tri[2]][0]["name"])) if tri[2] < len(pv) else None
        if gh is None or gt is None:
            continue
        key = (gh, tri[1], gt)
        votes_map[(d, key)] = max(votes_map.get((d, key), 0), votes[tri])
        models_map[(d, key)] = max(models_map.get((d, key), 0), props[tri])


def curve(key_fn):
    pool = []
    for d in docs:
        for x in per[d]:
            pool.append((scores_map[d][x], votes_map.get((d, x), 0), models_map.get((d, x), 0), d, x))
    pool.sort(key=key_fn, reverse=True)
    n_all = len(pool)
    out = []
    for k in KS:
        n = max(1, -(-k * n_all // 1) if False else int(round(k * n_all)))
        n = max(1, int(round(k * n_all)))
        tp = sum(1 for s, v, mo, d, x in pool[:n] if x in gold[d])
        out.append({"k_frac": k, "n": n, "precision": tp / n})
    return out


ext = curve(lambda r: (r[0], -r[3], r[4]))
vot = curve(lambda r: (r[1], r[0], -r[3]))
mod = curve(lambda r: (r[2], r[1], -r[3]))
e10 = next(p["precision"] for p in ext if p["k_frac"] == 0.10)
assert abs(next(p["precision"] for p in ext if p["k_frac"] == 0.05) - 0.0385) < 0.01
assert abs(e10 - 0.0769) < 0.01, e10
best10 = max(("votes", vot[1]["precision"]), ("proposer_models", mod[1]["precision"]), ("extractor", e10), key=lambda x: x[1])

out = {
    "note": "post hoc (KBS round-5 R19); precision-at-k of the deployment kept pool (520, 142 correct) under "
            "rule-available orderings (votes = 24-view vote count; proposer_models = distinct proposing models) "
            "vs extractor-score order; pool & extractor scores from triage_precision_at_k.rebuild_pred41",
    "pool": {"kept": N, "correct": T},
    "extractor_score_order": ext,
    "votes_order": vot,
    "proposer_models_order": mod,
    "decision_rule": "best top-10% precision decides the intended-use wording",
    "best_top10": {"ordering": best10[0], "precision": best10[1]},
    "gates": {"extractor_top5": ext[0]["precision"], "extractor_top10": e10},
}
(FACT / "deploy_orderings.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
for name, pts in (("extractor", ext), ("votes", vot), ("models", mod)):
    print("%-10s" % name, " ".join("%.3f@%d%%" % (p["precision"], int(p["k_frac"] * 100)) for p in pts))
print("best top-10%:", out["best_top10"])
print("written deploy_orderings.json")
