# -*- coding: utf-8 -*-
"""exp_retained_representativeness.py -- EA5（TASLP S3）：确认集被剔除文档与保留文档的代表性对照（CPU 秒级）

协议（在看任何结果之前定稿）：
  目的  回答"两个确认批剔除了 55 篇（批次 2 的 16 篇 q1val + 2 篇示例、批次 3 的 37 篇 q1val），
        剔除是否带偏"。q1val 是另一条探索线在 11-26 之前抽的 100 篇随机样本（val100.json），剔除应近似随机稀释。
  方法  从官方验证文件按实体名元组识别两段里的 q1val 文档（16 + 37）与示例文档（202、204），
        对 55 篇剔除与 245 篇保留算：token 数、实体数、金标三元组数、每百词金标数、关系类型数；
        报均值、中位数、标准差与标准化差（(均值差)/合并标准差）。
  正确性门  剔除数恰为 18 + 37 = 55；保留 100 + 145 与剔除零交集；批次 2 的保留集 =
        [200,318) 里非剔除的全部（118 − 18 = 100）。任一不符即停、不写文件。
  不做  不改任何判据；只产出对照表（进补充材料附录 D）。
Run: python -I src/exp_retained_representativeness.py
"""
import json, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
import constrained_generate as CG   # noqa: E402  (只用官方验证文件路径)

OUT = P2 / "paper" / "fact_extra"
OFFICIAL = Path(CG.DATA["redocred"][0])
Q1VAL = P2 / "data" / "q1val" / "val100.json"
B2 = P2 / "data" / "rdhold" / "val200up_official.json"
B3 = P2 / "data" / "rdhold" / "val318up_official.json"
EXEMPLARS = {202, 204}


def names(d):
    return tuple(v[0]["name"] for v in d["vertexSet"])


def stats(docs):
    tok = np.array([sum(len(s) for s in d["sents"]) for d in docs], float)
    ent = np.array([len(d["vertexSet"]) for d in docs], float)
    gold = np.array([len(d["labels"]) for d in docs], float)
    dens = gold / tok * 100.0
    rtypes = np.array([len({l["r"] for l in d["labels"]}) for d in docs], float)
    return {"tokens": tok, "entities": ent, "gold_triples": gold, "gold_per_100_tokens": dens, "relation_types": rtypes}


def summary(a, name):
    return {"n": len(a), "mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
            "sd": round(float(a.std(ddof=1)), 2), "min": round(float(a.min()), 2), "max": round(float(a.max()), 2)}


def main():
    off = json.load(open(OFFICIAL, encoding="utf-8"))
    q1_names = {names(d) for d in json.load(open(Q1VAL, encoding="utf-8"))}
    b2 = json.load(open(B2, encoding="utf-8"))
    b3 = json.load(open(B3, encoding="utf-8"))
    ret2 = [d["src_index"] for d in b2]
    ret3 = [d["src_index"] for d in b3]
    removed2 = [i for i in range(200, 318) if names(off[i]) in q1_names or i in EXEMPLARS]
    removed3 = [i for i in range(318, 500) if names(off[i]) in q1_names]
    print(f"removed batch2 = {len(removed2)} (expect 18), removed batch3 = {len(removed3)} (expect 37)")
    assert len(removed2) == 18 and len(removed3) == 37, "removed-set reconstruction does not match the registered counts"
    assert not (set(ret2) & (set(removed2) | set(removed3))) and not (set(ret3) & (set(removed2) | set(removed3)))
    assert sorted(set(range(200, 318)) - set(removed2)) == sorted(ret2), "batch2 retained != [200,318) minus removed"
    kept = stats([off[i] for i in ret2] + [off[i] for i in ret3])
    gone = stats([off[i] for i in removed2 + removed3])
    res = {"removed_batch2": sorted(removed2), "removed_batch3": sorted(removed3),
           "n_removed": 55, "n_retained": 245,
           "note": "q1val = 100-document random sample read by another exploration line before the preregistration; "
                   "exemplar documents 202 and 204 are the few-shot prompt documents",
           "comparison": {}}
    print(f"\n{'metric':22s} {'removed(mean/med/sd)':24s} {'retained(mean/med/sd)':24s} std.diff")
    for k in kept:
        a, b = gone[k], kept[k]
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        d = (a.mean() - b.mean()) / pooled
        res["comparison"][k] = {"removed": summary(a, k), "retained": summary(b, k),
                                "standardized_diff_removed_minus_retained": round(float(d), 3)}
        print(f"{k:22s} {a.mean():7.1f}/{np.median(a):7.1f}/{a.std(ddof=1):6.1f}     "
              f"{b.mean():7.1f}/{np.median(b):7.1f}/{b.std(ddof=1):6.1f}     {d:+.3f}")
    out = OUT / "retained_representativeness.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nwritten {out}  GATES PASS")


if __name__ == "__main__":
    main()
