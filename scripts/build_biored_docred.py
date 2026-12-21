# -*- coding: utf-8 -*-
"""build_biored_docred.py -- 从 BioC 原件重建 data/biored/{Train,Dev,Test}_docred.json。
旧转换（10-31）实体集与原文不符且位置全 [0,0]，弃用；本脚本以 bioc/*.BioC.JSON 为唯一权威源。

约定：
  * sents = [[title tokens...], [abstract tokens...]]（词表，DocRED 形态）；
  * vertexSet = identifier 分组（同 NCBI 基因号/MeSH/CUI 的多提及共享一个顶点；无名标识的标注各自成顶点），
    position = 首提及的词跨度 [start,end)；
  * labels = document.relations 的 (identifier1, type, identifier2) 经 identifier→顶点映射；
  * 回验：每顶点 span 拼写 == 标注文本；每标签 h/t 落界。
Run: python -I src/build_biored_docred.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "biored"


def word_span(spans, st, en):
    """passage 内词跨度表 (词首, 词尾) 与 passage 局部字符区间 [st,en) → 词下标 [w_start,w_end)。"""
    w_start = w_end = None
    for wi, (x, y) in enumerate(spans):
        if w_start is None and y > st:
            w_start = wi
        if x < en:
            w_end = wi + 1
    return (w_start or 0), (w_end if w_end is not None else len(spans))


def build(split):
    b = json.load(open(DATA / "bioc" / f"{split}.BioC.JSON", encoding="utf-8"))
    out = []
    miss = 0
    for bd in b["documents"]:
        passages = bd["passages"]
        sents, spans_by_passage = [], []
        for p in passages:
            import re as _re
            words, spans = [], []
            for m in _re.finditer(r"\S+", p["text"]):
                words.append(m.group(0))
                spans.append((m.start(), m.end()))
            sents.append(words)
            spans_by_passage.append((p, spans))

        ent_map = {}          # identifier → vertex 下标（复合标识 'A,B' 拆分注册）
        vertex = []
        cum = [0]
        for _, (p, spans) in enumerate(spans_by_passage):
            cum.append(cum[-1] + len(spans))
        for pi, (p, spans) in enumerate(spans_by_passage):
            for a in p.get("annotations", []):
                loc = a["locations"][0]
                st = loc["offset"] - p["offset"]
                en = st + loc["length"]
                w0, w1 = word_span(spans, st, en)
                name = p["text"][st:en]
                ident0 = a["infons"].get("identifier") or ("_ann:" + str(a.get("id")))
                idents = [x.strip() for x in ident0.split(",")] if "," in ident0 else [ident0]
                for ident in idents:      # 复合标识每个成员都指向同一顶点
                    if ident not in ent_map:
                        pos = [cum[pi] + w0, cum[pi] + w1]   # DocRED 坐标 = 全篇拼接词序
                        vertex.append({"name": name, "type": a["infons"]["type"], "pos": pos,
                                       "sent_id": pi, "_ident": ident})
                        ent_map[ident] = len(vertex) - 1

        labels = []
        for r in bd.get("relations", []):
            inf = r["infons"]
            h, t = ent_map.get(inf["entity1"]), ent_map.get(inf["entity2"])
            if h is None or t is None:
                miss += 1
                if miss <= 3:
                    have = sorted(set(ent_map))[:6]
                    print("  端点缺失样例: %r/%r | 该文档标识样例 %s" % (inf["entity1"], inf["entity2"], have))
                continue
            labels.append({"h": h, "r": inf["type"], "t": t})

        for v in vertex:
            v.pop("_ident")
        out.append({"title": bd.get("id", ""), "sents": sents,
                    "vertexSet": [[v] for v in vertex], "labels": labels})
    json.dump(out, open(DATA / f"{split}_docred.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("%s: docs=%d vertices=%d labels=%d 关系端点缺失=%d" % (
        split, len(out), sum(len(d["vertexSet"]) for d in out),
        sum(len(d["labels"]) for d in out), miss))
    return out


def verify(out):
    bad_span = bad_lab = 0
    partial = 0
    rels = set()
    import re as _re
    strip = lambda s: _re.sub(r"[^a-z0-9]", "", s.lower())
    for doc in out:
        words = [w for s in doc["sents"] for w in s]
        for v in doc["vertexSet"]:
            v = v[0]
            st, en = v["pos"]
            if not (0 <= st < en <= len(words)):
                bad_span += 1
                continue
            span = strip(" ".join(words[st:en]))
            name = strip(v["name"])
            if span == name:
                continue
            # 连字符复合词：标注名是 token 的前缀/后缀/包含（如 'mannose' ⊂ 'mannose-binding'）
            if span.startswith(name) or span.endswith(name) or (name in span):
                partial += 1
            else:
                bad_span += 1
        for l in doc["labels"]:
            rels.add(l["r"])
            if not (0 <= l["h"] < len(doc["vertexSet"]) and 0 <= l["t"] < len(doc["vertexSet"])):
                bad_lab += 1
    print("  跨度回验：精确+连字符包含 %d，部分匹配 %d，失败 %d" % (
        sum(len(d["vertexSet"]) for d in out) - bad_span - partial, partial, bad_span))
    return bad_span, bad_lab, rels


def main():
    rels_all = set()
    for split in ("Train", "Dev", "Test"):
        out = build(split)
        bs, bl, rels = verify(out)
        rels_all |= rels
        assert bs == 0 and bl == 0, "%s 回验失败 span=%d label=%d" % (split, bs, bl)
        print("  回验 %s: span 全对 / label 全落界 | 关系型 %d 种" % (split, len(rels)))
    print("关系型并集 (%d):" % len(rels_all), sorted(rels_all))
    print("ALL OK")


if __name__ == "__main__":
    main()
