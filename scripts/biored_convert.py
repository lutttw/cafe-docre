# -*- coding: utf-8 -*-
"""Convert BioRED BioC JSON -> DocRED-format JSON so the whole Paper 2
pipeline (loaders, compiler, evaluator) treats it like the other datasets.

DocRED-format doc:
  {"sents": [[passage_text], ...],            # passages as pseudo-sentences
   "vertexSet": [[{"name": ..., "type": ..., "pos": [start, end]}], ...],
   "labels": [{"h": vertex_idx, "r": rel, "t": vertex_idx}]}

Vertex = annotation (mention-level); duplicate surface names are fine --
the mention-ID automaton disambiguates by id.

Usage:  python -I biored_convert.py
Writes: ../data/biored/{train,dev,test}_docred.json
"""
import json
from pathlib import Path

P2 = Path(__file__).resolve().parent.parent
BIORED = P2 / "data" / "biored" / "bioc"


def convert(split):
    d = json.load(open(BIORED / f"{split}.BioC.JSON", encoding="utf-8"))
    out = []
    for doc in d["documents"]:
        passages = [p["text"].strip() for p in doc.get("passages", []) if p.get("text")]
        # DocRED semantics: vertex = ENTITY (unique identifier per doc); the
        # BioC relations reference infons.identifier, and several mentions
        # (annotations) of the same entity share one identifier
        id2idx, vertex = {}, []
        for p in doc.get("passages", []):
            for a in p.get("annotations", []):
                ident = a["infons"].get("identifier") or f"ann:{a['id']}"
                if ident not in id2idx:
                    id2idx[ident] = len(vertex)
                    vertex.append([{"name": a["text"].strip(),
                                    "type": a["infons"].get("type"),
                                    "pos": [int(a["infons"].get("offset", 0)),
                                            int(a["infons"].get("offset", 0))]}])
        labels = []
        for r in doc.get("relations", []):
            h, t = r["infons"].get("entity1"), r["infons"].get("entity2")
            if h in id2idx and t in id2idx:
                labels.append({"h": id2idx[h], "r": r["infons"].get("type"),
                               "t": id2idx[t]})
        out.append({"title": doc.get("id", ""),
                    "sents": [[p] for p in passages if p],
                    "vertexSet": vertex,
                    "labels": labels})
    dst = P2 / "data" / "biored" / f"{split}_docred.json"
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False)
    n_t = sum(len(o["labels"]) for o in out)
    n_v = sum(len(o["vertexSet"]) for o in out)
    print(f"[{split}] docs={len(out)} vertices(entities)={n_v} triples={n_t} -> {dst.name}")
    return out


def main():
    for split in ("Train", "Dev", "Test"):
        convert(split)


if __name__ == "__main__":
    main()
