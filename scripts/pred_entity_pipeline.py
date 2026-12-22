# -*- coding: utf-8 -*-
"""pred_entity_pipeline.py -- 路线图 #41：predicted-entity 端到端小样测试的 CPU 前段（GLiNER NER + 链接 + GLiDRE 重打分）

协议（先于任何 predicted-entity 视图生成写死）：
  * 样本 = 批次 2（val200up_official.json）文档 0–49（存储顺序前 50 篇；写定于任何预测实体视图存在之前）。
  * NER = GLiNER-base（稿内已引 zaratiana2024gliner；零样本，无训练），标签 = 样本 vertexSet 出现的 DocRED 类型名，
    阈值 0.5；每篇跨度去重（同名面保最高分）、重叠跨按分高者、清单按分截到 40（金标清单样本均值 ~25/篇）。
  * NER 文本 = " ".join(GLiDRE tokenized_text)（抽取器看到的同一词列）；char 跨 → 词位置按词偏移映射，
    词位置约定经"金标面重定位"自检校准。
  * 链接 = 预测面与金标实体名（vertexSet name，即管线自身 name2ids 的同一约定）正规化后精确相等；
    链接统计进 fact 文件；视图阶段之后评估只对可链接三元组计分，链接失败如实报告。
  * 抽取器 = 同一 GLiDRE 权重、同一关系名表、threshold 0.02 multi_label=True（与管线逐参一致），对预测清单打分。
  * 视图 = 24 视图全部重生成（所有臂的 prompt 都嵌实体清单，无视图可复用）；本轮只产出数据与打分，不碰 GPU。
  * 事后探索性，非预注册；结果不用于升级主结论。
  * E5 扩展（2026-12-19）：--start 50 --tag b 产出 rdhold2p50b（批次 2 第 50–99 篇），文件名全部带 b 后缀，
    不触碰前半的原件（fact=val200up_pred50 系列与 pred_entity_ner.json 保持只读）。
Run: HF_ENDPOINT=https://hf-mirror.com HF_HOME=E:/hf_cache python src/pred_entity_pipeline.py [--device cpu]
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
from docwise_lib import RESULTS  # noqa: E402
import validate_holdout as VH  # noqa: E402

NER_THRESHOLD = 0.5
CAP = 40
GOLD_FILE = P2 / "data" / "rdhold" / "val200up_official.json"
REPO = P2 / "docs" / "glidre_repro" / "glidre"
WEIGHTS = r"E:\WorkBuddy\参考文献解读\04_文档级IE\sc_phase0\glidre_large_weights"

norm = lambda s: " ".join(s.lower().split())  # noqa: E731


def char_to_word_spans(text, spans, tok_words):
    """char 跨 -> 词位置。词偏移表：每个词的 (char_start, char_end)。约定 = DocRED [start, end) 半开区间（经自检校准）。"""
    offsets, i = [], 0
    for w in tok_words:
        i = text.find(w, i)
        offsets.append((i, i + len(w)))
        i += len(w)
    out = []
    for s, e, lbl, score in spans:
        ws = [w for w, (a, b) in enumerate(offsets) if a <= s < b]
        we = [w for w, (a, b) in enumerate(offsets) if a < e <= b]
        if not ws or not we:
            continue
        out.append({"name": text[s:e], "type": lbl, "score": score,
                    "position": [ws[0], we[-1] + 1], "char": (s, e)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0, help="批次 2 文档切片起点（默认 0 = 原 rdhold2p50 前半）")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--tag", default="", help="文件名变体后缀：''=rdhold2p50 原样；'b'=rdhold2p50b（第 50–99 篇，E5）")
    args = ap.parse_args()
    N_DOCS, start, tag = args.count, args.start, args.tag
    assert 0 <= start and start + N_DOCS <= 200, "slice outside batch 2"
    OUT_DOCS = P2 / "data" / "rdhold" / f"rdhold2p50{tag}_docs.json"
    OUT_DS = P2 / "data" / "rdhold" / f"val200up_pred50{tag}.json"
    OUT_GOLD = P2 / "data" / "rdhold" / f"rdhold2p50{tag}_gold.json"
    OUT_RAW = f"rdhold2p50{tag}_{N_DOCS}_raw.json"
    OUT_FACT = P2 / "paper" / "fact_extra" / f"pred_entity_ner{tag}.json"

    all_official = json.load(open(GOLD_FILE, encoding="utf-8"))
    docs = all_official[start:start + N_DOCS]
    gl_val = json.load(open(REPO / "data" / "re-docred" / "validation_revised.json", encoding="utf-8"))
    gl_tra = json.load(open(REPO / "data" / "re-docred" / "train_revised.json", encoding="utf-8"))
    labels = sorted({rel[1] for line in gl_val + gl_tra for rel in line["relations"]})
    by_names = {}
    for g in gl_val:
        by_names.setdefault(tuple(m["mentions"][0]["value"] for m in g["mentions"]), g)
    aligned = []
    for d in docs:
        g = by_names.get(tuple(v[0]["name"] for v in d["vertexSet"]))
        assert g is not None and len(g["mentions"]) == len(d["vertexSet"]), "alignment failed"
        aligned.append(g)
    types = sorted({v[0]["type"] for d in docs for v in d["vertexSet"]})
    print(f"sample: {len(docs)} docs | types: {types} | relations: {len(labels)}")

    # ---- GLiNER NER（CPU）
    from gliner import GLiNER  # noqa: E402
    ner = GLiNER.from_pretrained("urchade/gliner_base")
    t0 = time.time()
    per_doc = []
    for i, g in enumerate(aligned):
        text = " ".join(g["tokenized_text"])
        spans = ner.predict_entities(text, types, threshold=NER_THRESHOLD)
        hits = char_to_word_spans(text, [(s["start"], s["end"], s["label"], s["score"]) for s in spans],
                                  g["tokenized_text"])
        # 重叠消解：词区间重叠者保分高
        hits.sort(key=lambda h: -h["score"])
        kept = []
        for h in hits:
            if all(h["position"][1] <= k["position"][0] or h["position"][0] >= k["position"][1] for k in kept):
                kept.append(h)
        kept.sort(key=lambda h: -h["score"])
        kept = kept[:CAP]
        per_doc.append(kept)
        if (i + 1) % 10 == 0:
            print(f"  NER {i + 1}/{len(aligned)} docs in {time.time() - t0:.0f}s", flush=True)
    inv_sizes = [len(h) for h in per_doc]
    inv_sizes.sort()
    print(f"inventory/doc min/med/max = {inv_sizes[0]}/{inv_sizes[len(inv_sizes)//2]}/{inv_sizes[-1]}")

    # ---- 链接统计（预测面 -> 金标实体名，正规化精确相等）
    gold_cov, pred_linked, n_gold_tot, n_pred_tot = 0, 0, 0, 0
    for i, g in enumerate(aligned):
        gold_names = {norm(v[0]["name"]) for v in docs[i]["vertexSet"]}
        pred_names = {norm(h["name"]) for h in per_doc[i]}
        gold_cov += len(gold_names & pred_names)
        pred_linked += sum(1 for h in per_doc[i] if norm(h["name"]) in gold_names)
        n_gold_tot += len(gold_names)
        n_pred_tot += len(per_doc[i])
    stats = {"n_docs": N_DOCS, "doc_slice": [start, start + N_DOCS],
             "src_index_first_last": [docs[0].get("src_index"), docs[-1].get("src_index")],
             "ner_model": "urchade/gliner_base", "threshold": NER_THRESHOLD, "cap": CAP,
             "types": types, "gold_entities": n_gold_tot, "predicted_mentions": n_pred_tot,
             "predicted_linked_share": round(pred_linked / n_pred_tot, 4),
             "gold_coverage": round(gold_cov / n_gold_tot, 4),
             "inventory_min_med_max": [inv_sizes[0], inv_sizes[len(inv_sizes) // 2], inv_sizes[-1]]}
    print("linking:", json.dumps(stats, ensure_ascii=False))

    # ---- 发射三个文件
    gl_docs = [{"tokenized_text": aligned[i]["tokenized_text"],
                "mentions": [{"id": j, "type": h["type"],
                              "mentions": [{"value": h["name"], "start": h["position"][0],
                                            "end": h["position"][1] - 1}]}
                             for j, h in enumerate(per_doc[i])]}
               for i in range(N_DOCS)]
    json.dump(gl_docs, open(OUT_DOCS, "w", encoding="utf-8"), ensure_ascii=False)
    ds_docs = []
    for i, d in enumerate(docs):
        ds_docs.append({"title": d.get("title", ""), "sents": d["sents"],
                        "vertexSet": [[{"name": h["name"], "type": h["type"], "sent_id": 0,
                                        "position": h["position"]}] for h in per_doc[i]],
                        "labels": [], "src_index": d.get("src_index")})
    json.dump(ds_docs, open(OUT_DS, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(docs, open(OUT_GOLD, "w", encoding="utf-8"), ensure_ascii=False)

    # ---- GLiDRE 重打分（同一权重/关系表/阈值；CPU）
    sys.path.insert(0, str(REPO))
    import torch  # noqa: E402
    from glidre import GLiDRE  # noqa: E402
    model = GLiDRE.from_pretrained(WEIGHTS).to("cpu").eval()
    raw, t1, sizes = {}, time.time(), []
    with torch.no_grad():
        for i, g in enumerate(gl_docs):
            res = model.predict_tokenized_entities(tokenized_text=g["tokenized_text"], labels=labels,
                                                   mentions=g["mentions"], threshold=0.02, multi_label=True)
            raw[str(i)] = [[it["entity_1"][0]["id"], it["entity_2"][0]["id"], it["relation_type"],
                            float(it["score"])] for it in res]
            sizes.append(len(raw[str(i)]))
            if (i + 1) % 10 == 0:
                print(f"  GLiDRE {i + 1}/{N_DOCS} docs in {time.time() - t1:.0f}s", flush=True)
    out_path = RESULTS / "glidre_zero_shot" / OUT_RAW
    json.dump(raw, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    sizes.sort()
    print(f"written {OUT_RAW}: {sum(sizes)} items; min/med/max = {sizes[0]}/{sizes[len(sizes)//2]}/{sizes[-1]}")
    rel_names = sorted({it[2] for v in raw.values() for it in v})
    unmappable = [r for r in rel_names if r not in VH.CODE_OF]
    print("relation names not mappable to codes:", unmappable or "none")
    stats["unmappable_rel_names"] = unmappable
    stats["raw_items"] = sum(sizes)
    json.dump(stats, open(OUT_FACT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("fact:", OUT_FACT)


if __name__ == "__main__":
    main()
