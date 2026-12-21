# -*- coding: utf-8 -*-
"""score_extractor_biored.py -- GLiDRE 零样本抽取器对 BioRED test 100 篇的原始打分（ACL/TASLP 版第二域转移；CPU）

与 Re-DocRED/SciERC 打分完全同协议（src/score_extractor_scierc.py 模板）：
  同一 GLiDRE 权重、同一阈值（0.02, multi_label=True）、同一输出格式：
  { "<doc idx>": [[h_id, t_id, "<关系名>", score], ...], ... }
输入：data/biored/Test_docred.json（build_biored_docred.py 从 BioC 原件重建，ALL OK）。
  sents=[[title tokens],[abstract tokens]] → 拼接词表 tokenized_text；顶点 pos 为拼接词序 [start,end)；
  GLiDRE 提及用闭区间 [start,end] → end-1 转换。
提及：每个实体（identifier 分组顶点）的全部 pos 只有一个跨度（首提及）——BioC 重建按 identifier 分组，
  每实体一个顶点一个跨度；全部交给抽取器。
输出：results/glidre_zero_shot/biored_100_raw.json；已存在则不动。
本脚本只写原始分数、只打印条数与分数分布，不读金标、不计算任何指标。
Run: conda pytorch 环境: HF_HOME=E:\\hf_cache HF_HUB_OFFLINE=1 python src/score_extractor_biored.py
"""
import json, os, statistics, sys, time
from pathlib import Path

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
from docwise_lib import RESULTS, SCHEMA_DIR  # noqa: E402

REPO = P2 / "docs" / "glidre_repro" / "glidre"
sys.path.insert(0, str(REPO))
WEIGHTS = r"E:\WorkBuddy\参考文献解读\04_文档级IE\sc_phase0\glidre_large_weights"
SRC = P2 / "data" / "biored" / "Test_docred.json"
OUT = RESULTS / "glidre_zero_shot" / "biored_100_raw.json"

schema = json.load(open(SCHEMA_DIR / "biored_schema.json", encoding="utf-8"))
labels = sorted(schema["relations"])
docs = json.load(open(SRC, encoding="utf-8"))
if OUT.exists():
    print("already scored -- nothing to do:", OUT)
    sys.exit(0)

import torch  # noqa: E402
from glidre import GLiDRE  # noqa: E402

model = GLiDRE.from_pretrained(WEIGHTS).to("cpu").eval()
raw, t0, sizes = {}, time.time(), []
with torch.no_grad():
    for di, doc in enumerate(docs):
        tokens = [w for s in doc["sents"] for w in s]
        mentions = []
        for vi, v in enumerate(doc["vertexSet"]):
            v0 = v[0]
            st, en = v0["pos"]            # [start, end) 词序
            mentions.append({"id": vi, "type": v0["type"],
                             "mentions": [{"value": v0["name"], "start": st, "end": en - 1}]})  # GLiDRE 闭区间
        res = model.predict_tokenized_entities(tokenized_text=tokens, labels=labels,
                                               mentions=mentions, threshold=0.02, multi_label=True)
        raw[str(di)] = [[it["entity_1"][0]["id"], it["entity_2"][0]["id"], it["relation_type"],
                         float(it["score"])] for it in res]
        sizes.append(len(raw[str(di)]))
        if (di + 1) % 20 == 0:
            print("  %d/%d docs in %.0fs" % (di + 1, len(docs), time.time() - t0), flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(raw, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
sizes.sort()
print("written %s: %d items; min/med/max = %d/%d/%d" % (
    OUT.name, sum(sizes), sizes[0], sizes[len(sizes) // 2], sizes[-1]))
rel_names = sorted({it[2] for v in raw.values() for it in v})
unmapped = [r for r in rel_names if r not in schema["relations"]]
print("relation names not in schema:", unmapped or "none")
