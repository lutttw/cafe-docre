# -*- coding: utf-8 -*-
r"""score_extractor_biored_devtrain.py -- GLiDRE 零样本抽取器对 BioRED dev(100) / train(400) 的原始打分
（KBS 第二轮评审 R4 完整修复：BioRED 的 dev-optimal 基线 B1' 与 a 重拟合诊断臂需要这两份分数；CPU）

与 score_extractor_biored.py（test 100 篇）逐行同协议：同一权重、同一阈值（0.02, multi_label=True）、同一输出格式。
只写原始分数，不读金标、不计算任何指标；已存在的输出不动。
Run: HF_HOME=E:\hf_cache HF_HUB_OFFLINE=1 python src/score_extractor_biored_devtrain.py dev|train
"""
import json
import os
import sys
import time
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
SPLIT = {"dev": ("Dev_docred.json", "biored_dev_100_raw.json"),
         "train": ("Train_docred.json", "biored_train_400_raw.json")}
src_name, out_name = SPLIT[sys.argv[1]]
SRC = P2 / "data" / "biored" / src_name
OUT = RESULTS / "glidre_zero_shot" / out_name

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
            st, en = v0["pos"]
            mentions.append({"id": vi, "type": v0["type"],
                             "mentions": [{"value": v0["name"], "start": st, "end": en - 1}]})
        res = model.predict_tokenized_entities(tokenized_text=tokens, labels=labels,
                                               mentions=mentions, threshold=0.02, multi_label=True)
        raw[str(di)] = [[it["entity_1"][0]["id"], it["entity_2"][0]["id"], it["relation_type"],
                         float(it["score"])] for it in res]
        sizes.append(len(raw[str(di)]))
        if (di + 1) % 20 == 0:
            print("  %d/%d docs in %.0fs" % (di + 1, len(docs), time.time() - t0), flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(raw, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print("written %s: %d docs, %d items" % (OUT.name, len(docs), sum(sizes)))
rel_names = sorted({it[2] for v in raw.values() for it in v})
print("relation names not in schema:", [r for r in rel_names if r not in schema["relations"]] or "none")
