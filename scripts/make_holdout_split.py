# -*- coding: utf-8 -*-
"""make_holdout_split.py -- 从 GLiDRE 仓库 validation_revised.json 生成留出集文件（与开发集文件同一套约定）

教训（2026-12-05，修正案 C 第 8、9 节）：旧留出集 data/rdhold/val100_199.json 与开发集文件有四处约定不一致——
  (1) sents 写成 [一个字符串]，load_doc 按 "句子列表 x 词列表" 用 " ".join 拼接 -> 喂给模型的文本逐字符加空格；
  (2) 标签里的关系是名字 -> few-shot 示例里给出的是名字，而开发集给的是 P 码；
  (3) 实体类型被映射成 person/org/place -> 开发集用的是 GLiDRE 原始的 PER/ORG/LOC/TIME/NUM/MISC；
  (4) 数据集名不在 build_prompt 的 docred 族分支里 -> 关系清单不带自然语言标签（由 constrained_generate 的注册修正）。
本脚本生成的文件与开发集文件（Re-DocRED 官方 dev_revised.json）同一套约定：标签 = P 码、类型原样、sents = [词列表]。

用法：python src/make_holdout_split.py START END OUT_NAME [--skip-q1val]      （不带 -I：要导入 numpy）
      取 validation_revised.json 下标 [START, END) 的文档，写到 data/rdhold/OUT_NAME。
      --skip-q1val：再剔除 q1val（Q1/Q2 探索线用过的 100 篇随机样本）里的文档，往后顺延取满 END-START 篇。

自带验证（不涉及任何模型输出，不读新批次的任何预测）：
  A. 同一套转换用在第 0–99 篇上，与开发集结果行逐篇逐实体一致：实体名、实体类型、金标（P 码）；文本去空白后相同；
  B. 新批次：词序列与 GLiDRE 的 tokenized_text 相同；按 load_doc 拼出的文本空格比例正常（< 0.3）；
     实体名 / 类型 / 金标条数与 GLiDRE 一致；金标关系全部是 schema 内的 P 码。
任一项不过则退出码 1，且不写文件。
"""
import json, sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2 / "src"))
import validate_holdout as VH  # noqa: E402  (只用它的关系名 -> 码映射 CODE_OF 与 schema 码表)

REPO = P2 / "docs" / "glidre_repro" / "glidre" / "data" / "re-docred" / "validation_revised.json"
OUT_DIR = P2 / "data" / "rdhold"
Q1VAL = P2 / "data" / "q1val" / "val100.json"
# 与 src/q1_convert_val.py 同一张表：GLiDRE 的 Re-DocRED 词表与 DocRED 96 有 7 处命名差异
REL_MAP = {
    "dissolved, abolished or demolished": "dissolved, abolished or demolished date",
    "located on terrain feature": "located in/on physical feature",
    "original language of work": "original language of film or TV show",
    "original network": "original broadcaster",
    "participant of": "participant in",
    "series": "part of the series",
    "sister city": "twinned administrative body",
}
if "--superseded-ok" not in sys.argv:
    sys.exit("SUPERSEDED 2026-12-05: use src/make_holdout_official.py. Batch 2 is copied verbatim from the official "
             "dev_revised.json; this converter (GLiDRE-file based) produced a file that contained two few-shot exemplar "
             "docs (202, 204) and differed from the official file in sentence spacing.")
ok = True


def say(good, text):
    global ok
    ok = ok and bool(good)
    print(f"  [{'ok' if good else 'FAIL'}] {text}")


def convert(d):
    """GLiDRE 文档 -> 开发集文件同约定的文档（标签 P 码、类型原样、sents = [词列表]）"""
    tokens = d["tokenized_text"]
    if not isinstance(tokens, list):
        raise SystemExit(f"doc {d['id']}: tokenized_text is {type(tokens).__name__}, expected list")
    vertices = [[{"name": m["mentions"][0]["value"], "type": m.get("type")}] for m in d["mentions"]]
    labels = []
    for h, rel, t in d["relations"]:
        code = VH.CODE_OF.get(REL_MAP.get(rel, rel))
        if code is None:
            raise SystemExit(f"doc {d['id']}: relation name {rel!r} cannot be mapped to a code")
        labels.append({"h": h, "r": code, "t": t})
    return {"vertexSet": vertices, "sents": [tokens], "labels": labels, "id": d["id"]}


def text_like_load_doc(doc):
    return "".join(" ".join(s) for s in doc["sents"])


val = json.load(open(REPO, encoding="utf-8"))
schema_codes = set(VH.lab2code.values())

print("== A. the same conversion on docs 0-99 must reproduce the dev rows (names, types, gold, text) ==")
dev = {}
for line in open(P2 / "results" / "Qwen2.5-3B" / "redocred__fsm.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if not r.get("error"):
        dev[tuple(r["entities"])] = r
import constrained_generate as CG  # noqa: E402

n_eq = g_eq = t_eq = x_eq = 0
type_pairs = Counter()
for d in val[:100]:
    c = convert(d)
    names = tuple(v[0]["name"] for v in c["vertexSet"])
    r = dev.get(names)
    if r is None:
        continue
    n_eq += 1
    g_eq += {(l["h"], l["r"], l["t"]) for l in c["labels"]} == {tuple(x[:3]) for x in r["gold"]}
    types_c = [v[0]["type"] for v in c["vertexSet"]]
    type_pairs.update(zip(types_c, r["types"]))
    t_eq += types_c == r["types"]
    _, _, _, dev_text, _ = CG.load_doc("redocred", r["doc"])
    x_eq += "".join(text_like_load_doc(c).split()) == "".join(dev_text.split())
say(n_eq == 100, f"entity-name sequences found in the dev rows: {n_eq} / 100")
say(g_eq == 100, f"gold (P-codes) equals the dev gold: {g_eq} / 100")
say(t_eq == 100, f"entity types equal the dev types for every entity: {t_eq} / 100 "
                 f"({sum(type_pairs.values())} entities; differing pairs: {[p for p in type_pairs if p[0] != p[1]] or 'none'})")
say(x_eq == 100, f"document text equals the dev text after removing whitespace: {x_eq} / 100")

argv = [a for a in sys.argv[1:] if not a.startswith("--")]
start, end, name = int(argv[0]), int(argv[1]), argv[2]
print(f"== B. requested split: indices [{start}, {end}) ==")
pick = list(range(start, end))
if "--skip-q1val" in sys.argv:
    q1_ids = {d["id"] for d in json.load(open(Q1VAL, encoding="utf-8"))}
    drop = sum(1 for i in pick if val[i]["id"] in q1_ids)
    pool = [i for i in range(start, len(val)) if val[i]["id"] not in q1_ids][:end - start]
    print(f"  --skip-q1val: {drop} of the first {end - start} docs were in the q1val sample; "
          f"took {len(pool)} docs from indices {pool[0]}..{pool[-1]} instead")
    pick = pool
out = [convert(val[i]) for i in pick]
texts = [text_like_load_doc(c) for c in out]
tok_ok = sum(1 for i, c in zip(pick, out) if c["sents"][0] == val[i]["tokenized_text"])
ratio = [t.count(" ") / max(len(t), 1) for t in texts]
name_ok = sum(1 for i, c in zip(pick, out)
              if [v[0]["name"] for v in c["vertexSet"]] == [m["mentions"][0]["value"] for m in val[i]["mentions"]])
type_ok = sum(1 for i, c in zip(pick, out)
              if [v[0]["type"] for v in c["vertexSet"]] == [m.get("type") for m in val[i]["mentions"]])
lab_ok = sum(1 for i, c in zip(pick, out) if len(c["labels"]) == len(val[i]["relations"]))
codes = {l["r"] for c in out for l in c["labels"]}
few = sum(1 for c in out if 2 <= len(c["labels"]) <= 5)
say(tok_ok == len(out), f"token sequence identical to GLiDRE tokenized_text: {tok_ok} / {len(out)}")
say(max(ratio) < 0.3, f"text assembled like load_doc has a normal space ratio (max {max(ratio):.2f}, mean {sum(ratio) / len(ratio):.2f})")
say(name_ok == len(out), f"entity names identical to GLiDRE: {name_ok} / {len(out)}")
say(type_ok == len(out), f"entity types identical to GLiDRE (PER/ORG/LOC/...): {type_ok} / {len(out)}")
say(lab_ok == len(out), f"label counts identical to GLiDRE: {lab_ok} / {len(out)}")
say(codes <= schema_codes, f"all {len(codes)} gold relation codes are schema P-codes")
ids = [c["id"] for c in out]
print(f"  docs: {len(out)} ; ids {ids[0]}..{ids[-1]} ; gold triples: {sum(len(c['labels']) for c in out)} ; "
      f"docs with 2-5 gold triples (few-shot exemplar pool): {few}")
if ok:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"WRITTEN {OUT_DIR / name}")
else:
    print("NOT WRITTEN -- a check failed")
sys.exit(0 if ok else 1)
