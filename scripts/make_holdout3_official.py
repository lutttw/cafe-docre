# -*- coding: utf-8 -*-
"""make_holdout3_official.py -- 留出集批次 3：官方 Re-DocRED 验证文件下标 >= 318 的干净文档，原样拷贝（修正案 F 第 1 节）

批次 3 = 官方下标 318..499（182 篇）剔除 q1val 样本（该段内 37 篇，按实体名匹配，与批次 2 同一条规则）。
示例文档 190/202/204 都在 318 之前。**断言恰好 145 篇**（修正案 F 写死的数目，2026-12-08 生成前量定）。
每篇是官方文档的原样拷贝，另加 src_index。写 data/rdhold/val318up_official.json。

自带验证（与批次 2 构建器同一条电池）：
  A. load_doc 读出的四字段与官方文件同一下标完全相同；
  B. 按实体名对齐到 GLiDRE 文件：词序列、类型、金标（经 CODE_OF）一致；
  C. 145 篇互不重复；下标都 >= 318；与开发集（0-99）、作废批次 1（100-199）、批次 2、冒烟集（100-119）、
     q1val 样本、三篇示例文档零重叠。
任一项不过则退出码 1，且不写文件。
Run: python -I src/make_holdout3_official.py
"""
import json, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2 / "src"))
import constrained_generate as CG  # noqa: E402
import validate_holdout as VH  # noqa: E402  (只用关系名 -> 码映射 CODE_OF)

OFFICIAL = Path(CG.DATA["redocred"][0])
GLIDRE = P2 / "docs" / "glidre_repro" / "glidre" / "data" / "re-docred" / "validation_revised.json"
Q1VAL = P2 / "data" / "q1val" / "val100.json"
OUT_DIR = P2 / "data" / "rdhold"
OUT_NAME, START = "val318up_official.json", 318
N_EXPECT = 145                                    # 修正案 F 第 1 节写死
ok = True


def say(good, text):
    global ok
    ok = ok and bool(good)
    print(f"  [{'ok' if good else 'FAIL'}] {text}")


def names_of_official(d):
    return tuple(m[0]["name"] for m in d["vertexSet"])


off = json.load(open(OFFICIAL, encoding="utf-8"))
gli = json.load(open(GLIDRE, encoding="utf-8"))
CODE_OF = VH.CODE_OF
exemplars = [190, 202, 204]                       # make_holdout_official.py 同一条规则选出的三篇（此处只为重叠断言）
q1_names = {tuple(v[0]["name"] for v in d["vertexSet"]) for d in json.load(open(Q1VAL, encoding="utf-8"))}

pick, dropped_q1 = [], 0
for i in range(START, len(off)):
    if names_of_official(off[i]) in q1_names:
        dropped_q1 += 1
        continue
    pick.append(i)
print(f"batch 3: {len(pick)} docs from official indices {pick[0]}..{pick[-1]} ; dropped (q1val) {dropped_q1}")
say(len(pick) == N_EXPECT, f"exactly {N_EXPECT} clean docs (amendment F section 1)")

batch = [dict(off[i], src_index=i) for i in pick]


def check_set(label, docs):
    print(f"== {label}: {len(docs)} docs ==")
    same = 0
    for d in docs:
        a = CG.load_doc("redocred", d["src_index"])
        entities = [m[0]["name"] for m in d["vertexSet"]]
        types = [m[0].get("type") for m in d["vertexSet"]]
        text = "".join(" ".join(s) for s in d["sents"])
        gold = [(lab["h"], lab["r"], lab["t"]) for lab in d.get("labels", [])]
        same += (entities, types, text, gold) == a[1:]
    say(same == len(docs), f"A. the four fields load_doc reads are identical to the official doc's: {same} / {len(docs)}")
    by_names = {}
    for g in gli:
        by_names.setdefault(tuple(m["mentions"][0]["value"] for m in g["mentions"]), g)
    found = tok = typ = lab = 0
    for d in docs:
        g = by_names.get(names_of_official(d))
        if g is None:
            continue
        found += 1
        tok += [t for s in d["sents"] for t in s] == g["tokenized_text"]
        typ += [m[0].get("type") for m in d["vertexSet"]] == [m.get("type") for m in g["mentions"]]
        lab += {(l["h"], l["r"], l["t"]) for l in d["labels"]} == {(h, CODE_OF[r], t) for h, r, t in g["relations"]}
    say(found == len(docs) and tok == len(docs) and typ == len(docs) and lab == len(docs),
        f"B. aligned to the GLiDRE file by entity names: found {found}, tokens {tok}, types {typ}, gold {lab} / {len(docs)}")
    say(all(isinstance(x["r"], str) and x["r"] in VH.lab2code.values() for d in docs for x in d["labels"]),
        "   every gold label is a schema P-code")
    ratio = ["".join(" ".join(s) for s in d["sents"]).count(" ") / max(len("".join(" ".join(s) for s in d["sents"])), 1) for d in docs]
    say(max(ratio) < 0.3, f"   text space ratio normal (max {max(ratio):.2f})")


check_set("batch 3", batch)

bn = [names_of_official(d) for d in batch]
ex_names = {names_of_official(off[i]) for i in exemplars}
say(len(set(bn)) == N_EXPECT, f"C. batch 3 has {len(set(bn))} distinct docs")
say(min(d["src_index"] for d in batch) >= 318, f"C. smallest official index in batch 3 = {min(d['src_index'] for d in batch)}")
say(not (set(bn) & q1_names), f"C. overlap with the q1val sample = {len(set(bn) & q1_names)}")
say(not (set(bn) & ex_names), "C. batch 3 contains no exemplar doc")
dev1 = {names_of_official(d) for d in off[:318]}
say(not (set(bn) & dev1), f"C. overlap with official docs 0-317 (dev + retired batch 1 + batch 2 + smoke) = {len(set(bn) & dev1)}")
b2 = {tuple(m[0]["name"] for m in d["vertexSet"]) for d in json.load(open(OUT_DIR / "val200up_official.json", encoding="utf-8"))}
say(not (set(bn) & b2), f"C. overlap with batch 2 = {len(set(bn) & b2)}")
print(f"  batch 3 gold triples: {sum(len(d['labels']) for d in batch)} ; relations used: "
      f"{len({x['r'] for d in batch for x in d['labels']})}")

if ok:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / OUT_NAME).write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")
    print(f"WRITTEN {OUT_DIR / OUT_NAME}")
else:
    print("NOT WRITTEN -- a check failed")
sys.exit(0 if ok else 1)
