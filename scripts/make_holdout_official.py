# -*- coding: utf-8 -*-
"""make_holdout_official.py -- 直接从官方 Re-DocRED 验证文件原样取出留出集批次 2 与冒烟集（不做任何转换）

为什么不用转换（2026-12-05 深度检查）：
  * 开发集的 24 个视图读的是官方文件 dev_revised.json；官方文件与 GLiDRE 仓库的 validation_revised.json 500 篇同序一一对应
    （实体名、类型、词序列、金标全部一致，src/_audit_sources.py）。所以批次 2 可以直接取官方文件里的同一批文档。
  * 由 GLiDRE 文件转出的版本与官方文件有一处表面差异：官方文件是“句子列表 x 词列表”，load_doc 拼出的文本在句与句之间
    没有空格（“2002 .He won”）；转出的版本只有一个词列表，句间多一个空格（“2002 . He won”）。
  * 转出的版本还包含了第 202、204 篇——正是 few-shot 示例文档（第 190/202/204 篇），它们的金标会出现在每条 few-shot 提示里。
    开发集（第 0–99 篇）不含示例文档；批次 2 从第 200 篇起就会撞上，必须剔除。

批次 2（修正案 D 第 2 节，2026-12-05 修订）：官方文件下标 >= 200，剔除 q1val 样本（Q1/Q2 探索线用过的 100 篇）与
三篇示例文档，按顺序取满 100 篇。每篇是官方文档的原样拷贝，另加一个字段 src_index = 它在官方文件里的下标。
冒烟集：官方文件下标 100–119（作废批次 1 的前 20 篇），原样拷贝。

自带验证（不涉及任何模型输出）：
  A. 对每个取出的文档，load_doc 读出的（实体名、类型、文本、金标）与 load_doc 直接读官方文件同一下标的结果完全相同；
  B. 跨来源：按实体名序列对齐到 GLiDRE 文件，词序列、实体名、类型一致，金标与 GLiDRE 的关系（经 CODE_OF 映射）相同；
  C. 批次 2：100 篇互不重复；下标都 >= 200；与开发集（0–99）、作废批次 1（100–199）、q1val 样本、三篇示例文档零重叠；
     冒烟集与批次 2 零重叠，也不含示例文档。
任一项不过则退出码 1，且不写文件。
Run: python -I src/make_holdout_official.py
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
BATCH_NAME, SMOKE_NAME = "val200up_official.json", "smoke100_119_official.json"
START, N, SMOKE_RANGE = 200, 100, range(100, 120)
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

# few-shot exemplars: run_batch.fewshot_examples("redocred", None) 的同一条规则
exemplars = []
for idx in range(len(off)):
    if 2 <= len(CG.load_doc("redocred", idx)[4]) <= 5:
        exemplars.append(idx)
    if len(exemplars) >= 3:
        break
q1_names = {tuple(v[0]["name"] for v in d["vertexSet"]) for d in json.load(open(Q1VAL, encoding="utf-8"))}
print(f"exemplar docs (official index): {exemplars} | q1val sample: {len(q1_names)} docs")
say(exemplars == [190, 202, 204], f"exemplar rule selects official docs {exemplars}")

pick, dropped_q1, dropped_ex = [], 0, []
for i in range(START, len(off)):
    nm = names_of_official(off[i])
    if nm in q1_names:
        dropped_q1 += 1
        continue
    if i in exemplars:
        dropped_ex.append(i)
        continue
    pick.append(i)
    if len(pick) == N:
        break
print(f"batch 2: {len(pick)} docs from official indices {pick[0]}..{pick[-1]} ; dropped (q1val) {dropped_q1} ; "
      f"dropped (exemplars) {dropped_ex}")

batch = [dict(off[i], src_index=i) for i in pick]
smoke = [dict(off[i], src_index=i) for i in SMOKE_RANGE]


def check_set(label, docs):
    print(f"== {label}: {len(docs)} docs ==")
    same = 0
    for d in docs:
        a = CG.load_doc("redocred", d["src_index"])        # (doc, entities, types, text, gold) from the official file
        entities = [m[0]["name"] for m in d["vertexSet"]]   # the same four fields, read the way load_doc reads them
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
    for key in ("labels",):
        say(all(isinstance(x["r"], str) and x["r"] in VH.lab2code.values() for d in docs for x in d[key]),
            "   every gold label is a schema P-code")
    ratio = ["".join(" ".join(s) for s in d["sents"]).count(" ") / max(len("".join(" ".join(s) for s in d["sents"])), 1) for d in docs]
    say(max(ratio) < 0.3, f"   text space ratio normal (max {max(ratio):.2f})")
    return docs


check_set("batch 2", batch)
check_set("smoke set", smoke)

bn = [names_of_official(d) for d in batch]
sn = {names_of_official(d) for d in smoke}
ex_names = {names_of_official(off[i]) for i in exemplars}
say(len(set(bn)) == N, f"C. batch 2 has {len(set(bn))} distinct docs")
say(min(d["src_index"] for d in batch) >= 200, f"C. smallest official index in batch 2 = {min(d['src_index'] for d in batch)}")
say(not (set(bn) & q1_names), f"C. overlap with the q1val sample = {len(set(bn) & q1_names)}")
say(not (set(bn) & ex_names) and not (sn & ex_names), "C. neither batch 2 nor the smoke set contains an exemplar doc")
dev1 = {names_of_official(d) for d in off[:200]}
say(not (set(bn) & dev1), f"C. overlap with official docs 0-199 (dev set + retired batch 1) = {len(set(bn) & dev1)}")
say(not (set(bn) & sn), f"C. overlap between batch 2 and the smoke set = {len(set(bn) & sn)}")
print(f"  batch 2 gold triples: {sum(len(d['labels']) for d in batch)} ; relations used: "
      f"{len({x['r'] for d in batch for x in d['labels']})} ; smoke gold triples: {sum(len(d['labels']) for d in smoke)}")

if ok:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, docs in ((BATCH_NAME, batch), (SMOKE_NAME, smoke)):
        (OUT_DIR / name).write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
        print(f"WRITTEN {OUT_DIR / name}")
else:
    print("NOT WRITTEN -- a check failed")
sys.exit(0 if ok else 1)
