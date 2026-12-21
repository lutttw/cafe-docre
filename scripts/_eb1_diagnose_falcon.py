# -*- coding: utf-8 -*-
"""_eb1_diagnose_falcon.py -- EB1 换池敏感性臂的第一步：Falcon3-1B 零产出诊断。

背景（评审整改）：Falcon3-1B 在 Re-DocRED 上近乎零产出（dev 三视图合计 17 条三元组；
pool_liveness.json: fsm 5 / PA 12 / FS 0 条，99/100 篇 fsm 原始输出为空）。本脚本在
开发集前 20 篇上，用与证据池完全一致的约束解码（fsm 臂：L1+L2，redocred schema
L3_ready=False -> type_rules=None；--max-new 3000 --budget-reserve 40 --temperature 0），
比较 4 种提示配置的非空率与精确率：

    v0 = 原提示（build_prompt 原样，预期全空——复现基线）
    v1 = 指令改为“列出你有把握的三元组；确实没有才输出 []”
    v2 = 关系清单带编号
    v3 = 清单与指令互换顺序

变体实现纪律：constrained_generate.py 带代码指纹，一律不改。变体是对提示文本的
参数化修改，实现为本地复制的 build_prompt_variant()（英文/DOCRED 分支的镜像），
启动时先断言 v0 与冻结的 build_prompt 输出逐字节一致（防止镜像漂移），再对
v1/v2/v3 只改对应块。约束解码器（trie_constrained.SchemaAutomaton /
SchemaLogitsProcessor）是独立模块，直接复用，不受提示文本影响。

───────────────────────────────────────────────────────────────────────────────
预注册的变体选择规则（先于运行定稿；守望器 _eb_watcher_launch.py 内实现同一规则）：
  取“非空文档比例最高、且精确率 >= 该模型开发集参考值一半”的变体；无达标变体则
  EB1 终止（守望器写 paper/fact_extra/eb1_aborted.json 并跳过 EB1 生成）。
  * 开发集参考值 = paper/fact_extra/pool_liveness.json 的
    sets.redocred.Falcon3-1B.fsm.dev_vs_gold.P（当前值 0.0）。
  * 候选只含 v1/v2/v3（v0 是基线，不参选）。
  * 平局裁决（确定性）：非空文档数多者优先；再比 micro 精确率高者；仍平则按
    v1 < v2 < v3 顺序。
  * 补充裁定（必要语义）：非空文档数 = 0 的变体不达标——全部变体都零产出时
    “比例最高”的也是死变体，EB1 终止。
  * 已知空洞（登记在案）：参考值 0.0 时精确率门槛（>= 0.0）形同虚设，选型实际
    由非空率决定；此空洞如实写入 eb1_diagnosis.json 的 caveat 字段。
  * 只用 fsm 视图诊断；选中的变体之后应用到全部三视图（EB1 生成脚本）。
───────────────────────────────────────────────────────────────────────────────
运行方式（不自动运行；手动或由守望器发车，GPU 任务）：
  PYTHONIOENCODING=utf-8 ~/anaconda3/envs/pytorch/python.exe -I src/_eb1_diagnose_falcon.py
输出：paper/fact_extra/eb1_diagnosis.json（已存在时不覆盖，除非 --force）。
模型本地路径解析 resolve_model()：先查显式目录（P2/models、E:/models），
再查 HF 离线缓存快照（HF_HOME=E:/hf_cache，本机已确认
models--tiiuae--Falcon3-1B-Instruct 快照完整：model.safetensors + tokenizer），
最后退回 repo id（HF_HUB_OFFLINE=1 下由 transformers 解析）——与 run_batch
的驱动（run_holdout2_views.py / master_table.py 注册表：tiiuae/Falcon3-1B-Instruct）
同一解析方式。
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))

import torch                                               # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trie_constrained import (DocSchema, SchemaAutomaton,      # noqa: E402
                              SchemaLogitsProcessor)
from constrained_generate import (DATA, SCHEMA_DIR, load_doc,  # noqa: E402
                                  build_prompt)

MODEL_TAG = "Falcon3-1B"
MODEL_ID = "tiiuae/Falcon3-1B-Instruct"          # master_table.py / batch2 MODELS8 注册表
HF_CACHE = Path(r"E:\hf_cache")                  # 驱动统一的 HF_HOME
LOCAL_DIRS = [P2 / "models" / "Falcon3-1B-Instruct",
              Path("E:/models") / "Falcon3-1B-Instruct"]
DEV_DATASET = "redocred"                          # run_batch/VH --dev 的开发集装载入口
N_DOCS = 20                                       # 开发集文件前 20 篇（docs 0-19）
MAX_NEW = 3000                                    # 与池内全部 fsm 运行一致
BUDGET_RESERVE = 40                               # 与池内全部 fsm 运行一致
OUT = P2 / "paper" / "fact_extra" / "eb1_diagnosis.json"
LIVENESS = P2 / "paper" / "fact_extra" / "pool_liveness.json"
VARIANTS = ("v0", "v1", "v2", "v3")
CANDIDATES = ("v1", "v2", "v3")                   # v0 基线不参选

RULE_TEXT = ("pre-registered: pick the variant with the highest non-empty-doc "
             "rate whose micro precision >= 0.5 * dev reference P "
             "(pool_liveness sets.redocred.Falcon3-1B.fsm.dev_vs_gold.P); "
             "tie-break: non-empty desc, then precision desc, then v1<v2<v3; "
             "a variant with zero non-empty docs never qualifies; "
             "no qualifying variant -> EB1 aborts.")


def resolve_model():
    """启动时先解析本地权重目录；与 run_batch 驱动同款解析（HF 离线缓存优先级同序）。"""
    for d in LOCAL_DIRS:
        if (d / "config.json").exists():
            return str(d), "local-dir"
    snaps = HF_CACHE / "hub" / "models--tiiuae--Falcon3-1B-Instruct" / "snapshots"
    if snaps.exists():
        for snap in sorted(snaps.iterdir()):
            if (snap / "config.json").exists() and (
                    (snap / "model.safetensors").exists() or
                    any(snap.glob("*.safetensors"))):
                return str(snap), "hf-cache-snapshot"
    return MODEL_ID, "repo-id-offline"


# ---------------------------------------------------------------- 提示变体（镜像 build_prompt 的 en/DOCRED 分支）
def _rel_listing(relations, numbered=False):
    labels = json.load(open(SCHEMA_DIR / "docred_rel_labels.json", encoding="utf-8"))
    lines = []
    for i, c in enumerate(sorted(relations)):
        bullet = f"{i + 1}. " if numbered else "- "
        lines.append(f"{bullet}{c} ({labels.get(c, '')})")
    return "\n".join(lines)


def build_prompt_variant(text, entities, relations, variant):
    """v0 必须与冻结的 build_prompt(..., dataset='redocred', include_relations=True,
    fmt='v2') 逐字节一致（启动时断言）；v1/v2/v3 只改指令句 / 清单行式 / 块顺序。"""
    ent_block = "\n".join(f"{i}. {n}" for i, n in enumerate(entities))
    ent_head = "Entity list (use these ids when outputting):\n"
    instr = ("You are an information extraction assistant. Extract all (head entity, "
             "relation, tail entity) triples from the document.\n\n")
    fmt_line = ('Output ONLY a JSON array of triples in the format:\n'
                '[{"h": "<head entity>", "h_id": <head id>, "r": "<relation code>", '
                '"t": "<tail entity>", "t_id": <tail id>}]\n'
                "Do not output anything else.")
    rel_block = ("Relation inventory (use exactly these relation codes):\n"
                 f"{_rel_listing(relations)}\n\n")
    doc_block = f"Document:\n{text[:4500]}\n\n"
    if variant == "v0":
        body = instr + ent_head + ent_block + "\n\n" + rel_block + doc_block + fmt_line
    elif variant == "v1":
        instr1 = ("You are an information extraction assistant. List every "
                  "(head entity, relation, tail entity) triple you are confident "
                  "the document states; output [] only if you are confident the "
                  "document states none.\n\n")
        body = instr1 + ent_head + ent_block + "\n\n" + rel_block + doc_block + fmt_line
    elif variant == "v2":
        rel_block2 = ("Relation inventory (use exactly these relation codes):\n"
                      f"{_rel_listing(relations, numbered=True)}\n\n")
        body = instr + ent_head + ent_block + "\n\n" + rel_block2 + doc_block + fmt_line
    elif variant == "v3":
        body = rel_block + instr + ent_head + ent_block + "\n\n" + doc_block + fmt_line
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return body


def chat_ids(tok, prompt, device):
    """与 run_batch 同款：apply_chat_template(..., enable_thinking=False)；无模板时退回裸编码。"""
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, tokenize=True, enable_thinking=False,
            return_tensors="pt").to(device), "chat-template"
    except Exception:
        return tok(prompt, return_tensors="pt").to(device), "raw-tokenize"


def micro(pred_by_doc, gold_by_doc):
    """与 exp_pool_liveness.micro 同口径（逐篇 tp/fp/fn 相加）。"""
    tp = fp = fn = 0
    for d, g in gold_by_doc.items():
        p = pred_by_doc.get(d, set())
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "P": round(P, 4), "R": round(R, 4), "F1": round(F, 4)}


def dev_reference_p():
    if not LIVENESS.exists():
        sys.exit(f"missing dev reference file: {LIVENESS}")
    lv = json.load(open(LIVENESS, encoding="utf-8"))
    cell = lv["sets"]["redocred"][MODEL_TAG]["fsm"]["dev_vs_gold"]
    return float(cell["P"]), lv["sets"]["redocred"][MODEL_TAG]["fsm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing eb1_diagnosis.json")
    ap.add_argument("--limit", type=int, default=N_DOCS)
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"[eb1] {OUT} already exists -- nothing to do (use --force to redo)")
        return 0

    model_path, how = resolve_model()
    print(f"[eb1] model: {MODEL_TAG} <- {model_path} ({how})", flush=True)
    dev_ref_p, dev_ref_cell = dev_reference_p()
    threshold = 0.5 * dev_ref_p
    print(f"[eb1] dev reference fsm P = {dev_ref_p:.4f}; precision gate >= {threshold:.4f}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16).to(device).eval()
    eos = tok.eos_token_id

    # v0 逐字节一致性检查（镜像漂移即失败，先于任何 GPU 消耗）
    _d, _e, _t, _text, _gold = load_doc(DEV_DATASET, 0)
    schema = json.load(open(SCHEMA_DIR / DATA[DEV_DATASET][1], encoding="utf-8"))
    _ds = DocSchema(_e, _t, schema["relations"],
                    schema["type_rules"] if schema.get("L3_ready") else None)
    frozen = build_prompt(_text, _e, dataset=DEV_DATASET,
                          relations=_ds.relations, include_relations=True, fmt="v2")
    if build_prompt_variant(_text, _e, _ds.relations, "v0") != frozen:
        sys.exit("[eb1] FATAL: v0 mirror of build_prompt drifted -- abort before running")
    print("[eb1] v0 byte-identical to frozen build_prompt: OK", flush=True)

    docs = []
    for idx in range(args.limit):
        doc, entities, types, text, gold = load_doc(DEV_DATASET, idx)
        # 与 run_batch 的 fsm 臂一致：L3_ready=False -> rules=None（L1+L2）
        rules = schema["type_rules"] if schema.get("L3_ready") else None
        docs.append((idx, entities, types, text, gold, rules))

    results = {}
    for variant in VARIANTS:
        t0 = time.perf_counter()
        pred_by_doc, raw_heads, per_doc = {}, {}, {}
        for idx, entities, types, text, gold, rules in docs:
            doc_schema = DocSchema(entities, types, schema["relations"], rules)
            prompt = build_prompt_variant(text, entities, doc_schema.relations, variant)
            chat, tmpl_mode = chat_ids(tok, prompt, device)
            fsm = SchemaAutomaton(doc_schema, tok, fmt="v2")
            proc = SchemaLogitsProcessor(fsm, eos, budget_reserve=BUDGET_RESERVE,
                                         max_new_tokens=MAX_NEW)
            t1 = time.perf_counter()
            try:
                out = model.generate(chat, logits_processor=[proc],
                                     max_new_tokens=MAX_NEW, do_sample=False)
                wall = time.perf_counter() - t1
                raw = tok.decode(out[0, chat.shape[1]:], skip_special_tokens=True)
                pred = {(h, r, t) for h, r, t, _hn, _tn in fsm.triples}
                gen_tok = int(out.shape[1] - chat.shape[1])
                err = None
            except Exception as ex:
                wall = time.perf_counter() - t1
                raw = ""
                pred = set()
                gen_tok = 0
                err = f"{type(ex).__name__}: {str(ex)[:150]}"
            pred_by_doc[idx] = pred
            per_doc[idx] = {"n_pred": len(pred), "gen_tokens": gen_tok,
                            "wall_s": round(wall, 1),
                            "fsm_finished": bool(getattr(fsm, "finished", False)),
                            "error": err}
            raw_heads[idx] = raw[:200]
            flag = f" ERROR {err}" if err else ""
            print(f"  [{variant}/doc{idx}] {len(pred)} triples "
                  f"{gen_tok}tok {wall:.1f}s{flag}", flush=True)
        m = micro(pred_by_doc, {d[0]: set(d[4]) for d in docs})
        nonempty = sum(1 for p in pred_by_doc.values() if p)
        results[variant] = {"n_docs": len(docs), "nonempty_docs": nonempty,
                            "nonempty_rate": round(nonempty / len(docs), 4),
                            "n_triples": sum(len(p) for p in pred_by_doc.values()),
                            "n_errors": sum(1 for v in per_doc.values() if v["error"]),
                            "micro": m,
                            "mean_gen_tokens": round(
                                sum(v["gen_tokens"] for v in per_doc.values()) /
                                max(len(per_doc), 1), 1),
                            "per_doc": per_doc,
                            "raw_output_heads": raw_heads}
        r = results[variant]
        print(f"[eb1] {variant}: nonempty {nonempty}/{len(docs)}, triples "
              f"{r['n_triples']}, micro P={m['P']:.4f} R={m['R']:.4f} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()

    # ---------------- 预注册选择规则（与 docstring 定稿一致；守望器内同规则复实现） ----------------
    qualified = [v for v in CANDIDATES
                 if results[v]["nonempty_docs"] >= 1 and results[v]["micro"]["P"] >= threshold]
    ranked = sorted(qualified,
                    key=lambda v: (-results[v]["nonempty_docs"],
                                   -results[v]["micro"]["P"], CANDIDATES.index(v)))
    chosen = ranked[0] if ranked else None
    caveat = ("vacuous precision gate: dev reference P is 0.0, so the >= 0.5*ref "
              "condition cannot reject; selection is effectively decided by the "
              "non-empty rate" if dev_ref_p == 0.0 else None)
    print(f"[eb1] qualifying variants: {qualified or 'none'}; chosen: {chosen}",
          flush=True)

    payload = {
        "protocol": "EB1 sensitivity arm, step 1: Falcon3-1B zero-yield diagnosis "
                    "(post-hoc, exploratory); published numbers untouched",
        "model": MODEL_TAG, "model_id": MODEL_ID,
        "model_path": model_path, "resolved_as": how,
        "dataset": DEV_DATASET, "n_docs": len(docs),
        "decoding": {"arm": "fsm (L1+L2; redocred L3_ready=False -> rules=None)",
                     "max_new_tokens": MAX_NEW, "budget_reserve": BUDGET_RESERVE,
                     "temperature": 0.0, "fmt": "v2"},
        "selection_rule": RULE_TEXT,
        "dev_reference": {"pool_liveness_fsm_dev_vs_gold_P": dev_ref_p,
                          "precision_threshold": threshold,
                          "pool_liveness_cell": dev_ref_cell},
        "caveat": caveat,
        "variants": {v: {k: r[k] for k in ("n_docs", "nonempty_docs", "nonempty_rate",
                                           "n_triples", "n_errors", "micro",
                                           "mean_gen_tokens")}
                     for v, r in results.items()},
        "per_variant_detail": results,
        "selection": {"qualifying": list(qualified), "chosen": chosen, "reason": None},
    }
    payload["selection"]["reason"] = (
        f"highest non-empty rate among qualifying variants ({chosen})" if chosen else
        "no variant reached >= 1 non-empty doc with precision >= threshold -> EB1 aborts")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(payload, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[eb1] written {OUT}", flush=True)
    return 0 if chosen is not None else 3   # rc 3 = 诊断完成但无达标变体（守望器据此写 eb1_aborted.json）


if __name__ == "__main__":
    sys.exit(main())
