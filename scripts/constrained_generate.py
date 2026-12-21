# -*- coding: utf-8 -*-
"""Constrained generation driver (Paper 2, step 4) -- v0.3 mention-ID.

Arms: fsm (L1+2+3) | trie (L1+2) | unconstrained

Usage:
  python -I constrained_generate.py --model Qwen/Qwen2.5-0.5B-Instruct \
      --dataset hacred --doc 0 --arm fsm [--max-new 800]

v0.3: entities are vertex-indexed (ids align with gold labels); the prompt
provides a numbered entity list; constrained outputs carry h_id/t_id.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trie_constrained import DocSchema, SchemaAutomaton, SchemaLogitsProcessor

ROOT4 = Path(r"E:\WorkBuddy\参考文献解读\04_文档级IE")   # read-only source
P2 = Path(__file__).resolve().parent.parent

DATA = {
    "hacred": (ROOT4 / "data" / "hacred" / "dev_revised.json", "hacred_schema.json"),
    "docred": (ROOT4 / "data" / "docred_local" / "dev.json", "docred_schema.json"),
    "redocred": (ROOT4 / "data" / "redocred_official_repo" / "data" / "dev_revised.json",
                 "redocred_schema.json"),
    "biored": (P2 / "data" / "biored" / "test_docred.json", "biored_schema.json"),
    "dwie": (P2 / "data" / "dwie" / "test_docred.json", "dwie_schema.json"),
    # Q1/Q2 (SOTA-upgrade line): 100-doc subsample of the GLiDRE official
    # validation split, converted to DocRED vertexSet format with the 7-name
    # relation mapping (src/q1_convert_val.py, 2026-11-26).
    "q1val": (P2 / "data" / "q1val" / "val100.json", "redocred_schema.json"),
    # HOLD-OUT batch 1 for the frozen CAFE rule (docs/validation_prereg_20261126.md):
    # GLiDRE validation_revised.json docs 100-199. RETIRED 2026-12-05: this file does not follow
    # the dev conventions (sents = [one string] -> load_doc joins it character by character), so
    # every view generated from it is invalid (docs/validation_prereg_amendment_C_20261205.md
    # section 9). Do not use.
    "rdhold": (P2 / "data" / "rdhold" / "val100_199.json", "redocred_schema.json"),
    # HOLD-OUT batch 2 (docs/validation_prereg_amendment_D_20261205.md): official dev_revised.json docs
    # from index 200, minus the q1val sample and the three few-shot exemplar docs, 100 docs, copied
    # VERBATIM from the official file by src/make_holdout_official.py (+ a src_index field). Same
    # source file and the same sentence structure as the dev set, so load_doc builds identical text.
    "rdhold2": (P2 / "data" / "rdhold" / "val200up_official.json", "redocred_schema.json"),
    "rdhold2p50": (P2 / "data" / "rdhold" / "val200up_pred50.json", "redocred_schema.json"),
    # #41 deployment-form second half (E5, post-hoc): batch-2 docs 50-99 with GLiNER predicted
    # inventories. Built by src/pred_entity_pipeline.py --start 50 --tag b; same protocol as
    # rdhold2p50 (first 50 docs). Linked-name-space evaluation merges both halves (_eval_pred41 --full100).
    "rdhold2p50b": (P2 / "data" / "rdhold" / "val200up_pred50b.json", "redocred_schema.json"),
    # HOLD-OUT batch 3 (docs/validation_prereg_amendment_F_20261208.md): official dev_revised.json docs
    # from index 318, minus the q1val sample (37 docs in that range), 145 docs, copied VERBATIM from the
    # official file by src/make_holdout3_official.py (+ a src_index field). Disjoint from dev 0-99, retired
    # batch 1 (100-199), batch 2, the smoke set and every exemplar doc.
    "rdhold3": (P2 / "data" / "rdhold" / "val318up_official.json", "redocred_schema.json"),
    # input-format smoke set for batch 2: retired batch-1 docs 100-119, copied verbatim from the official file
    "rdsmoke": (P2 / "data" / "rdhold" / "smoke100_119_official.json", "redocred_schema.json"),
    # SciERC, document-level (docs/validation_prereg_amendment_E_20261207.md, revised 2026-12-07). Built by
    # src/scierc_doclevel.py from the SciERC JSONL with the correct offset convention (cumulative over the
    # document, end inclusive) and entity grouping scheme C; checked by src/verify_scierc_split.py.
    # The earlier {split}_docred.json files (2026-11-01) misread the offsets and are invalid.
    #   scierctrain : few-shot exemplars (run_batch --fewshot-from scierctrain) and extractor-score quantiles
    #   sciercdev   : smoke / reference documents (--start 0 --limit 20) and the extractor's dev-optimal threshold
    #   scierc2     : the evaluated test set (scored once, with the author's authorisation)
    "scierctrain": (P2 / "data" / "scierc" / "dl" / "train_sciercd_C.json", "scierc_schema.json"),
    "sciercdev": (P2 / "data" / "scierc" / "dl" / "dev_sciercd_C.json", "scierc_schema.json"),
    "scierc2": (P2 / "data" / "scierc" / "dl" / "test_sciercd_C.json", "scierc_schema.json"),
}
# datasets whose prompts follow the docred/redocred form (relation inventory WITH natural-language labels)
DOCRED_LIKE = ("docred", "redocred", "rdhold2", "rdhold2p50", "rdhold2p50b", "rdhold3", "rdsmoke", "biored")
# SciERC datasets: sentences are joined by a single space. The source text has a space after each sentence-final
# token; the docred files reproduce their original text by joining WITHOUT a space ("2002 .He won"), which is a
# tokenisation artefact of DocRED, not a convention to carry over.
SCIERC_LIKE = ("scierctrain", "sciercdev", "scierc2")
SCHEMA_DIR = P2 / "data" / "schema"
# dataset -> prompt language (English datasets get English prompts)
PROMPT_LANG = {"hacred": "zh", "docred": "en", "redocred": "en", "scierc": "en",
               "biored": "en", "dwie": "en", "q1val": "en", "rdhold": "en",
               "rdhold2": "en", "rdhold2p50": "en", "rdhold2p50b": "en", "rdhold3": "en", "rdsmoke": "en",
               "scierctrain": "en", "sciercdev": "en", "scierc2": "en"}


def load_doc(dataset, idx):
    docs = json.load(open(DATA[dataset][0], encoding="utf-8"))
    doc = docs[idx]
    # id = vertex index (gold labels reference these indices directly)
    entities = [m[0]["name"] for m in doc["vertexSet"]]
    types = [m[0].get("type") for m in doc["vertexSet"]]
    text = (" " if dataset in SCIERC_LIKE else "").join(" ".join(s) for s in doc["sents"])
    gold = [(lab["h"], lab["r"], lab["t"]) for lab in doc.get("labels", [])]
    return doc, entities, types, text, gold


def build_prompt(text, entities, dataset=None, relations=None, include_relations=False,
                 fmt="v2", draft_triples=None):
    """v2 2x2: schema in prompt? x schema in decoder? (unconstrained=(n,n);
    prompt-assertion=(y,n); fsm/trie=(y,decoder)).
    fmt='v3' (Stage-0 axis F): id-only output -- entity names never repeated
    in output, referenced by list index (alignment-tax cut, ~15->8 scaffold
    tokens per triple).
    draft_triples (Stage-0 axis D): [(h_id, r, t_id), ...] from a prior free
    pass -- shown as candidate memory (DCCD draft conditioning), hint only."""
    lang = PROMPT_LANG.get(dataset, "zh")
    rel_block = ""
    if include_relations and relations:
        if dataset in DOCRED_LIKE:
            labels = json.load(open(SCHEMA_DIR / "docred_rel_labels.json",
                                    encoding="utf-8"))
            listing = "\n".join(f"- {c} ({labels.get(c, '')})"
                                for c in sorted(relations))
        else:
            listing = "\n".join(f"- {r}" for r in sorted(relations))
        rel_block = (f"Relation inventory (use exactly these relation codes):\n"
                     f"{listing}\n\n" if lang == "en" else
                     f"关系列表（只能使用这些关系）：\n{listing}\n\n")
    draft_block = ""
    if draft_triples:
        ents = entities
        lines = [f"- ({h}) {r} ({t}): {ents[h] if h < len(ents) else h} -> "
                 f"{ents[t] if t < len(ents) else t}"
                 for (h, r, t) in draft_triples[:60]]
        draft_block = ("\nCandidate triples recalled from a first reading pass "
                       "(consider verifying and including the correct ones):\n"
                       + "\n".join(lines) + "\n\n" if lang == "en" else
                       "\n初读阶段回忆出的候选三元组（请核验并纳入其中正确的）：\n"
                       + "\n".join(lines) + "\n\n")
    ent_block = "\n".join(f"{i}. {n}" for i, n in enumerate(entities))
    if lang == "zh":
        if fmt == "v3":
            fmt_line = ('只输出 JSON 数组，格式：[{"h": 头实体编号, "r": "关系", '
                        '"t": 尾实体编号}]（实体只用编号，不要写名字），不要输出其他内容。')
        else:
            fmt_line = ('只输出 JSON 数组，格式：[{"h": "头实体名", "h_id": 头实体编号, "r": "关系", '
                        '"t": "尾实体名", "t_id": 尾实体编号}]，不要输出其他内容。')
        return (
            "你是信息抽取助手。从文档中抽取所有(头实体, 关系, 尾实体)三元组。\n"
            "实体编号列表（输出时用这些编号）：\n"
            f"{ent_block}\n"
            + rel_block + draft_block +
            f"文档：{text[:3500]}\n"
            + fmt_line
        )
    if fmt == "v3":
        fmt_line = ('Output ONLY a JSON array in the format:\n'
                    '[{"h": <head id>, "r": "<relation code>", "t": <tail id>}]\n'
                    "(refer to entities by id only -- do not write names).\n"
                    "Do not output anything else.")
    else:
        fmt_line = ('Output ONLY a JSON array of triples in the format:\n'
                    '[{"h": "<head entity>", "h_id": <head id>, "r": "<relation code>", '
                    '"t": "<tail entity>", "t_id": <tail id>}]\n'
                    "Do not output anything else.")
    return (
        "You are an information extraction assistant. Extract all (head entity, "
        "relation, tail entity) triples from the document.\n\n"
        "Entity list (use these ids when outputting):\n"
        f"{ent_block}\n\n"
        + rel_block + draft_block +
        f"Document:\n{text[:4500]}\n\n"
        + fmt_line
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dataset", choices=list(DATA), default="hacred")
    ap.add_argument("--doc", type=int, default=0)
    ap.add_argument("--arm", choices=["fsm", "trie", "unconstrained"], default="fsm")
    ap.add_argument("--max-new", type=int, default=900)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16).to("cuda").eval()

    doc, entities, types, text, gold = load_doc(args.dataset, args.doc)
    schema = json.load(open(SCHEMA_DIR / DATA[args.dataset][1], encoding="utf-8"))
    rules = (schema["type_rules"]
             if args.arm == "fsm" and schema.get("L3_ready") else None)
    doc_schema = DocSchema(entities, types, schema["relations"], rules)

    prompt = build_prompt(text, entities, dataset=args.dataset,
                          relations=doc_schema.relations,
                          include_relations=(args.arm != "unconstrained"))
    chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=True,
                                   return_tensors="pt").to("cuda")

    t0 = time.perf_counter()
    if args.arm == "unconstrained":
        out = model.generate(chat, max_new_tokens=args.max_new, do_sample=False)
        output = tok.decode(out[0, chat.shape[1]:], skip_special_tokens=True)
        fsm = None
    else:
        fsm = SchemaAutomaton(doc_schema, tok)
        proc = SchemaLogitsProcessor(fsm, tok.eos_token_id)
        out = model.generate(chat, max_new_tokens=args.max_new, do_sample=False,
                             logits_processor=[proc])
        output = tok.decode(out[0, chat.shape[1]:], skip_special_tokens=True)
    dt = time.perf_counter() - t0
    n_new = out.shape[1] - chat.shape[1]

    result = {
        "model": args.model, "dataset": args.dataset, "doc": args.doc,
        "arm": args.arm, "n_entities": len(entities), "n_gold": len(gold),
        "gen_tokens": int(n_new), "wall_s": round(dt, 2),
        "tok_per_s": round(n_new / dt, 1),
    }
    if fsm is not None:
        result["fsm_triples"] = [{"h_id": h, "r": r, "t_id": t, "h": hn, "t": tn}
                                 for h, r, t, hn, tn in fsm.triples]
        result["fsm_finished"] = fsm.finished
        result["n_triples_constrained"] = len(fsm.triples)
    result["raw_output_head"] = output[:400]
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
