# -*- coding: utf-8 -*-
"""Batch experiment runner (Paper 2).

Order: model (load once) -> dataset -> arm -> docs.  Resumable: each
(model, dataset, arm) writes results/<model_tag>/<dataset>__<arm>.jsonl and
already-present doc ids are skipped.

Usage:
  python -I run_batch.py --model Qwen/Qwen2.5-0.5B-Instruct \
      --datasets hacred --arms fsm trie unconstrained --limit 20
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trie_constrained import (DocSchema, SchemaAutomaton, SchemaLogitsProcessor,
                              CONTENT_PHASES)
from constrained_generate import DATA, SCHEMA_DIR, load_doc, build_prompt

OUT = Path(__file__).resolve().parent.parent / "results"

# few-shot arm (main-table 补强): fixed exemplars per dataset, identical for
# every model (fairness).  Selected once from the TRAIN split by a deterministic
# rule: docs with 2-5 gold triples, first 3 by stable doc order.
FEWSHOT_K = 3
_FEWSHOT_CACHE = {}


def fewshot_examples(dataset, source=None):
    """source=None: exemplars come from the evaluated dataset itself (original behaviour).
    2026-12-05: hold-out batch 2 passes source="redocred", so the exemplars are the dev set's
    (docs 190/202/204 of the official file, outside every evaluated set). Exemplars then never
    come from evaluated documents, and the few-shot prompt is identical to the dev runs."""
    key = (dataset, source)
    if key in _FEWSHOT_CACHE:
        return _FEWSHOT_CACHE[key]
    from constrained_generate import load_doc
    src = source or dataset
    exs = []
    n_train = {"hacred": 200, "redocred": 1000, "docred": 1000,
               "biored": 200, "scierc": 200}.get(src, 200)
    for idx in range(n_train):
        try:
            _, _, _, _, gold = load_doc(src, idx)
        except Exception:
            continue
        if 2 <= len(gold) <= 5:
            exs.append((idx, gold))
        if len(exs) >= FEWSHOT_K:
            break
    _FEWSHOT_CACHE[key] = exs
    return exs


def model_tag(name):
    return name.split("/")[-1].replace("Instruct", "").replace("-it", "").strip("-")


GPU_LOCK = OUT / ".gpu_lock"


def _pid_alive(pid):
    """Windows-safe liveness probe (os.kill(pid,0) would TERMINATE on Windows!)."""
    import ctypes
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if h:
        k32.CloseHandle(h)
        return True
    return False


_acquired_lock = None


def acquire_gpu_lock(model_tag=None):
    """D17 hard lock: nvidia-smi preflight cannot see a python process that
    has not touched CUDA yet, so two near-simultaneous launches can BOTH
    pass the check (observed 2026-11-01 night).  The lockfile closes that
    race: refuse if a live PID holds it; otherwise take it.

    2026-11-04 dual-lane: the lock is PER-MODEL (different models write to
    disjoint directories and may share the GPU; a same-model double launch
    is still blocked)."""
    global _acquired_lock
    lock = OUT / f".gpu_lock_{model_tag}" if model_tag else GPU_LOCK
    if lock.exists():
        try:
            holder = int(lock.read_text().strip())
            if _pid_alive(holder):
                print(f"[preflight] GPU lock held by live PID {holder}; refusing")
                sys.exit(2)
        except ValueError:
            pass  # corrupt lock -> reclaim
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(__import__("os").getpid()))
    _acquired_lock = lock


def release_gpu_lock():
    try:
        if _acquired_lock is not None and _acquired_lock.exists() and \
                _acquired_lock.read_text().strip() == \
                str(__import__("os").getpid()):
            _acquired_lock.unlink()
    except OSError:
        pass


def preflight_gpu_check(allow_zombies=False, min_free_mib=0):
    """D17 discipline (user mandate 2026-11-01): BEFORE every experiment run,
    detect python processes holding the GPU (live runs AND zombies).  Under
    WDDM, two concurrent CUDA loads exhaust VRAM and the new one segfaults
    (exit 139) instead of raising OOM; killed runs also leave zombie contexts.
    Refuse to start if any are found, unless explicitly overridden.
    Also refuses when GPU free VRAM < min_free_mib (large-quantized models
    on the 24GB RTX 5090 Laptop).  CPU-only runs skip the check entirely."""
    import torch
    if not torch.cuda.is_available():
        print("[preflight] no CUDA device visible (CPU run); skipping "
              "GPU-process check")
        return
    import subprocess
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30)
        zombies = [l.strip() for l in r.stdout.splitlines()
                   if l.strip() and "python" in l.lower()]
    except Exception as ex:
        print(f"[preflight] nvidia-smi probe failed ({type(ex).__name__}); "
              "continuing without check")
        return
    if zombies:
        print("[preflight] python process(es) holding the GPU (live run or "
              "zombie) detected BEFORE start:")
        for z in zombies:
            print("   ", z)
        if allow_zombies:
            print("[preflight] --allow-zombies given; starting anyway")
        else:
            print("[preflight] REFUSING to start (D17: one GPU experiment at "
                  "a time on this WDDM machine). If it is a live run, wait "
                  "for it; if a zombie, kill it first:\n"
                  "  taskkill //PID <pid> //F\n"
                  "(then re-check free memory). Or pass --allow-zombies to "
                  "override for intentional parallel runs.")
            sys.exit(2)
    if min_free_mib > 0:
        try:
            r2 = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=30)
            free = int(r2.stdout.strip().splitlines()[0])
            if free < min_free_mib:
                print(f"[preflight] REFUSING to start: GPU free {free} MiB < "
                      f"required {min_free_mib} MiB (WDDM VRAM exhaustion "
                      "segfaults instead of raising OOM). Close apps or "
                      "lower --min-free-mib.")
                sys.exit(2)
            print(f"[preflight] free VRAM {free} MiB >= {min_free_mib} MiB OK")
        except Exception as ex:
            print(f"[preflight] free-VRAM probe failed "
                  f"({type(ex).__name__}); continuing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=["hacred"])
    ap.add_argument("--arms", nargs="+", default=["fsm", "trie", "unconstrained"],
                    choices=["fsm", "trie", "unconstrained", "prompt-assertion",
                             "oracle-rel", "few-shot"])
    ap.add_argument("--limit", type=int, default=20, help="docs per dataset")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy (main results); >0 = sampling subset")
    ap.add_argument("--seed", type=int, default=20261031)
    ap.add_argument("--fewshot-from", default=None,
                    help="dataset whose documents supply the few-shot exemplars "
                         "(default: the evaluated dataset itself). Hold-out batch 2 uses "
                         "'redocred' so exemplars never come from evaluated docs.")
    ap.add_argument("--load-8bit", action="store_true",
                    help="bitsandbytes 8-bit load (WDDM desktop-shared GPUs; "
                         "prereg deviation D17 -- all arms in a comparison "
                         "must share precision)")
    ap.add_argument("--load-4bit", action="store_true",
                    help="bitsandbytes NF4 4-bit load for 14B+ models on "
                         "the 24GB GPU (D17: all arms of a comparison share "
                         "the same precision)")
    ap.add_argument("--no-trust-remote-code", action="store_true",
                    help="force native transformers implementations even "
                         "when the checkpoint ships auto_map remote code "
                         "(Phi-4-mini: its auto_map redirects AutoTokenizer "
                         "to Xenova/gpt-4o, unavailable offline; phi3 has "
                         "native support since 4.39)")
    ap.add_argument("--min-free-mib", type=int, default=0,
                    help="preflight: refuse to start if GPU free VRAM below "
                         "this many MiB (0 = off; suggest ~17000 for 14B "
                         "int8, ~14000 for 24B int4)")
    ap.add_argument("--stop-tau", type=float, default=None,
                    help="confidence early-stop: force output closure at "
                         "AFTER_T when the completed triple's decision-token "
                         "confidence < tau (None = off)")
    ap.add_argument("--budget-reserve", type=int, default=0,
                    help="force output closure when remaining budget <= this "
                         "many tokens -- guarantees clean JSON closure, "
                         "eliminates truncation by construction (0 = off)")
    ap.add_argument("--stop-after-k", type=int, default=None,
                    help="position early-stop: force closure once K unique "
                         "triples have been emitted (None = off).  Online "
                         "equivalent of the prefix-K F1 analysis.")
    ap.add_argument("--rel-groups", type=int, default=1,
                    help="partition multi-pass (Solution 1): split the "
                         "relation inventory into this many groups and run "
                         "ONE group per invocation (default 1 = single pass)")
    ap.add_argument("--rel-group", type=int, default=0,
                    help="which relation group (0-based) this invocation "
                         "runs; requires --rel-groups > 1")
    ap.add_argument("--cpu", action="store_true",
                    help="force CPU execution and skip the GPU preflight "
                         "(smoke tests only; 10-50x slower)")
    ap.add_argument("--format-v3", action="store_true",
                    help="Stage-0 axis F: id-only output format (alignment-"
                         "tax cut; entity names stay in the prompt only)")
    ap.add_argument("--group-file", default=None,
                    help="Stage-0 axis P: JSON with custom relation groups "
                         "(from semantic_grouping.py) instead of alphabetical "
                         "chunks; overrides --rel-groups partitioning")
    ap.add_argument("--draft", action="store_true",
                    help="Stage-0 axis D: DCCD-style draft conditioning -- a "
                         "free (unconstrained) quick pass per doc whose triples "
                         "are shown as candidate memory in the constrained "
                         "pass prompt (only meaningful with --rel-groups/--group-file)")
    ap.add_argument("--allow-zombies", action="store_true",
                    help="override the D17 pre-flight zombie check (only for "
                         "intentional parallel runs)")
    ap.add_argument("--out-dir", default=None,
                    help="override output dir name (upgrade spot-checks; "
                         "never set by the master chain)")
    ap.add_argument("--tag", default=None,
                    help="canonical MODELS tag for the output dir (2026-11-04: "
                         "model_tag(model) disagrees with the master tag for "
                         "10/23 models -> postprocess aborts; the master now "
                         "always passes this)")
    args = ap.parse_args()
    if not args.cpu:
        preflight_gpu_check(allow_zombies=getattr(args, "allow_zombies", False),
                            min_free_mib=args.min_free_mib)
        acquire_gpu_lock(args.tag or model_tag(args.model))

    mt_tag = args.tag or model_tag(args.model)
    out_dir = OUT / mt_tag
    if args.temperature > 0:
        out_dir = OUT / (model_tag(args.model) +
                         f"_t{args.temperature}_s{args.seed}")
    if args.load_8bit and not args.tag:
        out_dir = OUT / (model_tag(args.model) + "_int8")
    if args.load_4bit and not args.tag:
        out_dir = OUT / (model_tag(args.model) + "_int4")
    if args.rel_groups > 1 or args.group_file:
        out_dir = OUT / f"{out_dir.name}_g{args.rel_groups}of{args.rel_group}"
    if args.format_v3:
        out_dir = OUT / (out_dir.name + "_v3")
    if args.group_file:
        out_dir = OUT / (out_dir.name + "_sem")
    if args.draft:
        out_dir = OUT / (out_dir.name + "_draft")
    if args.out_dir:            # 2026-11-04: spot-check override (never set
        out_dir = OUT / args.out_dir   # by the master chain)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    # trust_remote_code=True is a no-op for standard models and required by
    # the custom-code families (GLM/MiniCPM/InternLM3); 2026-11-04 audit.
    # --no-trust-remote-code bypasses checkpoint auto_map (Phi-4-mini ships
    # a tokenizer redirect to a non-cached repo); native phi3 is equivalent.
    trc = not args.no_trust_remote_code
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trc)
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available()
                                     else "cpu")
    if device == "cpu" and (args.load_8bit or args.load_4bit):
        raise SystemExit("quantized loads need CUDA")
    # Gemma3 4b/12b are multimodal ("gemma3" model_type) and must load via
    # Gemma3ForConditionalGeneration (AutoModelForCausalLM rejects them);
    # 1b is text-only "gemma3_text" -> standard path. Text-only generation
    # goes through the composite model's inherited GenerationMixin.
    from transformers import AutoConfig
    _mt = getattr(AutoConfig.from_pretrained(args.model, trust_remote_code=trc),
                  "model_type", "")
    load_cls = AutoModelForCausalLM
    if _mt == "gemma3":
        from transformers import Gemma3ForConditionalGeneration
        load_cls = Gemma3ForConditionalGeneration
    if args.load_8bit:
        model = load_cls.from_pretrained(
            args.model, load_in_8bit=True, device_map="cuda:0",
            trust_remote_code=trc).eval()
    elif args.load_4bit:
        from transformers import BitsAndBytesConfig
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True,
                                     bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=torch.bfloat16)
        model = load_cls.from_pretrained(
            args.model, quantization_config=bnb_cfg,
            device_map="cuda:0", trust_remote_code=trc).eval()
    else:
        model = load_cls.from_pretrained(
            args.model, torch_dtype=torch.bfloat16,
            trust_remote_code=trc).to(device).eval()
    eos = tok.eos_token_id

    for dataset in args.datasets:
        schema = json.load(open(SCHEMA_DIR / DATA[dataset][1], encoding="utf-8"))
        group_set = set(schema["relations"].keys())
        if args.rel_groups > 1 or args.group_file:
            # Solution 1 (partition multi-pass): each pass opens only its
            # relation group; gold coverage is preserved because every
            # relation belongs to exactly one group.  type_rules are filtered
            # to the same keys so L3 semantics stay consistent per pass.
            if args.group_file:
                gf = json.load(open(args.group_file, encoding="utf-8"))
                groups = gf["groups"]
                n_groups = len(groups)
                if not (0 <= args.rel_group < n_groups):
                    raise SystemExit(f"--rel-group {args.rel_group} outside "
                                     f"0..{n_groups - 1} of group file")
                group = groups[args.rel_group]
            else:
                rels = sorted(schema["relations"].keys())
                chunk = -(-len(rels) // args.rel_groups)   # ceil division
                group = rels[args.rel_group * chunk:
                            (args.rel_group + 1) * chunk]
            schema = dict(schema)
            schema["relations"] = {r: schema["relations"][r] for r in group}
            if schema.get("type_rules"):
                schema["type_rules"] = {
                    r: v for r, v in schema["type_rules"].items()
                    if r in group}
            print(f"[partition] group {args.rel_group}: "
                  f"{len(group)} relations {group[:5]}...")
            group_set = set(group)
        for arm in args.arms:
            res_path = out_dir / f"{dataset}__{arm}.jsonl"
            done = set()
            if res_path.exists():
                for line in open(res_path, encoding="utf-8"):
                    if line.strip():
                        done.add(json.loads(line)["doc"])
            # 2026-11-19 hang-skip hook: a per-arm "<res_path>.skip" file
            # listing one doc index per line marks docs whose generation
            # deterministically hangs (MiniCPM4-8B PA doc 49: unconstrained
            # generation non-termination, 4 process generations each stuck
            # hours on the same doc). Each skipped doc gets an error-record
            # line appended so (a) it lands in `done` for future resumes and
            # (b) the design-limit check (100 lines) stays satisfied while
            # evaluate.load_gold_preds drops the error record (n_docs=99).
            skip = set()
            skip_path = res_path.with_suffix(res_path.suffix + ".skip")
            if skip_path.exists():
                for line in open(skip_path, encoding="utf-8"):
                    if line.strip():
                        skip.add(int(line.strip()))
            f = open(res_path, "a", encoding="utf-8")
            n_new = 0
            for idx in range(args.start, args.start + args.limit):
                if idx in done:
                    continue
                if idx in skip:
                    rec = {"doc": idx, "error": "hang-skip",
                           "note": "deterministic generation hang (2026-11-19)"}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    n_new += 1
                    print(f"    -> [skip] doc {idx}: hang-skip", flush=True)
                    continue
                doc, entities, types, text, gold = load_doc(dataset, idx)
                # oracle-rel arm: gold relation subset = schema-knowledge upper
                # bound (prereg_v2 H9); decoding still constrained L1+L2(+L3)
                if arm == "oracle-rel":
                    gold_rels = {g[1] for g in gold}
                    schema_arm = dict(schema)
                    schema_arm["relations"] = {r: i for r, i in
                                               schema["relations"].items()
                                               if r in gold_rels}
                    if schema.get("type_rules"):
                        schema_arm["type_rules"] = {
                            r: v for r, v in schema["type_rules"].items()
                            if r in gold_rels}
                else:
                    schema_arm = schema
                rules = (schema_arm["type_rules"]
                         if arm in ("fsm", "oracle-rel")
                         and schema_arm.get("L3_ready") else None)
                doc_schema = DocSchema(entities, types, schema_arm["relations"],
                                       rules)
                # v2 2x2: schema in prompt for fsm/trie/prompt-assertion/oracle,
                # naive prompt for unconstrained; enforcement differs by arm
                include_rel = arm in ("fsm", "trie", "prompt-assertion", "oracle-rel")
                # Stage-0 axis D: free draft pass (DCCD conditioning)
                draft_triples = None
                if args.draft:
                    draft_prompt = build_prompt(
                        text, entities, dataset=dataset, fmt="v2",
                        relations=doc_schema.relations if include_rel else None,
                        include_relations=bool(include_rel))
                    dchat = tok.apply_chat_template(
                        [{"role": "user", "content": draft_prompt}],
                        add_generation_prompt=True, tokenize=True,
                        enable_thinking=False,
                        return_tensors="pt").to(device)
                    with torch.no_grad():
                        dout = model.generate(dchat, max_new_tokens=1000)
                    draw = tok.decode(dout[0, dchat.shape[1]:],
                                      skip_special_tokens=True)
                    from evaluate import parse_unconstrained as _pp
                    name2ids = {}
                    for i_, nm in enumerate(entities):
                        name2ids.setdefault(nm, []).append(i_)
                    draft_triples = []
                    for hn, rr, tn in _pp(draw)[:80]:
                        hi = name2ids.get(hn, [None])[0]
                        ti = name2ids.get(tn, [None])[0]
                        if hi is not None and ti is not None and rr in group_set:
                            draft_triples.append((hi, rr, ti))
                # few-shot arm: exemplar block prepended (arm runs WITHOUT the
                # automaton, like unconstrained, but with schema+examples)
                fs_block = ""
                if arm == "few-shot":
                    exs = fewshot_examples(dataset, args.fewshot_from)
                    parts = []
                    for eidx, egold in exs:
                        _, e_ents, _, _, _ = load_doc(args.fewshot_from or dataset, eidx)
                        trips = ", ".join(
                            json.dumps({"h": e_ents[g[0]], "h_id": g[0],
                                        "r": g[1], "t": e_ents[g[2]],
                                        "t_id": g[2]}, ensure_ascii=False)
                            for g in egold)
                        parts.append(f"[{trips}]")
                    fs_block = ("Here are example documents with their correct "
                                "extractions:\n"
                                + "\n".join(f"Example {i+1}:\n{p}"
                                            for i, p in enumerate(parts))
                                + "\n\nNow extract from the following document "
                                "in exactly the same format.\n\n")
                prompt = fs_block + build_prompt(
                    text, entities, dataset=dataset,
                    relations=doc_schema.relations,
                    include_relations=(include_rel or arm == "few-shot"),
                    fmt="v3" if args.format_v3 else "v2",
                    draft_triples=draft_triples)
                # 2026-12-05 audit hook, OFF unless the env var P2_DUMP_PROMPT=<dir> is set:
                # write the exact prompt handed to the tokenizer for the first doc of each
                # (tag, dataset, arm), so input equivalence with the dev runs can be checked
                # on a real run (src/_verify_batch_inputs.py) instead of on a reconstruction.
                _dump_dir = os.environ.get("P2_DUMP_PROMPT")
                if _dump_dir and idx == args.start:
                    _dp = Path(_dump_dir)
                    _dp.mkdir(parents=True, exist_ok=True)
                    (_dp / f"{args.tag or out_dir.name}__{dataset}__{arm}.txt").write_text(
                        prompt, encoding="utf-8")
                chat = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True, tokenize=True,
                    enable_thinking=False,
                    return_tensors="pt").to(device)
                t0 = time.perf_counter()
                gen_kwargs = dict(max_new_tokens=args.max_new,
                                  do_sample=args.temperature > 0)
                if args.temperature > 0:
                    gen_kwargs.update(temperature=args.temperature, top_p=0.95)
                try:
                    if arm in ("unconstrained", "prompt-assertion", "few-shot"):
                        out = model.generate(chat, **gen_kwargs)
                        raw = tok.decode(out[0, chat.shape[1]:], skip_special_tokens=True)
                        fsm_triples, finished, mech = None, None, None
                    else:
                        fsm = SchemaAutomaton(doc_schema, tok,
                                              fmt="v3" if args.format_v3 else "v2")
                        proc = SchemaLogitsProcessor(
                            fsm, eos, stop_tau=args.stop_tau,
                            budget_reserve=args.budget_reserve,
                            max_new_tokens=args.max_new,
                            stop_after_k=args.stop_after_k)
                        out = model.generate(chat, logits_processor=[proc],
                                             **gen_kwargs)
                        raw = tok.decode(out[0, chat.shape[1]:], skip_special_tokens=True)
                        fsm_triples = [(h, r, t, hn, tn)
                                       for h, r, t, hn, tn in fsm.triples]
                        finished = fsm.finished
                        # per-triple confidence from pre-mask log-probs of the
                        # EMITTED tokens.  v2: decision-token variant averages
                        # only over semantic choice points (entity names/ids,
                        # relation) -- JSON scaffolding tokens are near-0 lp and
                        # dilute the signal (v1 all-token AUC was only 0.695).
                        triple_confs, triple_conf_sums = [], []
                        triple_conf_dec = []
                        for (start, end) in fsm.triple_token_ranges:
                            lps = proc.all_lps[start:end]
                            triple_confs.append(
                                round(sum(lps) / max(len(lps), 1), 4))
                            triple_conf_sums.append(
                                round(sum(lps), 4))
                            dec = [proc.all_lps[i] for i in range(start, end)
                                   if i < len(proc.step_phases)
                                   and proc.step_phases[i] in CONTENT_PHASES]
                            src = dec if dec else lps
                            triple_conf_dec.append(
                                round(sum(src) / max(len(src), 1), 4))
                        # Stage-0 axis V: per-triple projection tax
                        # = -sum log(alpha) over the triple's steps
                        # (DCCD-inspired voluntariness signal, immune to
                        # constraint inflation -- alpha measured on raw dist)
                        triple_tax = []
                        for (start, end) in fsm.triple_token_ranges:
                            alphas = proc.all_alphas[start:end]
                            if alphas:
                                triple_tax.append(
                                    round(-sum(a for a in alphas
                                               if a > -1e9) /
                                          max(len(alphas), 1), 4))
                            else:
                                triple_tax.append(None)
                        mech = {k: (round(v / proc.metrics["steps"], 4)
                                    if k != "flip" and k != "n_allowed_sum"
                                    and proc.metrics["steps"] else v)
                                for k, v in proc.metrics.items()}
                        mech["avg_allowed"] = round(
                            proc.metrics["n_allowed_sum"] /
                            max(proc.metrics["steps"], 1), 1)
                        mech["forced_closes"] = proc.forced_closes
                        mech["stop_tau"] = args.stop_tau
                        mech["budget_reserve"] = args.budget_reserve
                except Exception as ex:
                    rec = {"doc": idx, "error": f"{type(ex).__name__}: {str(ex)[:200]}",
                           "n_gold": len(gold), "gold": gold}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                    print(f"  [{dataset}/{arm}/doc{idx}] ERROR {type(ex).__name__}",
                          flush=True)
                    continue
                dt = time.perf_counter() - t0
                n_new_tok = int(out.shape[1] - chat.shape[1])
                rec = {
                    "doc": idx, "n_entities": len(entities), "n_gold": len(gold),
                    "gold": gold,
                    "entities": entities,
                    "types": types,
                    "pred_constrained": fsm_triples,
                    "triple_confidences": triple_confs if fsm_triples else None,
                    "triple_conf_sums": triple_conf_sums if fsm_triples else None,
                    "triple_conf_decision": triple_conf_dec if fsm_triples else None,
                    "triple_tax": triple_tax if fsm_triples else None,
                    "fsm_finished": finished,
                    "mechanism": mech,
                    "temperature": args.temperature, "seed": args.seed,
                    "raw_output": raw if arm in ("unconstrained", "prompt-assertion", "few-shot")
                                  else raw[:2000],
                    "gen_tokens": n_new_tok, "wall_s": round(dt, 2),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                n_new += 1
                print(f"  [{dataset}/{arm}/doc{idx}] {n_new_tok}tok "
                      f"{dt:.1f}s gold={len(gold)}", flush=True)
            f.close()
            print(f"[done] {dataset}/{arm}: +{n_new} docs -> {res_path.name}")


if __name__ == "__main__":
    try:
        main()
    finally:
        release_gpu_lock()
