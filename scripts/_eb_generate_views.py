# -*- coding: utf-8 -*-
"""_eb_generate_views.py -- EB1 / EB2 换池敏感性臂的视图生成（run_batch.py 的薄包装）。

用途（评审整改，post-hoc / exploratory）：
  EB1: python -I src/_eb_generate_views.py --model Falcon3-1B --tag Falcon3-1B_live \
           --datasets rdhold2 rdhold3 --arms fsm prompt-assertion few-shot \
           --prompt-variant <v1|v2|v3>          （变体来自 eb1_diagnosis.json 的预注册选型）
  EB2: python -I src/_eb_generate_views.py --model Llama-3.2-1B --tag Llama-3.2-1B_poolswap \
           --datasets rdhold2 rdhold3 --arms fsm prompt-assertion few-shot --prompt-variant none

安全边界（硬性）：
  * 只写 results/<tag>/；--tag 若命中任何已注册模型目录名（master_table.py 注册表，
    含 Falcon3-1B / Llama-3.2-1B / deepseek-coder 等）一律拒绝启动 —— 绝不写
    results/<原模型名>/ 的原文件。
  * constrained_generate.py / run_batch.py 带指纹，一律不改。变体提示的注入方式：
    进程内 monkeypatch —— import run_batch 后替换其命名空间里的 build_prompt
    （run_batch 在模块顶层 `from constrained_generate import build_prompt`，替换
    run_batch.build_prompt 即覆盖其全部调用点），变体实现复用
    _eb1_diagnose_falcon.build_prompt_variant（与诊断同一实现）。--prompt-variant
    none 时不做任何替换（EB2 用原提示）。
  * 每臂配置与池内运行逐项一致（run_holdout2_views.py / run_holdout3_views.py 同款）：
      fsm:  --arms fsm --budget-reserve 40
      PA+FS: --arms prompt-assertion few-shot（无 budget-reserve）
      公共: --max-new 3000 --fewshot-from redocred --allow-zombies
            rdhold2 --limit 100 / rdhold3 --limit 145（run_batch 的 --limit 对所有
            数据集一刀切且无按文档数截断，超限会 IndexError，因此按数据集分别发车）
      模型解析：--model 用注册表 tag（或显式模型 id/路径），HF_HOME=E:/hf_cache +
      HF_HUB_OFFLINE=1（与 run_holdout2_views.run() 相同；Gemma 类本地相对路径
      依赖 cwd=src）。

断电续跑语义与 run_batch 相同：输出按 <dataset>__<arm>.jsonl 追加，已写过的文档号
跳过（done-set）；本包装启动前只修文件末尾半行（batch2_common.repair_torn_tail 同
逻辑），失败重试一次（间隔 300 s），仍失败退出码 1。
完成判据与批次驱动一致：每文件完整行数 >= 批量、无半行、无 error 行（scan_file 口径）。

GPU 时与显存纪律（启动前后各跑一次 nvidia-smi --query-gpu=memory.used
--format=csv,noheader 查整机占用，写进日志）：
  EB1  Falcon3-1B   245 篇 x 3 视图：开发集实测 0.25 h / 100 篇（pool_selection_ledger）
                    -> 约 0.6 h，按 1-2 h 预留。
  EB2  Llama-3.2-1B 245 篇 x 3 视图：开发集实测 6.78 h / 100 篇（同上，fsm 2.65 +
                    PA 2.11 + FS 2.01）-> 约 16.6 h，按 16 h 预留（fsm ~6.5 h、
                    PA ~5.2 h、FS ~4.9 h）。
  显存被占（整机 >= --busy-mib，默认 2000）时拒绝发车；--wait-gpu 每 300 s 轮询等待
  （上限 24 h）。单卡 WDDM 机器：一次只跑一个 CUDA 进程（D17）。

运行方式（GPU 任务；手动或由守望器 _eb_watcher_launch.py 发车，守望器会给 --wait-gpu）：
  PYTHONIOENCODING=utf-8 ~/anaconda3/envs/pytorch/python.exe -I src/_eb_generate_views.py ...
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
RESULTS = P2 / "results"

# ---- 环境必须先于 import run_batch（transformers 在 import 时读 HF_HOME/HF_HUB_OFFLINE）----
# 与 run_holdout2_views.run() 同款：强制指定（不是 setdefault），模型离线解析到 E:/hf_cache
os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
except Exception:
    pass

# 模型注册表（master_table.py MODELS + run_holdout2_views.py MODELS8 同源；tag -> (模型id, 附加旗标)）
REGISTRY = {
    "Falcon3-1B": ("tiiuae/Falcon3-1B-Instruct", []),
    "Qwen2.5-0.5B": ("Qwen/Qwen2.5-0.5B-Instruct", []),
    "Qwen2.5-1.5B": ("Qwen/Qwen2.5-1.5B-Instruct", []),
    "Qwen2.5-3B": ("Qwen/Qwen2.5-3B-Instruct", []),
    "Qwen2.5-7B": ("Qwen/Qwen2.5-7B-Instruct", []),
    "Llama-3.2-1B": ("unsloth/Llama-3.2-1B-Instruct", []),
    "Llama-3.2-3B": ("unsloth/Llama-3.2-3B-Instruct", []),
    "Llama-3.1-8B": ("NousResearch/Meta-Llama-3.1-8B-Instruct", []),
    "Gemma3-1b": ("../models/gemma-3-1b-it", []),
    "Gemma3-4b": ("../models/gemma-3-4b-it", []),
    "Phi-4-mini": ("microsoft/Phi-4-mini-instruct", ["--no-trust-remote-code"]),
    "deepseek-coder": ("deepseek-ai/deepseek-coder-6.7b-instruct", []),
    "Falcon3-3B": ("tiiuae/Falcon3-3B-Instruct", []),
    "Falcon3-7B": ("tiiuae/Falcon3-7B-Instruct", []),
    "Qwen3-8B": ("Qwen/Qwen3-8B", []),
    "InternLM3-8B": ("E:/models_ascii/InternLM3-8B-Instruct", []),
    "MiniCPM4-8B": ("OpenBMB/MiniCPM4-8B", []),
    "GLM-4-9B": ("THUDM/glm-4-9b-hf", []),
    "Qwen3.5-9B": ("../models/Qwen3.5-9B", []),
    "Mistral-Nemo": ("mistralai/Mistral-Nemo-Instruct-2407", ["--load-8bit"]),
}
VARIANT_PROMPTS = ("rdhold2", "rdhold3")      # 变体只作用于这两个英文 DOCRED 族数据集
DATASET_LIMITS = {"rdhold2": 100, "rdhold3": 145}
FEWSHOT_FROM = "redocred"                     # 批次 2/3 驱动的固定示例源
MAX_NEW = 3000
GPU_BUSY_MIB = 2000
POLL_S, MAX_WAIT_S = 300, 24 * 3600


def gpu_used_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return max(int(x) for x in out.strip().splitlines() if x.strip().isdigit())
    except Exception:
        return 10 ** 6


def scan_file(path):
    """-> (完整行数, 半行数, 错误行数)；与 batch2_common.scan_file 同口径（只读复制）。"""
    path = Path(path)
    if not path.exists():
        return 0, 0, 0
    good = bad = err = 0
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            bad += 1
            continue
        if isinstance(r, dict) and not r.get("error"):
            good += 1
        elif isinstance(r, dict):
            err += 1
        else:
            bad += 1
    return good, bad, err


def repair_torn_tail(path):
    """只修文件末尾半行（进程被杀时写了一半）；与 batch2_common.repair_torn_tail 同逻辑（只读复制，避免牵连批次状态文件）。"""
    path = Path(path)
    if not path.exists():
        return "ok"
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text:
        return "ok"
    lines = text.split("\n")
    body = lines[:-1] if text.endswith("\n") else lines
    if not body:
        return "ok"
    try:
        json.loads(body[-1])
        return "ok"
    except Exception:
        pass
    try:
        for l in body[:-1]:
            if l.strip():
                json.loads(l)
    except Exception:
        return "middle"                        # 中间半行 -> 人工处理
    path.write_text("\n".join(body[:-1]) + ("\n" if len(body) > 1 else ""),
                    encoding="utf-8")
    return "fixed"


def wait_gpu(label, busy_mib=None):
    busy_mib = GPU_BUSY_MIB if busy_mib is None else busy_mib
    t0 = time.time()
    while True:
        used = gpu_used_mib()
        if used < busy_mib:
            print(f"[gpu] {label}: free (used {used} MiB)", flush=True)
            return True
        if time.time() - t0 > MAX_WAIT_S:
            return False
        print(f"[gpu] {label}: busy (used {used} MiB) -- retry in {POLL_S}s", flush=True)
        time.sleep(POLL_S)


def run_argv(model_id, model_flags, tag, dataset, arms, variant, extra):
    argv = ["run_batch.py", "--model", model_id, "--datasets", dataset,
            "--arms", *arms, "--tag", tag, "--limit", str(DATASET_LIMITS[dataset]),
            "--max-new", str(MAX_NEW), "--fewshot-from", FEWSHOT_FROM,
            *model_flags, *extra, "--allow-zombies"]
    return argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="注册表 tag（如 Falcon3-1B / Llama-3.2-1B）或显式模型 id/路径")
    ap.add_argument("--tag", required=True,
                    help="results/ 下的新目录名（不得命中任何已注册模型目录名）")
    ap.add_argument("--datasets", nargs="+", default=["rdhold2", "rdhold3"],
                    choices=sorted(DATASET_LIMITS))
    ap.add_argument("--arms", nargs="+", default=["fsm", "prompt-assertion", "few-shot"],
                    choices=["fsm", "prompt-assertion", "few-shot"])
    ap.add_argument("--prompt-variant", default="none", choices=["v1", "v2", "v3", "none"],
                    help="EB1 选中变体；EB2 用 none（原提示）")
    ap.add_argument("--wait-gpu", action="store_true", help="显存被占时轮询等待而不是拒绝")
    ap.add_argument("--busy-mib", type=int, default=GPU_BUSY_MIB)
    ap.add_argument("--dry-run", action="store_true", help="只打印计划与当前文件状态")
    ap.add_argument("--lock-suffix", default="",
                    help="GPU 锁名后缀（同一模型按视图分道并行时各道不同；输出目录不变）")
    args = ap.parse_args()

    if args.tag in REGISTRY:
        sys.exit(f"[guard] refusing: --tag {args.tag!r} collides with a registered "
                 f"model directory (results/{args.tag}/ is an existing model's output)")
    if args.prompt_variant != "none" and not (
            set(args.datasets) <= set(VARIANT_PROMPTS)):
        sys.exit("[guard] --prompt-variant is only defined for the DOCRED-family "
                 f"hold-out datasets {VARIANT_PROMPTS}")

    model_id, model_flags = REGISTRY.get(args.model, (args.model, []))
    phases = []
    for ds in args.datasets:
        if "fsm" in args.arms:
            phases.append((f"{args.tag}/{ds}/fsm", model_id, model_flags, ds,
                           ["fsm"], ["--budget-reserve", "40"]))
        rest = [a for a in args.arms if a != "fsm"]
        if rest:
            phases.append((f"{args.tag}/{ds}/{'+'.join(rest)}", model_id, model_flags,
                           ds, rest, []))
    if args.dry_run:
        for label, mid, mf, ds, arms, extra in phases:
            print(f"[dry-run] {label}: run_batch.py --model {mid} --datasets {ds} "
                  f"--arms {' '.join(arms)} --tag {args.tag} "
                  f"--limit {DATASET_LIMITS[ds]} --max-new {MAX_NEW} "
                  f"--fewshot-from {FEWSHOT_FROM} {' '.join(mf)} {' '.join(extra)} "
                  f"--prompt-variant {args.prompt_variant} --allow-zombies", flush=True)
        return 0

    # ---- 进程内 import run_batch，并按需替换其 build_prompt（唯一允许的注入点）----
    import run_batch as RB
    if args.lock_suffix:
        _orig_lock = RB.acquire_gpu_lock
        RB.acquire_gpu_lock = lambda mt: _orig_lock(f"{mt}{args.lock_suffix}")
        print(f"[eb-gen] GPU lock name suffixed in-process: {args.lock_suffix}", flush=True)
    if args.prompt_variant != "none":
        from _eb1_diagnose_falcon import build_prompt_variant
        _orig = RB.build_prompt

        def _patched(text, entities, dataset=None, relations=None,
                     include_relations=False, fmt="v2", draft_triples=None):
            if (dataset in VARIANT_PROMPTS and fmt == "v2" and not draft_triples
                    and include_relations):
                return build_prompt_variant(text, entities, relations,
                                            args.prompt_variant)
            return _orig(text, entities, dataset=dataset, relations=relations,
                         include_relations=include_relations, fmt=fmt,
                         draft_triples=draft_triples)

        RB.build_prompt = _patched
        print(f"[eb-gen] build_prompt patched in-process: variant={args.prompt_variant}",
              flush=True)

    rc = 0
    for label, mid, mf, ds, arms, extra in phases:
        out_dir = RESULTS / args.tag
        paths = [out_dir / f"{ds}__{a}.jsonl" for a in arms]
        for p in paths:
            how = repair_torn_tail(p)
            if how == "middle":
                sys.exit(f"[guard] torn line in the MIDDLE of {p} -- fix by hand "
                         f"(p2ctl.py pause repairs end-of-file tails only)")
            if how == "fixed":
                print(f"[resume] repaired torn tail: {p}", flush=True)
        good, bad, err = zip(*[scan_file(p) for p in paths]) if paths else ((0,), (0,), (0,))
        if all(g >= DATASET_LIMITS[ds] for g in good) and sum(bad) == 0 and sum(err) == 0:
            print(f"[skip] {label}: already complete", flush=True)
            continue
        if not args.wait_gpu:
            used = gpu_used_mib()
            if used >= args.busy_mib:
                sys.exit(f"[gpu] {label}: refusing, {used} MiB used >= {args.busy_mib} "
                         f"(re-run with --wait-gpu to poll)")
        elif not wait_gpu(label, args.busy_mib):
            sys.exit(f"[gpu] {label}: still busy after {MAX_WAIT_S // 3600} h -- giving up")
        print(f"[gpu] pre-flight memory.used = {gpu_used_mib()} MiB ({label})", flush=True)
        attempts = 0
        while True:
            attempts += 1
            RB.sys.argv = run_argv(mid, mf, args.tag, ds, arms, args.prompt_variant, extra)
            print(f"\n===== {label} (attempt {attempts}: "
                  f"{' '.join(RB.sys.argv[1:])}) =====", flush=True)
            t0 = time.time()
            try:
                RB.main()
            except SystemExit as ex:               # 预检/锁拒绝：不重试
                print(f"===== {label}: SystemExit({ex.code}) after "
                      f"{(time.time() - t0) / 60:.1f} min =====", flush=True)
                rc = ex.code if isinstance(ex.code, int) and ex.code else 1
                break
            except Exception as ex:
                print(f"===== {label}: FAILED {type(ex).__name__}: {str(ex)[:300]} "
                      f"after {(time.time() - t0) / 60:.1f} min =====", flush=True)
                for p in paths:
                    repair_torn_tail(p)
                if attempts >= 2:
                    rc = 1
                    break
                print(f"[retry] sleeping 300 s before attempt 2", flush=True)
                time.sleep(300)
                continue
            good, bad, err = zip(*[scan_file(p) for p in paths])
            if (all(g >= DATASET_LIMITS[ds] for g in good) and sum(bad) == 0
                    and sum(err) == 0):
                print(f"===== {label}: complete in {(time.time() - t0) / 60:.1f} min "
                      f"({good}) =====", flush=True)
                break
            if attempts >= 2:
                print(f"===== {label}: INCOMPLETE after 2 attempts "
                      f"(good={good}, bad={bad}, err={err}) =====", flush=True)
                rc = 1
                break
            time.sleep(300)
        print(f"[gpu] post-run memory.used = {gpu_used_mib()} MiB ({label})", flush=True)
        if rc:
            break
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        try:
            import run_batch as RB
            RB.release_gpu_lock()
        except Exception:
            pass
