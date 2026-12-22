# -*- coding: utf-8 -*-
"""_run_biored_views_v5.py -- BioRED 视图链 v5（单实例锁定版）。

v4 教训（2026-12-20）：两个副本并发跑了 2.5h，互踩日志/状态文件、险些双写 jsonl。
v5 变化：
  ① PID 锁文件：启动前检查，已有实例在跑则直接退出（双开根除）
  ② scan() 按 doc id 去重计数：完成判据=去重后 doc 数≥LIMIT 且 0 坏行 0 错误行
  ③ 单批失败不再 sys.exit 整链：标记 needs-human 后继续跑后续批，最后统一评估并
     报出缺失视图（评估器自身也会报缺失）
  ④ 保留 v4 四层防护：每步 3h 超时 kill+重试 / 并发失败降串行 / 串行失败等 10min
     重试一轮 / eval 缺视图报具体名单
"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
PY = sys.executable
STATUS = P2 / "results" / "_biored_status.json"
LOCK = P2 / "results" / "_biored_v5.lock"
DATASET, LIMIT = "biored", 100
ENV = {**os.environ, "HF_HOME": r"E:\hf_cache", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
STEP_TIMEOUT_S = 3 * 3600  # 3h per step

M = {
    "Falcon3-1B":     ("tiiuae/Falcon3-1B-Instruct", []),
    "Qwen2.5-0.5B":   ("Qwen/Qwen2.5-0.5B-Instruct", []),
    "Qwen2.5-1.5B":   ("Qwen/Qwen2.5-1.5B-Instruct", []),
    "Qwen2.5-7B":     ("Qwen/Qwen2.5-7B-Instruct", []),
    "Gemma3-4b":      ("../models/gemma-3-4b-it", []),
    "Phi-4-mini":     ("microsoft/Phi-4-mini-instruct", ["--no-trust-remote-code"]),
    "Falcon3-7B":     ("tiiuae/Falcon3-7B-Instruct", []),
    "deepseek-coder": ("deepseek-ai/deepseek-coder-6.7b-instruct", []),
}
BATCHES = [
    ["Gemma3-4b"],
    ["Qwen2.5-7B"],
    ["Phi-4-mini"],
    ["Falcon3-7B"],
    ["deepseek-coder"],
]
# 单模型批：两步（fsm / PA+FS）串行跑——同模型双进程并发会加载两份权重
# （7B 级 15GB×2 超显存，WDDM 静默回退慢 10×），单模型批内并发无收益。
ARMS = ("fsm", "prompt-assertion few-shot")

# ---- 单实例锁 ----
def acquire_lock():
    if LOCK.exists():
        try:
            old_pid = int(LOCK.read_text(encoding="utf-8").strip())
        except Exception:
            old_pid = -1
        if old_pid > 0:
            alive = False
            try:
                import psutil
                alive = psutil.pid_exists(old_pid)
            except Exception:
                out = subprocess.run(["tasklist", "/FI", f"PID eq {old_pid}"],
                                     capture_output=True, text=True).stdout
                alive = str(old_pid) in out
            if alive and "python" in subprocess.run(
                    ["tasklist", "/FI", f"PID eq {old_pid}"],
                    capture_output=True, text=True).stdout.lower():
                print(f"LOCK: another instance alive (pid {old_pid}) -- exiting.", flush=True)
                sys.exit(3)
        print(f"LOCK: stale lock pid={old_pid} -- taking over.", flush=True)
    LOCK.write_text(str(os.getpid()), encoding="utf-8")


def wstatus(**kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(kw, ensure_ascii=False, indent=1), encoding="utf-8")


def scan(tag, arm):
    """返回 (去重后完成 doc 数, 坏行数, 错误行数)。"""
    p_ = P2 / "results" / tag / f"{DATASET}__{arm}.jsonl"
    if not p_.exists():
        return 0, 0, 0
    ids, bad, err = set(), 0, 0
    for line in open(p_, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            bad += 1
            continue
        if r.get("error"):
            err += 1
        elif isinstance(r.get("doc"), int):
            ids.add(r["doc"])
        else:
            bad += 1
    return len(ids), bad, err


def step_done(tag, arm):
    g, b, e = scan(tag, arm)
    return g >= LIMIT and b == 0 and e == 0


def model_done(tag):
    return all(step_done(tag, a.split()[0]) for a in ARMS)


def make_cmd(tag, arms_str):
    mid, flags = M[tag]
    cmd = [PY, "-I", "run_batch.py", "--model", mid, "--datasets", DATASET,
           "--arms", *arms_str.split(), "--tag", tag, "--limit", str(LIMIT),
           "--max-new", "3000", "--budget-reserve", "40", *flags, "--allow-zombies"]
    if "few-shot" in arms_str:
        cmd += ["--fewshot-from", "redocred"]
    return cmd


def run_step_with_timeout(tag, arms_str, timeout_s=STEP_TIMEOUT_S):
    if step_done(tag, arms_str.split()[0]) and (len(arms_str.split()) < 2 or step_done(tag, arms_str.split()[1])):
        return True
    cmd = make_cmd(tag, arms_str)
    for attempt in (1, 2):
        label = f"{tag}/{arms_str.split()[0]}"
        print(f"  [{label}] attempt {attempt} {time.strftime('%H:%M:%S')}", flush=True)
        wstatus(state="running", step=label, attempt=attempt)
        proc = subprocess.Popen(cmd, cwd=str(HERE), env=ENV)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            print(f"  [{label}] TIMEOUT {timeout_s}s -- killing", flush=True)
            proc.kill()
            proc.wait()
            rc = 1
        if rc == 0:
            return True
        print(f"  [{label}] rc={rc}", flush=True)
        time.sleep(60)
    return False


def run_batch_concurrent(tags):
    procs = []
    for tag in tags:
        for arms_str in ARMS:
            if step_done(tag, arms_str.split()[0]) and (len(arms_str.split()) < 2 or step_done(tag, arms_str.split()[1])):
                continue
            lbl = f"{tag}/{arms_str.split()[0]}"
            print(f"  launch {lbl}", flush=True)
            procs.append((lbl, tag, arms_str,
                          subprocess.Popen(make_cmd(tag, arms_str), cwd=str(HERE), env=ENV)))
    if not procs:
        return True
    ok = True
    for lbl, tag, arms_str, proc in procs:
        try:
            rc = proc.wait(timeout=STEP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            print(f"  [{lbl}] TIMEOUT -- killing", flush=True)
            proc.kill()
            proc.wait()
            rc = 1
        print(f"  [{lbl}] rc={rc}", flush=True)
        if rc != 0:
            ok = False
    return ok


def run_batch_sequential(tags):
    ok = True
    for tag in tags:
        if model_done(tag):
            continue
        for arms_str in ARMS:
            if not run_step_with_timeout(tag, arms_str):
                ok = False
    return ok


def main():
    acquire_lock()
    failed_batches = []
    for bi, tags in enumerate(BATCHES):
        todo = [t for t in tags if not model_done(t)]
        if not todo:
            print(f"[batch {bi}] all done -- skip", flush=True)
            continue
        wstatus(state="running", batch=bi, models=todo)
        t0 = time.time()
        print(f"[batch {bi}] {tags} (todo={todo}) started {time.strftime('%H:%M:%S')}", flush=True)

        if len(tags) == 1:
            # 单模型批：步间串行（防同模型双份权重同卡）
            ok = run_batch_sequential(todo)
        else:
            ok = run_batch_concurrent(todo)

        if not ok and len(tags) > 1:
            print(f"[batch {bi}] concurrent failed -- falling back to sequential", flush=True)
            wstatus(state="fallback-sequential", batch=bi)
            ok = run_batch_sequential(todo)

        if not ok:
            print(f"[batch {bi}] sequential also failed -- waiting 10 min then retrying once", flush=True)
            wstatus(state="retry-wait", batch=bi)
            time.sleep(600)
            ok = run_batch_sequential(tags)

        el = time.time() - t0
        print(f"[batch {bi}] {'OK' if ok else 'FAIL'} in {el:.0f}s", flush=True)
        if not ok:
            failed_batches.append(bi)
            wstatus(state="batch-failed", batch=bi, reason="all retries exhausted; continuing to next batch")

    if failed_batches:
        print(f"batches failed (continuing to eval on what exists): {failed_batches}", flush=True)

    wstatus(state="scoring")
    rc = subprocess.call([PY, "-I", "eval_biored.py"], cwd=str(HERE), env=ENV)
    wstatus(state="done" if rc == 0 else "needs-human",
            reason=None if rc == 0 else "evaluator rc!=0 (see eval output)",
            failed_batches=failed_batches,
            result="paper/fact_extra/biored_result.json")
    LOCK.unlink(missing_ok=True)
    print("all views + eval finished, rc =", rc, flush=True)


if __name__ == "__main__":
    main()
