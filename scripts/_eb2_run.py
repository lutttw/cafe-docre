# -*- coding: utf-8 -*-
"""_eb2_run.py -- EB2 换池臂（Llama-3.2-1B 顶替 deepseek-coder）的稳定运行器。
2026-12-21 取代 _eb2_supervisor.sh：那个脚本 (a) 用 PATH 上的 python（3.14，不是 conda 环境）、
(b) 盲目重启——包装脚本缺 import json 导致守卫恒判"中间断行"，它空转了 15 次。

机制（每一条都对应今天实际发生的事故）：
  * 解释器 = 启动本脚本的解释器，且必须是 conda pytorch 环境；子进程一律用 sys.executable，cwd=src。
  * 脱离会话启动（DETACHED_PROCESS | NEW_PROCESS_GROUP，尽力 BREAKAWAY）：本命令返回后继续跑，
    不随工具调用的中断被联杀。
  * 续跑：包装脚本启动前自动修文件末尾半行（run_batch 按 docid 跳过已完成文档）。
  * 自愈但不盲目：子进程退出且**行数无进展**记一振，三振即停该道并写 NEEDS-HUMAN；
    有进展则清零。运行中 60 分钟行数不变视为卡死，杀掉重起（计一振）。
  * 让卡：出现 train_multi.py / run_campaign 进程（ICML 线训练）即停本臂全部子进程，训练结束自动续跑。
  * 显存闸：每道起跑前要求 (总显存 - 已用 - 本轮已启动道数*单道) >= 单道 + 余量；两道起跑间隔 >= STAGGER_S。
  * 防双开：PID 文件 + 已存在本臂包装进程则拒绝启动（run_batch 的 GPU 锁按道名互斥是第二道闸）。
  * 六个视图文件收满后自动跑重评（src/_eb2_reeval.py），写 paper/fact_extra/pool_swap_<batch>.json。

道数（lane = 一个包装进程，写互不相交的文件；不需要合并步骤，生成代码与解码参数不变）：
  1 道：三个视图顺序跑两个数据集           约 16.5 h（串行当量），显存约 4.9 GB
  3 道：每个视图一道（先批 2 后批 3）        最长道 6.5 h 串行当量，显存约 11 GB
  5 道：数据集 x 视图（批 3 三个视图各一道、批 2 的约束一道、批 2 的清单+少样本合一道）
                                            最长道 4.1 h 串行当量，显存约 19 GB
  并行后各道互相拖慢，实际 wall ≈ 串行当量 x 1.0-1.4（受 CPU 侧解码循环与显存带宽限制）。
  6 道约 22.8 GB，离 24.4 GB 上限太近（WDDM 溢出到共享内存会慢一个量级），不提供。

用法（src/ 目录；conda pytorch 解释器；不带 -I）：
  python _eb2_run.py --selftest          续跑守卫自测（CPU，临时目录）
  python _eb2_run.py --lanes N --detach  脱离会话启动
  python _eb2_run.py --status            各文件行数/状态、显卡、是否有训练进程
  python _eb2_run.py --stop              停运行器与子进程（进度保留；下次启动按 docid 续跑）
中途切换道数：--stop 后用新的 --lanes 再 --detach，不丢进度。
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
P2 = HERE.parent
FACT = P2 / "paper" / "fact_extra"
LOGS = P2 / "logs"
STATUS = FACT / "_eb_chain_status.txt"
PIDF = FACT / "_eb2_run.pid"
sys.path.insert(0, str(HERE))
from _eb_watcher_launch import NOWIN, PS_LIST, _pid_alive, gpu_used_mib  # noqa: E402
import _eb_generate_views as W   # noqa: E402  (scan_file / repair_torn_tail；同一份实现)

TAG, MODEL = "Llama-3.2-1B_poolswap", "Llama-3.2-1B"
DATASETS = ("rdhold2", "rdhold3")
EXPECT = {"rdhold2": 100, "rdhold3": 145}
ALL = ("fsm", "prompt-assertion", "few-shot")
LANES = {                     # 每道 = (数据集 或 None=两个都跑, 视图元组)
    1: ((None, ALL),),
    3: ((None, ("fsm",)), (None, ("prompt-assertion",)), (None, ("few-shot",))),
    5: (("rdhold3", ("fsm",)), ("rdhold2", ("fsm",)), ("rdhold3", ("prompt-assertion",)),
        ("rdhold3", ("few-shot",)), ("rdhold2", ("prompt-assertion", "few-shot"))),
}
LANE_MIB = 4000            # 实测单道 3.58 GB（权重 2.5 GB + 上下文/激活），留少量余量
TOTAL_MIB = 24463          # RTX 5090 Laptop 24 GB
RESERVE_MIB = 1500         # 起跑一道后至少还剩这么多（5 道实占约 19.2 GB，余约 5 GB）
STAGGER_S = 120            # 两道起跑间隔：等上一道把模型加载完
POLL_S = 20
HEARTBEAT_S = 300
STALL_S = 3600             # 运行中行数多久不变算卡死
MAX_NO_PROGRESS = 3


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def status(msg):
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(f"step=eb2-generate {msg} ts={now()}\n")


def lane_ds(l):
    return DATASETS if l["ds"] is None else (l["ds"],)


def lane_name(l):
    return f"{l['ds'] or 'both'}:{'+'.join(l['arms'])}"


def lane_files(l):
    return [f"{ds}__{a}.jsonl" for ds in lane_ds(l) for a in l["arms"]]


def rows(l):
    return sum(W.scan_file(W.RESULTS / TAG / f)[0] for f in lane_files(l))


def complete(l):
    for f in lane_files(l):
        g, b, e = W.scan_file(W.RESULTS / TAG / f)
        if g < EXPECT[f.split("__")[0]] or b or e:
            return False
    return True


def ps_procs():
    """全部 python.exe 进程 [(pid, cmd)]；探测失败返回 None。
    字节进、坏字节替换：脱离控制台时 PowerShell 会吐 GBK（命令行含中文路径），text=True 按 UTF-8 解码会炸
    （2026-12-21 运行器首启即崩于此）。匹配只用 ASCII 子串，替换字符无影响。"""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; & '"
                            + str(PS_LIST).replace("'", "''") + "'"],
                           capture_output=True, timeout=60, creationflags=NOWIN)
    except Exception:
        return None
    procs = []
    for line in r.stdout.decode("utf-8", errors="replace").splitlines():
        parts = line.split("\t", 1)
        if len(parts) == 2 and parts[0].strip().isdigit():
            procs.append((int(parts[0].strip()), parts[1].strip()))
    return procs


def wrapper_procs():
    """本臂已在跑的包装进程 [(pid, cmd)]（防双开 / --stop 清残留）；探测失败按无。"""
    return [(p, c) for p, c in (ps_procs() or []) if "_eb_generate_views.py" in c and TAG in c]


def trainers_running():
    """ICML 线训练/编排进程 [(pid, cmd)]（train_multi.py / run_campaign）；探测失败按无，由显存闸兜底。"""
    return [(p, c) for p, c in (ps_procs() or []) if "train_multi.py" in c or "run_campaign" in c]


def kill_tree(pid):
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                   capture_output=True, creationflags=NOWIN)


def check_interpreter():
    exe = Path(sys.executable)
    if "envs" not in exe.parts or "pytorch" not in str(exe):
        sys.exit(f"[eb2-run] 必须用 conda pytorch 环境的解释器启动（当前 {sys.executable}）")


def start_lane(l):
    name = lane_name(l)
    busy_mib = 2000 if len(lane_ds(l)) == 2 and len(l["arms"]) == 3 else 20000   # 并行时各道不得把同道显存当成"卡忙"
    cmd = [sys.executable, "_eb_generate_views.py", "--model", MODEL, "--tag", TAG,
           "--datasets", *lane_ds(l), "--arms", *l["arms"],
           "--prompt-variant", "none", "--wait-gpu", "--busy-mib", str(busy_mib)]
    if len(lane_ds(l)) < 2 or len(l["arms"]) < 3:
        cmd += ["--lock-suffix", "__" + lane_name(l).replace(":", "_").replace("+", "_")]
    log = open(LOGS / f"eb2_lane_{name.replace(':', '_')}.log", "a", encoding="utf-8")
    l["p"] = subprocess.Popen(cmd, cwd=str(HERE), env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                              stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    l.update(state="running", last=rows(l), last_change=time.time())
    status(f"lane {name} start pid={l['p'].pid} rows={l['last']}")


def supervise(n_lanes):
    check_interpreter()
    orphans = wrapper_procs()
    if orphans:
        sys.exit(f"[eb2-run] 本臂已有包装进程在跑 {orphans}；先 --stop")
    PIDF.parent.mkdir(parents=True, exist_ok=True)
    PIDF.write_text(str(os.getpid()), encoding="utf-8")
    lanes = [{"ds": ds, "arms": arms, "p": None, "fails": 0, "state": "pending"} for ds, arms in LANES[n_lanes]]
    for l in lanes:
        l["last"] = rows(l)
    last_start, last_hb, yielding = -10 ** 9, time.time(), False
    status(f"runner-start lanes={n_lanes} pid={os.getpid()} rows={[l['last'] for l in lanes]}")

    while any(l["state"] in ("pending", "running", "waiting") for l in lanes):
        trainers = trainers_running()
        if trainers:
            if not yielding:
                status(f"yield: 训练进程在跑 {[p for p, _ in trainers]}，暂停本臂")
                yielding = True
            for l in lanes:
                if l["p"] is not None:
                    kill_tree(l["p"].pid)
                    l["p"], l["state"] = None, "waiting"
            time.sleep(POLL_S)
            continue
        if yielding:
            status("resume: 训练进程已退出，续跑")
            yielding = False
        budget = TOTAL_MIB - gpu_used_mib()
        for l in lanes:
            if l["state"] in ("complete", "failed"):
                continue
            if l["p"] is not None and l["p"].poll() is not None:
                rc, l["p"] = l["p"].returncode, None
                r = rows(l)
                if complete(l):
                    l["state"] = "complete"
                    status(f"lane {lane_name(l)} complete rows={r}")
                    continue
                if r > l["last"]:
                    l["last"], l["fails"], l["state"] = r, 0, "pending"
                    status(f"lane {lane_name(l)} exited rc={rc} after progress rows={r}; resuming")
                else:
                    l["fails"] += 1
                    l["state"] = "failed" if l["fails"] >= MAX_NO_PROGRESS else "pending"
                    status(f"lane {lane_name(l)} exited rc={rc} NO progress rows={r} "
                           f"strike={l['fails']}/{MAX_NO_PROGRESS}"
                           + (" -> NEEDS-HUMAN" if l["state"] == "failed" else ""))
            if l["state"] == "running" and l["p"] is not None:
                r = rows(l)
                if r > l["last"]:
                    l["last"], l["last_change"] = r, time.time()
                elif time.time() - l["last_change"] > STALL_S:
                    status(f"lane {lane_name(l)} stalled {STALL_S // 60} min; killing")
                    kill_tree(l["p"].pid)
            if l["state"] == "waiting":
                l["state"] = "pending"
            if l["state"] == "pending" and l["p"] is None:
                if budget - LANE_MIB < RESERVE_MIB or time.time() - last_start < STAGGER_S:
                    continue
                start_lane(l)
                budget -= LANE_MIB
                last_start = time.time()
        if time.time() - last_hb > HEARTBEAT_S:
            status(f"heartbeat rows={[rows(l) for l in lanes]} "
                   f"states={[l['state'] for l in lanes]} gpu_used_mib={gpu_used_mib()}")
            last_hb = time.time()
        time.sleep(POLL_S)

    if all(l["state"] == "complete" for l in lanes):
        status("all views complete; running re-evaluation")
        for b in DATASETS:
            with open(LOGS / f"eb2_reeval_{b}.log", "a", encoding="utf-8") as lg:
                rc = subprocess.run([sys.executable, "src/_eb2_reeval.py", "--batch", b], cwd=str(P2),
                                    env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                    stdout=lg, stderr=subprocess.STDOUT,
                                    creationflags=NOWIN).returncode
            status(f"eb2-reeval-{b} rc={rc}")
        status("DONE")
    else:
        status("NEEDS-HUMAN: states=" + str({lane_name(l): l["state"] for l in lanes}))
    PIDF.unlink(missing_ok=True)


def detach(n_lanes):
    check_interpreter()
    if PIDF.exists():
        try:
            if _pid_alive(int(PIDF.read_text().strip())):
                sys.exit(f"[eb2-run] 运行器已在跑（PID {PIDF.read_text().strip()}）；要改道数先 --stop")
        except ValueError:
            pass
    if wrapper_procs():
        sys.exit(f"[eb2-run] 本臂已有包装进程在跑 {wrapper_procs()}；先 --stop")
    LOGS.mkdir(exist_ok=True)
    cmd = [sys.executable, str(HERE / "_eb2_run.py"), "--lanes", str(n_lanes)]
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    with open(LOGS / "eb2_runner.log", "a", encoding="utf-8") as lg:
        try:
            p = subprocess.Popen(cmd, cwd=str(HERE), stdout=lg, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, close_fds=True,
                                 creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
            mode = "detached+breakaway"
        except OSError:
            p = subprocess.Popen(cmd, cwd=str(HERE), stdout=lg, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, close_fds=True, creationflags=flags)
            mode = "detached"
    PIDF.write_text(str(p.pid), encoding="utf-8")
    status(f"detached-launch lanes={n_lanes} runner_pid={p.pid} mode={mode}")
    print(f"runner PID {p.pid} started ({mode}); log: {LOGS / 'eb2_runner.log'}")


def stop():
    n = 0
    if PIDF.exists():
        try:
            pid = int(PIDF.read_text().strip())
            if _pid_alive(pid):
                kill_tree(pid)            # 先停运行器（树杀连带子进程），防止它把道重新拉起
                n += 1
        except ValueError:
            pass
        PIDF.unlink(missing_ok=True)
    time.sleep(2)
    for pid, _ in wrapper_procs():
        kill_tree(pid)
        n += 1
    status(f"runner-stop killed={n}")
    print(f"stopped ({n} process tree(s)); progress kept")


def view():
    alive = PIDF.exists() and _pid_alive(int(PIDF.read_text().strip() or 0))
    print(f"runner: {'PID ' + PIDF.read_text().strip() if alive else 'not running'}")
    for f in lane_files({"ds": None, "arms": ALL}):
        g, b, e = W.scan_file(W.RESULTS / TAG / f)
        print(f"  {f:32s} good {g:3d}/{EXPECT[f.split('__')[0]]:3d}  torn {b}  error {e}")
    print(f"  wrapper procs: {wrapper_procs()}")
    print(f"  gpu used MiB: {gpu_used_mib()} | trainers: {[p for p, _ in trainers_running()]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, choices=(1, 3, 5), default=1)
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(subprocess.run([sys.executable, "_selftest_ebgen.py"], cwd=str(HERE)).returncode)
    if a.status:
        view()
    elif a.stop:
        stop()
    elif a.detach:
        detach(a.lanes)
    else:
        try:
            supervise(a.lanes)
        except SystemExit:
            raise
        except Exception as ex:                      # 运行器自身崩溃也要落到状态文件，不只留在日志里
            PIDF.unlink(missing_ok=True)
            status(f"CRASH {type(ex).__name__}: {str(ex)[:200]} -> NEEDS-HUMAN")
            raise
