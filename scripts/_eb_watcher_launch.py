# -*- coding: utf-8 -*-
"""_eb_watcher_launch.py -- EB1/EB2 换池敏感性臂的守望发车器（评审整改，post-hoc）。

═══════════════════════════════════════════════════════════════════════════════
本脚本【不要由 ZCode/代理自动执行】——只交付脚本。由作者在终端手动放车：
  PYTHONIOENCODING=utf-8 ~/anaconda3/envs/pytorch/python.exe -I src/_eb_watcher_launch.py
（前台运行即可；后台放车请照 p2ctl.py 的惯例脱离终端。--dry-run 打印步骤计划。）

功能：
  * 每 60 秒轮询，判卡条件（两个都满足才发下一步）：
      (a) nvidia-smi --query-gpu=memory.used --format=csv,noheader 整机占用 < 2000 MiB
          （不用 --query-compute-apps：WDDM 桌面机下它恒返回 [N/A]，是项目已知教训，
          故查整机 memory.used）；
      (b) 没有 python 进程的命令行含 train_multi.py 或 run_campaign
          （用项目现成的 src/_ps_all_python.ps1 枚举 python.exe 命令行）。
    查询失败时按“忙”处理（与 batch2_common.gpu_used_mib 同约定）。
  * 条件满足即按顺序发车（每步一个子进程，串行；步间重新过判卡）：
      1. eb1-diagnose   src/_eb1_diagnose_falcon.py        （GPU，<=6 h；eb1_diagnosis.json
         已存在则跳过）
      2. 等 60 s 后内部读诊断结果，按预注册规则（与诊断脚本头部同一规则）选变体；
         无达标变体 -> 写 paper/fact_extra/eb1_aborted.json，EB1 生成/重评全部跳过
      3. eb1-generate   src/_eb_generate_views.py --model Falcon3-1B
         --tag Falcon3-1B_live --datasets rdhold2 rdhold3 --arms fsm prompt-assertion
         few-shot --prompt-variant <选中> --wait-gpu        （GPU，<=6 h）
      4. eb1-reeval-rdhold2 / 5. eb1-reeval-rdhold3
         src/_eb1_reeval.py --batch <b>                     （CPU，<=6 h；结果文件已存在则跳过）
      6. eb2-generate   src/_eb_generate_views.py --model Llama-3.2-1B
         --tag Llama-3.2-1B_poolswap --datasets rdhold2 rdhold3 --arms fsm
         prompt-assertion few-shot --prompt-variant none --wait-gpu  （GPU，<=24 h）
      7. eb2-reeval-rdhold2 / 8. eb2-reeval-rdhold3
         src/_eb2_reeval.py --batch <b>                     （CPU，<=6 h）
  * 每步写状态行到 paper/fact_extra/_eb_chain_status.txt（纯文本追加）：
      step=<name> start ts=...      step=<name> done rc=0 ts=...
      step=<name> failed rc=<n> ts=...    step=<name> timeout ts=...
      step=<name> skipped reason=<...> ts=...
  * 超时防护：单步 >6 h 视为失败，写状态并继续下一步（EB2 生成给 24 h）。
    超时/失败后继续链上后面的步骤（run_batch 按文档续跑，人工可随时接手）。
  * PID 锁文件 paper/fact_extra/_eb_watcher.pid 防双开：锁在且持有者存活则直接退出
    （Windows 安全探活用 OpenProcess，os.kill(pid,0) 在 Windows 会终止进程——
    run_batch._pid_alive 同款）。
  * 环境与解释器：默认 ~/anaconda3/envs/pytorch/python.exe（--python 可覆盖）；
    子进程环境 HF_HOME=E:/hf_cache、HF_HUB_OFFLINE=1、PYTHONIOENCODING=utf-8，
    CREATE_NO_WINDOW（脱离终端时防“关窗口杀进程”事故）。重评脚本按
    validate_holdout.py 的约定不带 -I（numpy 在用户 site-packages）。
  * EB1 中止后的语义：eb1_aborted.json 落盘后，重开守望器会跳过全部 EB1 步，
    只跑 EB2。
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
FACT = P2 / "paper" / "fact_extra"
STATUS_FILE = FACT / "_eb_chain_status.txt"
LOCK_FILE = FACT / "_eb_watcher.pid"
DIAGNOSIS = FACT / "eb1_diagnosis.json"
EB1_ABORTED = FACT / "eb1_aborted.json"
LIVE8 = {b: FACT / f"pool_live8_{b}.json" for b in ("rdhold2", "rdhold3")}
POOLSWAP = {b: FACT / f"pool_swap_{b}.json" for b in ("rdhold2", "rdhold3")}
PS_LIST = HERE / "_ps_all_python.ps1"          # 项目现成的 python 进程枚举器
GPU_BUSY_MIB = 2000
POLL_S = 60
DEFAULT_TIMEOUT_H = 6
EB2_TIMEOUT_H = 24
NOWIN = subprocess.CREATE_NO_WINDOW
ENV = dict(os.environ, HF_HOME=r"E:\hf_cache", HF_HUB_OFFLINE="1",
           PYTHONIOENCODING="utf-8")
RULE_TEXT = ("pre-registered: among v1/v2/v3 pick the variant with the highest "
             "non-empty-doc rate whose micro precision >= 0.5 * pool_liveness "
             "dev reference P; tie-break non-empty desc, precision desc, v1<v2<v3; "
             "zero-non-empty variants never qualify; none -> EB1 aborts")
CANDIDATES = ("v1", "v2", "v3")
VARIANT_HOLDER = {"variant": None}    # eb1-select 之后填选中的变体（None = EB1 中止）


def ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def status(msg):
    """状态行（纯文本追加，如 step=eb1-diagnose done rc=0 ts=...）"""
    with open(STATUS_FILE, "a", encoding="utf-8") as f:
        f.write(f"{msg} ts={ts()}\n")
    print(f"[watcher] {msg}", flush=True)


def log(msg):
    print(f"[watcher] {msg}", flush=True)


# ------------------------------------------------------------------ 防双开
def _pid_alive(pid):
    """Windows 安全探活（os.kill(pid,0) 在 Windows 会终止进程；run_batch 同款）。"""
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if h:
        k32.CloseHandle(h)
        return True
    return False


def acquire_lock():
    if LOCK_FILE.exists():
        try:
            holder = int(LOCK_FILE.read_text().strip())
            if _pid_alive(holder):
                sys.exit(f"[watcher] already running as PID {holder} "
                         f"({LOCK_FILE}); refusing double launch")
        except ValueError:
            pass                              # 锁损坏 -> 重占
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOCK_FILE.write_text(str(os.getpid()), encoding="utf-8")


def release_lock():
    try:
        if LOCK_FILE.exists() and LOCK_FILE.read_text().strip() == str(os.getpid()):
            LOCK_FILE.unlink()
    except OSError:
        pass


# ------------------------------------------------------------------ 判卡条件
def gpu_used_mib():
    """整机 memory.used（MiB）；查询失败按忙处理（10**6）。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, creationflags=NOWIN).stdout
        vals = [int(x) for x in out.strip().splitlines() if x.strip().isdigit()]
        return max(vals) if vals else 10 ** 6
    except Exception as ex:
        log(f"nvidia-smi probe failed ({type(ex).__name__}); treating GPU as busy")
        return 10 ** 6


def busy_trainers():
    """python 进程中命令行含 train_multi.py 或 run_campaign 的（训练/ campaign 优先）。"""
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", str(PS_LIST)],
            capture_output=True, text=True, timeout=60, creationflags=NOWIN)
        hits = []
        for line in r.stdout.splitlines():
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            pid_s, cmd = parts[0].strip(), parts[1]
            if not pid_s.isdigit():
                continue
            if "train_multi.py" in cmd or "run_campaign" in cmd:
                hits.append((int(pid_s), cmd.strip()[:160]))
        return hits
    except Exception as ex:
        log(f"process probe failed ({type(ex).__name__}); assuming no trainer "
            "(GPU-memory check remains the hard gate)")
        return []


# 2026-12-21 教训：链式训练的换挡间隙也能通过单次判卡（曾 27 秒"诊断"误判 EB1 中止）——
# GPU 步要求连续 _IDLE_STREAK_NEED 次 card_ready 通过（每轮询一次 +1，任何失败清零）才发车。
_IDLE_STREAK_NEED = 3
_idle_streak = 0


def card_ready(need_gpu):
    global _idle_streak
    trainers = busy_trainers()
    if trainers:
        for pid, cmd in trainers:
            log(f"trainer/campaign process holds the machine: PID {pid} {cmd}")
        _idle_streak = 0
        return False
    if need_gpu:
        used = gpu_used_mib()
        if used >= GPU_BUSY_MIB:
            log(f"GPU busy: {used} MiB used >= {GPU_BUSY_MIB} MiB")
            _idle_streak = 0
            return False
        log(f"GPU free: {used} MiB used ({_idle_streak + 1}/{_IDLE_STREAK_NEED} sustained)")
        _idle_streak += 1
        if _idle_streak < _IDLE_STREAK_NEED:
            return False
    else:
        _idle_streak = 0
    return True


# ------------------------------------------------------------------ EB1 选型（预注册规则，与诊断脚本同款）
def select_variant(diag):
    ref_p = float(diag.get("dev_reference", {}).get("pool_liveness_fsm_dev_vs_gold_P", 0.0))
    threshold = 0.5 * ref_p
    variants = diag.get("variants", {})
    qualified = []
    for v in CANDIDATES:
        cell = variants.get(v) or {}
        ne = cell.get("nonempty_docs", 0)
        p = (cell.get("micro") or {}).get("P", 0.0)
        if ne >= 1 and p >= threshold:
            qualified.append((-ne, -p, CANDIDATES.index(v), v))
    if not qualified:
        return None, ref_p, threshold
    qualified.sort()
    return qualified[0][3], ref_p, threshold


def run_select_step(python):
    """等 60 s 读诊断结果 -> 选变体；无达标变体写 eb1_aborted.json。"""
    time.sleep(60)                              # 等诊断文件落盘/缓冲刷新
    if not DIAGNOSIS.exists():
        status("step=eb1-select failed reason=diagnosis-file-missing")
        EB1_ABORTED.write_text(json.dumps(
            {"reason": f"{DIAGNOSIS} not found after eb1-diagnose", "ts": ts()},
            ensure_ascii=False, indent=1), encoding="utf-8")
        status("step=eb1-select aborted reason=no-diagnosis")
        return None
    diag = json.load(open(DIAGNOSIS, encoding="utf-8"))
    chosen, ref_p, threshold = select_variant(diag)
    log(f"eb1-select: dev ref P={ref_p:.4f}, threshold={threshold:.4f}, "
        f"qualifying={diag.get('selection', {}).get('qualifying')}, chosen={chosen}")
    if chosen is None:
        EB1_ABORTED.write_text(json.dumps(
            {"reason": "no qualifying prompt variant (pre-registered rule)",
             "rule": RULE_TEXT, "dev_reference_P": ref_p,
             "threshold": threshold, "diagnosis": str(DIAGNOSIS), "ts": ts()},
            ensure_ascii=False, indent=1), encoding="utf-8")
        status("step=eb1-select aborted reason=no-qualifying-variant -> EB1 aborted")
        return None
    status(f"step=eb1-select done chosen={chosen} rule-quality preregistered")
    return chosen


# ------------------------------------------------------------------ 步骤定义
def build_steps(python, variant_holder):
    """variant_holder: dict，eb1-select 之后填 'variant'（None = EB1 中止）。"""
    steps = []

    def eb1_skipped():
        return EB1_ABORTED.exists() or variant_holder.get("variant") is None

    steps.append(dict(
        name="eb1-diagnose", gpu=True, timeout_h=DEFAULT_TIMEOUT_H,
        skip=lambda: DIAGNOSIS.exists(),
        skip_reason="eb1_diagnosis.json already exists",
        cmd=[python, "-I", "src/_eb1_diagnose_falcon.py"]))
    steps.append(dict(
        name="eb1-select", internal=True))
    steps.append(dict(
        name="eb1-generate", gpu=True, timeout_h=DEFAULT_TIMEOUT_H,
        skip=eb1_skipped,
        skip_reason="EB1 aborted (no qualifying variant)",
        cmd=lambda: [python, "-I", "src/_eb_generate_views.py",
                     "--model", "Falcon3-1B", "--tag", "Falcon3-1B_live",
                     "--datasets", "rdhold2", "rdhold3",
                     "--arms", "fsm", "prompt-assertion", "few-shot",
                     "--prompt-variant", variant_holder.get("variant") or "none",
                     "--wait-gpu"]))
    for b in ("rdhold2", "rdhold3"):
        steps.append(dict(
            name=f"eb1-reeval-{b}", gpu=False, timeout_h=DEFAULT_TIMEOUT_H,
            skip=lambda b=b: LIVE8[b].exists(),
            skip_reason=f"{LIVE8[b].name} already exists",
            cmd=[python, "src/_eb1_reeval.py", "--batch", b]))
    steps.append(dict(
        name="eb2-generate", gpu=True, timeout_h=EB2_TIMEOUT_H,
        skip=lambda: False,
        cmd=[python, "-I", "src/_eb_generate_views.py",
             "--model", "Llama-3.2-1B", "--tag", "Llama-3.2-1B_poolswap",
             "--datasets", "rdhold2", "rdhold3",
             "--arms", "fsm", "prompt-assertion", "few-shot",
             "--prompt-variant", "none", "--wait-gpu"]))
    for b in ("rdhold2", "rdhold3"):
        steps.append(dict(
            name=f"eb2-reeval-{b}", gpu=False, timeout_h=DEFAULT_TIMEOUT_H,
            skip=lambda b=b: POOLSWAP[b].exists(),
            skip_reason=f"{POOLSWAP[b].name} already exists",
            cmd=[python, "src/_eb2_reeval.py", "--batch", b]))
    return steps


def run_step(st):
    """发一个子进程步骤；返回 rc 整数 / 'timeout' / 'error'。"""
    cmd = st["cmd"]() if callable(st.get("cmd")) else st["cmd"]
    timeout_s = st["timeout_h"] * 3600
    status(f"step={st['name']} start")
    try:
        r = subprocess.run(cmd, cwd=str(P2), env=ENV, creationflags=NOWIN,
                           timeout=timeout_s)
        return r.returncode
    except subprocess.TimeoutExpired:
        return "timeout"
    except Exception as ex:
        log(f"step {st['name']}: launcher error {type(ex).__name__}: {ex}")
        return "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=None,
                    help="发车用的解释器（默认 ~/anaconda3/envs/pytorch/python.exe）")
    ap.add_argument("--dry-run", action="store_true", help="打印步骤计划后退出")
    args = ap.parse_args()

    python = args.python or str(Path.home() / "anaconda3" / "envs" / "pytorch" / "python.exe")
    if not Path(python).exists():
        sys.exit(f"[watcher] interpreter not found: {python} (--python to override)")
    steps = build_steps(python, VARIANT_HOLDER)
    if args.dry_run:
        for st in steps:
            cmd = st["cmd"]() if callable(st.get("cmd")) else st.get("cmd")
            print(f"[dry-run] {st['name']}: gpu={st.get('gpu')} "
                  f"timeout={st.get('timeout_h')}h cmd={' '.join(cmd) if cmd else '(internal)'}")
        return 0

    acquire_lock()
    log(f"watcher PID {os.getpid()}; status file {STATUS_FILE}")
    status("watcher=start")
    try:
        pending = [st for st in steps]
        while pending:
            st = pending[0]
            if st.get("internal"):                      # eb1-select：本地执行
                v = run_select_step(python)
                VARIANT_HOLDER["variant"] = v
                pending.pop(0)
                continue
            if st.get("skip", lambda: False)():
                status(f"step={st['name']} skipped reason={st.get('skip_reason', 'done')}")
                pending.pop(0)
                continue
            if not card_ready(bool(st.get("gpu"))):
                log(f"waiting {POLL_S}s before retrying step {st['name']}")
                time.sleep(POLL_S)
                continue
            rc = run_step(st)
            if rc == "timeout":
                status(f"step={st['name']} timeout after {st['timeout_h']}h")
            elif rc == "error":
                status(f"step={st['name']} failed reason=launcher-error")
            elif rc == 0:
                status(f"step={st['name']} done rc=0")
            elif rc == 3 and st["name"] == "eb1-diagnose":
                # 诊断脚本约定：rc=3 = 诊断已写盘但无达标变体（eb1-select 随后写中止文件）
                status(f"step={st['name']} done rc=3 note=no-qualifying-variant")
            else:
                status(f"step={st['name']} failed rc={rc}")
            pending.pop(0)
            if st["name"] == "eb1-diagnose":
                time.sleep(60)                          # 等诊断文件稳定再读
        aborted = EB1_ABORTED.exists()
        missing = [n for n, p in (("pool_live8_rdhold2", LIVE8["rdhold2"]),
                                  ("pool_live8_rdhold3", LIVE8["rdhold3"]),
                                  ("pool_swap_rdhold2", POOLSWAP["rdhold2"]),
                                  ("pool_swap_rdhold3", POOLSWAP["rdhold3"]))
                  if not (p.exists() or (n.startswith("pool_live8") and aborted))]
        if missing:
            status(f"watcher=done incomplete missing={';'.join(missing)}")
        else:
            status("watcher=done")
    finally:
        status("watcher=exit")
        release_lock()
    return 0


if __name__ == "__main__":
    sys.exit(main())

