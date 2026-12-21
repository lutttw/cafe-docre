# -*- coding: utf-8 -*-
"""batch2_common.py -- 批次 2 各驱动与控制器 p2ctl.py 共用的东西（放在一处，避免各写一版对不上）

内容：
  * code_hashes() / hash_differences() / marker_valid()  -- 代码指纹；冒烟放行标记与之绑定
  * 保存点：CHECKPOINT（results/_batch2_checkpoint.json）。链条与视图驱动在每个阶段/步骤切换时写入；
    p2ctl.py start 据此报告“从哪个保存点恢复”，pause 据此记录“停在哪”。
  * progress() / dev_hours_remaining() -- 24 个输出文件的进度与剩余时间估计
  * NOWIN -- 子进程启动标志：本链脱离终端运行（没有控制台），任何子进程都必须带 CREATE_NO_WINDOW，
    否则 Windows 会给它新开一个可见的控制台窗口，窗口被关掉进程就死（2026-12-01 事故）。
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

P2 = Path(__file__).resolve().parent.parent
RESULTS = P2 / "results"
NOWIN = subprocess.CREATE_NO_WINDOW

DATASET = "rdhold2"
MODELS8 = ["Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini",
           "Falcon3-7B", "deepseek-coder"]
ARMS = ("fsm", "prompt-assertion", "few-shot")
LIMIT = 100

CHECKPOINT = RESULTS / "_batch2_checkpoint.json"
GATE = RESULTS / "_smoke2_gate.json"
R1_RECORD = RESULTS / "_r1_repro_record.json"
CHAIN_STATUS = RESULTS / "_batch2_chain_status.json"
VIEWS_STATUS = RESULTS / "_holdout2_status.json"
SMOKE_STATUS = RESULTS / "_smoke2_status.json"

# 决定生成结果的文件：生成脚本、提示构造、约束解码、解析器、两个数据文件、两个 schema 文件
PIPELINE_FILES = (
    "src/run_batch.py",
    "src/constrained_generate.py",
    "src/trie_constrained.py",
    "src/evaluate.py",
    "data/rdhold/val200up_official.json",
    "data/rdhold/smoke100_119_official.json",
    "data/schema/redocred_schema.json",
    "data/schema/docred_rel_labels.json",
)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def code_hashes():
    out = {}
    for rel in PIPELINE_FILES:
        p = P2 / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "MISSING"
    return out


def hash_differences(recorded):
    """-> 指纹不一致的文件列表（空 = 一致）"""
    cur = code_hashes()
    return [rel for rel in PIPELINE_FILES if (recorded or {}).get(rel) != cur[rel]]


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def child_io():
    """启动子进程时的 stdout/stderr 参数。本进程的输出若是文件（脱离终端运行时重定向到日志），必须显式传给子进程：
    实验（src/_t_logtest.py）表明，用 CREATE_NO_WINDOW 启动的子进程靠“继承”拿不到这个句柄，它和它再启动的孙进程的
    打印都会丢——2026-12-05 链条首次启动时 R1 被预检拒绝，报错就这样丢了。本进程的输出是终端时照常继承。"""
    try:
        if sys.stdout is not None and not sys.stdout.isatty() and sys.stdout.fileno() >= 0:
            return {"stdout": sys.stdout, "stderr": subprocess.STDOUT}
    except Exception:
        pass
    return {}


def gpu_used_mib():
    """显卡总占用（MiB）；查不到时返回一个很大的数（当作忙）"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, creationflags=NOWIN).stdout
        return max(int(x) for x in out.strip().splitlines() if x.strip().isdigit())
    except Exception as e:
        print(f"[gpu] query failed ({type(e).__name__}); treating as busy", flush=True)
        return 10 ** 6


# 启动一步的显存门槛。run_batch 的 D17 预检是“显卡上只要有别的 python 进程就拒绝启动”，本意是防两个 CUDA 加载把显存
# 耗尽、防僵尸上下文。2026-12-05 起 ICML 的常驻小模型扫描（两个 train.py，约 0 MiB）会一直登记为显卡计算进程，
# 该预检在本机将永远拒绝。于是由驱动在每一步启动前量显存：总占用低于这个门槛才启动该步，并附带 --allow-zombies
# 跳过“进程计数”那一条。显存余量这一预检本意得以保留；别人的进程一律不碰。
GPU_FREE_MIB = 4000


def repair_torn_tail(path):
    """只修“文件末尾的半行”（子进程被结束时写了一半）：删掉它，续跑时该文档会重新生成。
    半行在文件中间则不动。-> 'fixed' / 'ok' / 'middle'"""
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
        return "middle"
    path.write_text("\n".join(body[:-1]) + ("\n" if len(body) > 1 else ""), encoding="utf-8")
    return "fixed"


def vram_gb():
    """-> (total_GB, used_GB)；查不到返回 (None, None)"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, creationflags=NOWIN).stdout
        t, u = [int(x) for x in out.strip().splitlines()[0].split(",")]
        return t / 1024, u / 1024
    except Exception:
        return None, None


def gate_marker():
    return read_json(GATE)


def marker_valid(marker=None):
    """冒烟放行标记有效 = 已通过，且标记里记的那组文件指纹与现在完全一致"""
    m = gate_marker() if marker is None else marker
    return bool(m and m.get("passed") and not hash_differences(m.get("code_sha256")))


def record_valid(record):
    """R1 复现记录有效 = 已通过，且指纹与现在一致"""
    return bool(record and record.get("passed") and not hash_differences(record.get("code_sha256")))


def write_checkpoint(event=None, **fields):
    """保存点（读-改-写，原子替换）。fields 覆盖对应键；event 追加进 history（保留最近 80 条）。"""
    cp = read_json(CHECKPOINT) or {}
    for k, v in fields.items():
        if v is not None:
            cp[k] = v
    if event:
        hist = cp.get("history", [])
        hist.append({"time": now(), "event": event})
        cp["history"] = hist[-80:]
    cp["updated"] = now()
    tmp = CHECKPOINT.with_suffix(".tmp")
    tmp.write_text(json.dumps(cp, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(CHECKPOINT)


def view_file(tag, arm):
    return RESULTS / tag / f"{DATASET}__{arm}.jsonl"


def scan_file(path):
    """-> (完整行数, 无法解析的行数, 错误行数)；无法解析的行只可能出现在文件末尾（进程被杀时写了半行）"""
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


def progress():
    """-> {'rows': 总完整行, 'complete': 完成的文件数, 'files': {(模型, 视图): 完整行数}}"""
    files, rows, complete = {}, 0, 0
    for m in MODELS8:
        for a in ARMS:
            good, bad, err = scan_file(view_file(m, a))
            files[(m, a)] = good
            rows += good
            complete += good >= LIMIT and bad == 0 and err == 0
    return {"rows": rows, "complete": complete, "files": files}


_DEV_HOURS = {}


def dev_hours(m, a):
    """该模型该视图在开发集 100 篇上的生成时间（小时，按行内 wall_s）——用来估计剩余时间"""
    if (m, a) not in _DEV_HOURS:
        p = RESULTS / m / f"redocred__{a}.jsonl"
        s = 0.0
        if p.exists():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if not r.get("error") and r.get("wall_s") is not None:
                        s += r["wall_s"]
        _DEV_HOURS[(m, a)] = s / 3600
    return _DEV_HOURS[(m, a)]


def dev_hours_remaining(prog=None):
    """-> (剩余小时估计, 总小时) —— 未完成的文件按“开发集时间 x 未完成比例”累加"""
    prog = prog or progress()
    total = rem = 0.0
    for (m, a), good in prog["files"].items():
        h = dev_hours(m, a)
        total += h
        rem += h * max(0.0, 1.0 - good / LIMIT)
    return rem, total


def observed_ratio(prog=None):
    """本次运行的实测速度相对开发集基准的比值（按已完成的开发集小时加权）。
    分子 = 24 个输出文件里各行 wall_s 之和；分母 = 这些文档在开发集基准里的时间（未完成的文件按比例折算）。
    返回 (比值, 已覆盖的开发集小时)；尚无数据时返回 (None, 0.0)。"""
    prog = prog or progress()
    run_s = base_h = 0.0
    for (m, a), good in prog["files"].items():
        if good <= 0:
            continue
        p = view_file(m, a)
        for line in open(p, encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if isinstance(r, dict) and not r.get("error") and r.get("wall_s") is not None:
                run_s += r["wall_s"]
        base_h += dev_hours(m, a) * good / LIMIT
    return (run_s / 3600 / base_h if base_h > 0.02 else None), base_h


def eta_hours(prog=None):
    """-> (剩余小时的自适应估计, 按开发集基准的剩余小时, 实测速度比值, 比值所依据的开发集小时)
    自适应估计 = 开发集基准剩余时间 x 实测比值（实测值缺失时退回基准）。并跑期间主链会被拉慢，比值里包含这部分。"""
    prog = prog or progress()
    rem, total = dev_hours_remaining(prog)
    ratio, base_h = observed_ratio(prog)
    adaptive = rem * ratio if ratio else rem
    return adaptive, rem, ratio, base_h
