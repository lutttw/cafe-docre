# -*- coding: utf-8 -*-
"""scierc_common.py -- SciERC 迁移线（修正案 E 修订稿）各驱动、评估与控制器共用的东西

与批次 2 的关系：通用函数直接从 batch2_common 复用（进程启动标志、显卡读数、半行修复、文件扫描等）；这里只放 SciERC 线
自己的常量、路径与指纹。批次 2 的文件与脚本一律不改（它们对应的管线文件已冻结在 src/_frozen_batch2_pipeline_20261207/）。
"""
import hashlib
import json
import time
from pathlib import Path

import batch2_common as B

P2, RESULTS, NOWIN = B.P2, B.RESULTS, B.NOWIN
now, read_json, child_io = B.now, B.read_json, B.child_io
gpu_used_mib, repair_torn_tail, scan_file, vram_gb = B.gpu_used_mib, B.repair_torn_tail, B.scan_file, B.vram_gb
GPU_FREE_MIB = B.GPU_FREE_MIB          # 显卡总占用低于它才算空闲（ICML 的常驻扫描约 0 MiB 会一直登记为显卡进程）

TEST, DEV, TRAIN = "scierc2", "sciercdev", "scierctrain"
FEWSHOT_FROM = TRAIN                   # few-shot 示例永远取自训练集（run_batch --fewshot-from scierctrain）
LIMIT, REF_DOCS = 100, 20              # 测试集 100 篇；参考集 = 验证集第 0–19 篇
ARMS = ("fsm", "prompt-assertion", "few-shot")
# 与批次 2 完全相同的 8 个模型（同样的 checkpoint id、同样的加载参数）
MODELS8 = [
    ("Falcon3-1B", "tiiuae/Falcon3-1B-Instruct", []),
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", []),
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", []),
    ("Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", []),
    ("Gemma3-4b", "../models/gemma-3-4b-it", []),
    ("Phi-4-mini", "microsoft/Phi-4-mini-instruct", ["--no-trust-remote-code"]),
    ("Falcon3-7B", "tiiuae/Falcon3-7B-Instruct", []),
    ("deepseek-coder", "deepseek-ai/deepseek-coder-6.7b-instruct", []),
]
SMALL = ("Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B")      # B 道（小模型）；其余为 A 道
NEED_GB = {"Falcon3-1B": 3.0, "Qwen2.5-0.5B": 3.0, "Qwen2.5-1.5B": 4.0, "Qwen2.5-7B": 18.0, "Gemma3-4b": 10.0,
           "Phi-4-mini": 9.0, "Falcon3-7B": 17.0, "deepseek-coder": 16.0}
SMOKE_MODEL = "Qwen2.5-7B"

CHECKPOINT = RESULTS / "_scierc_checkpoint.json"
GATE = RESULTS / "_smoke_scierc_gate.json"
CHAIN_STATUS = RESULTS / "_scierc_chain_status.json"
VIEWS_STATUS = RESULTS / "_scierc_views_status.json"
SMOKE_STATUS = RESULTS / "_scierc_smoke_status.json"
LANE_B_STATUS = RESULTS / "_scierc_laneB_status.json"
SELFCHECK = RESULTS / "_scierc_selfcheck.json"
PROMPT_DUMP = RESULTS / "_prompt_dump_scierc"
CALIBRATION = P2 / "paper" / "fact_extra" / "scierc_calibration.json"
COMPONENTS = P2 / "paper" / "fact_extra" / "scierc_components.json"
RESULT_FILE = P2 / "paper" / "fact_extra" / "scierc_holdout_result.json"

# 决定生成结果与计分输入的文件：生成脚本、提示构造、约束解码、解析器、三个数据文件、schema。放行标记与保存点记录它们的指纹。
PIPELINE_FILES = (
    "src/run_batch.py",
    "src/constrained_generate.py",
    "src/trie_constrained.py",
    "src/evaluate.py",
    "data/scierc/dl/train_sciercd_C.json",
    "data/scierc/dl/dev_sciercd_C.json",
    "data/scierc/dl/test_sciercd_C.json",
    "data/schema/scierc_schema.json",
)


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


def gate_marker():
    return read_json(GATE)


def marker_valid(marker=None):
    """冒烟放行标记有效 = 已通过，且标记里记的那组文件指纹与现在完全一致"""
    m = gate_marker() if marker is None else marker
    return bool(m and m.get("passed") and not hash_differences(m.get("code_sha256")))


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


def ref_tag(tag):
    """参考集（验证集第 0–19 篇）输出的目录名：与测试集输出分开放，永不进入测试集计分"""
    return f"{tag}_sciercref"


def view_file(tag, arm, dataset=TEST):
    return RESULTS / tag / f"{dataset}__{arm}.jsonl"


def progress():
    """-> {'test_rows', 'test_complete', 'ref_rows', 'ref_complete', 'files': {(tag, arm, 'test'|'ref'): 完整行数}}"""
    files, t_rows, r_rows, t_c, r_c = {}, 0, 0, 0, 0
    for tag, _, _ in MODELS8:
        for arm in ARMS:
            g, bad, err = scan_file(view_file(tag, arm, TEST))
            files[(tag, arm, "test")] = g
            t_rows += g
            t_c += g >= LIMIT and bad == 0 and err == 0
            g, bad, err = scan_file(view_file(ref_tag(tag), arm, DEV))
            files[(tag, arm, "ref")] = g
            r_rows += g
            r_c += g >= REF_DOCS and bad == 0 and err == 0
    return {"test_rows": t_rows, "test_complete": t_c, "ref_rows": r_rows, "ref_complete": r_c, "files": files}


def calibration():
    return read_json(CALIBRATION) or {}


def a_recal():
    return float(calibration()["recalibration"]["a_recal"])


def b1prime_threshold():
    return float(calibration()["B1prime"]["threshold"])
