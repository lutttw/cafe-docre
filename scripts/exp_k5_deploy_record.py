# -*- coding: utf-8 -*-
r"""exp_k5_deploy_record.py -- KBS 第五轮评审 R8/R14（方法学席 W7）+ R3（logs 缺口）：部署形态的过程记录
（post hoc，零 GPU；2026-12-22）。① 预测实体清单两份文件的 sha256 与 mtime（机器时间戳，证明前半清单生成
远早于任何部署视图）；② 部署计分运行日志：在私有副本上重跑 _eval_pred41 --full100（冒烟已证确定性），
stdout 存为日志文件，输出与已入稿工件逐位比对。**不改写任何已入稿文件。**
输出 paper/fact_extra/deployment_freeze_record.json + logs 候选 deploy_scoring_20261222.log
Run: python src/exp_k5_deploy_record.py   （pytorch 环境）"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
FACT = P2 / "paper" / "fact_extra"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


inv = {}
for name in ("val200up_pred50.json", "val200up_pred50b.json"):
    p = P2 / "data" / "rdhold" / name
    st = os.stat(p)
    inv[name] = {"sha256": sha(p), "bytes": st.st_size,
                 "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}
print(json.dumps(inv, indent=1))

# ---- 私有副本重跑（同 _k5_bootstrap 冒烟的做法：拷最小树，跑完比对，不触碰工作区工件）----
tmp = Path(tempfile.mkdtemp(prefix="k5deploy_"))
log_lines = []
try:
    (tmp / "src").mkdir()
    (tmp / "data" / "rdhold").mkdir(parents=True)
    (tmp / "data" / "schema").mkdir(parents=True)
    (tmp / "results" / "glidre_zero_shot").mkdir(parents=True)
    (tmp / "paper" / "fact_extra").mkdir(parents=True)
    for f in ("docred_rel_labels.json", "redocred_schema.json"):
        shutil.copy2(P2 / "data" / "schema" / f, tmp / "data" / "schema" / f)
    for f in ("_eval_pred41.py", "validate_holdout.py", "validate_scierc.py", "evaluate.py", "batch2_common.py",
              "docwise_lib.py", "constrained_generate.py", "frozen_rule.py", "closure_rule.py", "scierc_common.py",
              "scierc_score.py", "exp_k3_deploy_halves.py", "consensus_lib.py", "scierc_schema.json"):
        src_f = P2 / "src" / f
        if src_f.is_file():
            shutil.copy2(src_f, tmp / "src" / f)
    for f in ("val200up_official.json", "val200up_pred50.json", "val200up_pred50b.json", "rdhold2p50_gold.json",
              "rdhold2p50b_gold.json"):
        shutil.copy2(P2 / "data" / "rdhold" / f, tmp / "data" / "rdhold" / f)
    for f in ("rdhold2p50_50_raw.json", "rdhold2p50b_50_raw.json"):
        shutil.copy2(P2 / "results" / "glidre_zero_shot" / f, tmp / "results" / "glidre_zero_shot" / f)
    for f in ("pred_entity_ner.json", "pred_entity_nerb.json"):
        shutil.copy2(P2 / "paper" / "fact_extra" / f, tmp / "paper" / "fact_extra" / f)
    # 部署形态的 24 视图（评估端 dawid_skene 需要 fam；48 个文件 ≈ 8.8 MB）
    for m in ("Falcon3-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Gemma3-4b", "Phi-4-mini", "Falcon3-7B", "deepseek-coder"):
        (tmp / "results" / m).mkdir(parents=True, exist_ok=True)
        for arm in ("fsm", "prompt-assertion", "few-shot"):
            shutil.copy2(P2 / "results" / m / ("rdhold2p50__%s.jsonl" % arm), tmp / "results" / m / ("rdhold2p50__%s.jsonl" % arm))
            shutil.copy2(P2 / "results" / m / ("rdhold2p50b__%s.jsonl" % arm), tmp / "results" / m / ("rdhold2p50b__%s.jsonl" % arm))
    # 视图文件（链接评估需要？_eval_pred41 只用 raw + gold + pred 清单；视图在 --full100 不参与）
    r = subprocess.run([sys.executable, "-I", str(tmp / "src" / "_eval_pred41.py"), "--full100"],
                       cwd=str(tmp), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    log_lines.append("$ python -I src/_eval_pred41.py --full100   (private copy, cwd=%s)" % tmp)
    log_lines.append(r.stdout)
    if r.stderr.strip():
        log_lines.append("[stderr]\n" + r.stderr)
    log_lines.append("rc=%d" % r.returncode)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    out_new = json.load(open(tmp / "paper" / "fact_extra" / "holdout_rdhold2p100_linked_result.json", encoding="utf-8"))
    out_ref = json.load(open(FACT / "holdout_rdhold2p100_linked_result.json", encoding="utf-8"))
    def leaves(o, path=""):
        if isinstance(o, bool) or o is None:
            return {}
        if isinstance(o, (int, float)):
            return {path: o}
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                out.update(leaves(v, path + "/" + str(k)))
            return out
        if isinstance(o, list):
            out = {}
            for i, v in enumerate(o):
                out.update(leaves(v, path + "#%d" % i))
            return out
        return {}
    la, lb = leaves(out_new), leaves(out_ref)
    assert la.keys() == lb.keys() and all(abs(la[k] - lb[k]) < 1e-12 for k in la), "rerun diverges from the audited artifact"
    log_lines.append("gate: rerun output identical to the audited holdout_rdhold2p100_linked_result.json (%d leaves)" % len(la))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

log = "\n".join(log_lines)
(P2 / "logs" / "deploy_scoring_20261222.log").write_text(log, encoding="utf-8", newline="\n")

out = {
    "note": "post hoc (KBS round-5 R8/R14): machine record for the deployment-form measurement — sha256+mtime of "
            "the two predicted-entity inventories (pre-committed first half generated before any predicted-entity "
            "view existed, per author report) and a deterministic scoring rerun archived at "
            "logs/deploy_scoring_20261222.log",
    "inventories": inv,
    "scoring_rerun": {"log": "logs/deploy_scoring_20261222.log",
                      "gate": "output identical to holdout_rdhold2p100_linked_result.json",
                      "date": time.strftime("%Y-%m-%d %H:%M:%S")},
}
(FACT / "deployment_freeze_record.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print("log bytes", len(log))
print("written deployment_freeze_record.json + logs/deploy_scoring_20261222.log")
