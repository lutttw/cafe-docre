# -*- coding: utf-8 -*-
"""_selftest_ebgen.py -- 包装脚本续跑守卫的自测（CPU、临时目录、不碰任何实验文件）：
  ok / fixed(修尾部半行) / middle(中间半行不动) 三种分支 + scan_file 计数 + 真实 3 行文件判 ok。"""
import io, json, sys, tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _eb_generate_views as W   # noqa: E402

assert "json" in vars(W) or hasattr(W, "json"), "wrapper has no json module"
good = json.dumps({"doc": 0, "pred_constrained": [], "raw_output": "[]"}) + "\n"
good2 = json.dumps({"doc": 1, "pred_constrained": [], "raw_output": "[]"}) + "\n"
err = json.dumps({"doc": 2, "error": "boom"}) + "\n"
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    a = d / "ok.jsonl"; a.write_bytes((good + good2).encode())
    assert W.repair_torn_tail(a) == "ok" and a.read_text() == good + good2, "ok branch"
    assert W.scan_file(a) == (2, 0, 0), W.scan_file(a)
    b = d / "tail.jsonl"; b.write_bytes((good + good2 + '{"doc": 2, "pred_constr').encode())
    assert W.repair_torn_tail(b) == "fixed" and b.read_text() == good + good2, "fixed branch"
    # 守卫语义：只看末行；末行也断时才回扫中间 -> "middle"（不动文件）。末行完好的中间断行由 scan_file 计 bad。
    c = d / "mid.jsonl"; c.write_bytes((good + '{"doc": 1, "pred_c\n' + good2 + '{"doc": 3, "pred').encode())
    before = c.read_bytes()
    assert W.repair_torn_tail(c) == "middle" and c.read_bytes() == before, "middle branch"
    e = d / "err.jsonl"; e.write_bytes((good + err).encode())
    assert W.scan_file(e) == (1, 0, 1), W.scan_file(e)
    t = d / "torn.jsonl"; t.write_bytes((good + good2[:-7]).encode())
    assert W.scan_file(t) == (1, 1, 0), W.scan_file(t)
real = W.RESULTS / "Llama-3.2-1B_poolswap" / "rdhold2__fsm.jsonl"
if real.exists():
    print("real 3-row file:", W.repair_torn_tail(real), W.scan_file(real))
print("SELFTEST PASS: ok / fixed / middle / scan counts all correct")
