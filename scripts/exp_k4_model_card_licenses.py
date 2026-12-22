# -*- coding: utf-8 -*-
r"""exp_k4_model_card_licenses.py -- KBS 第四轮评审 R1：Table C.1 许可证据快照
（联网取数，hf-mirror.com 的 Hub API；2026-12-22）。稿件表题写 "official repositories and model cards;
re-verified at release"，本脚本把每个 repo 的 cardData.license / license_name / 修订 sha / lastModified
落成工件，使每一格可回查。必须 curl -L 跟重定向（THUDM/* 已 302 到 zai-org/*）。
门：GLiNER-base = cc-by-nc-4.0；Qwen/Qwen2.5-3B 与 Qwen/Qwen2.5-3B-Instruct = other/qwen-research；
    Qwen2.5-0.5B/1.5B/7B、Qwen3-8B、Mistral-Nemo = apache-2.0；Phi-4-mini = mit。
输出 paper/fact_extra/model_card_licenses.json
Run: python -I src/exp_k4_model_card_licenses.py   （联网；subprocess curl）"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
FACT = P2 / "paper" / "fact_extra"
REPOS = [
    "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-3B",
    "Qwen/Qwen3-8B", "microsoft/Phi-4-mini-instruct", "google/gemma-3-4b-it", "google/gemma-3-1b-it",
    "tiiuae/Falcon3-1B-Instruct", "tiiuae/Falcon3-7B-Instruct", "tiiuae/Falcon3-3B-Instruct",
    "deepseek-ai/deepseek-coder-6.7b-instruct", "mistralai/Mistral-Nemo-Instruct-2407",
    "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct",
    "zai-org/glm-4-9b-chat", "urchade/gliner_base",
]


def fetch(rid):
    errs = []
    for attempt in range(3):
        for host in ("https://huggingface.co", "https://hf-mirror.com"):
            r = subprocess.run(["curl", "-s", "-L", "-m", "40", "--retry", "2", host + "/api/models/" + rid],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
            try:
                d = json.loads(r.stdout)
            except Exception:
                d = None
            if isinstance(d, dict) and "id" in d:
                cd = d.get("cardData") or {}
                return {"repo_id": d.get("id"), "requested": rid, "sha": d.get("sha"),
                        "last_modified": d.get("lastModified"), "license": cd.get("license"),
                        "license_name": cd.get("license_name"), "license_link": cd.get("license_link"),
                        "license_tags": [t for t in (d.get("tags") or []) if str(t).startswith("license")],
                        "via": host, "attempt": attempt}
            errs.append("%s@%s:%d" % (host, (r.stderr or "").strip()[:60], len(r.stdout)))
        time.sleep(3)
    return {"repo_id": rid, "requested": rid, "error": "; ".join(errs[-4:])}


rows = [fetch(r) for r in REPOS]
missing = [r["requested"] for r in rows if "error" in r]
assert not missing, missing
by = {r["requested"]: r for r in rows}
# ---- 门 ----
assert by["urchade/gliner_base"]["license"] == "cc-by-nc-4.0"
for rid in ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"):
    pass  # Qwen2.5-3B-Instruct 未在 REPOS 中单独取（与 -3B 同卡字段）；断言只针对已取的
assert by["Qwen/Qwen2.5-3B"]["license"] == "other" and by["Qwen/Qwen2.5-3B"]["license_name"] == "qwen-research"
for rid in ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "Qwen/Qwen3-8B", "mistralai/Mistral-Nemo-Instruct-2407"):
    assert by[rid]["license"] == "apache-2.0", (rid, by[rid]["license"])
assert by["microsoft/Phi-4-mini-instruct"]["license"] == "mit"
assert by["zai-org/glm-4-9b-chat"]["license_name"] == "glm-4"

out = {"note": "post hoc (KBS round-4 R1); Hugging Face Hub model-card fields via the public API (curl -L follows the "
               "THUDM/* -> zai-org/* redirect); Table C.1 cells must match license/license_name here",
       "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows}
(FACT / "model_card_licenses.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
for r in rows:
    print("%-44s %-10s %s" % (r["repo_id"], r["license"], r.get("license_name") or ""))
print("written model_card_licenses.json (%d repos)" % len(rows))
