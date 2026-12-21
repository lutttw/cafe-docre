# -*- coding: utf-8 -*-
"""_eb2_reeval.py -- EB2“7 原模型 + Llama-3.2-1B”换池重评（post-hoc、exploratory；
已入稿数字一律不动）。

协议（先于运行登记）：
  * EB2 把证据池里最贵的 deepseek-coder（开发集 7.5 h/300 视图，pool_selection_ledger
    rank 11）换成次快候选 Llama-3.2-1B（6.78 h/300 视图，rank 9；GLM-4-9B 因作者裁定
    不可用而排除）生成的 results/Llama-3.2-1B_poolswap/ 三视图，其余 7 个模型不动，
    按冻结评分流程 validate_holdout.main(batch, closure=True) 重算。
  * 不改任何冻结文件：validate_holdout.py / frozen_rule.py / closure_rule.py 只
    import。deepseek-coder 槽位的文件路径在内存里指向 poolswap 目录（SUB8 名单本身
    不动，8 个槽位保持占位；报告 json 里用 rerouted 字段如实登记这一替换）。
  * VH.write_report 被内存替换，结果只写 paper/fact_extra/pool_swap_<batch>.json ——
    绝不写（更不覆盖）holdout_result.json / holdout_rdhold3_result.json 等已入稿工件。

路径替换方案与 _eb1_reeval.py 相同：VH.RESULTS 换成 RootProxy（__truediv__ 对
deepseek-coder 返回 results/Llama-3.2-1B_poolswap，其余透传），冻结脚本零改动。

用法：
  装载检查（不加载模型、不评分）：
    python src/_eb2_reeval.py --check --batch rdhold2
    python src/_eb2_reeval.py --check --batch rdhold3
  正式重评（CPU；numpy 在用户 site-packages，按 validate_holdout.py 约定不带 -I）：
    PYTHONIOENCODING=utf-8 ~/anaconda3/envs/pytorch/python.exe src/_eb2_reeval.py --batch rdhold2
    PYTHONIOENCODING=utf-8 ~/anaconda3/envs/pytorch/python.exe src/_eb2_reeval.py --batch rdhold3
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_holdout as VH    # noqa: E402  (只 import，不改)

ROUTE = {"deepseek-coder": "Llama-3.2-1B_poolswap"}   # 槽位名 -> 结果目录（相对 results/）
OUT_NAME = {b: f"pool_swap_{b}.json" for b in ("rdhold2", "rdhold3")}
PROTOCOL = ("EB2 pool-swap sensitivity arm: the deepseek-coder slot of SUB8 rerouted "
            "to results/Llama-3.2-1B_poolswap (Llama-3.2-1B, next-fastest candidate; "
            "GLM-4-9B excluded by author ruling); other 7 models unchanged; post-hoc, "
            "exploratory; published numbers untouched")
BATCH_LIMIT = {"rdhold2": 100, "rdhold3": 145}


class RootProxy:
    """RESULTS/<name>/... 的路径代理：route 里的名字换目录，其余透传。"""

    def __init__(self, base, route):
        self.base = Path(base)
        self.route = dict(route)

    def __truediv__(self, name):
        return self.base / self.route.get(name, name)


def reroute():
    VH.RESULTS = RootProxy(VH.RESULTS, ROUTE)


def write_report(res, out_path, label):
    """内存替换 VH.write_report：只写 pool_swap_<batch>.json，绝不碰已入稿文件。
    out_path 参数（VH.main 传来的 holdout_result.json 之类的路径）被有意忽略。"""
    out = HERE.parent / "paper" / "fact_extra" / OUT_NAME[label]
    payload = {"batch": label, "protocol": PROTOCOL,
               "rerouted": {"deepseek-coder slot": "results/Llama-3.2-1B_poolswap/ "
                                                  "(model: unsloth/Llama-3.2-1B-Instruct)"},
               "systems": res}
    json.dump(payload, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{out} written")


def check(batch):
    """装载检查：8 槽位 x 3 视图的文件都存在且行数 >= 批量；不加载模型、不评分。"""
    lim = BATCH_LIMIT[batch]
    ok = True
    print(f"[check] batch={batch} (expect >= {lim} rows/file), "
          f"reroute={ROUTE} (deepseek-coder slot from results/Llama-3.2-1B_poolswap/)")
    for m in VH.SUB8:
        for arm in ("fsm", "prompt-assertion", "few-shot"):
            p = RootProxy(VH.RESULTS, ROUTE) / m / f"{batch}__{arm}.jsonl"
            n = 0
            exists = p.exists()
            if exists:
                n = sum(1 for line in open(p, encoding="utf-8", errors="replace")
                        if line.strip())
            flag = "OK " if exists and n >= lim else "MISS"
            if flag == "MISS":
                ok = False
            print(f"  [{flag}] {m:15s} {arm:17s} rows={n:4d}  {p}")
    if ok:
        print("[check] all 8x3 view files present and full")
    else:
        print("[check] INCOMPLETE -- run/finish _eb_generate_views.py for the "
              "Llama-3.2-1B_poolswap tag first")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="rdhold2", choices=["rdhold2", "rdhold3"])
    ap.add_argument("--check", action="store_true",
                    help="只做装载检查（文件存在 + 行数 >= 批量），不加载模型")
    args = ap.parse_args()
    if args.check:
        sys.exit(check(args.batch))
    reroute()
    VH.write_report = write_report
    print(f"[eb2] protocol: {PROTOCOL}")
    VH.main(batch=args.batch, closure=True)   # v1.1 次级臂与留出集正式计分同款
    return 0


if __name__ == "__main__":
    sys.exit(main())
