# -*- coding: utf-8 -*-
"""_eb1_reeval.py -- EB1“8 活模型”重评（post-hoc、exploratory；已入稿数字一律不动）。

协议（先于运行登记）：
  * 这是评审整改的可选敏感性臂 EB1 的评分步：把证据池中近零产出的 Falcon3-1B 的
    三视图文件路径在内存里指向 results/Falcon3-1B_live/（EB1 诊断选中的提示变体
    生成的 rdhold2/rdhold3 输出），其余 7 个模型仍读原目录，然后按冻结评分流程
    validate_holdout.main(batch, closure=True) 重算。
  * 不改任何冻结文件：validate_holdout.py / frozen_rule.py / closure_rule.py 只
    import。路径替换用内存对象（VH.RESULTS 换成路径代理），冻结脚本的全部装载与
    判据代码原样执行。写报告函数也被内存替换，结果只写本臂的新文件
    paper/fact_extra/pool_live8_<batch>.json —— 绝不写（更不覆盖）
    holdout_result.json / holdout_rdhold3_result.json 等已入稿工件。
  * 预登记数字（dev_ref 表、v1 门、区间判据）不动：evaluate 逻辑全部来自冻结脚本。

路径替换方案（选最干净、不动冻结文件的一种）：VH.load_views / VH.main 用
`RESULTS / m / f"{batch}__{arm}.jsonl"` 构造固定路径。这里把 VH.RESULTS 换成
RootProxy —— __truediv__ 对被换模型名返回 results/Falcon3-1B_live，其余名字原样
透传（glidre_zero_shot 等）。冻结的 load_views/main 一行不用改。

用法：
  装载检查（不加载模型、不评分）：
    python src/_eb1_reeval.py --check --batch rdhold2
    python src/_eb1_reeval.py --check --batch rdhold3
  正式重评（CPU，只跑冻结规则 + bootstrap；numpy 在用户 site-packages，按
  validate_holdout.py 的约定不带 -I 启动）：
    PYTHONIOENCODING=utf-8 ~/anaconda3/envs/pytorch/python.exe src/_eb1_reeval.py --batch rdhold2
    PYTHONIOENCODING=utf-8 ~/anaconda3/envs/pytorch/python.exe src/_eb1_reeval.py --batch rdhold3
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_holdout as VH    # noqa: E402  (只 import，不改)

ROUTE = {"Falcon3-1B": "Falcon3-1B_live"}     # 模型名 -> 结果目录（相对 results/）
OUT_NAME = {b: f"pool_live8_{b}.json" for b in ("rdhold2", "rdhold3")}
PROTOCOL = ("EB1 pool-liveness sensitivity arm: Falcon3-1B rerouted to "
            "results/Falcon3-1B_live (diagnosed prompt variant); other 7 models "
            "unchanged; post-hoc, exploratory; published numbers untouched")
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
    """内存替换 VH.write_report：只写 pool_live8_<batch>.json，绝不碰已入稿文件。
    out_path 参数（VH.main 传来的 holdout_result.json 之类的路径）被有意忽略。"""
    out = HERE.parent / "paper" / "fact_extra" / OUT_NAME[label]
    payload = {"batch": label, "protocol": PROTOCOL,
               "rerouted": {m: f"results/{d}/" for m, d in ROUTE.items()},
               "systems": res}
    json.dump(payload, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{out} written")


def check(batch):
    """装载检查：8 模型 x 3 视图的文件都存在且行数 >= 批量；不加载模型、不评分。"""
    lim = BATCH_LIMIT[batch]
    ok = True
    print(f"[check] batch={batch} (expect >= {lim} rows/file), "
          f"reroute={ROUTE} (fsm/PA/FS from live dir for rerouted models)")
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
        print("[check] INCOMPLETE -- run/finish _eb_generate_views.py first")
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
    print(f"[eb1] protocol: {PROTOCOL}")
    VH.main(batch=args.batch, closure=True)   # v1.1 次级臂与留出集正式计分同款
    return 0


if __name__ == "__main__":
    sys.exit(main())
