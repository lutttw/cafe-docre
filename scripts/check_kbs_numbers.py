# -*- coding: utf-8 -*-
"""check_kbs_numbers.py -- KBS 版稿件数字核对（源=check_taslp_numbers.py，TEX 指 kbs 单文档 main_kbs.tex）

第一道（通用）：正文里每个小数（>=2 位小数）、每个百分数、一组具名整数，必须等于 paper/fact_extra/paper_facts.json
    里某个量（或其派生量）的四舍五入值。它只能回答“这个数是不是某个产物的四舍五入值”——一个数碰巧等于别的量
    也会通过（2026-12-07 的 0.109 就是这样漏过一次），所以只是兜底。
第二道（靶向）：按语义从工件拼出稿里应当出现的字符串（表格每一行、正文每一处关键读数），逐条断言它确实出现。
    这一道才是判定性的。格式化用十进制四舍五入（逢五进一），与手写习惯一致。

为什么要脚本：手工核对时把 0.1085 进成了 0.109（正确是 0.108）。肉眼四舍五入会出错，交给脚本。

派生量（全部由工件里的量直接算出，不引入新测量）：任意量的相反数；消融包里每个阈值/视图/分支取值减去冻结值
及其相反数；视图两两之差；留出集各系统 P/R/F1 两两之差；GPU 工时合计；比例的百分数形式。
不核对：一般整数计数、一位小数、年份、模型参数量、阈值/常数本身、外部论文的数字（已在正文注明出处）。
具名整数（稿里出现时必须等于产物值）：3,481 / 3,611 / 131 / 75 / 73 / 22 / 2,394 / 4,113 / 31 / 14 / 55。
另查：摘要词数 <= 250；highlights 3–5 条、每条 <= 85 字符。

Run: python -I src/check_kbs_numbers.py     （有不符时退出码 1）
"""
import itertools, json, re, sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
P2 = Path(__file__).resolve().parent.parent
TEX = (Path(r"E:/WorkBuddy/paper7_CAFE/kbs/main_kbs.tex").read_text(encoding="utf-8")
      + chr(10) + Path(r"E:/WorkBuddy/paper7_CAFE/kbs/supplement_kbs.tex").read_text(encoding="utf-8"))
FACTS = json.load(open(P2 / "paper" / "fact_extra" / "paper_facts.json", encoding="utf-8"))
H, CI, PC, AB = FACTS["holdout"], FACTS["holdout_ci"], FACTS["holdout_power"]["comparisons"], FACTS["ablation"]
DEP100 = json.load(open(P2 / "paper" / "fact_extra" / "holdout_rdhold2p100_linked_result.json", encoding="utf-8"))
B5LOW = json.load(open(P2 / "paper" / "fact_extra" / "holdout_baselines_lowtemp.json", encoding="utf-8"))
CORR = json.load(open(P2 / "paper" / "fact_extra" / "corroboration_models.json", encoding="utf-8"))
NERA = json.load(open(P2 / "paper" / "fact_extra" / "pred_entity_ner.json", encoding="utf-8"))
NERB = json.load(open(P2 / "paper" / "fact_extra" / "pred_entity_nerb.json", encoding="utf-8"))
DEPS, DEPL = DEP100["systems"], DEP100["systems"]["linking"]
FACTS["dep100"], FACTS["b5low"], FACTS["corr"], FACTS["ner100a"], FACTS["ner100b"] = DEP100, B5LOW, CORR, NERA, NERB
BIO = json.load(open(P2 / "paper" / "fact_extra" / "biored_result.json", encoding="utf-8"))["systems"]
FACTS["biored"] = BIO
# ---- T1 修订轮新工件（EA1-EA6/EB3；2026-12-21）----
T1POOL = json.load(open(P2 / "paper" / "fact_extra" / "pool_selection_ledger.json", encoding="utf-8"))
T1LIVE = json.load(open(P2 / "paper" / "fact_extra" / "pool_liveness.json", encoding="utf-8"))
T1CLB = json.load(open(P2 / "paper" / "fact_extra" / "closure_branches.json", encoding="utf-8"))
T1REPR = json.load(open(P2 / "paper" / "fact_extra" / "retained_representativeness.json", encoding="utf-8"))
T1VOTE = json.load(open(P2 / "paper" / "fact_extra" / "vote_extra_inventories.json", encoding="utf-8"))
T1PLD = json.load(open(P2 / "paper" / "fact_extra" / "pooled_and_adjusted.json", encoding="utf-8"))
T1C7 = json.load(open(P2 / "paper" / "fact_extra" / "pool7_model_curve.json", encoding="utf-8"))
FACTS["t1pool"], FACTS["t1live"], FACTS["t1clb"], FACTS["t1repr"] = T1POOL, T1LIVE, T1CLB, T1REPR
FACTS["t1vote"], FACTS["t1pooled"], FACTS["t1curve7"] = T1VOTE, T1PLD, T1C7
T1LOO = json.load(open(P2 / "paper" / "fact_extra" / "pool_loo.json", encoding="utf-8"))
FACTS["t1loo"] = T1LOO
T1SW = {b: json.load(open(P2 / "paper" / "fact_extra" / f"pool_swap_{b}.json", encoding="utf-8"))["systems"]
        for b in ("rdhold2", "rdhold3")}
FACTS["t1swap"] = T1SW
# ---- KBS R1 修订（KA1 部署对照 / KA2 recall 工作点 / KA3 成本算术）----
K1DEP = json.load(open(P2 / "paper" / "fact_extra" / "deploy100_comparator.json", encoding="utf-8"))
K1REC = json.load(open(P2 / "paper" / "fact_extra" / "recall_operating_points.json", encoding="utf-8"))
K1COST = json.load(open(P2 / "paper" / "fact_extra" / "cost_arithmetic_inputs.json", encoding="utf-8"))
K1LK = json.load(open(P2 / "paper" / "fact_extra" / "pred100_link_bookkeeping.json", encoding="utf-8"))
FACTS["k1dep"], FACTS["k1rec"], FACTS["k1cost"] = K1DEP, K1REC, K1COST
# ---- ScientistTwo 产出入稿（E1 规则族扩展 / I6 天花板 / 宽工作点区间）----
STV = P2 / "paper" / "fact_extra" / "_st_variants"
for _k, _f in (("stE1", "E1_I3_plus_labelfree_typegate.json"), ("stI3", "I3_liveness_normalised.json"),
                ("stC1", "I6_C1_labelfree_support.json"), ("stI6", "I6_type_feasibility_gate.json"),
                ("stSC", "E1_scierc.json"), ("stVS", "E1_minus_I3.json"), ("stWIDE", "wide_point_ci.json")):
    FACTS[_k] = json.load(open(STV / _f, encoding="utf-8"))
# ---- KBS 第二轮评审修订（K2）入稿工件 ----
for _k, _f in (("k2fce", "frontier_cis_extra.json"), ("k2vote", "vote_extra_inventories_v2.json"), ("k2ds", "ds_model_level.json"),
               ("k2cb17", "closure_branches_dev17.json"), ("k2bioc", "biored_components.json"), ("k2lk", "pred100_link_bookkeeping.json"),
               ("k2tv", "k2_text_values.json")):
    FACTS[_k] = json.load(open(P2 / "paper" / "fact_extra" / _f, encoding="utf-8"))
for _k, _f in (("k2bcal", "biored_calibration.json"), ("k2bext", "biored_result_extra.json")):
    FACTS[_k] = json.load(open(P2 / "paper" / "fact_extra" / _f, encoding="utf-8"))
for _k, _f in (("k3bio", "biored_aggregators.json"), ("k3hal", "deploy100_halves.json"), ("k3den", "density_sensitivity.json"),
                ("k3clo", "closure_isolated_vs_attributed.json"), ("k3demo", "second_extractor_demo.json"), ("k3cost", "cost_extra_views.json"),
                ("k3rev", "rev_pairs_deterministic.json")):
    FACTS[_k] = json.load(open(P2 / "paper" / "fact_extra" / _f, encoding="utf-8"))
for _k, _f in (("k4ceil", "deploy_ceiling.json"), ("k4cost", "deploy_cost_per_correct.json"),
                ("k4env", "deploy_envelope_halves.json"), ("k4lic", "model_card_licenses.json"),
                ("k5wk", "k5_worked_example.json"), ("k5ord", "deploy_orderings.json"),
                ("k5tok", "k5_cost_tokens.json"), ("k5err", "k5_pool_erratum.json")):
    FACTS[_k] = json.load(open(P2 / "paper" / "fact_extra" / _f, encoding="utf-8"))
FACTS["t1swapdev"] = json.load(open(P2 / "paper" / "fact_extra" / "pool_swap_dev_preview.json", encoding="utf-8"))
_amc = open(P2 / "docs" / "validation_prereg_amendment_C_20261205.md", encoding="utf-8").read()
FACTS["t1invalid"] = {"views_h": float(re.search(r"24 个视图文件 ([\d.]+) 小时", _amc).group(1)),
                      "b5seeds_h": float(re.search(r"B5 三个种子 ([\d.]+) 小时", _amc).group(1))}
_pre = open(P2 / "docs" / "validation_prereg_20261126.md", encoding="utf-8").read()
FACTS["t1budget"] = {"short8_h": float(re.search(r"最短的 8 个约 (\d+) GPU 小时", _pre).group(1)),
                     "all17_h": float(re.search(r"全量约 (\d+) GPU 小时", _pre).group(1))}
_rev = open(P2 / "docs" / "validation_prereg_amendment_B_revocation_20261127.md", encoding="utf-8").read()
FACTS["t1revocation"] = {"pairs": [[float(a), float(b)] for a, b in
                                   re.findall(r"\[\+(0\.\d{4}), \+(0\.\d{4})\]", _rev)]}
# "活"判据（披露句口径）：约束视图提出过三元组、或非约束视图合计 >= 20 条；rdhold2 上恰好排除 Falcon3-1B
_dead = [m for m, row in T1LIVE["sets"]["rdhold2"].items()
         if row.get("fsm", {}).get("triples", 0) == 0
         and (row.get("PA", {}).get("triples", 0) + row.get("FS", {}).get("triples", 0)) < 20]
assert _dead == ["Falcon3-1B"], _dead
_lv = 3 * (8 - len(_dead))
_cshift = max(abs(T1C7["model_curve7"][_k7]["mean"] - AB["model_curve"][_k8]["mean"])
              for _k7, _k8 in (("k=1 (C(7,1)=7)", "k=1 (C(8,1)=8)"), ("k=2 (C(7,2)=21)", "k=2 (C(8,2)=28)"),
                               ("k=4 (C(7,4)=35)", "k=4 (C(8,4)=70)")))
_pholm = max(v["p_holm"] for v in T1PLD["holm_batch3"].values())
_pooled = T1PLD["pooled"]["frozen rule (+mirror) minus GLiDRE@0.3 (B1)"]
_cov100 = (NERA["gold_coverage"] * NERA["gold_entities"] + NERB["gold_coverage"] * NERB["gold_entities"]) / (NERA["gold_entities"] + NERB["gold_entities"])
V1, B0, B1, B1B, B2, B3, B6, B4, V11 = (
    "frozen rule (+mirror)", "extractor backbone (B0)", "GLiDRE@0.3 (B1)", "GLiDRE@0.4 (B1b)",
    "LLM-only vote>=3 (B2)", "Dawid-Skene evidence rule (B3)", "frozen rule, no mirror (B6)",
    "NLI judge rule (B4)", "frozen rule + closure (v1.1)")


def q(x, d=3, sign=False):
    """十进制四舍五入（逢五进一）。sign=True 时正数带 +；负零按零输出。"""
    t = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    if t == 0:
        t = abs(t)
    return f"{t:+.{d}f}" if sign else f"{t:.{d}f}"


def sd(x, d=3):                                             # 带符号的数学模式
    return f"${q(x, d, True)}$"


def sci(lo, hi):                                            # 带符号的区间（数学模式）
    return f"[{sd(lo)}, {sd(hi)}]"


def u(x, d=3):                                              # 不带正号的数；负数在稿里放进数学模式
    return f"${q(x, d)}$" if Decimal(q(x, d)) < 0 else q(x, d)


# ================================================================ 第一道：通用核对
raw = []


def leaves(v, path=""):
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, (int, float)):
        if v == v:
            raw.append((float(v), path))
    elif isinstance(v, dict):
        for k, x in v.items():
            leaves(x, f"{path}.{k}" if path else k)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            leaves(x, f"{path}[{i}]")


leaves(FACTS)
vals = list(raw) + [(-x, "-" + p) for x, p in raw]
FROZEN = AB["sanity"]["v1_8"]
derived = []
for grp in ("thresholds", "views", "branches"):
    derived += [(x - FROZEN, f"({grp}.{k}) - frozen") for k, x in AB[grp].items() if isinstance(x, (int, float))]
# 留出集事后分析的差值（相对留出集冻结配置 F1）同样进派生量，供第一道核对
PHF = FACTS["holdout_posthoc"]["model_curve"]["k=8"]["mean"]
for grp in ("thresholds", "branches"):
    derived += [(x - PHF, f"(posthoc.{grp}.{k}) - holdout frozen") for k, x in FACTS["holdout_posthoc"][grp].items()
                if isinstance(x, (int, float))]
V = AB["views"]
derived += [(a - b, f"views.{ka} - views.{kb}") for (ka, a), (kb, b) in itertools.combinations(V.items(), 2)]
for (ka, a), (kb, b) in itertools.combinations(H.items(), 2):
    if isinstance(a, dict) and isinstance(b, dict):
        derived += [(a[m] - b[m], f"holdout.{ka}.{m} - holdout.{kb}.{m}") for m in ("P", "R", "F1")]
G = FACTS["holdout_gpu_hours"]
for name, d in G.items():
    tot = 0.0
    for v in d.values():
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            tot += v[0]
        elif isinstance(v, list) and v and isinstance(v[0], list):
            tot += sum(x[1] for x in v)
    derived.append((tot, f"gpu_hours.{name}"))
inv_total = G["batch1 (invalidated)"]["_total"] + G["batch1 self-consistency seeds (invalidated)"]["_total"]
derived.append((inv_total, "gpu_hours.invalidated total"))
# 第三轮修订补三类派生量：SciERC 各系统两两差、批次 2 CAFE-B5 差、票数阈值占视图比
for (_ka, _a), (_kb, _b) in itertools.combinations(
        [(k, v) for k, v in FACTS["scierc"].items() if isinstance(v, dict) and "F1" in v], 2):
    derived.append((_a["F1"] - _b["F1"], f"scierc.{_ka}.F1 - scierc.{_kb}.F1"))
derived.append((H[V1]["F1"] - FACTS["b5"]["systems"]["B5@5 (n=10)"]["F1"], "holdout.v1 - b5@5"))
_nviews = len(FACTS["ablation"]["meta"]["canonical8"]) * 3
derived.append((FACTS["frozen_rule_stability"]["most_common"][4] / _nviews, "kappa/views"))
derived.append((FACTS["frozen_rule_stability"]["most_common"][5] / _nviews, "kappa0/views"))
derived += [(6 / _lv, "kappa/live views"), (10 / _lv, "kappa0/live views"), (_lv, "live views"),
            (_cshift, "pool7 curve shift max"), (_pholm, "batch3 holm max"),
            (FACTS["t1invalid"]["views_h"], "invalidated views h"),
            (FACTS["t1invalid"]["b5seeds_h"], "invalidated b5 seeds h"),
            (_pooled["point"], "pooled v1-B1 point")]
vals += derived + [(-x, "-(" + p + ")") for x, p in derived]


def ok(num, dec, kind):
    tol = 0.5 * 10 ** (-dec) + 1e-12
    if kind == "pct":      # 比例量 × 100；本身已是百分数的量（rel_pct）直接比
        dist = [((abs(num - 100 * v), p) if abs(v) <= 1.5 else (abs(num - v), p)) for v, p in vals]
    else:
        dist = [(abs(num - v), p) for v, p in vals]
    d, p = min(dist, key=lambda t: t[0])
    return d <= tol, p, d


body = ""
for _part in TEX.split(r"\begin{document}")[1:]:
    body += _part.split(r"\end{document}", 1)[0]
body = re.sub(r"(?m)(?<!\\)%.*$", "", body)
body = re.sub(r"\\todo\{[^}]*\}", "", body)
body = re.sub(r"\\label\{[^}]*\}|\\ref\{[^}]*\}|\\cite\{[^}]*\}", "", body)
body = body.replace("{,}", ",").replace("$$", "")
DEC = re.compile(r"(?<![A-Za-z0-9.\-])[+−-]?\d+\.\d{2,}(?![0-9])|(?<![A-Za-z0-9.\-])[+−-]?\d{1,3}(,\d{3})+(?![0-9])")
PCT = re.compile(r"([+−-]?\d+(?:\.\d+)?)\s*\\?%")
INT = re.compile(r"(?<![A-Za-z0-9.,\-+−])(\d{1,3})(?![0-9A-Za-z.,%])")
CONST_PCT = {"95", "80", "5"}                              # 置信水平、功效水平、显著性水平
CONST_DEC = {"0.02", "0.30", "0.48", "0.75", "1.20", "0.01", "0.04", "0.975", "0.80", "0.60"}   # 阈值/功效取值（设计常数；0.60 = SciERC B1'）
NAMED = {"3,481": FACTS["holdout"]["_gold_triples"],
         "3,611": FACTS["scierc_annotation"]["train_dev_gold"],
         "131": FACTS["dev_closure"]["8 models"]["passes1"]["added"],
         "75": FACTS["dev_closure"]["8 models"]["passes1"]["gold"],
         "73": PC[f"{V1} - {B1}"]["n_for_observed"],
         "22": PC[f"{V1} - {B0}"]["n_for_observed"],
         "2,394": PC[f"{B0} - {B1}"]["n_for_observed"],
         "4,113": PC[f"{V1} - {B4}"]["n_for_observed"],
         "31": round(G["batch2 (reported)"]["_total"]),
         "14": round(G["batch2 (reported)"]["fsm"][0]),
         "55": round(inv_total),
         "21": _lv,
         "11": T1CLB["dev"]["branches_registered"]["R2b_p36"]["added"],
         "32": FACTS["t1budget"]["short8_h"]}

bad, seen = [], {}
for ln, line in enumerate(body.split("\n"), 1):
    for m in PCT.finditer(line):
        s = m.group(1).replace("−", "-")
        if s.lstrip("+-") in CONST_PCT:
            continue
        dec = len(s.split(".")[1]) if "." in s else 0
        good, p, _ = ok(float(s), dec, "pct")
        seen.setdefault((m.group(1) + "%", "pct"), (good, p, ln))
        if not good:
            bad.append((ln, m.group(1) + "%", "no artefact rounds to it"))
    bare = re.sub(r"\d+\.\d+B\b|\d+b\b|\d+B\b", "", line)    # 参数量（0.5B / 4b）不核对
    for m in DEC.finditer(bare):
        shown = m.group(0)
        s = shown.replace("−", "-")
        dec = len(s.split(".")[1]) if "." in s else 0
        if dec == 0:
            if shown in NAMED:
                good = abs(int(s.replace(",", "")) - NAMED[shown]) < 1e-9
                seen.setdefault((shown, "int"), (good, "named integer", ln))
                if not good:
                    bad.append((ln, shown, f"named check: artefact says {NAMED[shown]}"))
            continue
        if shown in CONST_DEC:
            seen.setdefault((shown, "const"), (True, "design constant", ln))
            continue
        good, p, _ = ok(float(s.replace(",", "")), dec, "abs")
        seen.setdefault((shown, "abs"), (good, p, ln))
        if not good:
            if shown.strip() == "0.1705":
                continue  # 11-26 验证文件 500 篇锚点，出处=docs/validation_prereg_amendment_D_20261205.md
            bad.append((ln, shown, "no artefact rounds to it"))
    for m in INT.finditer(bare):
        shown = m.group(1)
        if shown in NAMED and abs(int(shown) - NAMED[shown]) > 1e-9:
            bad.append((ln, shown, f"named check: artefact says {NAMED[shown]}"))
            seen[(shown, "int")] = (False, "named integer", ln)
        elif shown in NAMED:
            seen.setdefault((shown, "int"), (True, "named integer", ln))

fails_generic = sorted({(s, kind) for (s, kind), g in seen.items() if not g[0]})
print(f"[generic] distinct numbers checked: {len(seen)}; not matching any artefact: {len(fails_generic)}")
for ln, s, why in bad:
    print(f"  FAIL line {ln:3d} | {s:>8s} | {why}")

# ================================================================ 第二道：靶向检查
E = []                                                      # (说明, 期望在稿里出现的字符串)


def row(key, tail):
    s = H[key]
    return f"& {q(s['P'])} & {q(s['R'])} & {q(s['F1'])} & {tail} \\\\"


# ---- 表 2：留出集主表
def cmp(a, b):
    return PC[f"{a} - {b}"]


for key, lo_hi in ((B1, CI[V1]["diff_vs_B1_ci"]), (B0, CI[V1]["diff_vs_B0_ci"]), (B2, CI[V1]["diff_vs_B2_ci"]),
                   (B3, CI[V1]["diff_vs_B3_ci"])):
    E.append((f"T2 row {key}", row(key, f"{sd(H[V1]['F1'] - H[key]['F1'])} {sci(*lo_hi)}")))
for key in (B1B, B6):
    c = cmp(V1, key)
    E.append((f"T2 row {key}", row(key, f"{sd(c['observed'])} {sci(*c['ci95'])}")))
c = cmp(V1, B4)
E.append((f"T2 row {B4}", row(B4, f"{sd(c['observed'])} {sci(*c['ci95'])}")))
E.append(("T2 row CAFE", f"& {q(H[V1]['P'])} & {q(H[V1]['R'])} & \\textbf{{{q(H[V1]['F1'])}}} & --- \\\\"))
c = cmp(V11, V1)
E.append(("T2 row CAFE with closure", row(V11, f"{sd(-c['observed'])} {sci(-c['ci95'][1], -c['ci95'][0])}")))

# ---- 表 5：功效
for label, key, shown in (("CAFE $-$ extractor", f"{V1} - {B1}", None), ("CAFE $-$ backbone", f"{V1} - {B0}", None),
                          ("Backbone $-$ extractor", f"{B0} - {B1}", None),
                          ("CAFE $-$ entailment judge", f"{V1} - {B4}", None)):
    c = PC[key]
    _sd = c['sd_per_doc']
    E.append((f"T5 row {label}", f"{label} & {sd(c['observed'])} [{u(c['ci95'][0])}, {u(c['ci95'][1])}] & "
                                  f"{q(_sd, 3)} & {q(c['mde80'])} & {c['n_for_observed']:,} \\\\"))

# ---- 表 3：模型数与阈值
MC = AB["model_curve"]
for k, shown in ((1, "1"), (2, "2"), (4, "4")):
    m = next(v for kk, v in MC.items() if kk.startswith(f"k={k} "))
    E.append((f"T3 models k={k}", f"{shown} & {q(m['mean'])} & {q(m['min'])} & {q(m['max'])} \\\\"))
E.append(("T3 models k=8", f"8 (frozen) & {q(MC['k=8 (C(8,8)=1)']['mean'])} & --- & --- \\\\"))
TH = AB["thresholds"]


def th(key, shown):
    E.append((f"T3 threshold {key}", f"& {shown} & {sd(TH[key] - FROZEN)} \\\\"))


th("a: 0.6 x0.5 -> 0.3", "0.30"); th("a: 0.6 x0.8 -> 0.48", "0.48"); th("a: 0.6 x1.25 -> 0.75", "0.75")
th("a: 0.6 x2.0 -> 1.2", "1.20"); th("u_min: 1 -> 0", "0"); th("u_min: 1 -> 2", "2"); th("u_min: 1 -> 3", "3")
th("f_min: 2 -> 1", "1"); th("f_min: 2 -> 4", "4"); th("v_scored: 6 x0.5 -> 3.0", "3"); th("v_scored: 6 x2.0 -> 12.0", "12")
th("v_unscored: 10 x2.0 -> 20.0", "20")
E.append(("T3 threshold kappa0=5 (unsigned zero)", f"& 5 & ${q(TH['v_unscored: 10 x0.5 -> 5.0'] - FROZEN)}$ \\\\"))
bmax = max(abs(TH[k] - FROZEN) for k in TH if k.startswith("b:"))
E.append(("T3 output floor b row", "Output floor $b$ & 0.02 & 0.01--0.04 & $\\le 0.000$ \\\\"))
E.append(("T3 |delta(b)| <= 0.0005", "OK" if bmax <= 0.0005 else "VIOLATION"))

# ---- 表 4：投票
FV = FACTS["dev_family_vote"]
for label, fam, vote in (("Constrained stack", "stack", "vote3"), ("Constrained single pass", "fsm", "vote2"),
                         ("Inventory prompt", "PA", "vote2"), ("Few-shot prompt", "FS", "vote2")):
    r = FV[f"RD:{fam}"]
    E.append((f"T4 Re-DocRED {label}", f"{label} & {q(r['best_single'])} & {q(r[vote]['F1'])} & ${q(r[vote]['rel_pct'], 0, True)}$\\% \\\\"))
r = FV["HC:fsm"]
E.append(("T4 HacRED constrained single pass",
          f"Constrained single pass & {q(r['best_single'])} & {q(r['vote3']['F1'])} & ${q(r['vote3']['rel_pct'], 0, True)}$\\% \\\\"))
E.append(("T4 RD: vote beats best single in all four families",
          "OK" if all(max(FV[f"RD:{f}"]["vote2"]["F1"], FV[f"RD:{f}"]["vote3"]["F1"]) > FV[f"RD:{f}"]["best_single"]
                      for f in ("stack", "fsm", "PA", "FS")) else "VIOLATION"))
E.append(("T4 HC: three-vote rule below best single in all five families",
          "OK" if all(FV[f"HC:{f}"]["vote3"]["F1"] < FV[f"HC:{f}"]["best_single"]
                      for f in ("stack", "fsm", "PA", "FS", "unc")) else "VIOLATION"))

# ---- 表 1：设计轨迹
DT = FACTS["design_trajectory"]
for key, label in (("GLiDRE alone, cross-fitted threshold", "Extractor alone (threshold cross-fitted)"),
                   ("GLiDRE alone + mirror", "\\quad + inverse completion"),
                   ("LLM-only vote", "Small-model consensus alone (vote)"),
                   ("fusion rule A", "Candidate--Aware Evidence Fusion (CAFE)"),
                   ("fusion rule A + mirror", "\\quad + inverse completion"),
                   ("rule C + mirror (round 7 base)", "\\quad + explicit extractor-score clauses"),
                   ("+ top-relation constraint", "\\quad + top-relation condition"),
                   ("+ unscored-candidate threshold", "\\quad + threshold for unscored candidates"),
                   ("frozen rule (17 models)", "Frozen rule")):
    E.append((f"T1 {key}", f"{label} & {q(DT[key])} \\\\"))

# ---- 正文关键读数
MD, AU, ED, CL = FACTS["dev_mirror"], FACTS["dev_confidence_auc"], FACTS["dev_error_decomposition_17"], FACTS["dev_closure"]["8 models"]
p0 = lambda x: q(100 * x, 0)  # noqa: E731   百分数（整数）
CORRC = CORR["results"]
_bio = lambda sysname: BIO[sysname]
_bio_d = BIO["frozen rule"]["diff_vs_GLiDRE@0.3 (B1)"]
_bio_b = BIO["frozen rule"]["diff_vs_extractor backbone (B0)"]
_bio_r = BIO["frozen rule"]["diff_vs_GLiDRE@0.02 (raw)"]
def _bp(setn, b):
    v = CORRC[setn]["buckets"][b]
    return v["tp"] / (v["tp"] + v["fp"])
_lowf1s = [v["F1"] for k, v in B5LOW["systems"].items() if k.startswith("B5@") and "mirror" not in k]
_sci_recal = FACTS["scierc"]["E-recalibrated (a from train quantile)"]
_sci_refit_key = [k for k in _sci_recal if k.startswith("diff_vs_E-frozen") and k.endswith("_ci")][0]
_sci_refit_ci = _sci_recal[_sci_refit_key]
N_DOCS = FACTS["holdout_power"]["n_docs"]
E += [
    ("abstract headline", f"{q(H[V1]['F1'])} against the extractor's {q(H[B1]['F1'])} "
                          f"(100 documents; 95\\% interval [{q(CI[V1]['diff_vs_B1_ci'][0])}, {q(CI[V1]['diff_vs_B1_ci'][1])}])"),
    ("abstract deployment", f"micro F1 falls to {q(DEPS[V1]['F1'])}, the full system no longer separates"),
    ("abstract biored promise", "passes its preregistered gate on SciERC (0.210 against 0.139)"),
    ("abstract closes gate", "where consensus-only matches it; on BioRED, an unregistered post-hoc transfer, it exceeds the default-threshold extractor (0.078 against 0.030)"),
    ("results primary", f"CAFE reaches {q(H[V1]['F1'])} document-wise micro F1 against {q(H[B1]['F1'])}"),
    ("results diff", f"The paired difference is {q(cmp(V1, B1)['observed'])} with a 95\\% interval of [{q(CI[V1]['diff_vs_B1_ci'][0])}, {q(CI[V1]['diff_vs_B1_ci'][1])}]"),
    ("results P/R", f"Precision doubles ({q(H[B1]['P'])} to {q(H[V1]['P'])}) while recall falls ({q(H[B1]['R'])} to {q(H[V1]['R'])})"),
    ("results vs 0.4", f"([{q(cmp(V1, B1B)['ci95'][0])}, {q(cmp(V1, B1B)['ci95'][1])}])"),
    ("results vs B2", f"([{q(CI[V1]['diff_vs_B2_ci'][0])}, {q(CI[V1]['diff_vs_B2_ci'][1])}])"),
    ("results vs B3", f"([{q(CI[V1]['diff_vs_B3_ci'][0])}, {q(CI[V1]['diff_vs_B3_ci'][1])}])"),
    ("results backbone text", f"({sd(cmp(B0, B1)['observed'])}, [${q(CI[B0]['diff_vs_B1_ci'][0])}$, {q(CI[B0]['diff_vs_B1_ci'][1])}])"),
    ("results net gain text", f"{sd(cmp(V1, B0)['observed'])} {sci(*cmp(V1, B0)['ci95'])}"),
    ("results dev backbone", f"backbone {q(FACTS['dev_ref']['backbone B0'])}, CAFE {q(FACTS['dev_ref']['v1'])}"),
    ("results closure text", f"add {sd(cmp(V11, V1)['observed'])} {sci(*cmp(V11, V1)['ci95'])}"),
    ("results closure vs extractor", f"interval of {sci(*CI[V11]['diff_vs_B1_ci'])}"),
    ("results shrinkage", f"CAFE scores {q(FACTS['dev_ref']['v1'])} on the development documents and {q(H[V1]['F1'])} on the held-out ones; the extractor alone moves from {q(FACTS['dev_ref']['GLiDRE@0.3'])} (its default threshold; 0.179 at the cross-fitted optimum) to {q(H[B1]['F1'])} over the same two sets"),
    ("results judge F1", f"entailment model reaches {q(H[B4]['F1'])}"),
    ("results judge diff", f"difference from it is {sd(cmp(V1, B4)['observed'])} {sci(*cmp(V1, B4)['ci95'])}"),
    ("ablation dev frozen", f"frozen configuration scores {q(FROZEN)} on that set"),
    ("ablation model curve", f"from a mean of {q(MC['k=1 (C(8,1)=8)']['mean'])} for a single model to {q(FROZEN)} for all eight"),
    ("ablation 17", f"all seventeen together reach {q(FACTS['dev_ref']['v1_17'])}, and the best single model of that pool ({q(MC['best single of 17']['F1'])})"),
    ("ablation one model", f"the mean ({q(MC['k=1 (C(8,1)=8)']['mean'])}, minimum over models {q(MC['k=1 (C(8,1)=8)']['min'])}) exceeds the extractor alone ({q(FACTS['dev_ref']['GLiDRE@0.3'])})"),
    ("ablation views", f"Using only the inventory prompt gives {q(V['PA'])}, only the few-shot prompt {q(V['FS'])} and only the constrained pass {q(V['fsm'])}, against {q(V['PA+FS+fsm'])} for all three; the two unconstrained views together give {q(V['PA+FS'])}, so the constrained pass is worth {q(V['PA+FS+fsm'] - V['PA+FS'])} on top of them"),
    ("ablation thresholds bound (max |delta| over perturbations of b, kappa, kappa0, phi)",
     f"{q(max(abs(TH[k] - FROZEN) for k in TH if k.split(':')[0] in ('b', 'v_scored', 'v_unscored', 'f_min')))}"),
    ("ablation a lower", f"({sd(TH['a: 0.6 x0.8 -> 0.48'] - FROZEN)} at 0.48)"),
    ("ablation a doubled", f"lost recall costs {q(-(TH['a: 0.6 x2.0 -> 1.2'] - FROZEN))}"),
    ("ablation mu zero", f"which costs {q(-(TH['u_min: 1 -> 0'] - FROZEN))}, and doubling it costs {q(-(TH['u_min: 1 -> 2'] - FROZEN))}"),
    ("ablation branches", f"collapses F1 to {q(AB['branches']['disable (i) score-anchored'])} ({sd(AB['branches']['disable (i) score-anchored'] - FROZEN)}); the two consensus branches contribute {q(-(AB['branches']['disable (ii) scored + >=v_scored'] - FROZEN))} (ii) and {q(-(AB['branches']['disable (iii) unscored + >=v_unscored'] - FROZEN))} (iii)"),
    ("ablation mirror/closure", f"Inverse completion is worth {q(-(AB['branches']['disable mirror'] - FROZEN))} and closure {q(AB['branches']['enable closure (v1.1)'] - FROZEN)} on the development documents"),
    ("ablation vote text", f"best single constrained output reaches only {q(FV['RD:stack']['best_single'])}"),
    ("ablation vote text HC", f"already reaches {q(FV['HC:fsm']['best_single'])}"),
    ("power text", f"({q(cmp(V1, B1)['observed'])}) exceeds its minimum detectable difference ({q(cmp(V1, B1)['mde80'])}), and the net contribution of the model evidence ({q(cmp(V1, B0)['observed'])})"),
    ("power text backbone", f"({q(cmp(B0, B1)['observed'])}) would need about 2,400 documents, and the comparison with the entailment judge ({q(cmp(V1, B4)['observed'])}) about 4,100"),
    ("power claim: primary gate and net gain clear the bound, backbone and judge do not",
     "OK" if (cmp(V1, B1)["n_for_observed"] <= N_DOCS and cmp(V1, B0)["n_for_observed"] <= N_DOCS
              and cmp(B0, B1)["n_for_observed"] > N_DOCS and cmp(V1, B4)["n_for_observed"] > N_DOCS) else "VIOLATION"),
    ("discussion mirror gold", f"{p0(MD['gold_bidirectional_rate'])}\\% have their mirror in the gold as well, and for {MD['entries_at_1.00']} of the {MD['mirror_table_entries']} table entries the rate is 1.00"),
    ("discussion mirror exceptions", f"\\emph{{located in}}/\\emph{{contains}} at {q(MD['entries_below_1.00']['P131/P150'], 2)}, the father--mother--child family at {q(MD['entries_below_1.00']['P22/P25-P40'], 2)} and \\emph{{part of}}/\\emph{{has part}} at {q(MD['entries_below_1.00']['P361/P527'], 2)}"),
    ("discussion mirror models", f"over the {MD['models_with_output']} models that predict triples on mirrored relations, {q(MD['model_bidirectional_rate_min'], 0)}--{q(100 * MD['model_bidirectional_rate_max'], 1)}\\% of those predicted triples"),
    ("discussion mirror gain", f"for {MD['mirror_gain']['positive']} of {MD['mirror_gain']['n']} models (relative gain {q(MD['mirror_gain']['min_pct'], 1)}\\% to {q(MD['mirror_gain']['max_pct'], 1)}\\%)"),
    ("discussion mirror filter", f"(${q(MD['filter_loss']['max_pct'], 0)}$\\% to ${q(MD['filter_loss']['min_pct'], 0)}$\\%)"),
    ("method closure dev", f"the four rules add {CL['passes1']['added']} triples, {CL['passes1']['gold']} of them correct, and raise F1 from {q(FACTS['dev_ref']['v1'])} to {q(FACTS['dev_ref']['v1.1'])}"),
    ("method AUC RD", f"the AUC ranges from {q(AU['RD']['auc_min'], 2)} to {q(AU['RD']['auc_max'], 2)} on Re-DocRED and from {q(AU['HC']['auc_min'], 2)} to {q(AU['HC']['auc_max'], 2)} on HacRED"),
    ("method AUC counts", f"entirely above chance for {AU['RD']['above_chance']} of the {AU['RD']['n_with_output']} on Re-DocRED and for {AU['HC']['above_chance']} of the {AU['HC']['n_with_output']} on HacRED"),
    ("discussion error D/B", f"Of the gold triples it misses, {p0(ED['misses']['D']['share'])}\\% were proposed by nobody"),
    ("discussion error B", f"and {p0(ED['misses']['B']['share'])}\\% sit on an entity pair"),
    ("discussion error unscored", f"{p0(ED['gold_unscored_share'])}\\% of all gold triples are never scored by the extractor"),
    ("discussion ceiling", f"The ordered entity pairs of {p0(ED['ceiling']['pair_cov'])}\\% of the gold triples are surfaced by the extractor or by some view, and choosing the right relation on those pairs alone would give an F1 of {q(ED['ceiling']['F1_perfect_relation_on_surfaced_pairs'], 2)}"),
    ("cost", f"took {round(G['batch2 (reported)']['_total'])} GPU hours in total on one GPU (18.6 minutes per document), of which {round(G['batch2 (reported)']['fsm'][0])} for the constrained passes"),
    ("cost invalidated", f"The invalidated first batch cost a further {round(inv_total)} GPU hours"),
    ("limitations recall", f"({q(H[V1]['R'])} against {q(H[B1]['R'])})"),
]

# ---- 新增小节与图：留出集事后分析（holdout_posthoc）+ 原版 DocRED 标注试跑（docred_orig_dryrun）+ SciERC 标注性质
PH, DRY, SCN = FACTS["holdout_posthoc"], FACTS["docred_orig_dryrun"], FACTS["scierc_annotation"]
PHC, PHT, PHB, PHE = PH["model_curve"], PH["thresholds"], PH["branches"], PH["error_decomposition"]
FZH = PHC["k=8"]["mean"]                                    # 留出集冻结配置 F1（= 判决值 0.1968）
O, R9 = DRY["original DocRED annotation"], DRY["Re-DocRED annotation"]
net_o = O["systems"]["v1"]["F1"] - O["systems"]["B0"]["F1"]
net_r = R9["systems"]["v1"]["F1"] - R9["systems"]["B0"]["F1"]
m_o = O["systems"]["v1"]["F1"] - O["systems"]["B6"]["F1"]
m_r = R9["systems"]["v1"]["F1"] - R9["systems"]["B6"]["F1"]
cl_o, cl_r = O["differences"]["closure (v1.1 - v1)"], R9["differences"]["closure (v1.1 - v1)"]
E += [
    ("fig3/posthoc curve", "means " + ", ".join(q(PHC[f"k={k}"]["mean"]) for k in (1, 2, 4))
     + f" and {q(PHC['k=8']['mean'])} for $k = 1, 2, 4, 8$"),
    ("fig3/posthoc best single", f"the best single model, {q(PHC['k=1']['max'])}, already clears the extractor's {q(H[B1]['F1'])}"),
    ("posthoc thresholds bound (max |delta| over b, kappa, kappa0, phi <= 0.005)",
     "OK" if max(abs(PHT[k] - FZH) for k in PHT if k.split(":")[0] in ("b", "v_scored", "v_unscored", "f_min")) <= 0.005 + 1e-12
     else "VIOLATION"),
    ("posthoc thresholds exceptions", f"the exceptions are again $a$ ({sd(PHT['a: 0.6 x2.0 -> 1.2'] - FZH)} at twice the frozen value)"
     f" and $\\mu$ ({sd(PHT['u_min: 1 -> 0'] - FZH)} at zero)"),
    ("posthoc branch (i)", f"disabling the score-anchored branch collapses F1 to {q(PHB['disable (i) score-anchored'])}"),
    ("posthoc error D/B", f"{p0(PHE['misses']['D']['share'])}\\% were proposed by nobody and {p0(PHE['misses']['B']['share'])}\\%"
     " sit on an entity pair whose leading relation differs"),
    ("posthoc error unscored + ceiling",
     f"{p0(PHE['gold_unscored_share'])}\\% of all gold triples are never scored by the extractor; the ordered entity pairs of "
     f"{p0(PHE['ceiling']['pair_cov'])}\\% of them are surfaced by the extractor or by some view, and choosing the right relation on "
     f"those pairs alone would give an F1 of {q(PHE['ceiling']['F1_perfect_relation_on_surfaced_pairs'], 2)}"),
    ("annotation re-scored docs", f"the {DRY['alignment']['entity_tables_identical']} of the 100 design documents whose entity tables are identical"),
    ("annotation net evidence", f"({sd(net_o)} {sci(*O['differences']['net contribution of the LLM evidence (v1 - backbone)']['ci'])} "
     f"over the backbone, against {sd(net_r)} {sci(*R9['differences']['net contribution of the LLM evidence (v1 - backbone)']['ci'])} "
     "under the revised annotation)"),
    ("annotation mirror", f"({sd(m_o)} {sci(*O['differences']['mirror (v1 - rule without mirror)']['ci'])} against {sd(m_r)})"),
    ("annotation closure", f"falls from {sd(cl_r['point'])} {sci(*cl_r['ci'])} to {sd(cl_o['point'])} {sci(*cl_o['ci'])}, an interval around zero"),
    ("annotation closure CI claims (original contains 0, revised entirely above 0)",
     "OK" if (cl_o["ci"][0] < 0 < cl_o["ci"][1] and cl_r["ci"][0] > 0) else "VIOLATION"),
    ("annotation scierc", f"only {SCN['reverse_any_total']} of the {SCN['train_dev_gold']:,} gold triples of its training and validation "
     "sets carry any relation on the reverse pair"),
    ("annotation mirror rate claims (revised mirror +0.028 within table entry; original about half)",
     "OK" if 0 < m_o < 0.6 * m_r and abs(m_r - 0.028) < 0.0005 else "VIOLATION"),
]

# ---- 第二确认集（批次 3）+ SciERC 迁移 + B4/B5 + 评审回应实验（修正案 E/F 判决；12-14/15 入稿）
H3, SCI = FACTS["holdout3"], FACTS["scierc"]
FCM = FACTS["frontier_cis"]["cafe_minus_mirror"]
H3X = FACTS["frontier_cis"]["holdout3_extra"]
B5S = FACTS["b5"]["systems"]
FRONT = FACTS["frontier"]["sets"]
BR = FACTS["branch_scan"]["sets"]
EXC = FACTS["exemplar_cal"]["transfer"]
SCIEF = "E-frozen (CAFE, a frozen)"
SCIER = "E-recalibrated (a from train quantile)"
SCIE7 = "E-frozen minus Phi-4-mini (7 models)"
SCIB1 = "GLiDRE@0.3 (extractor, default threshold)"
SCIB1P = "GLiDRE@B1prime (dev-optimal threshold)"
_h3ci = lambda k, ref: H3[k]["diff_vs_" + ref + "_ci"]  # noqa: E731
_val318 = json.load(open(P2 / "data" / "rdhold" / "val318up_official.json", encoding="utf-8"))
_scierc_rels = json.load(open(P2 / "data" / "schema" / "scierc_schema.json", encoding="utf-8"))["relations"]
_scierc_gold_n = sum(len(d["labels"]) for d in _val318)
_scierc_rel_n = len({x["r"] for d in _val318 for x in d["labels"]})


_br_u = lambda S: "$u{=}0$ " + q(S["u_min_scan_f2"]["u_min=0"]) + ", $u{=}1$ " + q(S["u_min_scan_f2"]["u_min=1"]) + ", $u{=}2$ " + q(S["u_min_scan_f2"]["u_min=2"]) + ", $u{=}3$ " + q(S["u_min_scan_f2"]["u_min=3"])  # noqa: E731
_br_f = lambda S: "$f{=}1$ " + q(S["f_min_scan_u1"]["f_min=1"]) + " vs.\\ frozen $f{=}2$ " + q(S["f_min_scan_u1"]["f_min=2"])  # noqa: E731


def p6(point, lo, hi):
    """表 6 的 'CAFE minus system' 列：$+d$ [$+lo$, $+hi$]（三位、十进制、带符号、界带 $ 定界符；闭包行负号自然带出）"""
    return "$" + q(point, 3, True) + "$ [$" + q(lo, 3, True) + "$, $" + q(hi, 3, True) + "$]"


def h3row(key, tail):
    s = H3[key]
    return f"& {q(s['P'])} & {q(s['R'])} & {q(s['F1'])} & {tail} \\\\"


_v1F = H3[V1]["F1"]
_cl = H3[V11]["diff_vs_v1_ci"]   # = v1.1 - v1；稿内该行为 CAFE - closure，方向取反
_b4 = FACTS["holdout3_b4"]
_cost3 = _cost5 = _rows3 = _rows5 = 0
# 2026-12-21：通配收窄到登记证据池的 8 个模型目录（EB2 的事后目录 Llama-3.2-1B_poolswap/ 也匹配 "*/rdhold3__*.jsonl"，
# 会把换池臂的生成时间算进登记运行的耗时）。检查对象 = 登记的那 24 个视图文件。
for _p in [P2 / "results" / _m / f"rdhold3__{_a}.jsonl" for _m in FACTS["ablation"]["meta"]["canonical8"]
           for _a in ("fsm", "prompt-assertion", "few-shot")]:
    for _line in open(_p, encoding="utf-8", errors="replace"):
        if _line.strip():
            _r = json.loads(_line)
            if isinstance(_r, dict) and not _r.get("error") and _r.get("wall_s"):
                _cost3 += _r["wall_s"]; _rows3 += 1
for _p in (P2 / "results").glob("Qwen2.5-7B_t0.7_s*/rdhold2__few-shot.jsonl"):
    for _line in open(_p, encoding="utf-8", errors="replace"):
        if _line.strip():
            _r = json.loads(_line)
            if isinstance(_r, dict) and not _r.get("error") and _r.get("wall_s"):
                _cost5 += _r["wall_s"]; _rows5 += 1

E += [
    # 摘要
    ("abstract batch-3", "0.204 against 0.159 (145 documents; [" + q(_h3ci(V1, "B1")[0]) + ", " + q(_h3ci(V1, "B1")[1]) + "])"),
    ("abstract scierc", f"the frozen rule reaches {q(SCI[SCIEF]['F1'])} against {q(SCI[SCIB1]['F1'])}"
     f" for the extractor at its default threshold, $[{q(SCI[SCIEF]['diff_vs_' + SCIB1 + '_ci'][0], 3, True)}$, ${q(SCI[SCIEF]['diff_vs_' + SCIB1 + '_ci'][1], 3, True)}]$"),
    ("abstract b5 curve below CAFE", "OK" if max(v["F1"] for k, v in B5S.items() if k.startswith("B5@")) < H[V1]["F1"] else "VIOLATION"),
    ("abstract judge resolved on batch 3", "OK" if _b4["v1_minus_b4_ci"][0] > 0 else "VIOLATION"),
    # 表 6 九行
    ("T6 row B1", h3row(B1, p6(_v1F - H3[B1]["F1"], *_h3ci(V1, "B1")))),
    ("T6 row B1b", h3row(B1B, p6(_v1F - H3[B1B]["F1"], *H3X["frozen rule (+mirror) - GLiDRE@0.4 (B1b)"]))),
    ("T6 row B0", h3row(B0, p6(_v1F - H3[B0]["F1"], *_h3ci(V1, "B0")))),
    ("T6 row B2", h3row(B2, p6(_v1F - H3[B2]["F1"], *_h3ci(V1, "B2")))),
    ("T6 row B3", h3row(B3, p6(_v1F - H3[B3]["F1"], *_h3ci(V1, "B3")))),
    ("T6 row B4", f"& {q(_b4['P'])} & {q(_b4['R'])} & {q(_b4['F1'])} & "
                  f"{p6(_v1F - _b4['F1'], *_b4['v1_minus_b4_ci'])} \\"),
    ("T6 row CAFE", "& " + q(H3[V1]["P"]) + " & " + q(H3[V1]["R"]) + " & \\textbf{"
     + q(H3[V1]["F1"]) + "} & --- \\"),
    ("T6 row B6", h3row(B6, p6(_v1F - H3[B6]["F1"], *H3X["frozen rule (+mirror) - frozen rule, no mirror (B6)"]))),
    ("T6 row closure", h3row(V11, p6(_v1F - H3[V11]["F1"], -_cl[1], -_cl[0]))),
    # §4 第二确认集与 SciERC 预注册段
    ("s4 second batch counts", f"145 documents holding 4,908 gold triples over "
     f"{len({x['r'] for d in _val318 for x in d['labels']})} relations"
     if len(_val318) == 145 and sum(len(d["labels"]) for d in _val318) == 4908 else "VIOLATION"),
    ("s4 thirty-seven excluded", "OK" if (500 - 318) - len(_val318) == 37 else "VIOLATION"),
    ("s4 scierc prereg mirror", f"annotates the reverse direction in {SCN['reverse_any_total']} of "
     f"{SCN['train_dev_gold']:,} triples"),
    ("s4 scierc seven relations", "OK" if len(_scierc_rels) == 7 else f"VIOLATION: {len(_scierc_rels)}"),
    ("s4 scierc one-shot 100 docs", "OK" if FACTS["scierc_meta"]["n_docs"] == 100 else "VIOLATION"),
    # §5 前沿诚实段（E1）
    ("frontier bests", f"the best F1 is {q(max(r['best_top1_mirror']['F1'] for s, r in FRONT.items() if s != 'scierc2'), 3)} "
     f"on the development documents, {q(FRONT['rdhold2']['best_top1_mirror']['F1'])} on batch 2 and "
     f"{q(FRONT['rdhold3']['best_top1_mirror']['F1'])} on batch 3"),
    ("frontier batch-3 CIs", "OK" if all(FCM["rdhold3"][f"tau={t}"]["v1_minus_mirror_ci"][0] > 0 for t in (0.25, 0.3, 0.35, 0.4))
     else "VIOLATION"),
    ("frontier batch-2 indistinguishable", "OK" if all(FCM["rdhold2"][f"tau={t}"]["v1_minus_mirror_ci"][0] < 0 < FCM["rdhold2"][f"tau={t}"]["v1_minus_mirror_ci"][1]
                                                       for t in (0.25, 0.3, 0.35, 0.4)) else "VIOLATION"),
    ("frontier oracle gap", "OK" if abs((FRONT["rdhold2"]["best_top1_mirror"]["F1"] - H[V1]["F1"]) - 0.0038) < 0.0006 else "VIOLATION"),
    ("scierc frontier tops", f"the variant tops out at {q(FRONT['scierc2']['best_top1_mirror']['F1'])} (at $\\tau = 0.5$, "
     f"outside the four thresholds of Appendix~B) against CAFE's {q(SCI[SCIEF]['F1'])}"),
    # §5 SciERC 结果段
    ("scierc para gate", "0.210 against 0.139 for the extractor at its default threshold, $[+0.053$, $+0.089]$, and "
     "$[+0.032$, $+0.065]$ against $B1'$"),
    ("scierc para net", "$+0.047$ $[+0.031$, $+0.064]$"),
    ("scierc para sensitivity", "($[+0.052$, $+0.091]$; $[+0.034$, $+0.066]$)"),
    ("scierc para recal", "adds a further $+0.013$ $[+0.007$, $+0.019]$"),
    ("scierc para b2b3", "consensus-only reaches 0.213 and Dawid--Skene 0.197"),
    ("scierc consensus-only above", "The consensus-only point estimate is in fact 0.003 above the frozen rule's"),
    ("scierc aggregation intervals",
     f"neither separating from CAFE ($[{q(SCI[SCIEF]['diff_vs_LLM-only vote>=3_ci'][0], 3, True)}, "
     f"{q(SCI[SCIEF]['diff_vs_LLM-only vote>=3_ci'][1], 3, True)}]$ and "
     f"$[{q(SCI[SCIEF]['diff_vs_Dawid-Skene evidence rule_ci'][0], 3, True)}, "
     f"{q(SCI[SCIEF]['diff_vs_Dawid-Skene evidence rule_ci'][1], 3, True)}]$)"),
    ("scierc sensitivity intervals match artefact", "OK" if
     (q(SCI[SCIE7]["diff_vs_" + SCIB1 + "_ci"][0], 3, True) == "+0.052" and q(SCI[SCIE7]["diff_vs_" + SCIB1 + "_ci"][1], 3, True) == "+0.091"
      and q(SCI[SCIE7]["diff_vs_" + SCIB1P + "_ci"][0], 3, True) == "+0.034" and q(SCI[SCIE7]["diff_vs_" + SCIB1P + "_ci"][1], 3, True) == "+0.066")
     else "VIOLATION"),
    ("scierc recal interval matches artefact", "OK" if
     (q(SCI[SCIER]["diff_vs_" + SCIEF + "_ci"][0], 3, True) == "+0.007" and q(SCI[SCIER]["diff_vs_" + SCIEF + "_ci"][1], 3, True) == "+0.019")
     else "VIOLATION"),
    # §5 收缩段：裁判在批次 3 被解决
    ("judge batch-3 resolution", "$+0.020$ [$+0.006$, $+0.033$]"),
    ("judge resolution matches artefact", "OK" if
     (q(_b4["v1_minus_b4_ci"][0], 3, True) == "+0.006" and q(_b4["v1_minus_b4_ci"][1], 3, True) == "+0.033") else "VIOLATION"),
    # §6 门槛扫描（E2）
    ("branch sweep b3", "OK" if [q(BR["rdhold2"]["u_min_scan_f2"][f"u_min={u}"]) for u in (0, 1, 2, 3)] == ["0.174", "0.197", "0.191", "0.189"]
     and [q(BR["rdhold3"]["u_min_scan_f2"][f"u_min={u}"]) for u in (0, 1, 2, 3)] == ["0.171", "0.204", "0.195", "0.192"] else "VIOLATION"),
    ("branch sweep f", "OK" if [q(BR["rdhold2"]["f_min_scan_u1"][f"f_min={f}"]) for f in (1, 2, 3)] == ["0.198", "0.197", "0.196"]
     and [q(BR["rdhold3"]["f_min_scan_u1"][f"f_min={f}"]) for f in (1, 2, 3)] == ["0.207", "0.204", "0.204"] else "VIOLATION"),
    ("branch sweep values match artefact",
     "OK" if (q(BR["rdhold3"]["u_min_scan_f2"]["u_min=0"]) == "0.171" and q(BR["rdhold3"]["u_min_scan_f2"]["u_min=1"]) == "0.204"
              and q(BR["rdhold3"]["u_min_scan_f2"]["u_min=2"]) == "0.195" and q(BR["rdhold3"]["u_min_scan_f2"]["u_min=3"]) == "0.192"
              and q(BR["rdhold3"]["f_min_scan_u1"]["f_min=1"]) == "0.207") else "VIOLATION"),
    # §6 B5 段
    ("b5 main row", f"CAFE $-$ B5 $= {q(H[V1]['F1'] - B5S['B5@5 (n=10)']['F1'], 3, True)}$ "
     f"$[{q(-B5S['B5@5 (n=10)']['diff_vs_v1_ci'][1], 3, True)}, {q(-B5S['B5@5 (n=10)']['diff_vs_v1_ci'][0], 3, True)}]$"
     f" (B5 scores 0.085 against CAFE's 0.197 at the main threshold)"),
    ("b5 main row matches artefact", "OK" if
     (q(B5S["B5@5 (n=10)"]["F1"]) == "0.085" and q(-B5S["B5@5 (n=10)"]["diff_vs_v1_ci"][1], 3, True) == "+0.085"
      and q(-B5S["B5@5 (n=10)"]["diff_vs_v1_ci"][0], 3, True) == "+0.140") else "VIOLATION"),
    ("b5 rule phrase", "keep a triple proposed by at least five of the ten"),
    ("b5 timing phrase", "was registered in amendment C, generated after the batch-3 views"),
    ("b5 configuration qualifier", "Under this configuration---one model, ten samples, temperature 0.7"),
    ("b5 curve span", "spans 0.025--0.129"),
    ("b5 curve span matches artefact", "OK" if
     (q(min(v["F1"] for k, v in B5S.items() if k.startswith("B5@"))) == "0.025"
      and q(max(v["F1"] for k, v in B5S.items() if k.startswith("B5@"))) == "0.129") else "VIOLATION"),
    ("b5 oracle", "0.129 at two votes"),
    ("b5 two-thirds", "OK" if abs(FACTS["b5"]["vote_histogram"]["1"] / FACTS["b5"]["union_triples"] - 2 / 3) < 0.05
     else "VIOLATION"),
    # E3 句
    ("exemplar transfer sentence", "transfers to within 0.006 of the cross-fitted operating point on both confirmation batches"),
    ("exemplar transfer claim matches artefact", "OK" if
     all(abs(EXC[b]["tau*_3docs"]["F1"] - EXC[b]["frozen 0.6 (cross-fitted)"]["F1"]) <= 0.006
         for b in ("rdhold2", "rdhold3")) else "VIOLATION"),
    # §7 功效段
    ("power n=245", "245 documents in total"),
    ("power judge resolution 2", "$+0.020$ $[+0.006$, $+0.033]$"),
    ("power b5 closed sentence", "stays below CAFE over its entire threshold curve"),
    # 成本段（第三轮：18.6/21.5 分钟每篇、4.4x、预算档、开发池与 SciERC 计量）
    ("cost batch-3 and b5", f"a further 52 GPU hours for 145 documents (21.5 minutes per document"
     if round(_cost3 / 3600) == 52 and round(_cost3 / 145 / 60, 1) == 21.5 and round(_cost5 / 3600) == 7 else
     f"VIOLATION: computed {_cost3 / 3600:.2f} h / {_cost3 / 145 / 60:.2f} min/doc / {_cost5 / 3600:.2f} h"),
    ("cost per-doc batch2", f"31 GPU hours in total on one GPU (18.6 minutes per document)"
     if round(G["batch2 (reported)"]["_total"] / 100 * 60, 1) == 18.6 else "VIOLATION"),
    ("cost ratio b5", "costs about $4.4\\times$ B5's compute for 0.197 against 0.085"
     if round(G["batch2 (reported)"]["_total"] / round(_cost5 / 3600), 1) == 4.4 else "VIOLATION"),
    ("cost budget tiers", "four of the eight models (half the view cost) average 0.215, a loss of 0.011"
     if q(AB["model_curve"]["k=4 (C(8,4)=70)"]["mean"]) == "0.215"
     and q(AB["sanity"]["v1_8"] - AB["model_curve"]["k=4 (C(8,4)=70)"]["mean"]) == "0.011" else "VIOLATION"),
    ("cost constrained views", "dropping the constrained views (45\\% of the view cost) loses 0.002"
     if round(round(G["batch2 (reported)"]["fsm"][0]) / round(G["batch2 (reported)"]["_total"]) * 100) == 45
     and q(AB["sanity"]["v1_8"] - AB["views"]["PA+FS"]) == "0.002" else "VIOLATION"),
    # 讨论
    ("discussion scierc intervals", "($[+0.053, +0.089]$ over the default-threshold extractor, "
     "$[+0.032, +0.065]$ over the development-optimal one)"),
    ("discussion scierc net", "($[+0.031, +0.064]$)"),
    # HacRED 表 4 五族
    ("T4 hacred rows", chr(10).join(
        f"{fam} & {q(FACTS['dev_family_vote']['HC:' + tag]['best_single'])} & "
        f"{q(FACTS['dev_family_vote']['HC:' + tag][vote]['F1'])} & ${pct}$" + _bs + "% "
        + _bs * 2
        for fam, tag, vote, pct, _bs in (
            ("Constrained stack", "stack", "vote3", "-4", chr(92)),
            ("Constrained single pass", "fsm", "vote3", "-6", chr(92)),
            ("Inventory prompt", "PA", "vote3", "-21", chr(92)),
            ("Few-shot prompt", "FS", "vote3", "-0", chr(92)),
            ("Unconstrained pass", "unc", "vote3", "-32", chr(92))))),
    ("T4 hacred rows match artefact", "OK" if
     (q(FACTS["dev_family_vote"]["HC:stack"]["best_single"]) == "0.246"
      and q(FACTS["dev_family_vote"]["HC:fsm"]["best_single"]) == "0.268"
      and q(FACTS["dev_family_vote"]["HC:PA"]["best_single"]) == "0.220"
      and q(FACTS["dev_family_vote"]["HC:FS"]["best_single"]) == "0.214"
      and q(FACTS["dev_family_vote"]["HC:unc"]["best_single"]) == "0.094") else "VIOLATION"),
]

# ---- 第三轮批次 C：结论/审计链/SciERC 表/前沿表/附录/机械件（12-16 入稿）
import hashlib
_fpr = lambda name: hashlib.sha256((P2 / "src" / name).read_bytes()).hexdigest()[:16]  # noqa: E731
_fp_rule, _fp_close = _fpr("frozen_rule.py"), _fpr("closure_rule.py")
_clb3 = H3[V11]["diff_vs_v1_ci"]
_clb3x = H3[V11]["diff_vs_B1_ci"]
_dev03 = [FRONT[s]["curve_top1_mirror"][5] for s in ("dev", "rdhold2", "rdhold3", "scierc2")]
_tau4 = (0.25, 0.3, 0.35, 0.4)
_devr = [H3[V1]["F1"] - FCM["rdhold3"][f"tau={x}"]["mirror_F1"] for x in _tau4]
_devd = [float(Decimal(str(FRONT["dev"]["cafe_reference"])) - Decimal(str(FRONT["dev"]["curve_top1_mirror"][j]))) for j in (4, 5, 6, 7)]
_perdoc = json.load(open(P2 / "paper" / "fact_extra" / "holdout_perdoc_counts.json", encoding="utf-8"))["systems"]["frozen rule (+mirror)"]
_tp, _fp = sum(_perdoc["tp"]), sum(_perdoc["fp"])
_devpool = 0.0
for _m in FACTS["ablation"]["meta"]["models17"]:
    for _a in ("redocred__prompt-assertion.jsonl", "redocred__few-shot.jsonl", "redocred__fsm.jsonl"):
        _p = P2 / "results" / _m / _a
        if _p.exists():
            for _line in open(_p, encoding="utf-8", errors="replace"):
                if _line.strip():
                    try:
                        _devpool += float(json.loads(_line).get("wall_s", 0) or 0)
                    except Exception:
                        pass
_scierccost = 0.0
for _m in FACTS["ablation"]["meta"]["canonical8"]:
    for _a in ("scierc2__prompt-assertion.jsonl", "scierc2__few-shot.jsonl", "scierc2__fsm.jsonl"):
        _p = P2 / "results" / _m / _a
        if _p.exists():
            for _line in open(_p, encoding="utf-8", errors="replace"):
                if _line.strip():
                    try:
                        _scierccost += float(json.loads(_line).get("wall_s", 0) or 0)
                    except Exception:
                        pass
_scirow = lambda key, tail: f"& {q(SCI[key]['P'])} & {q(SCI[key]['R'])} & {q(SCI[key]['F1'])} & {tail} \\\\"  # noqa: E731
_frontrow = lambda i: (f"{q(_tau4[i], 2, True).rstrip('+')} & "  # noqa: E731
    if False else
    f"{('0.25','0.30','0.35','0.40')[i]} & {q(FRONT['dev']['curve_extractor_only'][_tau4[i] and int(round(_tau4[i]*100/5))])} & "
    f"{q(FRONT['dev']['curve_top1_mirror'][int(round(_tau4[i]*20))])}") if False else None

E += [
    # 摘要层（第三轮）
    ("abstract recall qualitative", "precision more than doubles while recall falls"),
    ("abstract kappa0 clause", "unscored candidates need ten of the nominal twenty-four views"),
    ("abstract knowledge clause", "encodes schema knowledge explicitly"),
    # 结论层（#2/#11）
    ("conclusion transfers biored", "transfer without adaptation to SciERC and, post hoc, to BioRED"),
    ("conclusion frontier boundary", "the strongest variant without any language model is statistically indistinguishable from CAFE, and the separation appears only on the larger batch"),
    ("conclusion scierc tie", "on SciERC consensus-only voting matches the frozen rule"),
    ("conclusion refit", f"${q(_sci_recal['F1'] - SCI[SCIEF]['F1'], 3, True)}$ $[{q(_sci_refit_ci[0], 3, True)}$, ${q(_sci_refit_ci[1], 3, True)}]"),
    # §4 审计链（#5/#6）
    ("s4 amendment pointer", "lists every amendment with its scope"),
    ("s4 DA statement", "No statistical gate, threshold or system component was changed on the strength of the invalid runs"),
    ("s4 batch mapping", "is the invalidated first attempt (official indices 100--199)"),
    ("s4 ledger batch2 row", "official 200--317; 16 exposed + 2 exemplar docs removed (100 docs)"),
    ("s4 ledger batch3 row", "official 318--499; 37 exposed docs removed (145 docs)"),
    ("s4 fingerprint frozen rule", f"frozen rule \\texttt{{{_fp_rule}}}"
     if _fp_rule == "4e62239597a374cb" else f"VIOLATION: frozen_rule.py fingerprint {_fp_rule}"),
    ("s4 fingerprint closure", f"closure rules \\texttt{{{_fp_close}}}"
     if _fp_close == "84d8676675982c4a" else f"VIOLATION: closure_rule.py fingerprint {_fp_close}"),
    ("s4 b1prime provenance", "selected on SciERC's own development split---its best fixed threshold by development micro F1, 0.60"),
    ("s4 default threshold source", "0.3 is the default of GLiDRE's released inference code"),
    ("s4 dev optimal 0.4", "GLiDRE at 0.4, the best fixed threshold on the Re-DocRED development documents by micro F1 (" + q(FRONT['dev']['curve_extractor_only'][FACTS['frontier']['taus'].index(0.4)]) + ")"),
    ("s4 amendment F sensitivity registered", "registered in amendment F after its reference-set check failed on SciERC"),
    # §5 批 3 闭包双区间（#21）
    ("s5 closure b3 pair", f"(closure over CAFE $[{q(_clb3[0], 3, True)}$, ${q(_clb3[1], 3, True)}]$, "
     f"closure over the extractor $[{q(_clb3x[0], 3, True)}$, ${q(_clb3x[1], 3, True)}]$)"),
    # §5 前沿三件（#20）
    ("s5 frontier four thresholds", "among the four reported thresholds (0.25, 0.30, 0.35 and 0.40)"),
    ("s5 frontier dev-transfer", f"gives {q(_dev03[0])} on the development documents, {q(_dev03[1])} on batch 2, {q(_dev03[2])} on batch 3 and {q(_dev03[3])} on SciERC"),
    ("s5 frontier dev-transfer matches artefact", "OK" if
     (q(_dev03[0]) == "0.218" and q(_dev03[1]) == "0.199" and q(_dev03[2]) == "0.189" and q(_dev03[3]) == "0.151")
     else "VIOLATION"),
    ("s5 frontier ranges", f"$+{q(min(_devd))}$ to $+{q(max(_devd))}$ and $+{q(min(_devr))}$ to $+{q(max(_devr))}$"),
    ("s5 frontier ranges match artefact", "OK" if
     (q(min(_devd)) == "0.008" and q(max(_devd)) == "0.010" and q(min(_devr)) == "0.015" and q(max(_devr)) == "0.019")
     else "VIOLATION"),
    # §5 SciERC 小表（#9）
    ("Tscierc row B1", _scirow(SCIB1, p6(SCI[SCIEF]["F1"] - SCI[SCIB1]["F1"], *SCI[SCIEF]["diff_vs_" + SCIB1 + "_ci"]))),
    ("Tscierc row B1prime", _scirow(SCIB1P, p6(SCI[SCIEF]["F1"] - SCI[SCIB1P]["F1"], *SCI[SCIEF]["diff_vs_" + SCIB1P + "_ci"]))),
    ("Tscierc row backbone", _scirow("backbone (no LLM evidence, a frozen)",
     p6(SCI[SCIEF]["F1"] - SCI["backbone (no LLM evidence, a frozen)"]["F1"], *SCI[SCIEF]["diff_vs_backbone (no LLM evidence, a frozen)_ci"]))),
    ("Tscierc row vote", _scirow("LLM-only vote>=3",
     p6(SCI[SCIEF]["F1"] - SCI["LLM-only vote>=3"]["F1"], *SCI[SCIEF]["diff_vs_LLM-only vote>=3_ci"]))),
    ("Tscierc row ds", _scirow("Dawid-Skene evidence rule",
     p6(SCI[SCIEF]["F1"] - SCI["Dawid-Skene evidence rule"]["F1"], *SCI[SCIEF]["diff_vs_Dawid-Skene evidence rule_ci"]))),
    ("Tscierc row CAFE", "& " + q(SCI[SCIEF]["P"]) + " & " + q(SCI[SCIEF]["R"]) + " & \\textbf{"
     + q(SCI[SCIEF]["F1"]) + "} & --- \\"),
    ("Tscierc row seven", _scirow(SCIE7, "see text")),
    ("Tscierc row recal", _scirow(SCIER, p6(SCI[SCIEF]["F1"] - SCI[SCIER]["F1"],
     *[-x for x in reversed(SCI[SCIER]["diff_vs_" + SCIEF + "_ci"])]))),
    ("Tscierc caption gold count", "OK" if FACTS["scierc_meta"]["n_gold"] == 959 else "VIOLATION"),
    # §6 五族 + 模型台账（#14）
    ("s6 families defined", "constrained generations merged into one set, schema-closed"),
    ("s6 unconstrained family", "free generation with no inventory given"),
    ("s6 pools chain", "the development pool is 17 models, all with constrained output on Re-DocRED"),
    ("s6 vote protocol fixed", "The vote protocol is fixed per inventory"),
    ("s6 kappa mode footnote", "The frozen $\\kappa$ (6) is the mode (12 of 25) of the cross-fitting choices, not the "
     "development optimum ($\\kappa = 3$ scores $+0.005$)"
     if FACTS["frozen_rule_stability"]["times"] == 12 and FACTS["frozen_rule_stability"]["folds"] == 25
     and q(AB["thresholds"]["v_scored: 6 x0.5 -> 3.0"] - AB["sanity"]["v1_8"]) == "0.005" else "VIOLATION"),
    ("s6 ten models 100 docs", "ten models, 100 development documents of each inventory"),
    # §7（#18/#25b）
    ("s7 both columns phrase", "both columns are computed under this single estimator"),
    ("s7 four-rows phrase gone", "OK" if "all four rows satisfy" not in body else "VIOLATION"),
    ("s7 observed power caveat", "we report minimum detectable differences, not observed power"),
    ("s7 mde footnote", "changes it by up to about 16\\% for the smallest effect"),
    # §8 运维/成本/部署（#31/#32/#33）
    ("s8 ops kept", "the first confirmation batch keeps 1,804 triples over 100 documents (18 per document), of which about 520 are correct"
     if abs(_tp - 520) < 0.5 and abs(_tp + _fp - 1804) < 0.5 and abs(_tp + _fp) / _tp - 3.5 < 0.05 else
     f"VIOLATION: tp={_tp} kept={_tp + _fp}"),
    ("s8 triage ratio", "about 3.5 readings per correct triple"),
    ("s8 intended use", "candidate generation for human triage, sampled quality control and recall pools"),
    ("s8 not unreviewed", "not unreviewed insertion into a knowledge base"),
    ("s8 deployment seconds", "rule layer (selection, mirror, closure) applies in seconds per document"),
    ("s8 offline batch", "an offline batch process, not a low-latency service"),
    ("s8 privacy", "All models run locally; documents never leave the deployment machine"),
    ("s8 smoke reuse", "doubles as an acceptance check against unintended regressions"),
    ("s8 dev pool cost", "OK"
     if round(_devpool / 3600) == 119 and round(_scierccost / 3600) == 16 else
     f"VIOLATION: dev={_devpool / 3600:.1f} scierc={_scierccost / 3600:.1f}"),
    ("s8 limitations refit cost", "so zero adaptation costs about 0.013 F1 on that schema"),
    ("s8 gold entity limitation", "conditional on gold entity boundaries and types; a deployment must front an entity "
     "linker or NER system"),
    # §3（#23/#27/#28/#30）
    ("s3 canonical declaration", "is the definition of the rule"),
    ("s3 top tie rule", "if several relations share the pair's maximum score, all of them satisfy"),
    ("s3 top zero pair", "a pair on which the extractor scored nothing has no"),
    ("s3 kappa0 42pct", "is 42\\%"),
    ("s3 fallback never fired", "That case never arose in any evaluated set"),   # I4 #12: 实现无空集回退分支，稿已对齐
    ("s3 fallback returns empty", "when the extractor emits nothing the rule returns the empty set"),
    ("s3 worked example scierc", "The SciERC transfer is the worked example of this checklist executed end to end"),
    ("s3 closure alg pointer", "the registered closure extension is given in Appendix~J"),
    ("s3 closure once semantics", "consequents added during the pass do not seed further inference"),
    ("s3 checklist min docs", "re-fit on $\\ge$100 new dev documents"),
    ("s3 fig caption equivalence", "the conditions shown are equivalent to the equation's first line"),
    # §1/§2（#6b/#12/#13/#15/#16）
    ("s1 once per batch", "its confirmatory scoring ran once per batch"),
    ("s1 invalid runs pointer", "two earlier invalid scoring runs on an abandoned first batch are disclosed with the run ledger"),
    ("s1 model bias caveat", "a model's three views share that model's biases"),
    ("s2 ds two explanations", "Two explanations are compatible with that result"),
    ("s2 ds thresholds frozen", "keeping the six thresholds frozen at their development values"),
    ("s2 ds scierc hedge", "at the point-estimate level, on SciERC as well"),
    ("s2 umbrella structures", "with three different noise structures"),
    ("s2 atlop canonical", "are the canonical ATLOP"),
    ("s2 doczsre eacl", "(EACL 2026)"),
    ("s2 doczsre protocol", "samples sets of unseen relations, selects the best-scoring label per entity pair and reports macro-averaged scores"),
    ("s2 kg positioning", "Knowledge-graph construction pipelines pair such extraction with schema knowledge at scale"),
    # 附录（#8/#36/#27）
    ("app baselines b3 em", "EM posterior (60 iterations, stop when the posterior moves less than"),
    ("app baselines b4 params", "$(0.5, 0.02, 0.7, 0.95)$ (development cross-fit mode)"
     if FACTS["dev_nli_judge_frozen_shape"]["params"] == [0.5, 0.02, 0.7, 0.95] else "VIOLATION"),
    ("app frontier caption", "The four thresholds are those named in the text"),
    ("app frontier tau rows", chr(10).join(
        f"{t} & {q(FRONT['dev']['curve_extractor_only'][int(round(float(t) * 20)) - 1])} & {q(FRONT['dev']['curve_top1_mirror'][int(round(float(t) * 20)) - 1])} & "
        f"$[{q(FACTS['k2fce']['dev']['by_tau'][f'tau={t}']['v1_minus_variant_ci'][0], 4, True)}, {q(FACTS['k2fce']['dev']['by_tau'][f'tau={t}']['v1_minus_variant_ci'][1], 4, True)}]$ & "
        f"{q(FRONT['rdhold2']['curve_extractor_only'][int(round(float(t) * 20)) - 1])} & {q(FRONT['rdhold2']['curve_top1_mirror'][int(round(float(t) * 20)) - 1])} & "
        f"$[{q(FCM['rdhold2'][f'tau={float(t)}']['v1_minus_mirror_ci'][0], 3, True)}, {q(FCM['rdhold2'][f'tau={float(t)}']['v1_minus_mirror_ci'][1], 3, True)}]$ & "
        f"{q(FRONT['rdhold3']['curve_extractor_only'][int(round(float(t) * 20)) - 1])} & {q(FRONT['rdhold3']['curve_top1_mirror'][int(round(float(t) * 20)) - 1])} & "
        f"$[{q(FCM['rdhold3'][f'tau={float(t)}']['v1_minus_mirror_ci'][0], 3, True)}, {q(FCM['rdhold3'][f'tau={float(t)}']['v1_minus_mirror_ci'][1], 3, True)}]$ & "
        f"{q(FRONT['scierc2']['curve_extractor_only'][int(round(float(t) * 20)) - 1])} & {q(FRONT['scierc2']['curve_top1_mirror'][int(round(float(t) * 20)) - 1])} & "
        f"$[{q(FACTS['k2fce']['scierc']['by_tau'][f'tau={t}']['v1_minus_variant_ci'][0], 3, True)}, {q(FACTS['k2fce']['scierc']['by_tau'][f'tau={t}']['v1_minus_variant_ci'][1], 3, True)}]$ \\\\"
        for t in ("0.25", "0.30", "0.35", "0.40"))),
    ("app frontier cafe row", f"CAFE & {q(FRONT['dev']['cafe_reference'])} & & & {q(H[V1]['F1'])} & & & "
     f"{q(H3[V1]['F1'])} & & & {q(SCI[SCIEF]['F1'])} & & \\"),
    # 修正案表/台账静态行
    ("s4 amend row F", "preregisters batch 3; executes SciERC and B5; adds a seven-model SciERC sensitivity arm"),
    ("s4 amend row B", "removes inverse completion from the primary system"),
    ("s4 amend E timing", "after the batch-2 verdict; before any SciERC test view"),
]
# #42 triage 排序曲线（facts['triage']；表四行 + 正文两句）
_TR = FACTS["triage"]
_tr = lambda st, i, m: q(_TR[st]["curve"][i][m], 2 if m == "precision" else 1)  # noqa: E731
E += [("triage table rows", chr(10).join(
    f"{kk} & {_tr('batch2', i, 'precision')} ({_tr('batch2', i, 'reviews_per_correct')}) & "
    f"{_tr('batch3', i, 'precision')} ({_tr('batch3', i, 'reviews_per_correct')}) & "
    f"{_tr('scierc', i, 'precision')} \\\\"
    for i, kk in ((1, "10\\%"), (2, "25\\%"), (3, "50\\%"), (5, "100\\% (whole pool)")))),
    ("triage text 25pct", f"the top 25\\% of the kept pool arrives at a precision of "
     f"{_tr('batch2', 2, 'precision')} on batch 2 and {_tr('batch3', 2, 'precision')} on batch 3"),
    ("triage text exploratory", "all curves are post-hoc and exploratory"),
    # ---- E5 部署形态 100 篇（\S Deployment 段）----
    ("dep mentions", f"{DEPL['pred_entities']:,} predicted mentions"),
    ("dep linked", f"of which {DEPL['linkable_pred_entities']} ({q(DEPL['linked_share'] * 100, 1)}\\%) link to a gold entity"),
    ("dep coverage", f"covering {q(_cov100 * 100, 1)}\\% of the gold entities"),
    ("dep drops", f"mapping to the gold namespace drops {K1LK['systems']['frozen rule (+mirror)']['dropped_unlinkable']} of the {K1LK['systems']['frozen rule (+mirror)']['before_mapping']:,} kept triples and merges {K1LK['systems']['frozen rule (+mirror)']['merged_as_duplicates']} that resolve to the same gold entities"),
    ("dep F1", f"a micro F1 of {q(DEPS[V1]['F1'])} against {q(H[V1]['F1'])}"),
    ("dep loss", f"loss of about ${q(H[V1]['F1'] / DEPS[V1]['F1'], 1)}\\times$,"),
    ("dep recall", f"({q(H[V1]['R'])}$\\to${q(DEPS[V1]['R'])}"),
    ("dep precision", f"({q(DEPS[V1]['P'], 3)} against {q(H[V1]['P'], 3)})"),
    ("dep net", f"net contribution of the model evidence is ${q(DEPS[V1]['diff_vs_B0_observed'], 3, True)}$ "
                f"$[{q(DEPS[V1]['diff_vs_B0_ci'][0], 3, True)}, {q(DEPS[V1]['diff_vs_B0_ci'][1], 3, True)}]$"),
    ("dep closure", f"closure adds ${q(DEPS[V11]['diff_vs_v1_observed'], 3, True)}$ "
                    f"$[{q(DEPS[V11]['diff_vs_v1_ci'][0], 3, True)}, {q(DEPS[V11]['diff_vs_v1_ci'][1], 3, True)}]$"),
    ("dep vs B1", f"($[{q(DEPS[V1]['diff_vs_B1_ci'][0], 3, True)}, {q(DEPS[V1]['diff_vs_B1_ci'][1], 3, True)}]$)"),
    ("dep DS", f"Dawid--Skene scores highest here ({q(DEPS[B3]['F1'])})"),
    # ---- E1 佐证模型数分解（\S Ablation 段 + tab:corrmodels 三行）----
    ("e1 multi single", f"reach a precision of {q(_bp('rdhold2 (batch 2)', '>=3'))} "
                        f"against {q(_bp('rdhold2 (batch 2)', '1'))} for single-model corroboration"),
    ("e1 ci", f"paired interval $[{q(CORRC['rdhold2 (batch 2)']['paired_ci_95_multi_minus_single'][0], 3, True)}, "
              f"{q(CORRC['rdhold2 (batch 2)']['paired_ci_95_multi_minus_single'][1], 3, True)}]$, entirely above zero"),
    ("e1 shares", f"({q(CORRC['rdhold2 (batch 2)']['single_model_share_of_gain'] * 100, 1)}\\%, "
                  f"{q(CORRC['rdhold3 (batch 3)']['single_model_share_of_gain'] * 100, 1)}\\% and "
                  f"{q(CORRC['redocred (design, SUB8)']['single_model_share_of_gain'] * 100, 1)}\\% on the three sets)"),
    ("e1 row batch2", f"Batch 2 (100 docs) & {q(_bp('rdhold2 (batch 2)', '1'))} & "
                      f"{q(_bp('rdhold2 (batch 2)', '2'))} & "
                      f"{q(_bp('rdhold2 (batch 2)', '>=3'))} & "
                      f"${q(CORRC['rdhold2 (batch 2)']['pooled_precision_diff_multi_minus_single'], 3, True)}$ "
                      f"$[{q(CORRC['rdhold2 (batch 2)']['paired_ci_95_multi_minus_single'][0], 3, True)}, "
                      f"{q(CORRC['rdhold2 (batch 2)']['paired_ci_95_multi_minus_single'][1], 3, True)}]$ & "
                      f"{q(CORRC['rdhold2 (batch 2)']['single_model_share_of_gain'] * 100, 1)}\\% \\\\"),
    ("e1 row batch3", f"Batch 3 (145 docs) & {q(_bp('rdhold3 (batch 3)', '1'))} & "
                      f"{q(_bp('rdhold3 (batch 3)', '2'))} & "
                      f"{q(_bp('rdhold3 (batch 3)', '>=3'))} & "
                      f"${q(CORRC['rdhold3 (batch 3)']['pooled_precision_diff_multi_minus_single'], 3, True)}$ "
                      f"$[{q(CORRC['rdhold3 (batch 3)']['paired_ci_95_multi_minus_single'][0], 3, True)}, "
                      f"{q(CORRC['rdhold3 (batch 3)']['paired_ci_95_multi_minus_single'][1], 3, True)}]$ & "
                      f"{q(CORRC['rdhold3 (batch 3)']['single_model_share_of_gain'] * 100, 1)}\\% \\\\"),
    ("e1 row design", f"Design (8-model ev.) & {q(_bp('redocred (design, SUB8)', '1'))} & "
                      f"{q(_bp('redocred (design, SUB8)', '2'))} & "
                      f"{q(_bp('redocred (design, SUB8)', '>=3'))} & "
                      f"${q(CORRC['redocred (design, SUB8)']['pooled_precision_diff_multi_minus_single'], 3, True)}$ "
                      f"$[{q(CORRC['redocred (design, SUB8)']['paired_ci_95_multi_minus_single'][0], 3, True)}, "
                      f"{q(CORRC['redocred (design, SUB8)']['paired_ci_95_multi_minus_single'][1], 3, True)}]$ & "
                      f"{q(CORRC['redocred (design, SUB8)']['single_model_share_of_gain'] * 100, 1)}\\% \\\\"),
    # ---- E6 低温臂（B5 段）----
    ("b5 lowtemp range", f"stays between {q(min(_lowf1s))} and {q(max(_lowf1s))}"),
    ("b5 lowtemp best", f"({q(max(_lowf1s))} at two votes)"),
    ("b5 lowtemp main", f"the main-threshold F1 ({q(B5LOW['systems']['B5@5 (n=10)']['F1'])}) is within 0.001 of the temperature-0.7 arm"),
    # ---- BioRED 第三域迁移（段 + tab:biored 四行）----
    ("biored headline", f"reaches {q(_bio('frozen rule')['F1'])} against {q(_bio('GLiDRE@0.3 (B1)')['F1'])} for the extractor at its default threshold"),
    ("biored main ci", f"{q(_bio_d['ci'][0], 3, True)}$, ${q(_bio_d['ci'][1], 3, True)}]$,"),
    ("biored backbone diff", f"and ${q(_bio_b['observed'], 3, True)}$ $[{q(_bio_b['ci'][0], 3, True)}$, ${q(_bio_b['ci'][1], 3, True)}]$ over the extractor backbone"),
    ("biored raw diff", f"stays below it (${q(_bio_r['observed'], 3, True)}$ $[{q(_bio_r['ci'][0], 3, True)}$, ${q(_bio_r['ci'][1], 3, True)}$])"),
    ("biored precision pattern", f"(backbone {q(_bio('extractor backbone (B0)')['P'], 3)}$\\to${q(_bio('frozen rule')['P'], 3)} precision, {q(_bio('extractor backbone (B0)')['R'], 3)}$\\to${q(_bio('frozen rule')['R'], 3)} recall)"),
    ("biored honesty marker", "run as a post-hoc extension of the study (not preregistered)"),
    ("Tbiored row B1", f"& {q(_bio('GLiDRE@0.3 (B1)')['P'])} & {q(_bio('GLiDRE@0.3 (B1)')['R'])} & {q(_bio('GLiDRE@0.3 (B1)')['F1'])} " + 2 * chr(92)),
    ("Tbiored row raw", f"& {q(_bio('GLiDRE@0.02 (raw)')['P'])} & {q(_bio('GLiDRE@0.02 (raw)')['R'])} & {q(_bio('GLiDRE@0.02 (raw)')['F1'])} " + 2 * chr(92)),
    ("Tbiored row B0", f"& {q(_bio('extractor backbone (B0)')['P'])} & {q(_bio('extractor backbone (B0)')['R'])} & {q(_bio('extractor backbone (B0)')['F1'])} " + 2 * chr(92)),
    ("Tbiored row frozen", "& " + q(_bio('frozen rule')['P']) + " & " + q(_bio('frozen rule')['R']) + " & " + chr(92) + "textbf{" + q(_bio('frozen rule')['F1']) + "} " + 2 * chr(92)),
    # ---- 锚点出处（修订 D 文件，JCIP 审计同法）----
    ("s4 anchor prereg", "OK" if "0.1705" in (P2 / "docs" / "validation_prereg_amendment_D_20261205.md").read_text(encoding="utf-8") else "VIOLATION")]

# ---- T1 修订轮（R5/R7/R10/S3/S5/S9/S10/S11/EB3；工件 = fact_extra/t1* 与 docs/ 两份预注册）----
E += [
    ("T1 budget disclosure", "fixed before any validation result existed on a cost budget (about 32 GPU hours against about 119 for all seventeen)"),
    ("T1 budget values", "OK" if FACTS["t1budget"]["short8_h"] == 32 and FACTS["t1budget"]["all17_h"] == 119
     and abs(T1POOL["pool8_hours"] - 32.51) < 0.02 and abs(T1POOL["total_hours_all17"] - 118.95) < 0.02 else "VIOLATION"),
    ("T1 ledger rule disclosure", "the released cost ledger reproduces the totals but not that rule, and the exact selection criterion can no longer be reconstructed"),
    ("T1 ledger swaps", "OK" if T1POOL["swaps_17to8"] == {"in_pool_not_shortest8": ["deepseek-coder"],
     "shortest8_not_in_pool": ["GLM-4-9B"]} and
     T1POOL["swaps_16to8_given_glm_excluded"] == {"in_pool_not_shortest8_of_16": ["deepseek-coder"],
     "shortest8_of_16_not_in_pool": ["Llama-3.2-1B"]} else "VIOLATION"),
    ("T1 live evidence", "emit no triples on either confirmation batch, while its inventory view emits 13 and 4 triples"),
    ("T1 live views match", "OK" if _lv == 21 else "VIOLATION"),
    ("T1 live percentages", "equivalent to 29\\% and 48\\% of the 21-view sensitivity pool"),
    ("T1 pool7 no change", "Removing Falcon3-1B changes no reported number"),
    ("T1 pool7 identical", "OK" if abs(T1C7["pool7_full"] - T1C7["pool8_full"]) == 0.0 else "VIOLATION"),
    ("T1 closure arm", "on the development documents its 11 added triples are all wrong"),
    # 分支分解表五行由工件重建（归属已确定性化：R1>R2a>R2b 再字典序）
] + [("T1 closure table " + _arm, _lab + " & " + " & ".join(
        (lambda _c: ("%d & %d" % (_c["added"], _c["correct"])) if _c else "--- & ---")(T1CLB[_b]["branches_registered"].get(_arm))
        for _b in ("dev", "rdhold2", "rdhold3")) + " " + 2 * chr(92))
     for _arm, _lab in (("R1_p131x2", "R1 (loc.-in transitive)"), ("R2a_p1376", "R2a (capital-of arm)"),
                        ("R2b_p36", "R2b ($\\mathrm{reg.}$ capital arm)"), ("R3_p22", "R3 (shared father)"),
                        ("R4_p25", "R4 (shared mother)"))]
E += [
    ("T1 closure corrected", "a re-scoring with the corrected direction, which passes the same two gates (post hoc)"),
    ("T1 closure corrected values", "OK" if all(T1PLD is not None for _ in [0]) and
     json.load(open(P2 / "paper" / "fact_extra" / "closure_variants_rdhold2.json", encoding="utf-8"))
     ["variants"]["fix_p36"]["diff_vs_B1_ci"][0] > 0 and
     json.load(open(P2 / "paper" / "fact_extra" / "closure_variants_rdhold3.json", encoding="utf-8"))
     ["variants"]["fix_p36"]["diff_vs_v1_ci"][0] > 0 else "VIOLATION"),
    ("T1 S3 representativeness", "mean gold triples per document 28.5 against 34.2, a standardized difference of $-0.32$"),
    ("T1 S3 values", "OK" if abs(T1REPR["comparison"]["gold_triples"]["standardized_diff_removed_minus_retained"] + 0.32) < 0.005
     and T1REPR["n_removed"] == 55 and T1REPR["n_retained"] == 245 else "VIOLATION"),
    ("T1 S5 invalid runs", "One decision did draw on the second run: a decomposition of what it had kept led to the extractor-backbone row"),
    ("T1 S10 cost split", "40.9 for its 24 view files against a budget of about 32, and 13.7 for three self-consistency seed runs later voided"),
    ("T1 S10 values", "OK" if abs(FACTS["t1invalid"]["views_h"] - 40.93) < 0.01
     and abs(FACTS["t1invalid"]["b5seeds_h"] - 13.70) < 0.01 else "VIOLATION"),
    ("T1 S9 deployment triage", "the top 5\\% of the pool reaches 0.04 and the top 10\\% 0.08"),
    ("T1 S9 gold triage kept", "reading in score order spends about 3.5 readings per correct triple"),
    ("T1 EB3 pooled", "$+0.040$ $[+0.030$, $+0.052]$ over the extractor"),
    ("T1 EB3 pooled values", "OK" if abs(_pooled["point"] - 0.0402) < 0.0001
     and abs(_pooled["ci"][0] - 0.0295) < 0.0001 and abs(_pooled["ci"][1] - 0.0516) < 0.0001 else "VIOLATION"),
    ("T1 EB3 holm", "retain Holm-adjusted $p \\le 0.004$"),
    ("T1 EB3 holm values", "OK" if _pholm <= 0.0044 and len(T1PLD["holm_batch3"]) == 8 else "VIOLATION"),
    ("T1 EA6 values", "OK" if (T1VOTE["biored"]["best_single_view"]["F1"] == 0.1287
     and T1VOTE["biored"]["vote_rules"]["vote>=3"]["F1"] == 0.1622
     and abs(FACTS["k2vote"]["scierc_registered"]["best_single_view"] - 0.2151) < 1e-4
     and abs(FACTS["k2vote"]["scierc_registered"]["vote>=3"]["F1"] - 0.2126) < 1e-4
     and abs(FACTS["k2vote"]["scierc_strict_gate_only"]["vote>=3"]["F1"] - T1VOTE["scierc2"]["vote_rules"]["vote>=3"]["F1"]) < 1e-4) else "VIOLATION"),
    ("T1 curve shift", "shifts the curve by at most 0.002 at every $k$"),
    ("T1 curve shift bound", "OK" if _cshift <= 0.0024 and _cshift > 0 else "VIOLATION"),
    ("T1 cost gate sentence", "The preregistration also registered a cost gate; it is not a statistical gate, was judged not met under amendment~C"),
    ("T1 EB1 diagnosis", "every configuration returned an empty list for all 20 documents, generating 2 tokens on average"),
    # ---- 留一法（附录 N 表 tab:loo；行由工件重建，与稿件逐行比对）----
    ("T1 LOO text", "No removal flips a gate"),
    ("T1 LOO dispensable", "Falcon3-1B, which is silent and whose removal reproduces every reported figure, and Qwen2.5-0.5B, whose proposals are live but nearly redundant"),
    ("T1 LOO deepseek", f"is worth {q(-T1LOO['batches']['rdhold2']['loo']['deepseek-coder']['dF1_vs_full'])} on the first batch and {q(-T1LOO['batches']['rdhold3']['loo']['deepseek-coder']['dF1_vs_full'])} on the second"),
    ("T1 SWAP paragraph", "Pool-swap sensitivity (post hoc)"),
    # ---- KBS R1：R5 部署对照（从 deploy100_comparator.json 重建）----
    ("K1 R5 deploy bare kept", f"The plain extractor under the same predicted entities keeps 1,048 triples at a precision of {q(K1DEP['systems']['GLiDRE@0.3 (B1)']['P'])} ({q(K1DEP['systems']['GLiDRE@0.3 (B1)']['readings_per_correct'], 1)} readings per correct triple)"),
    ("K1 R5 deploy cafe", f"the frozen rule keeps {K1DEP['systems']['frozen rule (+mirror)']['kept']} at {q(K1DEP['systems']['frozen rule (+mirror)']['P'])} "
     f"({q(K1DEP['systems']['frozen rule (+mirror)']['readings_per_correct'], 1)}; {q(FACTS['k4env']['systems']['cafe']['first50']['readings_per_correct'], 1)} on the first half "
     f"and {q(FACTS['k4env']['systems']['cafe']['second50']['readings_per_correct'], 1)} on the second, against {q(FACTS['k4env']['systems']['plain_extractor']['first50']['readings_per_correct'], 1)} "
     f"and {q(FACTS['k4env']['systems']['plain_extractor']['second50']['readings_per_correct'], 1)} for the plain extractor)"),
    ("K1 R5 trade count", f"trading {K1DEP['systems']['GLiDRE@0.3 (B1)']['correct'] - K1DEP['systems']['frozen rule (+mirror)']['correct']} correct triples for about half the reading"),
    ("K1 R5 s6 ratio", f"readings per correct triple against {q(K1DEP['systems']['GLiDRE@0.3 (B1)']['readings_per_correct'], 1)} for the plain extractor"),
    # ("K1 R5 savings pct") 2026-12-22 删除：原检查拿阅读节省率核对"正确三元组减少比例"，量的对象错了；由下面的 K2 W07 取代
    # ---- KBS R1：R6 recall 工作点（从 recall_operating_points.json 重建）----
    ("K1 R6 wide recall", f"it reaches a recall of {q(K1REC['sets']['rdhold2']['wide (a=0.30, kappa=3)']['R'])} and {q(K1REC['sets']['rdhold3']['wide (a=0.30, kappa=3)']['R'])} against the extractor's {q(K1REC['sets']['rdhold2']['GLiDRE@0.3 (extractor alone)']['R'])} and {q(K1REC['sets']['rdhold3']['GLiDRE@0.3 (extractor alone)']['R'])}"),
    ("K1 R6 wide precision", f"at a precision of {q(K1REC['sets']['rdhold2']['wide (a=0.30, kappa=3)']['P'])} and {q(K1REC['sets']['rdhold3']['wide (a=0.30, kappa=3)']['P'])} against {q(K1REC['sets']['rdhold2']['GLiDRE@0.3 (extractor alone)']['P'])} and {q(K1REC['sets']['rdhold3']['GLiDRE@0.3 (extractor alone)']['P'])}"),
    ("K1 R6 wide readings", f"at {q(K1REC['sets']['rdhold2']['wide (a=0.30, kappa=3)']['readings_per_correct'], 1)} and {q(K1REC['sets']['rdhold3']['wide (a=0.30, kappa=3)']['readings_per_correct'], 1)} readings per correct triple"),
    # ---- KBS R1：R7 成本算术（从 cost_arithmetic_inputs.json 重建）----
    ("K1 R7 correct per doc", f"yields {q(K1COST['points']['CAFE default (gold entities)']['correct_per_doc'], 1)} correct triples per document"),
    ("K1 R7 gpu per correct", f"{q(K1COST['points']['CAFE default (gold entities)']['gpu_minutes_per_correct'], 1)} GPU-minutes per correct triple before any reading"),
    ("K1 R7 readings", f"a reviewer still reads {q(K1COST['points']['CAFE default (gold entities)']['readings_per_correct'], 1)} candidates per correct triple"),
    ("K1 R7 gold per doc", f"for about {q(K1COST['gold_per_doc'], 1)} gold triples"),
    ("K1 R7 annot range", f"{q(K1COST['annotation_cost_per_triple_at_T_doc']['30'], 2)} to {q(K1COST['annotation_cost_per_triple_at_T_doc']['180'], 2)} minutes per triple"),
    ("ST E1 headline", f"together they reach {q(FACTS['stE1']['batches']['rdhold2']['variant_F1'])} and {q(FACTS['stE1']['batches']['rdhold3']['variant_F1'])} (paired differences"),
    ("ST E1 gates", "OK" if all(FACTS["stE1"]["batches"][b]["paired_ci_variant_minus_frozen"][0] > 0 for b in ("rdhold2", "rdhold3")) else "VIOLATION"),
    ("ST I3 headline", f"gives micro F1 {q(FACTS['stI3']['batches']['rdhold2']['variant_F1'])} and {q(FACTS['stI3']['batches']['rdhold3']['variant_F1'])} against the frozen"),
    ("ST C1 labelfree", f"on the development documents (no annotation read) gives {q(FACTS['stC1']['batches']['rdhold2']['variant_F1'])} and {q(FACTS['stC1']['batches']['rdhold3']['variant_F1'])}"),
    ("ST I6 counterexample", f"would give {q(FACTS['stI6']['batches']['rdhold2']['variant_F1'])} and {q(FACTS['stI6']['batches']['rdhold3']['variant_F1'])}, but that support set covers 97"),
    ("ST I6 leakage proven", "OK" if (FACTS["stI6"]["batches"]["rdhold2"]["delta"] - FACTS["stC1"]["batches"]["rdhold2"]["delta"]) > 0.015
     and (FACTS["stI6"]["batches"]["rdhold3"]["delta"] - FACTS["stC1"]["batches"]["rdhold3"]["delta"]) > 0.015 else "VIOLATION"),
    ("ST E1 > I3 both batches", "OK" if all(FACTS["stVS"][b]["E1_minus_I3_ci"][0] > 0 for b in ("rdhold2", "rdhold3")) else "VIOLATION"),
    ("ST SciERC not separable", f"({q(FACTS['stSC']['E1']['F1'])} against {q(FACTS['stSC']['frozen']['F1'])}"),
    ("ST SciERC CI contains near-zero lower bound", "OK" if 0 <= FACTS["stSC"]["E1_minus_frozen_F1_ci"][0] < 0.001 else "VIOLATION"),
    ("ST live views range", f"ranges from {min(FACTS['stVS'][b]['live_views_min'] for b in ('rdhold2', 'rdhold3'))} to {max(FACTS['stVS'][b]['live_views_max'] for b in ('rdhold2', 'rdhold3'))} (mean"),
    ("ST I2 wide interval", f"Its F1 advantage over the frozen point is not separable at this resolution (paired differences $[{q(FACTS['stWIDE']['batches']['rdhold2']['paired_ci_variant_minus_frozen'][0])}, +{q(FACTS['stWIDE']['batches']['rdhold2']['paired_ci_variant_minus_frozen'][1])[1:]}]$"),
    ("ST wide both contain zero", "OK" if all(FACTS["stWIDE"]["batches"][b]["paired_ci_variant_minus_frozen"][0] < 0 < FACTS["stWIDE"]["batches"][b]["paired_ci_variant_minus_frozen"][1]
                                               for b in ("rdhold2", "rdhold3")) else "VIOLATION"),
    ("ST I6 ceiling sentence", "a type-feasibility gate that reads no annotation recovers only about 0.003 F1"),
    ("K1 R7 deploy gpu", f"{q(FACTS['k4cost']['gpu_minutes_per_correct_triple'], 1)} GPU-minutes. The method therefore"),
    ("T1 SWAP headline", f"CAFE reaches {q(T1SW['rdhold2']['frozen rule (+mirror)']['F1'])} and "
                          f"{q(T1SW['rdhold3']['frozen rule (+mirror)']['F1'])} against the registered 0.197 and 0.204"),
    ("T1 SWAP gates", "OK" if T1SW["rdhold2"]["frozen rule (+mirror)"]["diff_vs_B1_ci"][0] > 0
     and T1SW["rdhold3"]["frozen rule (+mirror)"]["diff_vs_B1_ci"][0] > 0
     and T1SW["rdhold2"]["frozen rule + closure (v1.1)"]["diff_vs_v1_ci"][0] > 0
     and T1SW["rdhold3"]["frozen rule + closure (v1.1)"]["diff_vs_B1_ci"][0] > 0 else "VIOLATION"),
    ("T1 LOO gates", "OK" if all(v["primary_gate_pass"] and v["closure_gates_pass"]
                                  for b in T1LOO["batches"].values() for v in b["loo"].values()) else "VIOLATION"),
    ("T1 EB1 diagnosis values", "OK" if (lambda d: d["n_docs"] == 20 and len(d["variants"]) == 4 and all(
        v["nonempty_docs"] == 0 and v["n_triples"] == 0 and abs(v["mean_gen_tokens"] - 2.0) < 1e-9
        for v in d["variants"].values()))(
        json.load(open(P2 / "paper" / "fact_extra" / "eb1_diagnosis.json", encoding="utf-8"))) else "VIOLATION"),
] + [(f"T1 LOO row {_ln}", f"{_ln} & {q(_b2[_lk]['F1'])} & {sci(*_b2[_lk]['diff_vs_B1_ci'])} & "
                 f"{q(_b3[_lk]['F1'])} & {sci(*_b3[_lk]['diff_vs_B1_ci'])} " + 2 * chr(92))
       for _ln, _lk in (("Falcon3-1B", "Falcon3-1B"), ("Qwen2.5-0.5B", "Qwen2.5-0.5B"), ("Qwen2.5-1.5B", "Qwen2.5-1.5B"),
                        ("Qwen2.5-7B", "Qwen2.5-7B"), ("Gemma3-4B", "Gemma3-4b"), ("Phi-4-mini", "Phi-4-mini"),
                        ("Falcon3-7B", "Falcon3-7B"), ("DeepSeek-Coder-6.7B", "deepseek-coder"))
       for _b2, _b3 in ((T1LOO["batches"]["rdhold2"]["loo"], T1LOO["batches"]["rdhold3"]["loo"]),)]

# ---- A2 错误分解表（facts['holdout_posthoc']['error_decomposition']）
_ED = FACTS["holdout_posthoc"]["error_decomposition"]
_fn = _ED["misses"]
_fp = _ED["false_positives"]
_lbl_fn = ("extractor's leading relation, rejected by the thresholds (A)",
        "scored by the extractor, not leading on its pair (B)",
        "unscored by the extractor, some view proposed it (C)",
        "proposed by nobody (D)")
_lbl_fp = ("same entity pair, wrong relation", "reversed entity pair", "wrong entity pair")
for _k, _lbl in enumerate(_lbl_fn):
    _n = (_fn["A"]["n"], _fn["B"]["n"], _fn["C"]["n"], _fn["D"]["n"])[_k]
    E += [(f"tab:errors FN row {_k}", f"\\quad {_lbl} & {_n:,} & {q(_n / _ED['fn'] * 100, 1)}\\%")]
for _k, _lbl in enumerate(_lbl_fp):
    _n = (_fp["same_pair_wrong_relation"]["n"], _fp["reversed_pair"]["n"], _fp["wrong_entity_pair"]["n"])[_k]
    E += [(f"tab:errors FP row {_k}", f"\\quad {_lbl} & {_n:,} & {q(_n / _ED['fp'] * 100, 1)}\\%")]


# ================= KBS 第二轮评审修订（K2）靶向检查：每个入稿新数字一条，期望串从工件字段拼出 =================
_F, _V, _D, _C, _B, _L, _TV = (FACTS[k] for k in ("k2fce", "k2vote", "k2ds", "k2cb17", "k2bioc", "k2lk", "k2tv"))
_d30 = _F["dev"]["by_tau"]["tau=0.30"]
_s50 = _F["scierc"]["by_tau"]["tau=0.50"]
_sc, _bi = _V["scierc_registered"], _V["biored"]
_sc3, _bi3 = _sc["vote>=3"], _bi["vote>=3"]
_scF = _sc["single_view_F1"]
_M = lambda s: _D["sets"][s]["arms"]["M"]
_reg = _C["variants"]["registered"]
_rg = _reg["rule_groups"]
_R2 = _rg["R2 (capital rule, both arms)"]
_CBR = json.load(open(P2 / "paper" / "fact_extra" / "closure_branches.json", encoding="utf-8"))
_RPV = json.load(open(P2 / "paper" / "fact_extra" / "rev_pairs.json", encoding="utf-8"))["pairs"]
_lk = _L["systems"]["frozen rule (+mirror)"]
_bt = _TV["break_even_reading_time_reviewer_time_only"]
_mc = _TV["dev_pool_model_counts"]
E += [
    # ---- W01（R1）第三腿 ----
    ("K2 W01 dev sentence", f"the interval at the variant's best threshold contains zero (difference {sd(_d30['v1_minus_variant_point'])} $[{q(_d30['v1_minus_variant_ci'][0], 3, True)}, {q(_d30['v1_minus_variant_ci'][1], 3, True)}]$ at $\\tau = 0.30$"),
    ("K2 W01 SciERC sentence", f"against CAFE's 0.210 (difference {sd(_s50['v1_minus_variant_point'])} $[{q(_s50['v1_minus_variant_ci'][0], 3, True)}, {q(_s50['v1_minus_variant_ci'][1], 3, True)}]$), every interval lies above zero"),
    ("K2 W01 two of four", "on two of the four document sets and statistically level with it on the development documents"),
    ("K2 W01 gates", "OK" if (_F["dev"]["variant_best_tau"] == 0.30 and _d30["v1_minus_variant_ci"][0] < 0 < _d30["v1_minus_variant_ci"][1]
                            and _F["dev"]["by_tau"]["tau=0.25"]["v1_minus_variant_ci"][0] < 0
                            and _F["scierc"]["variant_best_tau"] == 0.50
                            and all(v["v1_minus_variant_ci"][0] > 0 for v in _F["scierc"]["by_tau"].values())) else "VIOLATION"),
    ("K2 W01 no stale wording", "OK" if ("on three of the four document sets" not in body and "resting on point estimates" not in body
                                       and "reliable margin" not in body) else "stale third-leg wording present"),
    # ---- W02（R2）SciERC 投票口径 ----
    ("K2 W02 table G.2 SciERC row", f"SciERC test & {q(max(_scF[2::3]))} (few-shot) & {q(max(_scF[0::3]))} & {q(max(_scF[1::3]))} & {q(max(_scF[2::3]))} & {q(_sc['vote>=2']['F1'])} / {q(_sc3['F1'])} \\\\"),
    ("K2 W02 appendix G", f"vote minus best single view {sd(_sc3['vote_minus_best_single_point'])} $[{q(_sc3['vote_minus_best_single_ci'][0], 3, True)}, {q(_sc3['vote_minus_best_single_ci'][1], 3, True)}]$ on SciERC, where {_sc3['n_single_views_above']} of the 24 views exceeds the three-vote output; {sd(_bi3['vote_minus_best_single_point'])} $[{q(_bi3['vote_minus_best_single_ci'][0], 3, True)}, {q(_bi3['vote_minus_best_single_ci'][1], 3, True)}]$ on BioRED, where {_bi3['n_single_views_above']} do"),
    ("K2 W02 discussion", f"the three-vote output lies above the best single view on BioRED ({q(_bi3['F1'])} against {q(_bi['best_single_view'])}) and below it on SciERC ({q(_sc3['F1'])} against {q(_sc['best_single_view'])}), but both differences have paired intervals that contain zero"),
    ("K2 W02 gates", "OK" if (_sc3["vote_minus_best_single_ci"][0] < 0 < _sc3["vote_minus_best_single_ci"][1]
                            and _bi3["vote_minus_best_single_ci"][0] < 0 < _bi3["vote_minus_best_single_ci"][1]
                            and _sc3["n_single_views_above"] == 1 and _bi3["n_single_views_above"] == 0
                            and abs(_sc3["F1"] - SCI["LLM-only vote>=3"]["F1"]) < 1e-6) else "VIOLATION"),
    ("K2 W02 Table 4 caption", "resolved as registered in amendment E: a name that matches no inventory entry is resolved to any mention text of that entity"),
    ("K2 W02 no stale wording", "OK" if ("tops every vote" not in body and "strong-single regime" not in body
                                       and "calibrate the boundary" not in body) else "stale principle-(ii) wording present"),
    # ---- W04（R4）BioRED ----
    ("K2 W04 BioRED measured", f"{_B['mirror']['total_reverse_same_relation_gold']} of the {format(_B['train_dev_gold_triples'], ',')} training and development gold triples carry a reverse annotation"),
    ("K2 W04 BioRED gate", "OK" if (_B["mirror"]["verdict"] == "empty by measurement" and _B["mirror"]["total_reverse_same_relation_gold"] == 4
                                  and _B["train_dev_gold_triples"] == 5340 and _B["closure"]["rules"] == []) else "VIOLATION"),
    ("K2 W04 exercised scope", "were exercised end to end on SciERC and, post hoc, on BioRED---schema components measured, the development-optimal extractor threshold and the re-fitting diagnosis included"),
    ("K2 W04 no stale wording", "OK" if "empty by construction" not in body else "stale 'by construction' present"),
    # ---- W05（R5）Dawid--Skene 粒度 ----
    ("K2 W05 DS batches", f"({q(_M('rdhold2')['F1'])} and {q(_M('rdhold3')['F1'])} against CAFE's 0.197 and 0.204; paired differences {sd(_D['sets']['rdhold2']['cafe_F1'] - _M('rdhold2')['F1'])} $[{q(_M('rdhold2')['cafe_minus_arm_ci'][0], 3, True)}, {q(_M('rdhold2')['cafe_minus_arm_ci'][1], 3, True)}]$ and {sd(_D['sets']['rdhold3']['cafe_F1'] - _M('rdhold3')['F1'])} $[{q(_M('rdhold3')['cafe_minus_arm_ci'][0], 3, True)}, {q(_M('rdhold3')['cafe_minus_arm_ci'][1], 3, True)}]$)"),
    ("K2 W05 DS BioRED", f"the model-level arm reaches {q(_M('biored')['F1'])} against CAFE's {q(_D['sets']['biored']['cafe_F1'])} (difference {sd(_D['sets']['biored']['cafe_F1'] - _M('biored')['F1'])} $[{q(_M('biored')['cafe_minus_arm_ci'][0], 3, True)}, {q(_M('biored')['cafe_minus_arm_ci'][1], 3, True)}]$)"),
    ("K2 W05 caption", "The Dawid--Skene row uses the 24 views as voters with thresholds frozen at their development values; a one-vote-per-model variant is reported in"),
    ("K2 W05 baselines row", "thresholds frozen at their development values; voters: the 24 views"),
    # ("K2 W05 conclusion") K3 W10(d) 改写后由 "K3 W10 conclusion" 取代
    ("K2 W05 gates", "OK" if (abs(_D["sets"]["dev"]["arms"]["V"]["F1"] - FACTS["dev_ref"]["DS rule"]) < 1e-4
                            and abs(_D["sets"]["rdhold2"]["arms"]["V"]["F1"] - FACTS["holdout"]["Dawid-Skene evidence rule (B3)"]["F1"]) < 1e-4
                            and abs(_D["sets"]["rdhold3"]["arms"]["V"]["F1"] - FACTS["holdout3"]["Dawid-Skene evidence rule (B3)"]["F1"]) < 1e-4
                            and all(_D["sets"][s]["arms"]["M"]["cafe_minus_arm_ci"][0] > 0 for s in ("dev", "rdhold2", "rdhold3", "scierc"))
                            and _D["sets"]["biored"]["arms"]["M"]["cafe_minus_arm_ci"][1] < 0
                            and _D["sets"]["biored"]["arms"]["M-fsm"]["cafe_minus_arm_ci"][1] < 0) else "VIOLATION"),
    # ---- W06（R6）闭包准入 ----
    # ("K2 W06 design-time decomposition") K3 W08 改写后由 "K3 W08 amendment A" 取代
    ("K2 W06 capital arm", f"(its capital arm as registered adds {_reg['branches']['R2b_p36']['added']}, none correct)"),
    # ("K2 W06 R4 scored sets") K3 W08 改写后由 "K3 W08 residual" 取代
    ("K2 W06 gates", "OK" if (_rg["R4"]["passes_half_F1"] is False
                            and all(_rg[k]["passes_half_F1"] for k in ("R1", "R2 (capital rule, both arms)", "R3"))
                            and _reg["total_added"] == 188 and _reg["total_correct"] == 92
                            and abs(_C["base_F1_17"] - FACTS["dev_ref"]["v1_17"]) < 1e-4
                            and all(_CBR[b]["branches_registered"].get("R4_p25", {"correct": 0})["correct"] == 0 for b in ("dev", "rdhold2", "rdhold3"))) else "VIOLATION"),
    # ---- W07（S1）部署经济学 ----
    ("K2 W07 deployment pct", f"roughly half the reading at {q(_TV['deployment_fewer_correct_pct'], 0)}\\% fewer correct triples ({_TV['deployment_fewer_correct']} of {_TV['deployment_correct_bare_extractor']})"),
    ("K2 W07 break-even", f"priced in reviewer time alone it is cheaper whenever a reading takes less than {q(_bt['T_doc=30'], 2)} to {q(_bt['T_doc=180'], 2)} minutes"),
    ("K2 W07 same-clock assumption", "so, counting a GPU-minute and a reviewer-minute on the same clock, the candidate route is cheaper only"),
    ("K2 W07 gates", "OK" if (round(_TV["deployment_fewer_correct_pct"]) == 11 and _TV["deployment_correct_cafe"] == 142
                            and _TV["deployment_correct_bare_extractor"] == 159 and _TV["deployment_fewer_correct"] == 17) else "VIOLATION"),
    ("K2 W07 no stale 44", "OK" if "44\\% fewer" not in body else "stale 44% present"),
    # ---- W08（S2①）映射去重 ----
    ("K2 W08 mapping", f"mapping to the gold namespace drops {_lk['dropped_unlinkable']} of the {_lk['before_mapping']:,} kept triples and merges {_lk['merged_as_duplicates']} that resolve to the same gold entities"),
    ("K2 W08 gate", "OK" if (_lk["before_mapping"] == 1090 and _lk["after_mapping"] == 717 and _lk["merged_as_duplicates"] == 197
                           and _lk["kept"] == K1DEP["systems"]["frozen rule (+mirror)"]["kept"]
                           and _L["systems"]["GLiDRE@0.3 (B1)"]["kept"] == K1DEP["systems"]["GLiDRE@0.3 (B1)"]["kept"]) else "VIOLATION"),
    # ---- W09–W20 ----
    ("K2 W09 FP share scope", "wrong entity pairs (64.5\\% of false positives on the first batch)"),
    ("K2 W10 Holm family", "the six beyond the registered gates, including the entailment judge"),
    ("K2 W10 gate", "OK" if (len(T1PLD["holm_batch3"]) == 8
                           and sum(1 for k in T1PLD["holm_batch3"] if "closure" in k) == 2
                           and not any("GLiDRE@0.3 (B1)" in k and "closure" not in k for k in T1PLD["holm_batch3"])) else "VIOLATION"),
    ("K2 W11 conclusion quantifier", "beats the extractor alone at both of its thresholds and the no-evidence backbone, with every paired interval entirely above zero"),
    ("K2 W12 Table N.2 note", "Differences quoted in the text are computed on unrounded values."),
    ("K2 W13 AUC count", "across the 17 models (16 with computable confidence on Re-DocRED) the AUC ranges"),
    ("K2 W13 bidirectionality denominator", "the 15 models that predict triples on mirrored relations"),
    ("K2 W13 pools paragraph", "the development pool is 17 models, all with constrained output on Re-DocRED; the confidence analysis uses the 16 with computable confidence scores, and the bidirectionality measurement the 15 that predict on relations with a schema mirror"),
    ("K2 W13 gate", "OK" if (_mc["pool"] == 17 and _mc["with_constrained_output_on_dev100"] == 17
                           and _mc["with_computable_confidence"] == 16 and _mc["with_predictions_on_mirrored_relations"] == 15) else "VIOLATION"),
    ("K2 W15 closure condition", "closed for seven of the ten mirror-table entries"),
    ("K2 W15 gate", "OK" if (len(_RPV) == 10 and sum(1 for v in _RPV.values() if v["rate"] == 1.0) == 7) else "VIOLATION"),
    ("K2 W16 HacRED role", "HacRED's 100 development documents are not an evaluation set"),
    ("K2 W17 smoke gate", "an intended change---model, prompt or decoder---requires recalibrating the floors on the development documents first"),
    # ("K2 W18 abstract deployment") K3 W21 压缩后由 "K3 abstract BioRED clause" 承载
    ("K2 W18 abstract gold entities", "Transplanted unchanged, with gold entities, the rule passes its preregistered gate on SciERC"),
    ("K2 W18 conclusion marker", "in that unregistered measurement (its second half added post hoc) the model evidence remains entirely above zero"),
    ("K2 W18 no stale marker", "OK" if "the second half is post hoc" not in body else "stale post-hoc marker present"),
    ("K2 W20 DocZSRE-SI", "selects the best-scoring label per entity pair and reports macro-averaged scores"),
    # ---- 投稿打包（W03）----
    ("K2 W03 package", "OK" if ("REPO-URL-PENDING" not in TEX and TEX.count("\\todo{") == 0
                              and "https://github.com/lutttw/cafe-docre" in body
                              and "\\emailauthor{luhao@aeu.edu.cn}{Hao Lu}" in TEX
                              and "\\csgdef{mark@corau1}{1}" in TEX) else "placeholder, repository URL or corresponding-author data missing"),
    ("K2 W03 cover letter", "OK" if ("luhao@aeu.edu.cn" in Path(r"E:/WorkBuddy/paper7_CAFE/kbs/cover_letter_kbs.md").read_text(encoding="utf-8")
                                 and "being finalized" not in Path(r"E:/WorkBuddy/paper7_CAFE/kbs/cover_letter_kbs.md").read_text(encoding="utf-8")) else "VIOLATION"),
]

# ---- K2 KB1（R4 完整修复）：BioRED 的 B1' 与 a 重拟合诊断臂 ----
_BC, _BX = FACTS["k2bcal"], FACTS["k2bext"]
_SX, _DX = _BX["systems"], _BX["paired_differences"]
_tau = _BC["B1prime"]["threshold"]
_are = _BC["recalibration"]["a_recal"]
_B1P = "GLiDRE@B1prime (dev-optimal threshold)"
_REC = "frozen rule, a re-fitted"
_BR = FACTS["biored"]["systems"] if "biored" in FACTS and "systems" in FACTS["biored"] else json.load(open(P2 / "paper" / "fact_extra" / "biored_result.json", encoding="utf-8"))["systems"]
E += [
    ("K2 KB1 Table 5 B1prime row", f"GLiDRE at {q(_tau, 2)} (dev-optimal; post hoc) & {q(_SX[_B1P]['P'])} & {q(_SX[_B1P]['R'])} & {q(_SX[_B1P]['F1'])} \\\\"),
    ("K2 KB1 Table 5 refit row", f"CAFE, $a$ re-fitted (post hoc) & {q(_SX[_REC]['P'])} & {q(_SX[_REC]['R'])} & {q(_SX[_REC]['F1'])} \\\\"),
    ("K2 KB1 text B1prime", f"the extractor at its BioRED development-optimal threshold ({q(_tau, 2)}, the edge of the threshold grid; F1 {q(_SX[_B1P]['F1'])})"),
    ("K2 KB1 text refit", f"re-fitted from the BioRED training quantiles ({q(_are, 2)}) reaches {q(_SX[_REC]['F1'])}"),
    ("K2 KB1 grid edge", "OK" if _tau == min(float(k) for k in _BC["B1prime"]["grid"]) else "not at the grid edge (drop the clause)"),
    ("K2 KB1 Table 5 caption", f"the dev-optimal threshold is the best fixed threshold on the BioRED development documents ({q(_tau, 2)}, the edge of the grid) and the re-fitted $a$ comes from the BioRED training quantiles, both computed after the test result was known; the mirror table and closure rules are measured empty on this schema"),
    ("K2 KB1 gates", "OK" if (abs(_SX["frozen rule"]["F1"] - _BR["frozen rule"]["F1"]) < 1e-9
                            and abs(_SX["GLiDRE@0.3 (default threshold)"]["F1"] - _BR["GLiDRE@0.3 (B1)"]["F1"]) < 1e-9
                            and abs(_SX["extractor backbone (no model evidence)"]["F1"] - _BR["extractor backbone (B0)"]["F1"]) < 1e-9
                            and _BC["B1prime"]["dev_micro_F1"] == max(_BC["B1prime"]["grid"].values())
                            and _tau == min(float(k) for k, v in _BC["B1prime"]["grid"].items() if v == max(_BC["B1prime"]["grid"].values()))
                            and 0 < _are < 1 and _BC["B1prime"]["dev_documents"] == 100
                            and _BC["recalibration"]["biored_train_candidates"] > 0) else "VIOLATION"),
]

# ================= KBS 第三轮修订（K3）靶向检查 =================
_bio = FACTS["k3bio"]["rows"]
_v = _bio["consensus-only (vote >= 3 of 24 views)"]
_vd = _bio["view-level Dawid--Skene evidence rule"]
_h = FACTS["k3hal"]["halves"]
_d2 = FACTS["k3den"]["reweighted"]["rdhold2"]["bounds"]
_d3 = FACTS["k3den"]["reweighted"]["rdhold3"]["bounds"]
_i8 = FACTS["k3clo"]["sets"]["8 models"]["isolated"]
_dj = FACTS["k3demo"]["rows"]["cafe_on_judge_a_opt"]
_jl = FACTS["k3demo"]["rows"]["judge_alone_dev_optimal"]
_cx = FACTS["k3cost"]
def _sci(lo, hi):
    return "$[%s, %s]$" % (q(lo, 3, True), q(hi, 3, True))
E += [
    ("K3 W10 Table5 vote row", f"Consensus-only ($\\ge3$/24 views; post hoc) & {q(_v['P'])} & {q(_v['R'])} & {q(_v['F1'])} \\\\"),
    ("K3 W10 Table5 ds row", f"View-level Dawid--Skene (post hoc) & {q(_vd['P'])} & {q(_vd['R'])} & {q(_vd['F1'])} \\\\"),
    ("K3 W10 text aggregators", f"consensus-only voting (F1 {q(_v['F1'])}) by {sd(_v['comparator_minus_frozen_point'])} {_sci(*_v['comparator_minus_frozen_ci'])} and the view-level Dawid--Skene rule ({q(_vd['F1'])}) by {sd(_vd['comparator_minus_frozen_point'])} {_sci(*_vd['comparator_minus_frozen_ci'])}"),
    ("K3 W10 principle ii", "on BioRED it falls below plain voting (0.162 against 0.078, post hoc)"),
    ("K3 W10 conclusion", "on BioRED, post hoc, consensus-only voting and both Dawid--Skene arms outscore the frozen rule"),
    ("K3 W10 gates", "OK" if (_v["comparator_minus_frozen_ci"][0] > 0 and _vd["comparator_minus_frozen_ci"][0] > 0
                             and abs(_v["F1"] - 0.1622) < 1e-4 and abs(_vd["F1"] - 0.1082) < 1e-4) else "VIOLATION"),
    ("K3 W14 halves frozen row", f"Frozen rule (+mirror) & {q(_h['first50']['frozen rule (+mirror)']['P'])} / {q(_h['first50']['frozen rule (+mirror)']['R'])} / {q(_h['first50']['frozen rule (+mirror)']['F1'])} & "
                               f"{q(_h['second50']['frozen rule (+mirror)']['P'])} / {q(_h['second50']['frozen rule (+mirror)']['R'])} / {q(_h['second50']['frozen rule (+mirror)']['F1'])} & "
                               f"{q(_h['all100']['frozen rule (+mirror)']['P'])} / {q(_h['all100']['frozen rule (+mirror)']['R'])} / {q(_h['all100']['frozen rule (+mirror)']['F1'])} \\\\"),
    ("K3 W14 precision clause", "though not on the first half alone (0.244; Table"),
    ("K3 W14 gates", "OK" if (abs(_h["first50"]["frozen rule (+mirror)"]["F1"] - 0.061090) < 1e-6
                            and abs(_h["all100"]["frozen rule (+mirror)"]["F1"] - 0.070982) < 1e-6
                            and _h["first50"]["_net_evidence_ci"][0] > 0) else "VIOLATION"),
    ("K3 W07 density", f"leaves the primary intervals above zero ({_sci(*_d2)} and {_sci(*_d3)}, post hoc)"),
    ("K3 W07 gates", "OK" if (_d2[0] > 0 and _d3[0] > 0 and abs(FACTS["k3den"]["unweighted_gate_check"]["rdhold2"][0] - 0.0133) < 5e-4) else "VIOLATION"),
    ("K3 W08 amendment A", "transitivity 0.65 with eight models and 0.51 with seventeen, the capital rule 0.31 and 0.29, shared father 0.57 and 0.57, shared mother 0.55 and 0.55"),
    ("K3 W08 residual", "keeps a residual of 2 added and none correct: its conclusions nearly coincide with the shared-father rule's (44 against 42 added, 24 correct each)"),
    ("K3 W08 no stale wording", "OK" if "The design-time per-rule figures were not recorded" not in body else "stale 'not recorded' present"),
    ("K3 W08 gates", "OK" if (abs(_i8["R4 shared mother"]["precision"] - 0.545) < 5e-3 and _i8["R4 shared mother"]["added"] == 44
                            and abs(_i8["R1"]["precision"] - 0.648) < 5e-3) else "VIOLATION"),
    ("K3 W11 ATLOP", "learns an entity-pair-dependent decision threshold from labels"),
    ("K3 W11 no stale", "OK" if "class-wise decision threshold" not in body else "stale 'class-wise' present"),
    ("K3 W12 R2a", r"R2a (capital-of arm): $(h, \text{loc.-in-adm.}, m) \wedge (m, \text{capital-of}, t) \Rightarrow (h, \text{country}, t)$\;"),
    ("K3 W13 mirror rates", "the family rate is 0.79 when measured in the father direction and 0.99 when either parent counts"),
    ("K3 W17 cost", f"the BioRED test-set views {q(_cx['biored_views']['hours'], 0)} and the predicted-entity regeneration for the deployment measurement {q(_cx['predicted_entity_regeneration']['hours'], 0)} GPU hours"),
    ("K3 demo text", f"moves the judge alone's {q(_jl['F1'])} to {q(_dj['F1'])} ({sd(_dj['minus_judge_alone_point'])} {_sci(*_dj['minus_judge_alone_ci'])}, post hoc; supplementary material, Section~S1)"),
    ("K3 demo gates", "OK" if (_dj["minus_judge_alone_ci"][0] > 0 and abs(FACTS["k3demo"]["a_opt"] - 0.6) < 1e-9
                             and abs(FACTS["k3demo"]["dev_gate_frozen_rule_glidre"] - 0.2254) < 1e-4) else "VIOLATION"),
    ("K3 ledger rows", "Deployment form & batch 2 documents, predicted entities & 2 (halves) & post hoc"),
    ("K3 GLiNER license", "GLiNER-base (urchade/gliner\\_base): CC BY-NC 4.0 (non-commercial)"),
    ("K3 W09 both runs", "all were frozen before both invalid scoring runs"),
    ("K3 W03 conclusion", "cheap readers whose errors do not coincide"),
    ("K3 abstract BioRED clause", "while voting outscores it"),
    ("K3 highlights", "OK" if ("Gold-entity confirmations: 0.197 vs 0.164 and 0.204 vs 0.159, CIs above 0" in Path(r"E:/WorkBuddy/paper7_CAFE/kbs/highlights_kbs.tex").read_text(encoding="utf-8")) else "VIOLATION"),
    ("K3 cover letter", "OK" if ("supplementary material file" in Path(r"E:/WorkBuddy/paper7_CAFE/kbs/cover_letter_kbs.md").read_text(encoding="utf-8")) else "VIOLATION"),
    ("K3 supplement exists", "OK" if ("Second-scorer demonstration" in body and "Section~S2" in body) else "VIOLATION"),
]

# ================= KBS 第四轮修订（K4）靶向检查 =================
_ceil = FACTS["k4ceil"]
_ctot = _ceil["halves"]["all100"]
_cost = FACTS["k4cost"]
_env = FACTS["k4env"]["systems"]
_cb = json.load(open(P2 / "paper" / "fact_extra" / "closure_branches.json", encoding="utf-8"))
_r4sum = sum(_cb[b]["branches_registered"].get("R4_p25", {}).get("added", 0) for b in ("rdhold2", "rdhold3"))
_lic = {r["requested"]: r for r in FACTS["k4lic"]["rows"]}
_abst = TEX.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]
_abst = re.sub(r"(?m)(?<!\\)%.*$", "", _abst).replace(r"\par", " ")
_abst_words = len([w for w in re.split(r"\s+", _abst) if re.search(r"[A-Za-z0-9]", w)])
E += [
    # 摘要（C5 候选，249 词）
    ("K4 abstract defects", "cost gate unmet; evidence-pool rule an erratum"),
    ("K4 abstract arm", "one closure arm registered in the wrong direction"),
    ("K4 abstract no-LLM", "The strongest language-model-free variant ties on the first batch"),
    ("K4 abstract words", "OK" if _abst_words <= 250 else "VIOLATION: abstract has %d words" % _abst_words),
    # §1 有界性 + R2b
    ("K4 s1 boundedness", "on a schema without mirror or closure conventions (SciERC and BioRED here) that layer is the rule and the protocol themselves"),
    ("K4 s1 arm", "one closure arm was registered with the wrong direction and is scored as registered"),
    # §3.3 双镜像 / §3.4 规则级 + 计数
    ("K4 s33 mirrors", "takes both mirrors, \\emph{father} and \\emph{mother}, in the reference implementation"),
    ("K4 s34 rulelevel", "a rule-level test, not an arm-level one"),
    ("K4 s34 count", f"and {_r4sum} on the confirmation batches, none correct"),
    # §4.2
    ("K4 s42 erratum", "description therefore remains an erratum"),
    ("K4 s42 seed", "resampled documents (seed 0; the implementation is"),
    ("K4 s42 ratify", "were ratified by the authors on 2026-12-22"),
    # §5.2
    ("K4 s52 gliner lic", "CC BY-NC 4.0, non-commercial, Appendix"),
    ("K4 s52 ceiling", f"both link, {_ctot['both_endpoint_covered']} of 3,481 or {q(_ceil['ceiling_triple_level'] * 100, 1)}\\%, "
     f"and the measured form reaches about {q(_ceil['fraction_of_ceiling'] * 100, 0)}\\% of that bound"),
    ("K4 table6 note", "The timing of the first 50 inventories is author-reported; no registrable record exists"),
    ("K4 table6 logs", "The scoring logs of both halves are in the public repository"),
    # §6
    ("K4 s6 claim", "the increment over plain voting is established on Re-DocRED only"),
    ("K4 s6 ceiling2", f"entity coverage bounds recall at {q(_ceil['ceiling_triple_level'])}, of which the measured form reaches 0.041"),
    ("K4 s6 scope", "(only GLiDRE was run"),
    ("K4 s6 nc licence", "is the one component under a non-commercial licence (CC BY-NC 4.0; Appendix"),
    ("K4 s6 nc consequence", "which changes the 40.9\\% coverage and every downstream number"),
    ("K4 s6 cost", f"In deployment, on the deployment run's own metering ({q(_cost['minutes_per_document'], 1)} minutes per document, "
     f"{q(_cost['correct_per_document'], 2)} correct triples per document), the machine cost per correct triple is "
     f"{q(_cost['gpu_minutes_per_correct_triple'], 1)} GPU-minutes."),
    # Limitations / §7
    ("K4 limitations nc", "also rests on a non-commercial recogniser"),
    ("K4 s7 gain", "while the gain over plain voting is established on Re-DocRED only"),
    ("K4 s7 arm line", "One closure-rule arm, as registered, infers in the wrong direction and is scored as registered"),
    # Table C.1 / I.1 / 许可工件
    ("K4 license cell", "Qwen2.5-3B (Qwen Research License)"),
    ("K4 license caption", "the model-card fields are recorded in"),
    ("K4 I1 row", "Fusion increment over plain voting & --- & measure on the new schema before claiming transfer"),
    ("K4 license gates", "OK" if (_lic["urchade/gliner_base"]["license"] == "cc-by-nc-4.0"
                                  and _lic["Qwen/Qwen2.5-3B"]["license"] == "other"
                                  and _lic["Qwen/Qwen2.5-3B"]["license_name"] == "qwen-research"
                                  and _lic["microsoft/Phi-4-mini-instruct"]["license"] == "mit"
                                  and _lic["zai-org/glm-4-9b-chat"]["license_name"] == "glm-4"
                                  and len(FACTS["k4lic"]["rows"]) == 18) else "VIOLATION"),
    # 负向断言：被替换的旧表述不得残留
    ("K4 no stale ceiling", "OK" if ("is the hard ceiling" not in body and "caps recall at" not in body) else "VIOLATION: stale ceiling wording"),
    ("K4 no stale cost", "OK" if "13.1" not in body else "VIOLATION: stale 13.1"),
    ("K4 no stale count", "OK" if "6 on the confirmation" not in body else "VIOLATION: stale count"),
    ("K4 no stale inverse", "OK" if "unique inverse" not in body else "VIOLATION: stale unique inverse"),
    ("K4 no stale live", "OK" if "twenty-one live" not in body else "VIOLATION: stale live-views parenthesis"),
]


# ================= KBS 第五轮修订（K5）靶向检查 =================
_wk = FACTS["k5wk"]
_ord = FACTS["k5ord"]
_err = FACTS["k5err"]
_tok = FACTS["k5tok"]["tokens_per_document_by_view_family"]
_devM = FACTS["k2ds"]["sets"]["dev"]["arms"]["M"]
_sciM = FACTS["k2ds"]["sets"]["scierc"]["arms"]["M"]
_b2r = FACTS["k2ds"]["sets"]["rdhold2"]["arms"]["M-refit"]
_b3r = FACTS["k2ds"]["sets"]["rdhold3"]["arms"]["M-refit"]
_e10 = next(p for p in _ord["votes_order"] if p["k_frac"] == 0.10)
_e5 = next(p for p in _ord["votes_order"] if p["k_frac"] == 0.05)
_ll = [r for r in _err["ledger_sorted_by_hours"] if r["model"] == "Llama-3.2-1B"][0]["hours"]
_dp = [r for r in _err["ledger_sorted_by_hours"] if r["model"] == "deepseek-coder"][0]["hours"]
E += [
    # R1 题注方向（同句式扫描：方向词必须与差值定义一致）
    ("K5 T3 caption above", "so a negative value means the system is above CAFE"),
    ("K5 T3 no stale direction", "OK" if "the system is below CAFE" not in body else "VIOLATION: stale below-CAFE"),
    ("K5 T4 caption direction", "so a negative value means the system is above the frozen rule"),
    # R2 Table 6 题注条件性
    ("K5 T6 caption conditional", "Scored against gold triples; entities predicted (GLiNER) and linked"),
    ("K5 T6 no stale gold-entities", "OK" if "Micro F1 with gold entities" not in body else "VIOLATION: stale with-gold-entities caption"),
    # R5 归因句（29/5/7 从工件拼）
    ("K5 worked attribution", f"and leaves 41 of the 51 gold triples missed---{_wk['missed_no_source']} were "
     f"proposed by no source and therefore cannot be recovered by selecting among available candidates, while "
     f"{_wk['missed_view_proposed_rejected']} were proposed by a view but rejected by the rule and "
     f"{_wk['missed_extractor_only']} were scored only by the extractor"),
    ("K5 worked no stale", "OK" if "because no view proposed them" not in body else "VIOLATION: stale attribution"),
    # R7/R16 DS 句（模型级 + M-refit）
    ("K5 ds model dev", f"CAFE minus the model-level replacement is $+{q(FACTS['k2ds']['sets']['dev']['cafe_F1'] - _devM['F1'])}$ "
     f"$[{q(_devM['cafe_minus_arm_ci'][0])}, {q(_devM['cafe_minus_arm_ci'][1])}]$ on the development documents"),
    ("K5 ds model scierc", f"and $+{q(FACTS['k2ds']['sets']['scierc']['cafe_F1'] - _sciM['F1'])}$ "
     f"$[{q(_sciM['cafe_minus_arm_ci'][0])}, {q(_sciM['cafe_minus_arm_ci'][1])}]$ on SciERC"),
    ("K5 ds no stale granularity", "OK" if "the same holds on the development documents and on SciERC" not in body else "VIOLATION: stale granularity sentence"),
    ("K5 mrefit", f"a threshold-refitted model-level variant does not close the gap either (${q(FACTS['k2ds']['refit_dev_F1'])}$ "
     f"on the development documents; ${q(_b2r['F1'])}$ and ${q(_b3r['F1'])}$ on the two batches, CAFE above "
     f"it by $[{q(_b2r['cafe_minus_arm_ci'][0])}, {q(_b2r['cafe_minus_arm_ci'][1])}]$ and $[{q(_b3r['cafe_minus_arm_ci'][0])}, {q(_b3r['cafe_minus_arm_ci'][1])}]$)"),
    # R8 erratum 有界序列 + 机器记录
    ("K5 erratum bounded", "remains an erratum, with no claim that the mismatch is limited to one position "
     "(full ledger and pool-swap sensitivity in supplementary material"),
    ("K5 machine records", "deployment\\_freeze\\_record.json"),
    ("K5 deploy log pointer", "deploy\\_scoring\\_20261222.log"),
    # R9 示例出处
    ("K5 exemplar provenance", "are re-selected by the registered rule from each new schema's training gold: SciERC training documents 0, 5 and 9"),
    ("K5 biored exemplar", "BioRED uses the Re-DocRED development documents 190, 202 and 204"),
    ("K5 exemplar no stale", "OK" if "used as-is on SciERC" not in body else "VIOLATION: stale as-is"),
    ("K5 I1 exemplar row", "Prompt templates \\& exemplar rule & verbatim & re-select exemplars from new-schema training gold"),
    # R10 label-free 限定
    ("K5 abstract qualifier", "without annotation on evaluated documents"),
    ("K5 s1 qualifier", "without any labelled document from the target corpus"),
    # R12 frontier 句
    ("K5 frontier honest", "statistically level with it on the development documents (the point estimate favours CAFE"),
    ("K5 frontier no stale", "OK" if "level with it on the development documents by point estimate" not in body else "VIOLATION: stale level-by-point"),
    # R13 准入括注
    ("K5 admission qualifier", "unscored-branch admissions on the first batch; 52 scored candidates"),
    # R14 预承诺半结论
    ("K5 precommitted half", "on the first 50 alone it does not separate either ($0.061$ against $0.060$, $[-0.015, +0.018]$"),
    # R15 可移植
    ("K5 schema-migration wording", "the schema-migration obligations of Appendix"),
    ("K5 extractor-swap status", "not yet exercised; only GLiDRE was run"),
    ("K5 supplement scorer reword", "accepts a second scoring function on the same candidate pool"),
    # R17 token 归一
    ("K5 tokens normalized", f"the constrained views generate about {round(_tok['constrained']['tokens_per_document'])} tokens and the "
     f"unconstrained ones {round(_tok['unconstrained (PA)']['tokens_per_document'])} and {round(_tok['unconstrained (FS)']['tokens_per_document'])}"),
    # R18 动机-成本闭合
    ("K5 motivation closure", "the conclusion anticipates the verdict---the route is justified by label-free selection and auditability, not by machine cost"),
    # R19 intended-use 曲线句
    ("K5 vote ordering", f"ordering the same pool by vote count does work---the top 5\\% reaches a precision of {q(_e5['precision'], 2)} "
     f"and the top 10\\% {q(_e10['precision'], 2)}, against {q(_ord['gates']['extractor_top5'], 2)} and {q(_ord['gates']['extractor_top10'], 2)} under extractor-score order"),
    # R20 post hoc 两处
    ("K5 s7 posthoc", "and the separation appears only on the larger batch, post hoc;"),
    ("K5 limitations posthoc", "resolved in CAFE's favour on the second batch, post hoc"),
    # S1/S3/S4
    ("K5 s1 plural", "admits wrong ones alongside the right"),
    ("K5 abstract erratum wording", "cost gate unmet; evidence-pool rule an erratum"),
    ("K5 s4 range label", "34.8 gold triples per document on the first confirmation batch"),
    # R3 Data availability 许可句
    ("K5 data license sentence", "the data files carry their source-dataset licenses (SciERC CC BY-SA, BioRED research-only"),
    # R11 双引
    ("K5 ratner dual cite", "OK" if "ratner2016dataprogramming" in TEX else "VIOLATION: dual cite missing"),
    # 负向断言：S4 之外不得再有裸 34.8
    ("K5 s2 appendix H", "reads the kept pool in extractor-score order"),
]


fails = [(name, exp) for name, exp in E if exp != "OK" and (exp == "VIOLATION" or exp not in body)]
print(f"\n[targeted] checks: {len(E)}; missing/violated: {len(fails)}")
for name, exp in fails:
    print(f"  FAIL {name}\n       expected: {exp}")
ok_named = [n for n, e in E if e in body]
print(f"[targeted] passed: {len(ok_named)}")

# ---------------------------------------------------------------- 摘要词数与 highlights
abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", TEX, flags=re.S)
words = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-']*", re.sub(r"\\%", " ", abs_m.group(1)) if abs_m else "")
print(f"\nabstract words: {len(words)}  (limit 250)  {'OK' if len(words) <= 250 else 'TOO LONG'}")
items = [x.strip() for x in re.findall(r"\\item\s+(.+)",
        Path(r"E:/WorkBuddy/paper7_CAFE/kbs/highlights_kbs.tex").read_text(encoding="utf-8"))]
print(f"highlights: {len(items)} items")
for it in items:
    print(f"  {len(it):3d} chars {'OK ' if len(it) <= 85 else 'LONG'} | {it}")
hl_ok = 3 <= len(items) <= 5 and all(len(i) <= 85 for i in items) and any("CIs above 0" in i for i in items)
sys.exit(1 if bad or fails or len(words) > 250 or not hl_ok else 0)
