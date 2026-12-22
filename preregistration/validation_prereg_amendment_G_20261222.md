# 预注册修正案 G（2026-12-22）：批次 4（Re-DocRED 官方测试集真独立确认）+ GLiREL 第二打分器臂 + 第二零样本实体识别器臂

- **授权**：作者令（2026-12-22，五席模拟评审 Major Revision 之后四项裁定）：①跑真独立确认批（B2）；
  ②GLiREL 第二打分器端到端（B1）；③部署形态跑第二个实体识别器（B3）；④主张收窄幅度待实验结果再定。
  本文件在任何新测试集生成、任何 GLiREL 推理、任何第二识别器推理之前写定；门与判决解读不得在其对应
  计分之后改写。时戳记录 = 仓库公开提交历史（本修正案随本提交推送，先于一切生成）。
- **写定时刻的 GPU 状态**：作者 ICML 线训练占用（`train_multi.py --device cuda`，18.9 GiB / 99%）。
  按既有纪律**严禁抢卡**：批次 4 与两臂的 GPU 执行由空窗守望器触发（条件见 §5），执行时点不影响本修正案
  的有效性（预注册约束的是生成/计分的先后与一次性，不是墙钟时刻）。
- **三个新测试面在写定时刻的状态**：批次 4（官方 test_revised.json）0 行视图、0 指标、0 抽取器分数；
  GLiREL 推理 0 行；第二识别器推理 0 行。

## 1. 批次 4：文档

- **来源**：官方 `test_revised.json`（500 篇、17,448 条金标三元组；本地
  `04_文档级IE/data/redocred_official_repo/data/test_revised.json`，与 `dev_revised.json` 同仓同格式），
  **按官方文件序取下标 0–99 共 100 篇**（选择规则冻结于此；无任何剔除——该文件此前零暴露，见下）。
  构建脚本 `src/make_holdout4_official.py` 断言恰好 100 篇、逐字段原样拷贝带 `src_index`。
  100 篇的金标三元组数与关系数是选择规则的确定函数，构建后如实记录进 §7（不是自由度）。
- **为什么是 test 划分**：Re-DocRED 修订标注的官方测试划分。本线全部既往工作只读 `dev_revised.json`
  （设计集 0–99、批次 2 = 200–317、批次 3 = 318–499、批次 1 = 100–199 已弃用）；q1val 探索线 100 篇
  全部落在 dev 段；SciERC/BioRED/HacRED/DWiE 是其它语料文件。
- **暴露审计**（写于任何生成之前）：全工作区脚本检索 `test_revised` 的唯一命中是 HacRED 的
  `hacred/test_revised.json`（`src/candidate_scan.py` 第 27 行），与 Re-DocRED 无关；paper5 与 ICML 线
  脚本检索无命中；GLiDRE 全 500 篇锚点（micro 0.1705）只覆盖 dev 文件。结论：**Re-DocRED test 划分
  对本项目 0 篇暴露**，批次 4 是第一个真正独立于一切设计/确认/探索读取的评测集。
- **生成期读数边界**：与批次 2/3 同口径——视图提示内嵌金标 `vertexSet` 的实体名与类型（金实体条件）；
  关系标签（`labels` 字段）在计分授权的一次性守卫放行之前不被任何脚本读取。构建、冒烟、生成阶段
  只读 `vertexSet` / `sents` / `tokenized_text`。
- **干净性核对**（`src/_verify_batch_inputs4.py`，批次 3 同款）：来源=官方 test 文件逐字段原样；
  与 dev_revised 500 篇、批次 1/2/3、冒烟集、示例文档 190/202/204 零重叠（不同文件 + 全部 `src_index`
  为 test 文件下标）；提示与开发集管线逐字节一致；文本空格比例正常；词序列等于 GLiDRE tokenized_text。

## 2. 批次 4：配置、基线与门（与批次 2/3 预注册 + 修正案 A/D 逐条相同，重申如下）

- **配置**：冻结规则原样（`src/frozen_rule.py`，指纹 4e62239597a374cb）；证据 = 同一批 8 模型 × 3 视图
  （PA / FS / fsm，fsm 带 budget-reserve 40）；few-shot 示例固定开发集第 190/202/204 篇；解码参数
  （温度 0、种子 20261031、≤3,000 新 token）与开发集/批次 2/3 完全一致。
- **指标**：文档内 micro F1；区间 = 文档级 bootstrap 2,000 次配对（同式）。
- **基线**：B1 GLiDRE@0.3、B1b GLiDRE@0.4、B2 共识 ≥3/24、B3 Dawid–Skene（阈值冻结）、B6 无镜像、
  B0 骨架、B4 蕴含裁判（NLI 为 CPU 步骤）。B5 不在批次 4 上定义（修正案 C 范围 = 批次 2）。
- **主门**：v1 高于 GLiDRE@0.3 且配对差 95% 区间整体 > 0（批次 4 的 100 篇上）。
- **净贡献规则**（修正案 D §9）：v1 − B0 区间整体 > 0 才可声称"LLM 证据在批次 4 上有净贡献"。
- **次级门**（修正案 A）：v1.1 = v1 + 闭包；v1.1 − v1 区间 > 0 且 v1.1 − GLiDRE@0.3 区间 > 0。
- **冒烟门**（判据照抄修正案 D §4，先于运行写定）：R1 复现探针（两模型 × 3 视图 × 开发集第 0–2 篇，
  每视图 ≥2/3 逐字相同）→ 正式冒烟（Qwen2.5-7B × rdsmoke 100–119 篇，输出 tag `Qwen2.5-7B_smoke4`，
  与批次 2/3 冒烟分开存放）：G1 `rdhold4` 名下提示 == 开发集名下提示逐字节；G2 产出文档数
  PA ≥16 / FS ≥15 / fsm ≥18；G3 精度 PA ≥0.080 / FS ≥0.085 / fsm ≥0.060。放行标记
  `results/_smoke4_gate.json` 绑定代码指纹。**冒烟全程不读 test 标签**（rdsmoke 是已暴露的弃用批次文档）。
- **多重性**：批次 4 是**独立预注册的第三次确认**。三批的门各自判读，不合并为单一检验；合并估计只作
  事后（post-hoc）分析并如实标注。n = 100 → 主门 MDE ≈ 0.028（按批次 2 的 σ_D 折算）。
- **判决解读表（计分后不得改写）**：

| 结果 | 能说 | 不能说 |
|---|---|---|
| 主门过 + 净贡献区间 > 0 | 冻结规则在独立官方测试划分上再次确认；LLM 证据有净贡献 | 不证其它语料（那是 §3 的事） |
| 主门过 + 净贡献区间含 0 | 主比较在批次 4 确认；证据贡献按三批合并事后讨论 | 不得只报主门不报净贡献 |
| 主门不过 | 如实报告批次 4 未确认；批次 4 作废，不得在其上再调任何参数 | 不得以任何口径声称批次 4 通过 |
| 次级门任一不过 | 闭包在批次 4 上不成立，如实报告 | 不得以 v1.1 宣称批次 4 通过 |

- **计分**：`python -I src/validate_holdout.py --batch rdhold4 --closure --dump-perdoc
  paper/fact_extra/holdout4_perdoc_counts.json`（+ B4 的 NLI 打分与 `eval_baselines_holdout.py` 扩展行）。
  **授权**：作者 2026-12-22 令"跑真独立确认批" = 本批从构建、生成到计分的常设授权（沿用 2026-12-11
  "授权不需要我，直接执行"的先例）；一次性守卫 + 预计分自检把关。

## 3. GLiREL 第二打分器臂（B1）

- **目的**：附录 I 适配清单"抽取器更换"行（`not yet exercised; only GLiDRE was run`）的端到端执行——
  检验"选择层可接入任何单阈值打分器"，而非 GLiDRE 专属配方。
- **打分器**：GLiREL（`github.com/jackboyla/GLiREL`，Apache-2.0；NAACL 2025，即稿件已引的
  boylan2025glirel）。检查点 `jackboyla/glirel-large`；下载时钉死实际 HF 修订号与文件哈希并记入 §7。
- **协议（在任何 GLiREL 推理之前冻结）**：
  1. **校准（设计侧资源，允许）**：在 100 篇设计文档上运行 GLiREL，按开发微 F1 固定其输出阈值
     （GLiREL@τ*，B1′ 同法）；据其分数分布固定 b（其发出分数的下限语义）与 top 并列规则（对内并列
     同分全保、跨对取该对最大分，与 GLiDRE 同款语义重述）；确认空候选回退（K=∅）行为。
     置信门 a 在 GLiREL 分数尺度上按开发交叉拟合重推；μ、φ、κ、κ0（视图侧）不动。
  2. **候选域**：GLiREL 打分的（实体对，关系）候选 ∪ 24 视图提出的候选；未计分分支照旧
     （s = 0 ∧ v ≥ κ0；此处 s 指 GLiREL 分数）。
  3. **评测集**：批次 2（100 篇）与批次 3（145 篇）——GLiREL 推理是这两集上的首次且唯一一次
     GLiREL 计分（one-shot）；批次 4 的 GLiREL 推理随其视图阶段执行、其指标行在批次 4 计分时产出。
  4. **门（每集各判）**：G1 = (GLiREL + 冻结规则) − (GLiREL 单独) 配对 95% 区间整体 > 0
     （注册次级臂，generality arm）；G2 描述行 = (GLiREL + 冻结规则) vs (GLiDRE + 冻结规则)，
     不设门、如实报告。证据等级标签 = registered secondary。
  5. **判决解读**：G1 过 → "同一证据视图与规则形状在第二打分器上保留正选择增益"（逐集表述）；
     G1 不过 → 如实报告，"any scorer"句维持收窄口径。GLiREL 单独分数低于 GLiDRE 不构成臂失败
     （打分器绝对强度不是被检验对象；如 GLiREL 候选质量过低致规则无候选可依，如实报告为边界）。
- **冒烟**：GLiREL 在开发集前 2 篇上结构核对（输出可解析为 (h, r, t) 代码三元组、分数在 [0,1] 或
  记录其实际量程）后才进入正式集。

## 4. 第二零样本实体识别器臂（B3）

- **目的**：检验部署形态结论对识别器的依赖（回应"40.9% 覆盖率是特定管线结果"）。
- **配置冻结**：识别器 2 = `urchade/gliner_large_v2`（GLiNER 家族 large 档；下载时钉死实际 HF id 与
  修订号；若该 id 不可得，回退 `gliner-community/gliner_multi_v2.1`，同为事先写明的备选）。
  阈值 0.5、清单上限 40、归一化精确名匹配映射、计分口径全部照抄第一识别器运行
  （`src/pred_entity_pipeline.py` 参数化识别器）；同一批 100 篇（批次 2 文档、金标三元组同一份）。
  两半结构（前 50 / 后 50）与合并口径照抄，并沿用其"事后、探索性"的既有标签。
- **门**：无（描述性敏感性臂）。报告同款表行（识别器 2 下 frozen / plain extractor / backbone 的
  P/R/F1 与净贡献区间）+ 覆盖率对照（识别器 1 的 40.9% / 981 链接 vs 识别器 2 的对应值）。
- **解读**：识别器 2 下净贡献区间仍 > 0 → "模型证据贡献在两个识别器下成立"；否则如实报告，
  部署节收窄为"识别器 1 下成立"。CAFE 与裸抽取器的端到端分离与否如实报告。
- **授权**：作者 2026-12-22 令覆盖（推理 + 计分）。

## 5. 编排与保存点

- **空窗守望器**（`src/_watch_g.py`）：触发条件 =（无作者他线训练进程——命令行匹配
  `train_multi.py` / `run_v2_fill.py` / paper5 注入线训练脚本——且整机 `query-gpu=memory.used`
  < 4 GiB）持续 15 分钟。触发后依序执行，链式脚本 `src/_chain_g.py`，控制器 `src/gctl.py
  start|pause|status|doctor`：
  1. R1 复现探针 + 正式冒烟（`src/run_smoke4.py --formal`，约 40 分钟）；
  2. **批次 4 视图**（`src/run_holdout4_views.py`：批次 2/3 驱动的 rdhold4 参数化克隆——双车道、
     内容绊线、逐文档保存点、失败重试一次、显卡忙默认等待；24 文件 × 100 行；约 31–36 GPU 时）；
  3. 批次 4 计分（CPU，常设授权 + 一次性守卫；自动计分器 `src/_autoscore_g.py` 脱离终端挂起）；
  4. GLiREL 臂推理与计分（§3）；
  5. 第二识别器臂推理与计分（§4）。
- **保存点**：统一 `results/_g_checkpoint.json`（阶段级事件史）+ 各流自己的保存点；每个输出文件按文档
  续跑；暂停 = 树杀全部本链进程 + 修掉每个输出文件末尾半行 + 记保存点；别人的进程一律不碰；
  解释器必须是 conda pytorch。
- **顺序说明**：批次 4 视图为长杆且可断点续跑，先于两臂；若两臂的安装/校准在空窗开启前已就绪，
  允许把 §3.4 的两短臂提前到冒烟之后、视图之前执行（两臂与批次 4 视图互不依赖；此顺序自由度
  不触及任何门）。
- **ETA**：关键路径 ≈ 34–40 GPU 时（含冒烟与两短臂；中断与等待不计）。

## 6. 指纹与自检

- 本修正案写定时的代码指纹：`frozen_rule.py` 4e62239597a374cb ／ `closure_rule.py` 84d8676675982c4a；
  其余（validate_holdout.py 加入 rdhold4 后的新指纹等）启动时由控制器打印并记入 §7。
- `constrained_generate.py` 增加 rdhold4 注册（DATA / DOCRED_LIKE / PROMPT_LANG，additive）→
  全部既有冒烟放行标记与 R1 记录按设计失效，本链重跑冒烟/R1（纪律：代码变了必须重新冒烟）；
  `validate_holdout.py` 增加 rdhold4 条目后以 `--dev` 彩排复核批次 2 数字无回归（0.2254/0.1952）。
- 预计分自检 `src/_selfcheck_g.py`：批次 4 输出完整性（24 文件 × 100 行）、GLiREL 与识别器臂输出
  齐全、无半行、结构核对（`_verify_batch_inputs4.py` 全过）、指纹一致；未过则链条以 needs-human 停下。

## 7. 执行记录（运行后补）

| 时间 | 事项 |
|---|---|
| 2026-12-22 | 五席模拟评审后作者四项裁定；本修正案落盘并随仓库提交推送（时戳=公开提交历史）；GPU 当时被作者 ICML 线占用（train_multi.py，18.9 GiB / 99%），守望器待空窗 |
| 2026-12-22 | 批次 4 数据 `data/rdhold/valtest0_99_official.json` 构建并全核对通过（`src/make_holdout4_official.py`）：**100 篇、3,625 条金标三元组、89 个关系**、官方 test 文件序 0–99 原样拷贝带 src_index；与 dev_revised 全 500 篇、批次 1/2/3、冒烟集、q1val 样本零重叠 |
| 2026-12-22 | rdhold4 注册（constrained_generate.py 的 DATA/DOCRED_LIKE/PROMPT_LANG 与 validate_holdout.py 的 HOLDOUTS，additive）。**注册后指纹**：validate_holdout.py e79c7f4ad5ac17de、constrained_generate.py b3fdd3e0739d2608；frozen_rule.py 4e62239597a374cb、closure_rule.py 84d8676675982c4a 不变。既有冒烟放行标记与 R1 记录按设计失效，本链重跑（§5）。`--dev` 彩排零回归：frozen 0.2254 / backbone 0.1952 / 主门 [+0.0335, +0.0635] 全部逐位复现 |
| 2026-12-22 | 批次 4 抽取器打分 `results/glidre_zero_shot/rdhold4_100_raw.json`（CPU 110 s；100 篇 37,104 条 (pair, relation, score)，逐篇 77/293/2,182；96 个关系名全部出现——批次 3 为 52,657 条/145 篇，同量级；不读金标、无指标）。实现注记：Re-DocRED 修订文件的 vertexSet `pos` 为**句内** [start,end)（dev/test 两文件按句内偏移核对：dev 0/32、test 残余 45/2,663 全为分词伪影如 "US$90 million" vs "US$ 90 million"，跨度正确）——GLiDRE 输入由 DocRED 格式直构（GLiDRE 仓库只打包 train/validation、无 test 文件），mention 全局跨度=句偏移累加，越界即停、失配计数记档（`src/score_extractor_batch4.py`） |
