# BDI-Bench 过程评测方法学与投稿计划

## 1. 项目定位

本项目的核心目标不是复用原开源仓库的 `evaluate.py` 做终局 teacher-style 评分，而是建立一个面向医疗多智能体诊断系统的 **BDI 过程评测基准**。

本研究主线固定为：

1. 从 `dataset/rare_disease_302.json` 构建病例级 `evidence bank`
2. 从多智能体 `conversation` 中提取逐轮 `belief / desire / intention`
3. 基于 `docs/bdi_metrics_formulas.md` 计算 16 个 BDI 过程指标
4. 对不同 agent 架构进行统一、可复现、可解释的过程比较

首稿只纳入 3 个当前仓库可稳定复现的主架构：

- `MAC`
- `MAC_WS`
- `MAC_WOEXPERT_WOCRITIC`

`self-consistency` 和 `self-refine` 暂不纳入首篇主结果，只作为后续扩展方向。

---

## 2. 研究目标

### 2.1 总体目标

建立一个统一的 BDI 过程评测框架，使不同医疗多智能体架构在同一病例集、同一 evidence bank、同一 BDI 协议下进行可复现比较。

### 2.2 核心研究问题

1. 不同多智能体架构是否在 BDI 过程指标上表现出稳定、可区分的差异？
2. `inital` 与 `follow_up` 两个阶段是否会系统性改变 belief、desire、intention 与 collaboration 行为？
3. 这些差异是否在不同提取策略、不同重复运行下仍然保持稳定？
4. BDI 指标是否能够揭示常规终局评估无法显式暴露的失败模式，例如 unsupported belief、intention thrashing、低效 handoff 与共享 belief 不足？

### 2.3 非目标

以下内容不属于本文主评测目标：

- 不以 `evaluate.py` 的 teacher score 作为主结果
- 不将论文写成“某架构临床上显著优于其他架构”的强临床论文
- 不在没有医学审核资源时声称 `clinical adjudication`
- 不把 benchmark 论文写成部署型医学系统论文

---

## 3. 数据资产与评测对象

### 3.1 输入数据

- 原始病例数据：`dataset/rare_disease_302.json`
- BDI 抽取规范：`docs/bdi_extraction_format_spec_zh.md`
- Agent trace 协议：`docs/bdi_agent_trace_eval_protocol_zh.md`
- 指标公式：`docs/bdi_metrics_formulas.md`

### 3.2 主输出对象

- `bdi_cases.jsonl`：病例级 benchmark 输入
- `bdi_verified*.jsonl`：逐轮 verified BDI 记录
- `bdi_agent_traces*.jsonl`：agent-dialogue sidecar trace
- `bdi_metrics_case_level.jsonl`：case-level 16 指标
- `bdi_metrics_summary.json`：整体与分组统计摘要
- `bdi_analysis_table.jsonl/csv`：统一分析总表

### 3.3 主评测单元

每个评测单元定义为：

- 一个 `case`
- 一个 `architecture`
- 一个 `stage`
- 一个 `run / repeat`
- 对应一条 `agent trace`
- 对应一组 16 个 BDI 指标

---

## 4. 冻结 benchmark 资产

正式实验开始前，必须冻结 benchmark 资产，避免边跑边改。

### 4.1 冻结内容

冻结内容包括：

- 病例源数据版本
- `bdi_cases.jsonl` 版本
- evidence 粒度
- intention label set
- `support_tau`
- `concept_merge_tau`
- extraction config
- model provider config
- schema 版本
- A/B track 配置

### 4.2 当前冻结配置

冻结配置文件：

- `configs/bdi/benchmark_freeze_v1.json`

当前主实验固定：

- 主评测对象：BDI process behavior
- 主架构：`MAC`、`MAC_WS`、`MAC_WOEXPERT_WOCRITIC`
- 阶段：`inital`、`follow_up`
- evidence 粒度：句级
- `support_tau = 0.70`
- `concept_merge_tau = 0.85`

### 4.3 Track 设计

#### A-track：主论文结果轨道

- `quality_profile = eval_balanced`
- `link_policy = strict`
- `belief_min_overlap = 0.38`
- `max_beliefs_per_turn = 7`
- `evidence_context_top_k = 12`
- `candidate_top_k = 10`

#### B-track：审计与稳健性轨道

- `quality_profile = high_linkage`
- `link_policy = trace`

主文所有核心结论统一基于 A-track，B-track 仅用于附录与稳健性分析。

---

## 5. 数据划分策略

正式实验中，数据必须按用途分开：

- `pilot`
- `dev`
- `repeat`
- `confirmatory`

### 5.1 各子集用途

#### pilot 集

- 规模：30 cases
- 用途：参数搜索、质量初筛、流程排障
- 不进入正式主结果表

#### dev 集

- 规模：120 cases
- 用途：消融实验、方差研究、结构调试
- 不用于主结论参数反推

#### repeat 集

- 规模：50 cases
- 用途：重复运行、一致性和稳定性分析
- 用于估计 stochastic variance

#### confirmatory 集

- 规模：302 cases
- 用途：正式主实验
- 所有主结果来自此集合

### 5.2 split manifest

split manifest 由脚本固定生成：

- `bdi_build_split_manifest.py`
- 输出：`configs/bdi/benchmark_split_manifest_v1.json`

要求：

- `pilot / dev / repeat` 两两不重叠
- `confirmatory` 包含全部病例
- 抽样可复现
- 推荐按 `case_type` 分层

---

## 6. 正式实验矩阵

### 6.1 主实验矩阵

正式实验固定为：

- `Architecture`：`MAC`、`MAC_WS`、`MAC_WOEXPERT_WOCRITIC`
- `Stage`：`inital`、`follow_up`
- `Backbone`：1 个固定模型
- `Confirmatory run`：302 cases 各 1 次
- `Repeat subset`：50 cases 各 3 次

### 6.2 约束条件

- 同一轮比较中必须使用同一 backbone
- 不允许架构 A 与架构 B 使用不同 backbone
- 所有运行必须保留 `*_conversation.json`
- 所有正式 run 应保留独立 manifest
- 不允许在 confirmatory 阶段再调 extraction 参数

---

## 7. 从 conversation 到 BDI 指标的正式流程

正式评测管线固定为：

1. `bdi_normalize_trace.py`
2. `bdi_extract.py`
3. `bdi_ground_verify.py`
4. `agent_trace/bdi_build_agent_trace.py`
5. `agent_trace/bdi_eval_metrics.py`

### 7.1 原则

- A-track 是主论文结果来源
- B-track 是审计与稳健性附录来源
- 所有分析必须能回溯到 `run_manifest`
- 不允许跳过 `verified -> agent_traces -> metrics` 的标准链路

---

## 8. 模型测评主线

### 8.1 主评测定义

本文中的“模型测评”定义为：

**不同 agent 架构在 BDI 过程指标上的比较**

而不是：

- `evaluate.py` 的终局 teacher score 比较
- 单纯最终答案正确率比较
- 临床部署性能评估

### 8.2 指标分组

16 个指标按四组汇报：

#### Belief

- `EC`
- `BV`
- `BR`

#### Desire

- `DC`
- `DCR`
- `DS`
- `DD`
- `GC`

#### Intention

- `IT`
- `IP`
- `ID_H`
- `PSE`

#### Collaboration

- `HC`
- `PB`
- `NAPP`
- `SBO`

### 8.3 主文重点指标

主文推荐优先强调：

- `EC`
- `GC`
- `IT`
- `PSE`
- `PB`
- `SBO`

因为这些指标最容易形成 reviewer 可理解的叙事：

- 是否有效利用证据
- 是否推进目标完成
- 是否发生 intention 抖动
- 每一步是否真的带来进展
- 参与是否平衡
- 多智能体是否形成共享 belief

---

## 9. 主比较设计

### 9.1 架构横向比较

在相同病例、相同阶段上进行 case-paired 比较：

- `MAC vs MAC_WS`
- `MAC vs MAC_WOEXPERT_WOCRITIC`
- `MAC_WS vs MAC_WOEXPERT_WOCRITIC`

每组比较都报告：

- 16 指标均值与方差
- 关键指标显著性
- effect size
- 95% CI
- 代表性 case study

### 9.2 阶段比较

在每个架构内部比较：

- `inital vs follow_up`

重点观察：

- `EC` 是否提升
- `GC` 是否提升
- `IT` 是否下降
- `PSE` 是否提升
- `HC` 是否更合理而非单纯变多

### 9.3 分层比较

正式分析建议增加以下 stratified analysis：

- 按疾病 `Type`
- 按 evidence bank 大小
- 按 turn 数
- 按 short-trace 与否
- 按 disagreement 强弱分层

---

## 10. 稳健性分析

必须补充以下稳健性比较：

- A-track vs B-track
- `llm/llm` vs `rule/lexical`
- 单次运行 vs repeat subset 多次运行

目标是证明：

- 结论不是某个提取器偶然造成的
- 架构排序不会因轻微提取设置变化而完全翻转
- 指标在重复运行下具有可接受的稳定性

---

## 11. 消融实验设计

中等预算下，优先做 5 组消融。

### 11.1 消融 1：Supervisor 消融

比较：

- `MAC`
- `MAC_WOEXPERT_WOCRITIC`

重点观察：

- `GC`
- `PSE`
- `SBO`
- `IT`
- `PB`

目的：

判断 Supervisor 到底是在改善推进与共识，还是只增加轮数与成本。

### 11.2 消融 2：Specialist Routing 消融

比较：

- `MAC`
- `MAC_WS`

重点观察：

- `EC`
- `HC`
- `NAPP`
- `SBO`

目的：

判断专科选择是否带来更有效信息流，而不是只是形式更复杂。

### 11.3 消融 3：轮数预算

只在 dev 集上做：

- `n_round = 6`
- `n_round = 10`
- `n_round = 14`

重点观察：

- `PSE` 是否饱和
- `IT` 是否恶化
- `HC` 是否无效增多
- `BR` 是否升高

### 11.4 消融 4：团队规模

只在 dev 集上做：

- `2`
- `4`
- `6`

重点观察：

- `PB`
- `SBO`
- `BR`
- `NAPP`

目的：

判断更多 agent 带来的是更丰富协作，还是更高冗余。

### 11.5 消融 5：提取策略

比较：

- A-track
- B-track
- `llm/llm`
- `rule/lexical`

目的：

验证 benchmark 结论是否对提取策略稳健。

---

## 12. Reliability 设计

benchmark 论文必须回答“这个评测过程是否稳定”。

### 12.1 必报 reliability 指标

至少报告：

1. `schema_valid_rate`
2. `parser_success_rate`
3. `speaker_recovery_rate`
4. `transition_valid_rate`
5. `evidence_link_rate`
6. `unsupported_belief_computable_rate`

### 12.2 重复提取一致性

在相同 raw traces 上重复抽取，比较：

- intention label 一致性
- belief support 一致性
- desire type 一致性
- case-level metric 波动范围

### 12.3 跨提取器一致性

同一 conversation 分别走：

- `llm/llm`
- `rule/lexical`

比较：

- 字段级 agreement
- 指标级 rank consistency
- 架构排序一致性

---

## 13. 没有医学背景时的人审替代方案

如果没有医学背景，不应自行做人类临床正确性裁决。

### 13.1 不建议做的事

以下内容不应由非医学背景审核者主导：

- 诊断是否临床正确
- belief 是否真正医学成立
- 两个疾病名是否临床等价

### 13.2 可以做的结构化审核

可以做人类可观察标签审核：

- speaker 恢复是否正确
- receiver 推断是否合理
- evidence id 是否能回指原句
- intention label 是否和文本语义一致
- disagreement 是否摘取合理
- schema 是否完整

### 13.3 推荐执行方式

建议：

- 抽 30 到 50 cases
- 双人独立审核
- 不一致项记录并仲裁

### 13.4 论文写法边界

在没有医学审查资源时，论文中应写为：

- `non-clinical structural audit`
- `observable-label validation`

不能写为：

- `clinical adjudication`
- `physician-validated benchmark`

---

## 14. 统计分析方案

### 14.1 主比较

对于三架构连续型指标：

- `Friedman test`

两两事后比较：

- `Wilcoxon signed-rank`

多重比较校正：

- `Holm correction`

### 14.2 稳定性分析

对于 repeat subset：

- 报告均值
- 标准差
- 95% CI

对于抽取一致性：

- exact agreement
- macro F1
- 必要时增加 kappa

### 14.3 必报统计量

每个主表至少报告：

- mean
- std 或 IQR
- 95% CI
- p-value
- corrected p-value
- effect size

要求：

- 不能只报平均值
- 不能只报趋势
- 不能只选显著结果写

---

## 15. 统一分析总表

正式统计分析之前，必须先构建 merged case-level analysis table。

### 15.1 总表作用

该总表是后续：

- 图表绘制
- 显著性分析
- 分层比较
- ablation 汇总
- case study 筛选

的唯一输入源。

### 15.2 每行至少包含

- `case_id`
- `run_id`
- `architecture`
- `stage`
- `repeat_id`
- `track`
- `case_type`
- `ground_truth`
- `evidence_count`
- `turn_count`
- `agent_count`
- 16 个 BDI 指标
- `schema_valid`
- `short_trace`
- computability / data presence flags
- `cost`
- `runtime`
- `conversation_path`
- `output_path`
- `manifest_path`

### 15.3 当前脚本

构建脚本：

- `bdi_build_analysis_table.py`

输出建议：

- `reports/analysis/bdi_analysis_table.jsonl`
- `reports/analysis/bdi_analysis_table.csv`
- `reports/analysis/bdi_analysis_table_summary.json`

---

## 16. 论文结果组织

### 16.1 主文最少图表

建议主文至少包含：

1. BDI-Bench 总流程图
2. evidence bank 与 trace schema 示意图
3. 三架构主比较表
4. 关键 BDI 指标分布图
5. stage comparison 图
6. ablation 表
7. reliability / consistency 表
8. case study 图

### 16.2 case study 选择原则

至少覆盖以下 6 类：

- 高 evidence coverage 且低 thrashing
- 高 coverage 但仍失败
- 低 coverage 导致失败
- handoff 频繁但推进不足
- Supervisor 有效纠偏
- specialist routing 无明显收益或反而引入噪声

### 16.3 主结论边界

主文推荐结论写法：

- `BDI-Bench can reproducibly quantify process differences among medical multi-agent architectures.`
- `BDI metrics reveal failure modes and coordination patterns not visible from final output alone.`

不建议写成：

- `architecture X is clinically superior`
- `our system is ready for medical deployment`

---

## 17. 执行清单

### 17.1 立刻要做

1. 将 `evaluate.py` 从 benchmark 主 methodology 中彻底剥离
2. 冻结 benchmark 配置与 split manifest
3. 确认 A-track 正式参数
4. 确认三架构在 `inital` 和 `follow_up` 下都能稳定产出 conversation
5. 建立 merged case-level analysis table

### 17.2 主实验前

1. 跑完 30-case pilot 并固定参数
2. 确定 120-case dev 集
3. 确定 50-case repeat 集
4. 确认所有正式 run 都保留 manifest 与 trace artifact
5. 准备图表输出模板

### 17.3 正式实验期

1. 跑 3 架构 × 2 阶段 × 302 cases confirmatory run
2. 跑 50-case × 3 repeats
3. 跑 5 组 ablation
4. 做 A/B track 稳健性比较
5. 做 observable-label audit

### 17.4 投稿前

1. 完成显著性分析与 effect size
2. 完成 6 个代表性 case study
3. 整理主文图表与附录表
4. 完成方法、实验设置、reliability、ablation、limitations 的论文写作
5. 明确声明 `evaluate.py` 非本文主评测来源

---

## 18. 结论

本项目的首篇论文应被定义为：

**面向医疗多智能体诊断系统的 BDI 过程评测 benchmark / methodology 论文**

其核心贡献不是“证明某个系统更强”，而是：

- 提出一套 evidence-linked 的 BDI 过程表示
- 建立可复现的 conversation-to-BDI 提取管线
- 用 16 个过程指标量化多智能体协作差异
- 揭示终局评估无法直接观察到的失败模式与协作机制

如果严格按照本计划推进，论文将具备 AI/CS 风格 benchmark 稿件所需要的三项核心说服力：

- 可复现
- 可区分
- 可解释
