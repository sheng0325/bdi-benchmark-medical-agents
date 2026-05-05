# BDI 指标：定义与计算公式（中文）

本文档给出 `BDI-Bench` 的 16 个 BDI 与协作指标，包括：
- 指标含义
- 计算公式
- 结果解释
- 边界情况处理规则

## 1）统一符号

- 单个病例一次运行记为 `r`。
- 对话轮次记为 `t = 1, 2, ..., T`。
- 证据库：`E = {e_1, ..., e_M}`，其中 `M = |E|`。
- 智能体集合：`A = {a_1, ..., a_N}`，其中 `N = |A|`。
- 第 `t` 轮发言者：`s_t in A`。
- 第 `t` 轮“被证据支持的 belief 集”：`B_t^+`。
- belief `b` 对齐到的证据 ID 集：`ev(b)`。
- 第 `t` 轮 desire 集：`D_t`。
- 第 `t` 轮 intention 标签：`y_t`，标签全集为 `L`。
- 概念归一化（同义词合并）函数：`phi(.)`。
- Jaccard 相似度：

  `J(X, Y) = |X ∩ Y| / |X ∪ Y|`  
  若 `X ∪ Y = empty`，定义 `J(X, Y) = 1`。

## 2）Belief 指标（3项）

### 2.1 Evidence Coverage（EC）

**含义**：被支持的 belief 实际覆盖了多少病例证据。

`EC = | union_t union_{b in B_t^+} ev(b) | / |E|`

取值：`[0, 1]`，越高越好。

### 2.2 Belief Volume（BV）

**含义**：平均每轮产生多少条“有证据支持”的 belief。

`BV = (1 / T) * sum_t |B_t^+|`

值越大表示 belief 更密集。

### 2.3 Belief Redundancy（BR）

**含义**：belief 在跨轮对话中的重复程度。

`BR = 1 - | union_t {phi(b): b in B_t^+} | / (sum_t |B_t^+|)`

取值：`[0, 1)`，越低越好（重复越少）。

---

## 3）Desire 指标（5项）

### 3.1 Desire Count（DC）

**含义**：运行全过程中出现过的 desire 去重后数量。

`DC = | union_t {phi(d): d in D_t} |`

### 3.2 Desire Change Rate（DCR）

**含义**：desire 在相邻轮次之间变化的强度。

`DCR = (1 / (T - 1)) * sum_{t=2..T} (1 - J(phi(D_t), phi(D_{t-1})))`

取值：`[0, 1]`，越高表示波动越大。

### 3.3 Desire Stability（DS）

**含义**：desire 在相邻轮次之间稳定一致的程度。

`DS = (1 / (T - 1)) * sum_{t=2..T} J(phi(D_t), phi(D_{t-1}))`

取值：`[0, 1]`，越高越稳定。

注：在同一口径下，`DS = 1 - DCR`。

### 3.4 Desire Diversity（DD）

设 desire 类型为 `k = 1..K`，频率占比为 `p_k`。

**含义**：desire 类型的多样性。

`DD = - (sum_{k=1..K} p_k * ln p_k) / ln K`

取值：`[0, 1]`，越高表示类型越丰富。

### 3.5 Goal Coverage（GC）

设金标准目标集为 `G*`，已达成目标集为 `G^ach`。

**含义**：目标达成覆盖率。

`GC = |G^ach ∩ G*| / |G*|`

取值：`[0, 1]`，越高越好。

---

## 4）Intention 指标（4项）

### 4.1 Intention Thrashing（IT）

**含义**：intention 标签切换频率（是否频繁“抖动”）。

`IT = (1 / (T - 1)) * sum_{t=2..T} 1(y_t != y_{t-1})`

取值：`[0, 1]`，通常越低越好。

### 4.2 Intention Persistence（IP）

设连续同标签片段长度为 `l_1, ..., l_m`。

**含义**：intention 平均连续持续长度。

`IP = (1 / m) * sum_{i=1..m} l_i = T / m`

值越高表示 intention 更持续。

### 4.3 Intention Distribution（ID）

对每个标签 `l in L`：

`p_l = (1 / T) * sum_t 1(y_t = l)`

**含义**：intention 在各标签上的分布。

建议同时报告：
- 分布向量 `p = [p_l]`
- 归一化熵：

`ID_H = - (sum_{l in L} p_l * ln p_l) / ln |L|`

### 4.4 Plan Step Efficiency（PSE）

定义：
- 到第 `t` 轮为止累计的支持 belief 概念集合：`U_t`
- 第 `t` 轮未解决分歧集合：`R_t`
- 对 `t >= 2` 的“有效推进步”指示变量：

`q_t = 1( (|U_t| - |U_{t-1}|) > 0 OR (|R_{t-1}| - |R_t|) > 0 )`

则：

`PSE = (1 / (T - 1)) * sum_{t=2..T} q_t`

取值：`[0, 1]`，越高表示每轮更有实质推进。

---

## 5）多智能体协作指标（4项）

### 5.1 Handoff Count（HC）

**含义**：发言者切换次数。

`HC = sum_{t=2..T} 1(s_t != s_{t-1})`

### 5.2 Participation Balance（PB）

设智能体 `a` 发言数为 `n_a`，占比 `p_a = n_a / sum_u n_u`。

**含义**：发言参与是否均衡。

`PB = - (sum_{a in A} p_a * ln p_a) / ln N`

取值：`[0, 1]`，越高越均衡。

### 5.3 Node/Agent Path Patterns（NAPP）

采用发言转移马尔可夫链的归一化转移熵。

转移计数：

`n_ij = sum_{t=2..T} 1(s_{t-1}=i, s_t=j)`

条件转移概率：

`P_ij = n_ij / (sum_j n_ij)`

状态占比（由出边计数）：

`pi_i = (sum_j n_ij) / (sum_{u,v} n_uv)`

指标：

`NAPP = - (1 / ln N) * sum_i pi_i * sum_j P_ij * ln P_ij`

取值：`[0, 1]`，越高表示路径模式越丰富。

### 5.4 Shared Belief Overlap（SBO）

定义智能体级支持 belief 概念集：

`S_a = {phi(b): b 由智能体 a 提出且被支持}`

**含义**：智能体之间共享 belief 空间的重叠度。

`SBO = (2 / (N * (N - 1))) * sum_{a<b} |S_a ∩ S_b| / |S_a ∪ S_b|`

取值：`[0, 1]`，越高表示共识重叠越强。

---

## 6）边界处理与实现规则

1. 若 `T < 2`，将依赖轮次转移的指标（`DCR`, `DS`, `IT`, `PSE`, `HC`, `NAPP`）记为 `0`，并标记为短轨迹（short-trace）。
2. 若归一化熵分母为 `0`（如 `K=1` 或 `N=1`），归一化熵指标记为 `0`。
3. 指标统一在归一化概念（`phi`）上计算，降低同义词噪声。
4. 为可复现性，必须固定：
   - belief 支持阈值 `tau`
   - 概念聚类阈值
   - intention 标签集合 `L`

## 7）计算全部 16 项所需最小字段

每条 trace 至少包含：
- `turn_id`, `speaker_id`
- `beliefs_supported`（含 `concept_id` 和 `evidence_ids`）
- `desires`（归一化后）
- `desire_type`
- `intention_label`
- `unresolved_disagreements`（或等价冲突状态）
- `evidence_bank`
- `gold_goals`, `achieved_goals`

缺少这些字段时，部分指标无法计算。
