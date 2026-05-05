# BDI Metrics: Definitions and Formulas

This document summarizes the 16 BDI and collaboration metrics for `BDI-Bench`, including:
- what each metric measures
- exact formula
- practical interpretation
- boundary handling rules

## 1) Notation

- One case run is indexed by `r`.
- Dialogue turns are indexed by `t = 1, 2, ..., T`.
- Evidence bank: `E = {e_1, ..., e_M}`, where `M = |E|`.
- Agent set: `A = {a_1, ..., a_N}`, where `N = |A|`.
- Speaker at turn `t`: `s_t in A`.
- Supported beliefs at turn `t`: `B_t^+`.
- Evidence IDs linked to belief `b`: `ev(b)`.
- Desires at turn `t`: `D_t`.
- Intention label at turn `t`: `y_t`, with label set `L`.
- Concept normalization function (synonym merge): `phi(.)`.
- Jaccard similarity:

  `J(X, Y) = |X ∩ Y| / |X ∪ Y|`  
  If `X ∪ Y = empty`, define `J(X, Y) = 1`.

## 2) Belief Metrics

### 2.1 Evidence Coverage (EC)

**Meaning**: How much case evidence is actually used by supported beliefs.

`EC = | union_t union_{b in B_t^+} ev(b) | / |E|`

Range: `[0, 1]`. Higher is better.

### 2.2 Belief Volume (BV)

**Meaning**: Average number of supported belief atoms per turn.

`BV = (1 / T) * sum_t |B_t^+|`

Higher means denser belief generation.

### 2.3 Belief Redundancy (BR)

**Meaning**: How repetitive the beliefs are across turns.

`BR = 1 - | union_t {phi(b): b in B_t^+} | / (sum_t |B_t^+|)`

Range: `[0, 1)`. Lower is better.

---

## 3) Desire Metrics

### 3.1 Desire Count (DC)

**Meaning**: Total number of unique desires in the run.

`DC = | union_t {phi(d): d in D_t} |`

### 3.2 Desire Change Rate (DCR)

**Meaning**: Average turn-to-turn desire shift intensity.

`DCR = (1 / (T - 1)) * sum_{t=2..T} (1 - J(phi(D_t), phi(D_{t-1})))`

Range: `[0, 1]`. Higher means more volatile desire dynamics.

### 3.3 Desire Stability (DS)

**Meaning**: Average turn-to-turn desire consistency.

`DS = (1 / (T - 1)) * sum_{t=2..T} J(phi(D_t), phi(D_{t-1}))`

Range: `[0, 1]`. Higher means more stable desires.

Note: `DS = 1 - DCR` under the same definition.

### 3.4 Desire Diversity (DD)

Suppose desire types are `k = 1..K`, with frequency proportion `p_k`.

**Meaning**: Diversity of desire types.

`DD = - (sum_{k=1..K} p_k * ln p_k) / ln K`

Range: `[0, 1]`. Higher means more type diversity.

### 3.5 Goal Coverage (GC)

Let gold goal set be `G*`, achieved goals be `G^ach`.

**Meaning**: Fraction of target goals achieved in the run.

`GC = |G^ach ∩ G*| / |G*|`

Range: `[0, 1]`. Higher is better.

---

## 4) Intention Metrics

### 4.1 Intention Thrashing (IT)

**Meaning**: Frequency of intention label switching.

`IT = (1 / (T - 1)) * sum_{t=2..T} 1(y_t != y_{t-1})`

Range: `[0, 1]`. Lower is generally better.

### 4.2 Intention Persistence (IP)

Let consecutive same-label segment lengths be `l_1, ..., l_m`.

**Meaning**: Average continuous duration of one intention.

`IP = (1 / m) * sum_{i=1..m} l_i = T / m`

Higher means more persistent intentions.

### 4.3 Intention Distribution (ID)

For each label `l in L`:

`p_l = (1 / T) * sum_t 1(y_t = l)`

**Meaning**: Distribution of intention focus across labels.

Recommended to report both:
- vector `p = [p_l]`
- normalized entropy:

`ID_H = - (sum_{l in L} p_l * ln p_l) / ln |L|`

### 4.4 Plan Step Efficiency (PSE)

Define:
- cumulative supported belief concepts up to turn `t`: `U_t`
- unresolved disagreement set at turn `t`: `R_t`
- productive-step indicator for `t >= 2`:

`q_t = 1( (|U_t| - |U_{t-1}|) > 0 OR (|R_{t-1}| - |R_t|) > 0 )`

Then:

`PSE = (1 / (T - 1)) * sum_{t=2..T} q_t`

Range: `[0, 1]`. Higher means more turns produce progress.

---

## 5) Multi-Agent Collaboration Metrics

### 5.1 Handoff Count (HC)

**Meaning**: Number of speaker transitions.

`HC = sum_{t=2..T} 1(s_t != s_{t-1})`

### 5.2 Participation Balance (PB)

Let `n_a` be message count by agent `a`, and `p_a = n_a / sum_u n_u`.

**Meaning**: How balanced agent participation is.

`PB = - (sum_{a in A} p_a * ln p_a) / ln N`

Range: `[0, 1]`. Higher means more balanced.

### 5.3 Node/Agent Path Patterns (NAPP)

Use normalized transition entropy on speaker Markov chain.

Transition counts:

`n_ij = sum_{t=2..T} 1(s_{t-1}=i, s_t=j)`

Conditional transition probability:

`P_ij = n_ij / (sum_j n_ij)`

State occupancy from outgoing transitions:

`pi_i = (sum_j n_ij) / (sum_{u,v} n_uv)`

Metric:

`NAPP = - (1 / ln N) * sum_i pi_i * sum_j P_ij * ln P_ij`

Range: `[0, 1]`. Higher means richer transition patterns.

### 5.4 Shared Belief Overlap (SBO)

Let agent-level supported concept set:

`S_a = {phi(b): b proposed by a and supported}`

**Meaning**: Average pairwise overlap of shared belief space.

`SBO = (2 / (N * (N - 1))) * sum_{a<b} |S_a ∩ S_b| / |S_a ∪ S_b|`

Range: `[0, 1]`. Higher means stronger shared belief consensus.

---

## 6) Boundary and Implementation Rules

1. If `T < 2`, define turn-transition metrics (`DCR`, `DS`, `IT`, `PSE`, `HC`, `NAPP`) as `0` and flag case as short-trace.
2. If entropy denominator is zero (for example `K=1` or `N=1`), define normalized entropy metric as `0`.
3. Always compute metrics on normalized concepts (`phi`) to reduce synonym noise.
4. For reproducibility, freeze:
   - belief support threshold `tau`
   - concept-clustering threshold
   - intention label set `L`

## 7) Minimum Required Fields from BDI Extraction

To compute all 16 metrics, each trace must include:
- `turn_id`, `speaker_id`
- `beliefs_supported` with `concept_id` and linked `evidence_ids`
- `desires` (normalized)
- `desire_type`
- `intention_label`
- `unresolved_disagreements` (or equivalent conflict state)
- `evidence_bank`
- `gold_goals` and `achieved_goals`

Without these fields, some metrics are not computable.

---

## 8) Ground Truth Comparison Metrics

These 4 metrics compare agent BDI against Ground Truth BDI to measure **evidence-chain quality** in diagnostic reasoning.

### 8.1 Belief Coverage (BC)

**Meaning**: Fraction of GT beliefs correctly identified by the agent.

Let GT belief set be `B_GT` and matched agent beliefs be `B_match` (via 3-layer matching).

`BC = |B_match| / |B_GT|`

Range: `[0, 1]`. Higher is better.

### 8.2 Desire Coverage (BD)

**Meaning**: Fraction of GT desires correctly identified by the agent.

Let GT desire set be `D_GT` and matched agent desires be `D_match`.

`BD = |D_match| / |D_GT|`

Range: `[0, 1]`. Higher is better.

### 8.3 Belief Gap (BF)

**Meaning**: Fraction of GT beliefs NOT covered by the agent.

`BF = 1 - BC`

Range: `[0, 1]`. Lower is better.

### 8.4 Diagnosis Correctness (DC_acc)

**Meaning**: How closely the final diagnosis stated in the agent dialogue matches ground truth.

`DC_acc = diagnosis_match_score / 5`

Range: `[0, 1]`. Higher is better.

Implementation note: `DC_acc` is computed from explicit final-diagnosis text in model turns, such as Markdown labels (`Final Diagnosis`, `Most Likely Diagnosis`, `Most Likely`, `Unified Diagnostic Statement`) or fenced JSON summary fields with the same meanings. Deterministic formatting cases such as exact or normalized-exact matches receive score 5 without an LLM call; semantic equivalence, synonyms, abbreviations, and broader/narrower disease-family matches are scored by the LLM judge on the same 0-5 scale used for BDI semantic pairing. It is not computed from BDI desires and must not use `achieved_goals_union`, because achieved goals are task-completion IDs rather than diagnosis text.

---

## 9) 3-Layer BDI Matching Protocol

To compare agent BDI with GT BDI, we use a 3-layer matching mechanism:

### Layer 1 (L1): Exact Match
- Normalized string equality check
- Score: 5 if matched

### Layer 2 (L2): Semantic Similarity
- Lexical overlap score using token Jaccard + containment
- Threshold: `l2_threshold` (default 0.6)
- If `score >= l2_threshold`: matched at L2

### Layer 3 (L3): LLM Judge
- Triggered when `l3_range_low <= L2_score < l3_range_high`
- LLM scores 0-5 on semantic equivalence
- Match if `LLM_score >= l3_score_threshold` (default 4)

### Parameters (configurable in shell scripts)
- `l2_similarity_threshold`: 0.6
- `l3_range_low`: 0.3
- `l3_range_high`: 0.7
- `l3_score_threshold`: 4
- `l3_max_calls_per_case`: 50
- `gt_max_beliefs`: 20

---

## 10) Complete 20-Metric Summary

| Category | Metric | Meaning | Range |
|----------|--------|---------|-------|
| **Belief** | EC | Evidence Coverage | [0,1] |
| | BV | Belief Volume | [0,∞) |
| | BR | Belief Redundancy | [0,1) |
| **Desire** | DC | Desire Count | [0,∞) |
| | DCR | Desire Change Rate | [0,1] |
| | DS | Desire Stability | [0,1] |
| | DD | Desire Diversity | [0,1] |
| | GC | Goal Coverage | [0,1] |
| **Intention** | IT | Intention Thrashing | [0,1] |
| | IP | Intention Persistence | [0,∞) |
| | ID_H | Intention Distribution Entropy | [0,1] |
| | PSE | Plan Step Efficiency | [0,1] |
| **Collaboration** | HC | Handoff Count | [0,∞) |
| | PB | Participation Balance | [0,1] |
| | NAPP | Node Agent Path Patterns | [0,1] |
| | SBO | Shared Belief Overlap | [0,1] |
| **GT Comparison** | BC | Belief Coverage | [0,1] |
| | BD | Desire Coverage | [0,1] |
| | BF | Belief Gap | [0,1] |
| | DC_acc | Diagnosis Correctness | {0,1} |
