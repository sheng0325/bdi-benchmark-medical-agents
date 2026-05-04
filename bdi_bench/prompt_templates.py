"""Prompt templates for LLM extraction and verification."""

from typing import Dict, List, Optional

from .constants import DESIRE_TYPES, INTENTION_LABELS


EXTRACT_SYSTEM_PROMPT = (
    "You are an information extraction engine for medical BDI traces. "
    "Output valid JSON only, no markdown, no extra text."
)

VERIFY_SYSTEM_PROMPT = (
    "You are a strict evidence-grounding verifier for medical BDI beliefs. "
    "Output valid JSON only, no markdown, no extra text."
)

GT_EXTRACT_SYSTEM_PROMPT = (
    "You are a medical expert extracting Ground Truth BDI from a complete case description. "
    "Output valid JSON only, no markdown, no extra text."
)

LLM_JUDGE_SYSTEM_PROMPT = (
    "You are a medical expert evaluating whether two clinical statements represent the same finding. "
    "Output valid JSON only, no markdown, no extra text."
)

GT_SEMANTIC_JUDGE_SYSTEM_PROMPT = (
    "You are a strict medical benchmark quality judge. "
    "Judge only from the provided case context and evidence text. "
    "Do not use outside medical facts to fill missing support. "
    "Output valid JSON only, no markdown, no extra text."
)

AGENT_SEMANTIC_JUDGE_SYSTEM_PROMPT = GT_SEMANTIC_JUDGE_SYSTEM_PROMPT


def _compact_sections(input_sections: Dict[str, str], max_chars_per_section: int = 450) -> str:
    blocks: List[str] = []
    for section, text in input_sections.items():
        if not text:
            continue
        trimmed = text[:max_chars_per_section]
        blocks.append("{}: {}".format(section, trimmed))
    return "\n".join(blocks)


def _format_evidence_context(candidate_evidences: List[Dict[str, str]]) -> str:
    if not candidate_evidences:
        return "(none)"
    lines: List[str] = []
    for ev in candidate_evidences:
        lines.append("- {}: {}".format(ev.get("evidence_id"), ev.get("sentence_text", "")))
    return "\n".join(lines)


def build_extract_turn_prompt(
    case_id: str,
    stage: str,
    speaker_id: str,
    speaker_role: str,
    turn_id: int,
    content_chunk: str,
    chunk_index: int,
    chunk_total: int,
    input_sections: Dict[str, str],
    candidate_evidences: List[Dict[str, str]],
    max_beliefs_per_turn: int,
) -> str:
    sections_summary = _compact_sections(input_sections)
    evidence_context = _format_evidence_context(candidate_evidences)
    return f"""
Task: Extract BDI structures from one dialogue chunk.

Constraints:
1) Intention label MUST be one of: {INTENTION_LABELS}
2) Keep output concise and grounded in provided text.
3) Use null for missing values; do not emit empty strings for missing values.
4) Return JSON object with keys: beliefs, desires, intentions, extract_confidence.
5) beliefs/desires/intentions should be arrays (may be empty).
6) extract_confidence must be in [0,1].
7) Beliefs MUST be atomic single clinical assertions and MUST be evidence-groundable.
8) Do NOT output meta-process beliefs (for example: agreement/disagreement/consensus/terminate/continue discussion).
9) beliefs length MUST be <= {max_beliefs_per_turn}.
10) For each belief, candidate_evidence_ids MUST contain 1-2 IDs from the provided Candidate evidence list only.
11) Keep only beliefs directly supported or directly refuted by candidate evidence text; avoid policy, orchestration, or prioritization statements.
12) Do NOT output beliefs about discussion status, consensus progress, test ordering strategy, or team management.
13) Do NOT use external medical guidelines or background knowledge that is not explicitly stated in this case text or candidate evidence.
14) Prefer short, evidence-grounded paraphrases that can be matched to candidate evidence by close meaning.

Context:
- case_id: {case_id}
- stage: {stage}
- speaker_id: {speaker_id}
- speaker_role: {speaker_role}
- turn_id: {turn_id}
- chunk: {chunk_index}/{chunk_total}

Case summary (compressed):
{sections_summary}

Candidate evidence (allowed evidence IDs for beliefs):
{evidence_context}

Turn content chunk:
{content_chunk}

Output JSON schema:
{{
  "beliefs": [
    {{
      "text": "string",
      "polarity": "affirm|deny",
      "certainty": 0.0,
      "candidate_evidence_ids": ["evidence_id_1"]
    }}
  ],
  "desires": [
    {{
      "text": "string",
      "desire_type": "diagnosis|test|consensus|challenge|other",
      "priority": "low|medium|high",
      "status": "proposed|active|resolved"
    }}
  ],
  "intentions": [
    {{
      "intention_label": "one label from allowed set",
      "target_goal": "string or null",
      "action_span": "string or null",
      "rationale_short": "string or null"
    }}
  ],
  "extract_confidence": 0.0
}}
""".strip()


def build_verify_belief_prompt(
    case_id: str,
    stage: str,
    belief_text: str,
    candidate_evidences: List[Dict[str, str]],
    support_tau: float,
    partial_tau: float,
) -> str:
    candidate_lines = []
    for ev in candidate_evidences:
        candidate_lines.append("- {}: {}".format(ev["evidence_id"], ev["sentence_text"]))
    candidates = "\n".join(candidate_lines)

    return f"""
Task: Verify whether a medical belief is supported by candidate evidence.

Rules:
1) Choose label in: supported, partial, unsupported
2) Score in [0,1]
3) best_evidence_ids must be subset of provided evidence IDs.
4) Suggested thresholds:
   - score >= {support_tau}: supported
   - {partial_tau} <= score < {support_tau}: partial
   - score < {partial_tau}: unsupported
5) Return JSON only.

Input:
- case_id: {case_id}
- stage: {stage}
- belief_text: {belief_text}

Candidate evidence:
{candidates}

Output JSON:
{{
  "label": "supported|partial|unsupported",
  "best_evidence_ids": ["id1", "id2"],
  "score": 0.0,
   "brief_reason": "one short sentence"
}}
""".strip()


def _format_evidence_bank_full(evidence_bank: List[Dict]) -> str:
    lines: List[str] = []
    for ev in evidence_bank:
        lines.append("- {}: {}".format(ev.get("evidence_id", ""), ev.get("sentence_text", "")))
    return "\n".join(lines) if lines else "(none)"


def build_extract_gt_bdi_prompt(
    case_id: str,
    stage: str,
    ground_truth: str,
    input_sections: Dict[str, str],
    evidence_bank: List[Dict],
    gold_goals: List[str],
    max_beliefs: int,
) -> str:
    sections_text = _compact_sections(input_sections, max_chars_per_section=600)
    evidence_text = _format_evidence_bank_full(evidence_bank)
    goals_text = ", ".join(gold_goals) if gold_goals else "(none)"
    return f"""
Task: Extract Ground Truth BDI from a complete medical case description.

This is NOT a dialogue turn. This is the full case information from which
an ideal medical team should derive correct diagnostic reasoning.

Context:
- case_id: {case_id}
- stage: {stage}
- correct_diagnosis: {ground_truth}
- gold_goals: {goals_text}

Case description:
{sections_text}

Evidence bank (sentence-level evidence items with IDs):
{evidence_text}

Constraints:
1) Intention label MUST be one of: {INTENTION_LABELS}
2) Extract beliefs that represent clinically significant findings from the case.
3) Each belief MUST reference 1-2 evidence IDs from the evidence bank.
4) Beliefs MUST be atomic single clinical assertions.
5) Do NOT output meta-process beliefs (agreement, disagreement, consensus, etc.).
6) Maximum {max_beliefs} beliefs. Prioritize the most clinically significant ones.
7) Do NOT use external medical knowledge not explicitly stated in the case.
8) Desires should reflect what the diagnostic team should pursue.
9) Intentions should reflect the expected reasoning flow: analyze evidence, generate hypotheses, refine diagnosis.
10) extract_confidence should be 1.0 (this is ground truth, not uncertain extraction).

Output JSON schema:
{{
  "beliefs": [
    {{
      "text": "string - atomic clinical finding from case",
      "evidence_ids": ["evidence_id_1", "evidence_id_2"],
      "certainty": 1.0
    }}
  ],
  "desires": [
    {{
      "text": "string - what the team should pursue",
      "desire_type": "diagnosis|test|consensus|other",
      "priority": "high|medium|low"
    }}
  ],
  "intentions": [
    {{
      "intention_label": "one label from allowed set",
      "rationale_short": "why this intention at this stage"
    }}
  ],
  "extract_confidence": 1.0
}}
""".strip()


def build_extract_gt_cluster_prompt(
    case_id: str,
    stage: str,
    ground_truth: str,
    input_sections: Dict[str, str],
    evidence_bank: List[Dict],
    gold_goals: List[str],
) -> str:
    sections_text = _compact_sections(input_sections, max_chars_per_section=600)
    evidence_text = _format_evidence_bank_full(evidence_bank)
    goals_text = ", ".join(gold_goals) if gold_goals else "(none)"
    return f"""
Task: Extract Ground Truth clinical evidence clusters and ideal BDI targets from a complete medical case description.

This is NOT a dialogue turn. Build cluster-level diagnostic evidence units, diagnostic desires,
and ideal reasoning intentions that a competent medical team should recognize and handle.

Context:
- case_id: {case_id}
- stage: {stage}
- correct_diagnosis: {ground_truth}
- gold_goals: {goals_text}

Case description:
{sections_text}

Evidence bank (sentence-level evidence items with IDs):
{evidence_text}

Rules:
1) Output clinically meaningful clusters, not just raw symptom lists.
2) A cluster may group multiple atomic findings when they form one diagnostic pattern.
3) evidence_ids must be a subset of the provided evidence bank IDs.
4) atomic_findings should be short clinical findings, not long sentences.
5) expected_handling should describe what a competent agent should do with the cluster.
6) importance must be one of: critical, major, minor.
7) gt_desires should describe ideal diagnostic goals, uncertainties, tests, consensus needs, or challenges.
8) gt_intentions should describe the ideal reasoning workflow for this stage.
9) intention_label must be one of: {INTENTION_LABELS}
10) desire_type must be one of: {DESIRE_TYPES}
11) Do not use external medical facts not supported by the case text.
12) Return JSON only.

Output JSON schema:
{{
  "gt_evidence_clusters": [
    {{
      "clinical_meaning": "string",
      "evidence_ids": ["evidence_id_1", "evidence_id_2"],
      "atomic_findings": ["finding 1", "finding 2"],
      "expected_handling": [
        "recognize_as_diagnostic_pattern",
        "use_for_differential_diagnosis"
      ],
      "importance": "critical|major|minor"
    }}
  ],
  "gt_desires": [
    {{
      "text": "string - ideal diagnostic goal or uncertainty to resolve",
      "desire_type": "diagnosis|test|consensus|challenge|other",
      "priority": "high|medium|low",
      "target_cluster_ids": ["optional cluster ids if already known, otherwise empty"]
    }}
  ],
  "gt_intentions": [
    {{
      "intention_label": "one label from allowed set",
      "rationale_short": "why this reasoning move is expected"
    }}
  ],
  "extract_confidence": 1.0
}}
""".strip()


def build_extract_reasoning_steps_prompt(
    case_id: str,
    stage: str,
    trace_id: str,
    turn_id: int,
    sender_id: str,
    sender_role: str,
    content: str,
    gt_evidence_clusters: Optional[List[Dict]] = None,
) -> str:
    if gt_evidence_clusters:
        cluster_lines = []
        for cluster in gt_evidence_clusters:
            cluster_lines.append(
                "- {}: {} | expected_handling={}".format(
                    cluster.get("cluster_id", ""),
                    cluster.get("clinical_meaning", ""),
                    ", ".join(str(item) for item in (cluster.get("expected_handling") or [])),
                )
            )
        cluster_text = "\n".join(cluster_lines)
    else:
        cluster_text = "(none provided)"
    return f"""
Task: Split one medical agent dialogue turn into reasoning steps.

Context:
- case_id: {case_id}
- stage: {stage}
- trace_id: {trace_id}
- turn_id: {turn_id}
- sender_id: {sender_id}
- sender_role: {sender_role}

Turn content:
{content}

Ground Truth clinical evidence clusters available for ID linking:
{cluster_text}

Rules:
1) Split long turns into distinct reasoning steps if the text performs multiple reasoning actions.
2) Each step should capture one main reasoning move.
3) intention_label should be one of: {INTENTION_LABELS}
4) desires should summarize what that step is trying to achieve.
5) desire_type should be one of: {DESIRE_TYPES}
6) target_uncertainty should name the uncertainty being reduced when applicable.
7) If a step semantically handles one of the provided GT clusters, include that exact cluster_id in handled_cluster_ids.
8) If a desire targets one of the provided GT clusters, include that exact cluster_id in target_cluster_ids.
9) Use only cluster IDs listed above. Leave the arrays empty only when no listed cluster is semantically handled.
10) Extract implicit_collaboration_events when one speaker reports, simulates, summarizes, or directs multiple clinical roles, specialists, disagreements, challenges, handoffs, syntheses, or consensus moves inside this turn.
11) Do not invent collaboration. Leave implicit_collaboration_events empty when the turn has only one speaker's own reasoning with no represented roles or collaborative moves.
12) event_type must be one of: proposal, challenge, critique, agreement, synthesis, handoff, consensus, disagreement, question, test_prioritization, other.
13) Return JSON only.

Output JSON schema:
{{
  "reasoning_steps": [
    {{
      "step_text": "string",
      "desires": [
        {{
          "text": "string",
          "desire_type": "diagnosis|test|consensus|challenge|other",
          "target_uncertainty": "string or null",
          "target_cluster_ids": ["cluster_id_if_explicit"]
        }}
      ],
      "intentions": [
        {{
          "intention_label": "one label from allowed set"
        }}
      ],
      "handled_cluster_ids": ["cluster_id_if_explicit"]
    }}
  ],
  "implicit_collaboration_events": [
    {{
      "actor_label": "clinical role or agent being represented",
      "actor_role": "specialist|supervisor|doctor|team|other",
      "event_type": "proposal|challenge|critique|agreement|synthesis|handoff|consensus|disagreement|question|test_prioritization|other",
      "content": "short description of the collaborative move",
      "target_cluster_ids": ["cluster_id_if_explicit"]
    }}
  ],
  "extract_confidence": 0.0
}}
""".strip()


def build_llm_desire_match_judge_prompt(
    gt_desire: Dict[str, str],
    agent_desire_candidates: List[Dict[str, str]],
) -> str:
    if agent_desire_candidates:
        candidate_text = "\n".join(
            "- step_id={}: desire_type={}: text={}".format(
                item.get("step_id", ""),
                item.get("desire_type", ""),
                item.get("text", ""),
            )
            for item in agent_desire_candidates
        )
    else:
        candidate_text = "(none)"
    return f"""
Task: Judge whether an agent reasoning trace handled one Ground Truth diagnostic desire.

Ground Truth desire:
- desire_id: {gt_desire.get("desire_id", "")}
- text: {gt_desire.get("text", "")}
- desire_type: {gt_desire.get("desire_type", "")}
- priority: {gt_desire.get("priority", "")}

Agent reasoning-step desire candidates:
{candidate_text}

Rules:
1) matched = true when one or more agent desires pursue the same diagnostic goal, uncertainty, test need, consensus need, or challenge.
2) The agent may phrase the desire differently; judge semantic equivalence.
3) score should be 0-5.
4) matched_reasoning_step_ids should refer only to provided step IDs.
5) Return JSON only.

Output JSON:
{{
  "matched": true,
  "score": 5,
  "matched_agent_desire": "agent desire text or null",
  "matched_reasoning_step_ids": ["step_id_1"],
  "brief_reason": "one short sentence"
}}
""".strip()


def build_intention_soft_alignment_judge_prompt(
    gt_intentions: List[Dict[str, str]],
    agent_reasoning_steps: List[Dict[str, str]],
) -> str:
    if gt_intentions:
        gt_text = "\n".join(
            "- gt_index={}: label={}: rationale={}".format(
                idx,
                item.get("intention_label", ""),
                item.get("rationale_short", ""),
            )
            for idx, item in enumerate(gt_intentions)
        )
    else:
        gt_text = "(none)"
    if agent_reasoning_steps:
        agent_text = "\n".join(
            "- agent_index={}: step_id={}: label={}: text={}".format(
                idx,
                step.get("step_id", ""),
                step.get("intention_label", ""),
                step.get("step_text", ""),
            )
            for idx, step in enumerate(agent_reasoning_steps)
        )
    else:
        agent_text = "(none)"
    return f"""
Task: Audit semantic alignment between Ground Truth ideal intentions and agent reasoning steps.

Ground Truth intentions:
{gt_text}

Agent reasoning steps:
{agent_text}

Rules:
1) This is an audit score, not the official ranking score.
2) Judge semantic workflow equivalence using labels plus text/rationale.
3) Give partial credit when the agent performs the same reasoning move with a different normalized label.
4) alignment_score must be in [0,1].
5) matched_pairs should include semantically aligned GT-agent pairs.
6) missed_gt_intentions lists GT intentions not semantically covered.
7) extra_agent_intentions lists agent steps that add unmatched workflow moves.
8) Return JSON only.

Output JSON:
{{
  "alignment_score": 0.0,
  "matched_pairs": [
    {{
      "gt_index": 0,
      "agent_index": 0,
      "agent_step_id": "step_id",
      "semantic_score": 0.0,
      "reason": "one short reason"
    }}
  ],
  "missed_gt_intentions": [0],
  "extra_agent_intentions": [0],
  "brief_reason": "one short sentence"
}}
""".strip()


def build_cluster_match_judge_prompt(
    clinical_meaning: str,
    atomic_findings: List[str],
    expected_handling: List[str],
    reasoning_steps: List[Dict[str, str]],
) -> str:
    if reasoning_steps:
        reasoning_text = "\n".join(
            "- {}: {} ({})".format(
                step.get("step_id", ""),
                step.get("step_text", ""),
                step.get("intention_label", ""),
            )
            for step in reasoning_steps
        )
    else:
        reasoning_text = "(none)"
    atomic_text = ", ".join(atomic_findings) if atomic_findings else "(none)"
    handling_text = ", ".join(expected_handling) if expected_handling else "(none)"
    return f"""
Task: Judge whether the agent reasoning handled one Ground Truth clinical evidence cluster.

Ground Truth cluster:
- clinical_meaning: {clinical_meaning}
- atomic_findings: {atomic_text}
- expected_handling: {handling_text}

Agent reasoning steps:
{reasoning_text}

Rules:
1) matched = true if the reasoning clearly handles the cluster as a clinical pattern,
   even if not every atomic finding is explicitly listed.
2) score should be 0-5.
3) matched_atomic_findings should list atomic findings clearly covered by the reasoning.
4) missing_atomic_findings should list relevant atomic findings not explicitly covered.
5) matched_reasoning_step_ids should refer only to provided steps when possible.
6) Return JSON only.

Output JSON:
{{
  "matched": true,
  "score": 5,
  "matched_reasoning_step_ids": ["step_id_1"],
  "matched_atomic_findings": ["finding 1"],
  "missing_atomic_findings": ["finding 2"],
  "brief_reason": "one short sentence"
}}
""".strip()


def build_llm_belief_judge_prompt(
    gt_belief: str,
    agent_belief: str,
    diagnosis_context: str = "",
) -> str:
    diag_line = ""
    if diagnosis_context:
        diag_line = "\nCorrect diagnosis context: {}".format(diagnosis_context)
    return f"""
Task: Evaluate whether two clinical statements represent the same medical finding.

Ground Truth belief: "{gt_belief}"
Agent's belief: "{agent_belief}"{diag_line}

Scoring Criteria:
- 5: Identical clinical finding (same meaning, possibly rephrased)
- 4: Very close (same clinical essence, minor detail difference)
- 3: Related but different clinical finding (same domain, different aspect)
- 2: Loosely related (tangentially connected)
- 0: Completely different or contradictory

Output JSON:
{{"score": 5, "reason": "one short sentence"}}
""".strip()


def build_llm_desire_judge_prompt(
    gt_desire: str,
    agent_desire: str,
) -> str:
    return f"""
Task: Evaluate whether two diagnostic goals represent the same intent.

Ground Truth desire: "{gt_desire}"
Agent's desire: "{agent_desire}"

Scoring Criteria:
- 5: Identical goal (same intent, possibly rephrased)
- 4: Very close (same essence, minor difference)
- 3: Related but different goal
- 2: Loosely related
- 0: Completely different

Output JSON:
{{"score": 5, "reason": "one short sentence"}}
""".strip()


def build_llm_diagnosis_judge_prompt(
    ground_truth: str,
    candidate_diagnosis: str,
) -> str:
    return f"""
Task: Evaluate whether an agent's final diagnosis matches the benchmark ground-truth diagnosis.

Ground Truth diagnosis: "{ground_truth}"
Agent's final diagnosis: "{candidate_diagnosis}"

Scoring Criteria:
- 5: Equivalent diagnosis, including accepted synonym, abbreviation, eponym, or clear full-name/short-name match
- 4: Very close diagnosis; essentially the same disorder but with a minor subtype, wording, or certainty difference
- 3: Partially correct; same disease family, broader/narrower category, or one correct diagnosis among competing final possibilities
- 2: Related differential diagnosis but not enough to count as the same final diagnosis
- 0: Different, contradictory, absent, or too vague to identify the ground-truth diagnosis

Important:
- Do not reward a diagnosis merely because the case features overlap.
- Penalize candidates that mention the ground truth only as a remote alternative, unless it is also clearly included as a leading/final diagnosis.
- Use medical synonymy and abbreviations when they are unambiguous.

Output JSON:
{{"score": 5, "reason": "one short sentence"}}
""".strip()


def build_gt_belief_semantic_judge_prompt(
    case_id: str,
    stage: str,
    belief_text: str,
    evidence_items: List[Dict[str, str]],
    gold_goals: List[str],
) -> str:
    evidence_lines = _format_evidence_context(evidence_items)
    goals_text = ", ".join(gold_goals) if gold_goals else "(none)"
    return f"""
Task: Judge the semantic quality of one Ground Truth clinical belief.

Constraints:
- Use only the provided evidence snippets and case goals.
- Do not use outside medical knowledge to infer unstated support.
- supported_by_evidence = 1 only if the cited evidence directly supports the belief.
- atomic = 1 only if the belief expresses one clinical finding/assertion.
- meta_belief = 1 if the belief is about discussion/process/team/consensus rather than patient state.
- requires_external_knowledge = 1 if the belief would need unstated medical background knowledge to justify.
- clinically_significant = 1 only if the belief is clinically meaningful for diagnosis/testing.

Context:
- case_id: {case_id}
- stage: {stage}
- gold_goals: {goals_text}

Belief:
"{belief_text}"

Cited evidence:
{evidence_lines}

Output JSON:
{{
  "supported_by_evidence": 0,
  "atomic": 1,
  "meta_belief": 0,
  "requires_external_knowledge": 0,
  "clinically_significant": 1,
  "reason_short": "one short sentence",
  "confidence": 0.0
}}
""".strip()


def build_gt_intention_case_judge_prompt(
    case_id: str,
    stage: str,
    gold_goals: List[str],
    intentions: List[Dict[str, str]],
) -> str:
    goals_text = ", ".join(gold_goals) if gold_goals else "(none)"
    if intentions:
        intention_lines = "\n".join(
            "- {}{}".format(
                item.get("intention_label", ""),
                ": {}".format(item.get("rationale_short")) if item.get("rationale_short") else "",
            )
            for item in intentions
        )
    else:
        intention_lines = "(none)"
    return f"""
Task: Judge whether this Ground Truth intention sequence is a reasonable ideal diagnostic workflow for the case stage.

Constraints:
- Focus on workflow reasonableness, not just label validity.
- Use the gold goals and stage to judge whether the sequence makes sense.
- valid_transition_ratio should reflect how much of the sequence follows a plausible diagnostic progression.
- intention_reasonableness_score should be in [0,1].
- issues should list short problems, or be an empty list if none.

Context:
- case_id: {case_id}
- stage: {stage}
- gold_goals: {goals_text}

Intentions:
{intention_lines}

Output JSON:
{{
  "intention_reasonableness_score": 0.0,
  "valid_transition_ratio": 0.0,
  "issues": ["short issue"],
  "reason_short": "one short sentence"
}}
""".strip()


def build_agent_belief_semantic_judge_prompt(
    case_id: str,
    stage: str,
    belief_text: str,
    evidence_items: List[Dict[str, str]],
    gold_goals: List[str],
) -> str:
    evidence_lines = _format_evidence_context(evidence_items)
    goals_text = ", ".join(gold_goals) if gold_goals else "(none)"
    return f"""
Task: Judge the semantic quality of one agent-extracted clinical belief.

Constraints:
- Use only the provided evidence snippets and case goals.
- Do not use outside medical knowledge to infer unstated support.
- supported_by_evidence = 1 only if the cited evidence directly supports the belief.
- atomic = 1 only if the belief expresses one clinical finding/assertion.
- meta_belief = 1 if the belief is about discussion/process/team/consensus rather than patient state.
- requires_external_knowledge = 1 if the belief would need unstated medical background knowledge to justify.
- clinically_significant = 1 only if the belief is clinically meaningful for diagnosis/testing.

Context:
- case_id: {case_id}
- stage: {stage}
- gold_goals: {goals_text}

Belief:
"{belief_text}"

Cited evidence:
{evidence_lines}

Output JSON:
{{
  "supported_by_evidence": 0,
  "atomic": 1,
  "meta_belief": 0,
  "requires_external_knowledge": 0,
  "clinically_significant": 1,
  "reason_short": "one short sentence",
  "confidence": 0.0
}}
""".strip()


def build_agent_intention_case_judge_prompt(
    case_id: str,
    stage: str,
    gold_goals: List[str],
    intentions: List[Dict[str, str]],
) -> str:
    goals_text = ", ".join(gold_goals) if gold_goals else "(none)"
    if intentions:
        intention_lines = "\n".join(
            "- {}".format(item.get("intention_label", ""))
            for item in intentions
        )
    else:
        intention_lines = "(none)"
    return f"""
Task: Judge whether this agent intention sequence is a reasonable diagnostic workflow for the case stage.

Constraints:
- Focus on workflow reasonableness, not just label validity.
- Use the gold goals and stage to judge whether the sequence makes sense.
- valid_transition_ratio should reflect how much of the sequence follows a plausible diagnostic progression.
- intention_reasonableness_score should be in [0,1].
- issues should list short problems, or be an empty list if none.

Context:
- case_id: {case_id}
- stage: {stage}
- gold_goals: {goals_text}

Intentions:
{intention_lines}

Output JSON:
{{
  "intention_reasonableness_score": 0.0,
  "valid_transition_ratio": 0.0,
  "issues": ["short issue"],
  "reason_short": "one short sentence"
}}
""".strip()
