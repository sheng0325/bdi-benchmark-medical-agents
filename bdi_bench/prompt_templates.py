"""Prompt templates for LLM extraction and verification."""

from typing import Dict, List

from .constants import INTENTION_LABELS


EXTRACT_SYSTEM_PROMPT = (
    "You are an information extraction engine for medical BDI traces. "
    "Output valid JSON only, no markdown, no extra text."
)

VERIFY_SYSTEM_PROMPT = (
    "You are a strict evidence-grounding verifier for medical BDI beliefs. "
    "Output valid JSON only, no markdown, no extra text."
)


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
