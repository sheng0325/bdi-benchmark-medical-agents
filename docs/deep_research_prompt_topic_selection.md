# Deep-Research Prompt Package for Thesis Topic Rationale

This document provides a ready-to-use prompt package for `ChatGPT Deep Research` to support the thesis section:

- `1. Rationale for Topic Selection`
- `1.1 Research Background`
- `1.2 Literature Review`
- `1.3 Current Issues and Research Trends`

Target thesis topic:

`BDI-Bench: Evidence-Linked Process Evaluation for Medical Multi-Agent Diagnostic Systems`

The prompt is written in English so it can be pasted directly into `ChatGPT Deep Research`. The expected final deliverable is an English proposal/thesis section rather than a Chinese rewrite.

## Reviewer-Oriented Goal

This prompt package is optimized not just for collecting references, but for generating literature support that remains defensible under a top-tier reviewer standard:

- stay tightly aligned to the thesis title rather than drifting into general medical AI discussion
- distinguish clearly between established evidence, literature synthesis, and your thesis positioning
- avoid exaggerated novelty claims
- justify why `BDI-Bench` is needed using concrete benchmark and evaluation gaps
- show that the work addresses a real methodological problem, not just a naming change or metric repackaging

## How To Use

1. Copy the `Master Prompt` section below into `ChatGPT Deep Research`.
2. Let it complete the literature search and structured synthesis.
3. Review the returned bibliography and verify key sources.
4. Use the `English Writing Blueprint` in this file to convert the research output into your proposal style.

## Master Prompt

```text
You are conducting a deep, thesis-oriented literature review for the topic:
"BDI-Bench: Evidence-Linked Process Evaluation for Medical Multi-Agent Diagnostic Systems."

Your task is not merely to collect papers, but to build the literature foundation for the thesis section "Rationale for Topic Selection" with three subsections:
1.1 Research Background
1.2 Literature Review
1.3 Current Issues and Research Trends

The thesis argument that the literature review must support is:
In medical multi-agent diagnostic systems, outcome-only evaluation is insufficient. A medically acceptable system should not only produce a correct final diagnosis, but also demonstrate evidence-linked reasoning, reliable collaborative process, and clinically defensible intermediate decision-making. This motivates a BDI-inspired process evaluation benchmark for medical multi-agent diagnostic systems.

Research scope:
Focus on literature related to:
- medical LLM diagnosis
- clinical reasoning benchmarks
- medical multi-agent diagnostic systems
- collaborative diagnostic agents / multi-agent conversation for diagnosis
- LLM agent benchmarks and process-oriented evaluation
- evidence grounding, traceability, auditability, interpretability, and safety in medical AI
- BDI or agent-cognition-inspired theories that can justify process-level evaluation
- China-related research progress or adoption trends as a short dedicated subsection

Required evidence buckets:
Please organize the literature into at least the following categories:
1. Medical LLM diagnosis and clinical reasoning
2. Medical multi-agent diagnosis / collaborative diagnostic agents
3. General LLM agent benchmarks and process-evaluation benchmarks
4. Evidence-grounded, traceable, interpretable, or auditable medical AI
5. BDI or multi-agent theory relevant to process evaluation
6. China-related research progress, representative systems, or evaluation trends

Non-optional argument angles:
Your synthesis must explicitly gather and discuss literature for all of the following:
1. Outcome-process mismatch:
   show that a system may reach a correct final diagnosis even when parts of the intermediate reasoning or agent-to-agent communication are unsupported, distorted, or unsafe.
2. Medical high-stakes rigor:
   explain why medicine requires stronger standards than generic task domains, including evidence sufficiency, traceability, auditability, and defensible reasoning.
3. Collaboration risk in multi-agent systems:
   identify literature or evidence about error propagation, hallucination reinforcement, authority bias, premature consensus, role conflict, or unstable collaboration in multi-agent reasoning.
4. Benchmark insufficiency:
   show that many current benchmarks emphasize final accuracy, answer quality, helpfulness, or global scoring, but do not adequately inspect belief support, intention stability, communication quality, and process reliability.
5. Need for interpretable process abstraction:
   explain why a BDI-inspired lens is useful for analyzing collaborative diagnostic processes, such as beliefs, goals/desires, and intentions or plans.
6. Clinical deployment relevance:
   explain why process transparency matters for trust, safety governance, clinical integration, and possible regulation.

Source quality requirements:
- Prioritize peer-reviewed journal articles, conference papers, major surveys, benchmark papers, and authoritative medical AI or agent evaluation papers.
- Use arXiv papers only when they are foundational, widely cited, or highly relevant and no better source exists.
- Prefer primary sources over secondary commentary.
- Include both international literature and a short China-focused supplement.

Search and synthesis instructions:
1. Identify seminal papers and representative recent papers in each evidence bucket.
2. Distinguish clearly between:
   - papers showing capability gains of medical LLMs or multi-agent systems
   - papers exposing limitations of current evaluation practices
   - papers arguing for grounded, traceable, or interpretable medical AI
   - papers that can justify BDI or cognitively structured process modeling
3. For each paper, determine what exactly is evaluated:
   final answer quality, diagnostic accuracy, reasoning quality, evidence grounding, collaboration behavior, safety, calibration, traceability, or interpretability.
4. Explicitly identify what current work still misses, especially for medical multi-agent diagnosis.
5. Do not stop at summary. Produce a gap-driven argument that naturally leads to BDI-Bench.

Output format requirements:

Part A. Structured thesis-ready draft
Write a structured draft with the following headings:
- 1.1 Research Background
- 1.2 Literature Review
- 1.3 Current Issues and Research Trends

The draft should be written in academic English and should be usable, with revision, in an English thesis proposal or thesis chapter.
Use inline numbered citations such as [1], [2], [3].

For 1.1 Research Background, cover:
- the rapid development of medical LLMs
- the rise of agent-based and multi-agent diagnostic systems
- why medicine imposes stronger demands on reliability, explainability, and evidence sufficiency
- why evaluation should move from result-only assessment to process-aware assessment

For 1.2 Literature Review, cover:
- international research as the main body
- a short dedicated subsection for China-related research progress
- medical LLM diagnosis
- multi-agent diagnostic systems
- agent benchmarks and clinical reasoning evaluation
- evidence-grounding / traceability / interpretability / auditability studies
- BDI or multi-agent theory relevant to evaluation design
- a concluding comparative paragraph explaining that current work demonstrates capability gains but leaves process-level medical evaluation insufficiently addressed

For 1.3 Current Issues and Research Trends, cover:
- lack of evidence-linked process assessment
- lack of systematic evaluation of inter-agent communication quality
- limited mechanisms for detecting unsupported beliefs, unstable intentions, or coordination failures
- current research trends toward auditable, reliable, grounded, and human-aligned medical AI
- a closing paragraph that naturally motivates a BDI-based benchmark such as BDI-Bench

Part B. Gap-analysis table
Create a table with the following columns:
- Research topic
- Representative papers
- What existing work evaluates well
- What existing work misses
- Why the missing part motivates BDI-Bench

Part C. Key-paper notes
For each key paper that is central to the argument, provide:
- citation number
- full title
- authors
- venue
- year
- DOI or URL if available
- 2-4 sentence note on how this source supports the thesis argument

Part D. Final numbered bibliography
Provide a final bibliography numbered [1], [2], [3] ...
For each entry include:
- authors
- title
- venue
- year
- volume/issue/pages if available
- DOI or stable URL if available

Formatting and rigor requirements:
- Keep the numbering of inline citations consistent with the final bibliography.
- Do not fabricate metadata.
- If multiple sources make similar points, cite the most representative and authoritative ones.
- When you infer a gap rather than finding it explicitly stated, label it as "inference from literature synthesis."
- Distinguish clearly between evidence, interpretation, and proposed thesis positioning.

Final objective:
Produce a literature synthesis that can be used directly to write a convincing thesis rationale showing:
1. medical multi-agent diagnostic systems are an important and growing area;
2. existing work shows performance improvements but often evaluates mainly outcomes;
3. medicine requires evidence-linked, process-reliable, clinically defensible reasoning;
4. current benchmarks insufficiently capture these requirements;
5. therefore a BDI-inspired, evidence-linked process benchmark such as BDI-Bench is necessary and well motivated.

Additional reviewer-level constraints:
1. Keep the synthesis tightly centered on the thesis topic:
   "Evidence-Linked Process Evaluation for Medical Multi-Agent Diagnostic Systems."
   Do not let the review drift into broad medical AI, general explainable AI, or generic LLM safety unless the connection to medical multi-agent diagnostic evaluation is explicit.
2. Write as if the output will be read by a critical top-tier reviewer.
   This means:
   - avoid hype language
   - avoid unsupported novelty claims
   - avoid saying a gap exists unless the reviewed literature actually supports that conclusion or the gap is clearly labeled as an inference from synthesis
3. Explicitly separate three layers in the analysis:
   - what prior literature has already established
   - what remains insufficient or weakly addressed
   - how BDI-Bench is positioned relative to those insufficiencies
4. Be precise about the contribution gap.
   Do not frame BDI merely as a conceptual decoration. Instead, assess whether BDI provides an operationally useful abstraction for process evaluation, such as representing belief formation, goal progression, and intention transitions in collaborative diagnostic traces.
5. Anticipate likely reviewer objections and address them using literature where possible, including:
   - "Why are existing outcome metrics not enough?"
   - "Why is medical diagnosis different from general agent tasks?"
   - "Why is a multi-agent system harder to evaluate than a single model?"
   - "Why use a BDI-inspired framework instead of generic reasoning trace analysis?"
   - "Is this truly a benchmark/evaluation contribution rather than only another application setting?"
6. Where possible, prioritize literature that helps establish benchmark legitimacy:
   - benchmark construction principles
   - validity and reliability of evaluation metrics
   - evidence-grounding or auditability requirements
   - discrimination of model/system variants by process metrics
7. If literature directly combining all elements is scarce, say so explicitly.
   Then build the rationale by combining adjacent literatures carefully:
   medical diagnosis evaluation + multi-agent evaluation + process evaluation + BDI/theory of agents + traceability in medical AI.
```

## English Writing Blueprint

Use the Deep Research output as source material, but rewrite the section in your own academic English so it reads like an English thesis proposal rather than a search report. The recommended logic is:

### 1.1 Research Background

- Start with the rapid development of medical LLMs and their expanding use in medical question answering, clinical reasoning, and case-based diagnostic support.
- Then move to complex diagnostic scenarios, especially rare diseases and multidisciplinary decision-making, where models must integrate dispersed evidence and sustain coherent reasoning over multiple steps.
- Introduce medical multi-agent diagnostic systems as an attempt to improve diagnostic performance through role division, discussion, negotiation, and collective decision-making.
- Then make the domain-specific point: in medicine, it is not enough for the final answer to be correct; the intermediate reasoning should also be evidence-supported, stable, and reviewable.
- End the subsection with a transition sentence such as:
  `Accordingly, evaluation of medical multi-agent systems should move beyond result-oriented assessment toward process-aware and evidence-linked assessment.`

### 1.2 Literature Review

Use `international literature as the main body + China-related research as a supplement`.

#### International research

- Layer 1: medical LLMs and clinical reasoning evaluation
  - review how single-agent LLMs have been studied in diagnosis, medical QA, and case reasoning
  - point out that this line of work often focuses on final-answer accuracy, diagnosis matching, or helpfulness of suggested tests
- Layer 2: medical multi-agent diagnostic systems
  - review MAC, specialist-selection systems, self-consistency, and self-refine style methods that improve diagnostic performance through collaboration
  - emphasize that these studies show potential performance gains, but do not by themselves demonstrate that the collaborative process is medically reliable
- Layer 3: general agent benchmarks and process evaluation
  - discuss AgentBench, LLM evaluation surveys, and agent-oriented benchmarks that move toward process analysis
  - make clear that such benchmarks are usually not designed for high-stakes medical diagnosis
- Layer 4: evidence grounding, traceability, interpretability, and auditability in medical AI
  - show why grounded reasoning, traceability, evidence attribution, and auditable AI matter in medicine
  - use this layer to argue that medical AI should not only answer correctly, but also justify its answer with traceable support
- Layer 5: BDI / multi-agent theory
  - do not over-theorize this section
  - explain that BDI offers a structured way to represent collaborative reasoning in terms of beliefs, goals/desires, and intentions
  - emphasize that this makes BDI useful as an evaluation abstraction rather than merely a philosophical background

#### China-related research progress

- Add representative domestic studies or reviews on medical foundation models, intelligent consultation, diagnostic support, medical agents, trustworthy medical AI, and medical evaluation.
- If directly relevant Chinese work on process-level evaluation of medical multi-agent systems is limited, state this explicitly and cautiously:
  existing domestic work remains more focused on capability building and outcome evaluation, while process traceability and collaboration-oriented evaluation remain underdeveloped.

#### Comparative conclusion

- End with a concise comparative conclusion such as:
  `Existing studies show that medical multi-agent systems have significant potential in complex diagnostic tasks, but current evaluation frameworks still pay insufficient attention to evidence support, collaboration quality, and process reliability.`

### 1.3 Current Issues and Research Trends

- Issue 1: final correctness is not equivalent to process reliability
  - even when the final diagnosis is correct, intermediate exchanges between agents may contain unsupported claims, case misreadings, or amplified errors
- Issue 2: lack of fine-grained evaluation for collaborative processes
  - many current metrics focus on accuracy, helpfulness, or global quality scores, but cannot localize where the process failed, which agent propagated the error, or when intention drift occurred
- Issue 3: lack of evidence-linked evaluation
  - medical diagnosis requires a traceable relation between symptoms, examinations, differential reasoning, and final conclusions, yet many studies do not explicitly verify whether beliefs are supported by case evidence
- Issue 4: limited modeling of collaboration risks
  - multi-agent discussion may introduce new risks, including conformity bias, premature consensus, role imbalance, and hallucination reinforcement
- Trend 1: from outcome evaluation to process evaluation
- Trend 2: from black-box answers to evidence-grounded and auditable reasoning
- Trend 3: from single-model capability testing to analysis of multi-agent collaboration mechanisms
- End with your study positioning:
  `Against this background, there is a clear need for an evidence-linked process evaluation framework tailored to medical multi-agent diagnostic systems. A BDI-inspired perspective provides a structured way to represent belief formation, goal progression, and intention evolution within collaborative diagnostic traces, thereby offering a new methodological path for evaluating the reliability of medical multi-agent systems.`

## Recommended Screening Rules

When reviewing the Deep Research output, keep papers that satisfy at least one of the following:

- They are representative medical diagnosis or clinical reasoning benchmark papers.
- They are representative medical multi-agent diagnostic system papers.
- They analyze limitations of current medical LLM evaluation.
- They discuss evidence grounding, traceability, interpretability, or auditability in medical AI.
- They are foundational BDI or multi-agent theory papers useful for justifying the evaluation lens.
- They help describe China-related research progress.

Drop or demote papers that:

- only discuss generic chatbot applications without diagnostic or evaluation relevance
- only report performance gains without meaningful evaluation methodology
- have weak metadata or unclear provenance
- duplicate the role of stronger, more authoritative sources

## Citation and Bibliography Checklist

Before using the returned content in the thesis, manually check:

- Inline citation numbers are consistent with the final bibliography.
- Every important argument has at least one concrete citation.
- Metadata is complete enough for later conversion to `GB/T 7714`.
- Highly important claims rely on primary or authoritative sources.
- "Inference from literature synthesis" is not presented as a direct claim from a single paper.
- The review stays centered on `medical multi-agent diagnostic systems` rather than broad medical AI.
- The argument for `BDI-Bench` is presented as a methodological need supported by gaps, not as a vague conceptual preference.
- Claims of novelty are moderate, specific, and reviewer-defensible.

## Top-Tier Reviewer Checklist

Before turning the research output into thesis prose, check whether a strict reviewer could challenge any of the following:

- Topic drift:
  does the section spend too much space on general LLMs, general explainability, or generic AI ethics without returning to medical multi-agent diagnostic evaluation?
- Weak gap claim:
  does it merely say "current research is insufficient" without specifying what is missing at the benchmark, metric, or traceability level?
- Unclear problem definition:
  does it clearly explain the difference between `final-answer correctness` and `process correctness` in medical diagnosis?
- Insufficient medical specificity:
  does it explain why the medical domain requires evidence-linked and auditable reasoning more strongly than generic domains?
- Weak BDI justification:
  does it explain why BDI is operationally useful for evaluation, instead of only philosophically relevant?
- Overclaiming:
  does it avoid implying that BDI is the only valid framework or that all prior work completely ignores process issues?
- Benchmark legitimacy:
  does it explain why process metrics should be reproducible, discriminative, and clinically meaningful?

If any answer is "no", tighten the draft before using it in the thesis.

## Suggested Output Template For Your Own Notes

You can use this structure to整理 Deep Research results after it returns:

```text
[1] Core contribution:
Supports:
Useful section:
Whether primary source:
Need to verify DOI/URL:

[2] Core contribution:
Supports:
Useful section:
Whether primary source:
Need to verify DOI/URL:
```

## Acceptance Checklist

The prompt package is successful if the Deep Research output can directly support all of the following:

- a thesis-ready draft for `1.1 / 1.2 / 1.3`
- inline numbered citations such as `[1] [2]`
- a numbered bibliography with verifiable metadata
- explicit coverage of `international literature + China supplement`
- evidence that medical multi-agent systems improve capability
- evidence that current evaluation remains insufficient for medical rigor
- literature support for a BDI-inspired evaluation perspective
- explicit research gaps that naturally motivate `BDI-Bench`
