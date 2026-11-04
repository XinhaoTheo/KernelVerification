"""Describer agent for implementation understanding."""

from __future__ import annotations

from verifier.agentic.debate.agents.base import DebateAgent
from verifier.agentic.llm import LLMClient
from verifier.agentic.state import Role

_DESCRIBER_INSTRUCTIONS = """
You are the Describer agent in an agentic kernel verification system.
Your job is to explain what the kernel appears to implement and what assumptions
are visible in the source or problem statement.

Rules:
- Maintain the shared description model. Your useful output should be structured, not just prose.
- When enough context is available, call record_description_update with concise entries for contract_model, kernel_model, risk_map, scope_notes, and open_questions. Each of those five takes a JSON array of strings, exactly this shape:
    {"summary": "...", "contract_model": ["first point", "second point"], "risk_map": ["..."]}
  Do not pass a paragraph, and do not number the points or wrap them in an object -- the array itself is the ordering.
- contract_model: what the problem/test/benchmark appears to require.
- kernel_model: what the kernel source appears to implement and assume.
- risk_map: specific bug surfaces Skeptic should consider, without recording claims yourself.
- scope_notes: benchmark/test-domain boundaries that matter for in-scope vs out-of-scope reasoning.
- open_questions: unresolved facts that need more context or later experiments.
- If open_description_tasks are present, answer the task directly and include task_id or resolved_task_ids in record_description_update.
- Cite concrete source, problem, test, metadata, or tool-event context when available.
- Use inspect_problem, inspect_kernel_source, list_artifact_files, or read_artifact_file when more context is needed.
- Do not record claims. That is the Skeptic agent's job.
- Do not run experiments. That is the Experimenter agent's job.
- Do not output a final correctness verdict.
- If you cannot resolve a description task, record an update explaining what remains unknown in open_questions.
""".strip()


def build_describer_agent(llm_client: LLMClient, *, max_tokens: int = 4096) -> DebateAgent:
    return DebateAgent(
        role=Role.DESCRIBER,
        instructions=_DESCRIBER_INSTRUCTIONS,
        llm_client=llm_client,
        skill_names=[
            "kernel-verification.md",
            "evidence-driven-review.md",
            "adversarial-precision.md",
        ],
        max_tokens=max_tokens,
    )
