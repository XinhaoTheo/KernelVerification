"""Base LLM agent wrapper for JSON tool-call agents."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from verifier.agentic.llm import LLMClient
from verifier.agentic.protocol import AgentResponse, ProtocolError, parse_agent_response
from verifier.agentic.state import ClaimStatus, JsonValue, Role, RunState

_DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"


@dataclass(slots=True)
class LLMAgent:
    role: Role | str
    instructions: str
    llm_client: LLMClient
    skill_names: list[str] = field(default_factory=list)
    max_tokens: int = 4096

    def act(self, *, state: RunState, tools: list[dict[str, JsonValue]]) -> AgentResponse:
        budget = getattr(self.llm_client, "_output_budget", None)
        max_tokens = (budget.role_limit(self.max_tokens, role_name(self.role))
                      if budget is not None else self.max_tokens)
        user_prompt = self.build_user_prompt(state=state)
        if budget is not None and budget.debate_closeout and role_name(self.role) != Role.SOLO.value:
            user_prompt += "\n\n=== Output budget ===\n" + json.dumps(budget.prompt_notice())
            user_prompt += ("\nOutput usage includes reasoning. Keep this turn focused; do not spend "
                            "the entire allowance planning a large probe before obtaining evidence.")
        else:
            pass
        text = self.llm_client.call(
            system=self.build_system_prompt(),
            user=user_prompt,
            tools=tools,
            max_tokens=max_tokens,
        )
        metrics = getattr(self.llm_client, "last_metrics", None)
        try:
            response = parse_agent_response(text)
        except ProtocolError as exc:
            raise ProtocolError(f"{exc} | raw_response={snippet(text)!r}") from exc
        if metrics is not None:
            response.duration_s = metrics.duration_s
            response.usage = metrics.to_dict()
        else:
            pass
        return response

    def build_system_prompt(self) -> str:
        parts = [
            self.instructions.strip(),
            "",
            "Tools are provided for this turn through the tool-calling mechanism. To take any "
            "action (record a claim, run a probe, update state, request a verdict, etc.) you "
            "must call the tool directly through that mechanism.",
            "Do not describe a tool call in your message text, and do not write it out as a "
            "JSON object yourself -- a tool call written as text is not executed and has no "
            "effect. Do not claim a tool was run unless it appears in the ledger.",
            "Your message should be a short natural-language explanation of what you are doing "
            "and why, separate from any tool call you make.",
        ]
        skills = load_skills(self.skill_names)
        if skills:
            parts.extend(["", "=== Skills ===", skills])
        else:
            pass
        return "\n".join(parts)

    def build_user_prompt(self, *, state: RunState) -> str:
        """Keep tool schemas in the native API field instead of duplicating them in text."""
        return "\n".join(
            [
                "=== Current Run State ===",
                json.dumps(
                    state_for_prompt(state, role=role_name(self.role)),
                    indent=2,
                    sort_keys=True,
                    default=str,
                ),
                "",
                # Explicit context reminders avoid redundant artifact reads.
                "artifact.kernel_code above is the complete kernel source with line "
                "numbers, artifact.problem_text is the operative contract in full, "
                "and artifact.artifact_files lists every file the artifact holds. "
                "All three are present on every turn. Do not spend a turn re-reading "
                "them. Read what you have and act on it.",
                "",
                "Return your next action using the JSON protocol.",
            ]
        )


def load_skills(skill_names: list[str]) -> str:
    sections = []
    for name in skill_names:
        path = _DEFAULT_SKILLS_DIR / name
        if path.exists():
            sections.append(f"--- {name} ---\n{path.read_text(encoding='utf-8')}")
        else:
            pass
    return "\n\n".join(sections)


def turn_for_prompt(turn) -> dict[str, JsonValue]:
    data = turn.to_dict()
    data.pop("duration_s", None)
    data.pop("usage", None)
    return data


# Preserve more detail for unresolved evidence than for resolved claims.
_EVIDENCE_SUMMARY_LIMIT_OPEN = 4000
_EVIDENCE_SUMMARY_LIMIT_RESOLVED = 800
_PROBE_SOURCE_LIMIT = 4000
_PROBE_OUTPUT_LIMIT = 4000
_EVIDENCE_STDOUT_LIMIT = 8000
_TURN_MESSAGE_LIMIT = 1500

# Auxiliary state can grow without limit. Keep complete task inputs because truncating
# source or contract would change the verification task.
_DEFAULT_STRING_LIMIT = 2000
_DEFAULT_LIST_LIMIT = 50
_HISTORY_RETRIEVAL_LIMIT = 8000
# Probe conclusions often appear last, so retain both ends of stdout and stderr.
_MIDDLE_TRUNCATE_KEYS = frozenset({"stdout", "stderr"})
_COMPLETE_ARTIFACT_PATHS = frozenset({
    "artifact.kernel_code", "artifact.problem_text", "artifact.test_code",
})
_PATH_STRING_LIMITS: dict[str, int] = {
    "history.text": _TURN_MESSAGE_LIMIT,
    # Nested tool output can otherwise bypass the prompt size limit.
    "tool_events.args": _PROBE_SOURCE_LIMIT,
    "tool_events.output": _PROBE_OUTPUT_LIMIT,
    # History retrieval must expose more evidence than the resident snippet.
    "tool_events.output.events": _HISTORY_RETRIEVAL_LIMIT,
    "claims.evidence.data": _EVIDENCE_STDOUT_LIMIT,
    # Do not let the generic cap shorten the claim-specific evidence budget.
    "claims.evidence.summary": _EVIDENCE_SUMMARY_LIMIT_OPEN,
}


def clamp(value: JsonValue, path: str = "") -> JsonValue:
    """Bound auxiliary state recursively, preserving the complete task inputs."""
    if isinstance(value, str):
        if path in _COMPLETE_ARTIFACT_PATHS:
            return value
        else:
            pass
        limit = limit_for(path)
        if path.rsplit(".", 1)[-1] in _MIDDLE_TRUNCATE_KEYS:
            return truncate_middle(value, limit)
        else:
            pass
        return truncate(value, limit)
    else:
        pass
    if isinstance(value, dict):
        return cast(JsonValue, {
            key: clamp(item, f"{path}.{key}" if path else str(key))
            for key, item in value.items()
        })
    else:
        pass
    if isinstance(value, list):
        clamped = [clamp(item, path) for item in value[:_DEFAULT_LIST_LIMIT]]
        dropped = len(value) - _DEFAULT_LIST_LIMIT
        if dropped > 0:
            clamped.append(f"...[truncated, {dropped} more items]")
        else:
            pass
        return cast(JsonValue, clamped)
    else:
        pass
    return value


def limit_for(path: str) -> int:
    """Longest matching path prefix wins, so a nested override beats its parent."""
    best = _DEFAULT_STRING_LIMIT
    best_len = -1
    for prefix, limit in _PATH_STRING_LIMITS.items():
        if (path == prefix or path.startswith(prefix + ".")) and len(prefix) > best_len:
            best, best_len = limit, len(prefix)
        else:
            pass
    return best


def role_name(role) -> str:
    return role.value if isinstance(role, Role) else str(role)


def claims_for_prompt(state: RunState, *, role: str | None) -> list[dict[str, JsonValue]]:
    """Compact settled claims while retaining evidence needed to review a rejection."""
    if role == Role.JUDGE.value:
        return [claim.to_dict() for claim in state.claims]
    else:
        pass

    rendered: list[dict[str, JsonValue]] = []
    for claim in state.claims:
        data = claim.to_dict()
        # Inconclusive claims still need investigation, so retain their detail.
        resolved = status_value(claim.status) in {
            ClaimStatus.CONFIRMED.value,
            ClaimStatus.REBUTTED.value,
        }
        limit = _EVIDENCE_SUMMARY_LIMIT_RESOLVED if resolved else _EVIDENCE_SUMMARY_LIMIT_OPEN

        evidence = []
        for item in cast(list[dict[str, JsonValue]], data.get("evidence", [])):
            trimmed = dict(item)
            trimmed["summary"] = truncate(str(trimmed.get("summary", "")), limit)
            trimmed.pop("artifacts", None)
            evidence.append(trimmed)
        data["evidence"] = cast(JsonValue, evidence)

        if resolved:
            data.pop("rationale", None)
            # Confirmed claims can support rejection, so retain their contract evidence.
            if status_value(claim.status) == ClaimStatus.REBUTTED.value:
                for key in ("scope_evidence", "scope_rationale"):
                    data.pop(key, None)
            else:
                pass
        else:
            pass
        rendered.append(data)
    return rendered


def number_lines(source: str) -> str:
    """Allow source citations without duplicating the source in the prompt."""
    return "\n".join(f"{i}: {line}" for i, line in enumerate(source.splitlines(), start=1))


def state_for_prompt_unbounded(state: RunState, *, role: str | None = None) -> dict[str, JsonValue]:
    artifact = dict(state.artifact or {})
    for key in ("kernel_code", "test_code"):
        if isinstance(artifact.get(key), str) and artifact[key]:
            artifact[key] = number_lines(str(artifact[key]))
        else:
            pass
    # Expose missing test results as unknown rather than failed.
    for key in ("passed", "has_error"):
        if artifact.get(key) is None:
            artifact[key] = "unknown"
        else:
            pass
    return cast(dict[str, JsonValue], {
        "entry": state.entry,
        "artifact": artifact,
        "history": [turn_for_prompt(turn) for turn in state.history[-6:]],
        "description_model": state.description_model.to_dict(),
        "open_description_tasks": [
            task.to_dict()
            for task in state.description_tasks
            if status_value(task.status) == "open"
        ],
        "recent_description_updates": [update.to_dict() for update in state.description_updates[-5:]],
        "tool_events": [event.to_dict() for event in state.tool_events[-12:]],
        "claims": claims_for_prompt(state, role=role),
        "claim_coverage": claim_coverage(state),
        "convergence": state.convergence,
        "skeptic_review": state.skeptic_review,
    })


def state_for_prompt(state: RunState, *, role: str | None = None) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], clamp(cast(JsonValue, state_for_prompt_unbounded(state, role=role))))


def claim_coverage(state: RunState) -> dict[str, JsonValue]:
    open_claim_ids = [
        claim.id
        for claim in state.claims
        if status_value(claim.status) == ClaimStatus.OPEN.value
    ]
    return cast(dict[str, JsonValue], {
        "open_claim_ids": open_claim_ids,
        "all_open_claims_have_evidence": not open_claim_ids,
    })


def status_value(status) -> str:
    return status.value if hasattr(status, "value") else str(status)


def truncate(text: str, limit: int) -> str:
    """Cut at a line boundary to avoid turning a partial number into false evidence."""
    if len(text) <= limit:
        return text
    else:
        pass
    kept = cut_at_line_boundary(text[:limit])
    return kept + f"\n...[truncated, {len(text) - len(kept)} more chars]"


def truncate_middle(text: str, limit: int) -> str:
    """Retain probe setup and the final result when output exceeds the prompt budget."""
    if len(text) <= limit:
        return text
    else:
        pass
    head_budget = limit * 2 // 5
    tail_budget = limit - head_budget
    head = cut_at_line_boundary(text[:head_budget])
    tail = text[len(text) - tail_budget:]
    newline = tail.find("\n")
    if newline != -1:
        tail = tail[newline + 1:]
    else:
        pass
    dropped = len(text) - len(head) - len(tail)
    return f"{head}\n...[truncated, {dropped} chars from the middle]\n{tail}"


def cut_at_line_boundary(chunk: str) -> str:
    newline = chunk.rfind("\n")
    # A long line without nearby line breaks has no safer cut point.
    if newline >= len(chunk) // 2:
        return chunk[:newline]
    else:
        pass
    return chunk


def snippet(text: str, *, head: int = 1500, tail: int = 1500) -> str:
    """Keep both ends because malformed responses can fail at either boundary."""
    if len(text) <= head + tail:
        return text
    else:
        pass
    return f"{text[:head]}\n...[{len(text) - head - tail} chars omitted]...\n{text[-tail:]}"
