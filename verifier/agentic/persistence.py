"""Persistence helpers for agentic verification runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .state import (
    ArtifactRef,
    Claim,
    DescriptionModel,
    DescriptionTask,
    DescriptionUpdate,
    Evidence,
    RunState,
    ToolCall,
    ToolEvent,
    Turn,
)


@dataclass(slots=True)
class PersistedRun:
    run_dir: Path
    run_json: Path
    tool_events_jsonl: Path
    claims_json: Path
    transcript_md: Path
    verdict_json: Path | None


def persist_run(state: RunState, run_dir: Path, *, stop_reason: str | None = None) -> PersistedRun:
    run_dir.mkdir(parents=True, exist_ok=True)

    run_json = run_dir / "run.json"
    tool_events_jsonl = run_dir / "tool_events.jsonl"
    claims_json = run_dir / "claims.json"
    transcript_md = run_dir / "transcript.md"
    verdict_json = run_dir / "verdict.json" if state.verdict is not None else None

    run_json.write_text(json_dumps(state.to_dict()), encoding="utf-8")
    tool_events_jsonl.write_text(
        "".join(json_dumps(event.to_dict(), indent=None) + "\n" for event in state.tool_events),
        encoding="utf-8",
    )
    claims_json.write_text(
        json_dumps([claim.to_dict() for claim in state.claims]),
        encoding="utf-8",
    )
    transcript_md.write_text(render_transcript(state, stop_reason=stop_reason), encoding="utf-8")
    if verdict_json is not None:
        verdict_json.write_text(json_dumps(state.verdict), encoding="utf-8")
    else:
        pass

    return PersistedRun(
        run_dir=run_dir,
        run_json=run_json,
        tool_events_jsonl=tool_events_jsonl,
        claims_json=claims_json,
        transcript_md=transcript_md,
        verdict_json=verdict_json,
    )


def load_run_state(run_json: Path) -> RunState:
    """Load a persisted run.json into structured RunState objects."""
    raw = json.loads(Path(run_json).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("run.json must contain a JSON object")
    else:
        pass
    return RunState(
        entry=raw.get("entry"),
        artifact=raw.get("artifact"),
        skills=list(raw.get("skills") or []),
        description_model=description_model_from_dict(raw.get("description_model") or {}),
        description_tasks=[description_task_from_dict(item) for item in raw.get("description_tasks") or []],
        description_updates=[description_update_from_dict(item) for item in raw.get("description_updates") or []],
        history=[turn_from_dict(item) for item in raw.get("history") or []],
        tool_events=[tool_event_from_dict(item) for item in raw.get("tool_events") or []],
        claims=[claim_from_dict(item) for item in raw.get("claims") or []],
        verdict=raw.get("verdict"),
        convergence=raw.get("convergence"),
        skeptic_review=raw.get("skeptic_review"),
    )


def load_tool_events_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    else:
        pass
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
        else:
            pass
    return events


def turn_from_dict(raw: dict[str, Any]) -> Turn:
    duration_s = raw.get("duration_s")
    return Turn(
        role=raw.get("role", "unknown"),
        round=int(raw.get("round", 0)),
        text=str(raw.get("text", "")),
        tool_calls=[tool_call_from_dict(item) for item in raw.get("tool_calls") or []],
        duration_s=float(duration_s) if duration_s is not None else None,
        usage=dict(raw["usage"]) if raw.get("usage") else None,
    )


def tool_call_from_dict(raw: dict[str, Any]) -> ToolCall:
    return ToolCall(tool=str(raw.get("tool", "")), args=dict(raw.get("args") or {}))


def tool_event_from_dict(raw: dict[str, Any]) -> ToolEvent:
    return ToolEvent(
        id=str(raw.get("id", "")),
        tool=str(raw.get("tool", "")),
        args=dict(raw.get("args") or {}),
        status=str(raw.get("status", "")),
        output=dict(raw.get("output") or {}),
        created_at=str(raw.get("created_at", "")),
    )


def description_model_from_dict(raw: dict[str, Any]) -> DescriptionModel:
    return DescriptionModel(
        contract_model=[str(item) for item in raw.get("contract_model") or []],
        kernel_model=[str(item) for item in raw.get("kernel_model") or []],
        risk_map=[str(item) for item in raw.get("risk_map") or []],
        scope_notes=[str(item) for item in raw.get("scope_notes") or []],
        open_questions=[str(item) for item in raw.get("open_questions") or []],
    )


def description_task_from_dict(raw: dict[str, Any]) -> DescriptionTask:
    return DescriptionTask(
        id=str(raw.get("id", "")),
        reason_kind=str(raw.get("reason_kind", "other")),
        question=str(raw.get("question", "")),
        requested_by=str(raw.get("requested_by", "unknown")),
        status=str(raw.get("status", "open")),
        related_claims=[str(item) for item in raw.get("related_claims") or []],
        source_refs=[str(item) for item in raw.get("source_refs") or []],
        request_turn=raw.get("request_turn"),
        response_summary=str(raw.get("response_summary", "")),
        created_at=str(raw.get("created_at", "")),
        resolved_at=raw.get("resolved_at"),
        resolved_turn=raw.get("resolved_turn"),
    )


def description_update_from_dict(raw: dict[str, Any]) -> DescriptionUpdate:
    return DescriptionUpdate(
        id=str(raw.get("id", "")),
        summary=str(raw.get("summary", "")),
        task_ids=[str(item) for item in raw.get("task_ids") or []],
        contract_model=[str(item) for item in raw.get("contract_model") or []],
        kernel_model=[str(item) for item in raw.get("kernel_model") or []],
        risk_map=[str(item) for item in raw.get("risk_map") or []],
        scope_notes=[str(item) for item in raw.get("scope_notes") or []],
        open_questions=[str(item) for item in raw.get("open_questions") or []],
        impact_on_claims=[str(item) for item in raw.get("impact_on_claims") or []],
        created_by=str(raw.get("created_by", "describer")),
        turn=raw.get("turn"),
        created_at=str(raw.get("created_at", "")),
    )


def claim_from_dict(raw: dict[str, Any]) -> Claim:
    return Claim(
        id=str(raw.get("id", "")),
        statement=str(raw.get("statement", "")),
        rationale=str(raw.get("rationale", "")),
        status=str(raw.get("status", "open")),
        raised_by=str(raw.get("raised_by", "unknown")),
        scope=str(raw.get("scope", "unknown")),
        scope_rationale=str(raw.get("scope_rationale", "")),
        scope_evidence=list(raw.get("scope_evidence") or []),
        evidence=[evidence_from_dict(item) for item in raw.get("evidence") or []],
        created_at=str(raw.get("created_at", "")),
        updated_at=str(raw.get("updated_at", "")),
    )


def evidence_from_dict(raw: dict[str, Any]) -> Evidence:
    return Evidence(
        id=str(raw.get("id", "")),
        kind=str(raw.get("kind", "agent_analysis")),
        tool_event_id=raw.get("tool_event_id"),
        summary=str(raw.get("summary", "")),
        supports=str(raw.get("supports", "inconclusive")),
        data=dict(raw.get("data") or {}),
        artifacts=[artifact_ref_from_dict(item) for item in raw.get("artifacts") or []],
        created_at=str(raw.get("created_at", "")),
    )


def artifact_ref_from_dict(raw: dict[str, Any]) -> ArtifactRef:
    return ArtifactRef(
        kind=raw.get("kind", "other"),
        path=str(raw.get("path", "")),
        description=str(raw.get("description", "")),
        sha256=raw.get("sha256"),
    )


_MAX_TRANSCRIPT_TEXT = 1200
_MAX_TRANSCRIPT_JSON = 2000


def usage_totals(state: RunState) -> dict[str, Any]:
    """Aggregate LLM call duration/token usage across every turn in this run."""
    total_duration_s = 0.0
    input_tokens = 0
    output_tokens = 0
    cache_creation_input_tokens = 0
    cache_read_input_tokens = 0
    calls_with_metrics = 0
    for turn in state.history:
        if turn.duration_s is not None:
            total_duration_s += turn.duration_s
        else:
            pass
        if turn.usage:
            calls_with_metrics += 1
            input_tokens += int(turn.usage.get("input_tokens") or 0)
            output_tokens += int(turn.usage.get("output_tokens") or 0)
            cache_creation_input_tokens += int(turn.usage.get("cache_creation_input_tokens") or 0)
            cache_read_input_tokens += int(turn.usage.get("cache_read_input_tokens") or 0)
        else:
            pass
    return {
        "llm_calls": calls_with_metrics,
        "total_duration_s": round(total_duration_s, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
    }


def render_transcript(state: RunState, *, stop_reason: str | None = None) -> str:
    lines: list[str] = []
    lines.append("# Agentic Verification Transcript")
    lines.append("")
    lines.append(f"- Entry: {md_inline(state.entry or 'unknown')}")
    lines.append(f"- Turns: {len(state.history)}")
    lines.append(f"- Tool events: {len(state.tool_events)}")
    lines.append(f"- Claims: {len(state.claims)}")
    lines.append(f"- Description updates: {len(state.description_updates)}")
    totals = usage_totals(state)
    if totals["llm_calls"]:
        lines.append(
            f"- LLM time: {totals['total_duration_s']}s across {totals['llm_calls']} calls "
            f"| tokens: in={totals['input_tokens']} out={totals['output_tokens']} "
            f"total={totals['total_tokens']}"
        )
        if totals["cache_read_input_tokens"] or totals["cache_creation_input_tokens"]:
            lines.append(
                f"- Cache tokens: created={totals['cache_creation_input_tokens']} "
                f"read={totals['cache_read_input_tokens']}"
            )
        else:
            pass
    else:
        pass
    open_description_tasks = sum(1 for task in state.description_tasks if value_text(task.status) == "open")
    if state.description_tasks:
        lines.append(f"- Description tasks: {open_description_tasks} open / {len(state.description_tasks)} total")
    else:
        pass
    if stop_reason:
        lines.append(f"- Stop reason: {md_inline(stop_reason)}")
    else:
        pass
    if state.verdict:
        lines.append(f"- Verdict: {md_inline(str(state.verdict.get('verdict', 'unknown')))}")
        lines.append(f"- Confidence: {state.verdict.get('confidence', 'unknown')}")
    else:
        pass
    if state.convergence:
        lines.append(f"- Convergence request: {md_inline(str(state.convergence.get('request', 'unknown')))}")
    else:
        pass
    if state.skeptic_review:
        lines.append(f"- Skeptic review: {md_inline(str(state.skeptic_review.get('decision', 'unknown')))}")
    else:
        pass
    lines.append("")

    append_timeline(lines, state)
    append_description_model(lines, state)
    append_claims(lines, state)
    append_tool_events(lines, state)
    append_verdict(lines, state)
    return "\n".join(lines).rstrip() + "\n"


def append_timeline(lines: list[str], state: RunState) -> None:
    lines.append("## Timeline")
    lines.append("")
    event_index = 0
    for turn in state.history:
        header = f"### Turn {turn.round} - {md_inline(value_text(turn.role))}"
        if turn.duration_s is not None or turn.usage:
            usage = turn.usage or {}
            header += (
                f" ({turn.duration_s if turn.duration_s is not None else '?'}s, "
                f"in={usage.get('input_tokens', '?')} out={usage.get('output_tokens', '?')})"
            )
        else:
            pass
        lines.append(header)
        lines.append("")
        if turn.text.strip():
            lines.append("Message:")
            lines.append("")
            lines.append(md_block(turn.text.strip(), limit=_MAX_TRANSCRIPT_TEXT))
            lines.append("")
        else:
            pass
        if not turn.tool_calls:
            lines.append("Tool calls: none")
            lines.append("")
            continue
        else:
            pass
        lines.append("Tool calls:")
        lines.append("")
        for call in turn.tool_calls:
            event = state.tool_events[event_index] if event_index < len(state.tool_events) else None
            event_index += 1
            label = f"{call.tool}"
            if event is not None:
                label += f" -> {event.id} {value_text(event.status)}"
            else:
                pass
            lines.append(f"- `{label}`")
            if call.args:
                lines.append("  Args:")
                lines.extend(indented_json(call.args, indent="  ", limit=800))
            else:
                pass
            if event is not None:
                summary = tool_output_summary(event)
                if summary:
                    lines.append("  Output summary:")
                    lines.extend(indented_json(summary, indent="  ", limit=1200))
                else:
                    pass
            else:
                pass
        lines.append("")


def append_description_model(lines: list[str], state: RunState) -> None:
    lines.append("## Description Model")
    lines.append("")
    model = state.description_model.to_dict()
    if not any(model.values()) and not state.description_tasks and not state.description_updates:
        lines.append("No description model recorded.")
        lines.append("")
        return
    else:
        pass
    lines.extend(indented_json(model, indent="", limit=_MAX_TRANSCRIPT_JSON))
    lines.append("")
    if state.description_tasks:
        lines.append("Description tasks:")
        for task in state.description_tasks:
            lines.append(f"- `{task.id}` `{value_text(task.status)}` {md_inline(task.reason_kind)}: {task.question}")
            if task.response_summary:
                lines.append(f"  Response: {task.response_summary}")
            else:
                pass
        lines.append("")
    else:
        pass
    if state.description_updates:
        lines.append("Recent description updates:")
        for update in state.description_updates[-5:]:
            task_ids = ", ".join(update.task_ids) if update.task_ids else "initial"
            lines.append(f"- `{update.id}` tasks={md_inline(task_ids)}: {update.summary}")
        lines.append("")
    else:
        pass


def append_claims(lines: list[str], state: RunState) -> None:
    lines.append("## Claims")
    lines.append("")
    if not state.claims:
        lines.append("No claims recorded.")
        lines.append("")
        return
    else:
        pass
    for claim in state.claims:
        lines.append(f"### {claim.id} - {md_inline(value_text(claim.status))}")
        lines.append("")
        lines.append(f"Statement: {claim.statement}")
        lines.append("")
        lines.append(f"Scope: `{value_text(claim.scope)}`")
        if claim.scope_rationale:
            lines.append("")
            lines.append(f"Scope rationale: {claim.scope_rationale}")
        else:
            pass
        if claim.scope_evidence:
            lines.append("")
            lines.append("Scope evidence:")
            for item in claim.scope_evidence:
                source = item.get("source", "unknown") if isinstance(item, dict) else "unknown"
                summary = item.get("summary", "") if isinstance(item, dict) else str(item)
                lines.append(f"- `{source}`: {summary}")
        else:
            pass
        lines.append("")
        lines.append(f"Rationale: {claim.rationale}")
        lines.append("")
        if not claim.evidence:
            lines.append("Evidence: none")
            lines.append("")
            continue
        else:
            pass
        lines.append("Evidence:")
        for evidence in claim.evidence:
            event = f", tool_event_id={evidence.tool_event_id}" if evidence.tool_event_id else ""
            lines.append(
                f"- `{evidence.id}` {value_text(evidence.kind)} supports `{value_text(evidence.supports)}`{event}: {evidence.summary}"
            )
        lines.append("")


def append_tool_events(lines: list[str], state: RunState) -> None:
    lines.append("## Tool Events")
    lines.append("")
    if not state.tool_events:
        lines.append("No tool events recorded.")
        lines.append("")
        return
    else:
        pass
    for event in state.tool_events:
        lines.append(f"### {event.id} - {event.tool} - {value_text(event.status)}")
        lines.append("")
        summary = tool_output_summary(event)
        if summary:
            lines.extend(indented_json(summary, indent="", limit=_MAX_TRANSCRIPT_JSON))
            lines.append("")
        else:
            pass


def append_verdict(lines: list[str], state: RunState) -> None:
    lines.append("## Verdict")
    lines.append("")
    if not state.verdict:
        lines.append("No final verdict recorded.")
        lines.append("")
        return
    else:
        pass
    lines.extend(indented_json(state.verdict, indent="", limit=_MAX_TRANSCRIPT_JSON))
    lines.append("")


def tool_output_summary(event: ToolEvent) -> dict[str, Any]:
    output = event.output or {}
    if value_text(event.status) == "error":
        return {"error_type": output.get("error_type"), "message": output.get("message")}
    else:
        pass

    summary: dict[str, Any] = {}
    for key in (
        "entry",
        "claim_id",
        "claim_statement",
        "expected_signal",
        "event_id",
        "exit_code",
        "timed_out",
        "timeout_s",
        "duration_s",
        "json_result",
        "json_parse_error",
        "request",
        "verdict",
        "confidence",
        "decisive_claims",
        "reason",
    ):
        if key in output and output[key] is not None:
            summary[key] = output[key]
        else:
            pass

    if event.tool == "request_description":
        summary = {
            key: output.get(key)
            for key in ("id", "status", "reason_kind", "question", "related_claims", "source_refs", "requested_by")
            if key in output
        }
    elif event.tool == "record_description_update":
        update_raw = output.get("update")
        update: dict[str, Any] = update_raw if isinstance(update_raw, dict) else {}
        resolved = output.get("resolved_tasks")
        summary = {
            "update_id": update.get("id"),
            "summary": update.get("summary"),
            "task_ids": update.get("task_ids"),
            "contract_model": update.get("contract_model"),
            "kernel_model": update.get("kernel_model"),
            "risk_map": update.get("risk_map"),
            "scope_notes": update.get("scope_notes"),
            "open_questions": update.get("open_questions"),
            "impact_on_claims": update.get("impact_on_claims"),
            "resolved_tasks": resolved,
        }
    elif event.tool == "record_claim":
        summary = {
            key: output.get(key)
            for key in ("id", "status", "scope", "scope_rationale", "scope_evidence", "statement", "rationale")
            if key in output
        }
    elif event.tool in {"append_evidence", "update_claim_status"}:
        summary = {key: output.get(key) for key in ("id", "status", "summary", "supports") if key in output}
    elif event.tool == "record_no_new_claims":
        summary = {
            key: output.get(key)
            for key in ("decision", "reason", "reviewed_claims", "reviewed_tool_event_count", "turn")
            if key in output
        }
    elif event.tool == "finalize_probe_evidence":
        claim_raw = output.get("claim")
        evidence_raw = output.get("evidence")
        claim: dict[str, Any] = claim_raw if isinstance(claim_raw, dict) else {}
        evidence: dict[str, Any] = evidence_raw if isinstance(evidence_raw, dict) else {}
        summary = {
            "claim_id": claim.get("id"),
            "claim_status": claim.get("status"),
            "evidence_id": evidence.get("id"),
            "supports": evidence.get("supports"),
            "summary": evidence.get("summary"),
            "tool_event_id": evidence.get("tool_event_id"),
        }
    elif event.tool in {"run_python_probe", "run_claim_probe"}:
        summary.setdefault("stdout", truncate(str(output.get("stdout", "")), 500))
        summary.setdefault("stderr", truncate(str(output.get("stderr", "")), 500))
        if "artifacts" in output:
            summary["artifacts"] = output.get("artifacts")
        else:
            pass
        if "evidence_draft" in output:
            summary["evidence_draft"] = output.get("evidence_draft")
        else:
            pass
    elif not summary:
        summary = compact_mapping(output)
    else:
        pass
    return {key: value for key, value in summary.items() if value is not None}


def compact_mapping(value: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, str):
            compact[key] = truncate(item, 500)
        elif isinstance(item, (int, float, bool)) or item is None:
            compact[key] = item
        elif key in {"artifacts", "files"}:
            compact[key] = item
        else:
            pass
    return compact


def indented_json(value: Any, *, indent: str, limit: int) -> list[str]:
    rendered = truncate(json_dumps(value), limit)
    return [indent + line for line in rendered.splitlines()]


def value_text(value: Any) -> str:
    return str(value.value) if hasattr(value, "value") else str(value)


def md_block(value: str, *, limit: int) -> str:
    return "```text\n" + truncate(value, limit) + "\n```"


def md_inline(value: str) -> str:
    return "`" + value.replace("`", "'") + "`"


def truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    else:
        pass
    return value[:limit] + f"\n...[truncated {len(value) - limit} chars]"


def json_dumps(value, *, indent: int | None = 2) -> str:
    return json.dumps(value, indent=indent, sort_keys=True, default=str)
