"""Orchestrator for agentic verification: it runs agents, dispatches their tool calls, and records every result."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol, cast

from .ledger import ClaimLedger
from .persistence import PersistedRun, persist_run
from .protocol import AgentResponse
from .state import ClaimStatus, JsonValue, Role, RunState, ToolCall, ToolEvent, Turn, enum_value, utc_now_iso
from .tools.registry import ToolContext, ToolRegistry, build_core_registry


class StopReason(str, Enum):
    """Why a run_* loop returned. Values are the stable strings persisted to run.json/transcripts."""

    VERDICT_RECORDED = "verdict_recorded"
    TOOL_BUDGET_EXHAUSTED = "tool_budget_exhausted"
    CLAIM_COVERAGE_REQUIRED = "claim_coverage_required"
    CLAIM_COVERAGE_STALLED = "claim_coverage_stalled"
    PROBE_OUTPUT_UNCONSUMED = "probe_output_unconsumed"
    SKEPTIC_REVIEW_REQUIRED = "skeptic_review_required"
    MORE_DEBATE_REQUESTED = "more_debate_requested"
    NO_OPEN_CLAIMS = "no_open_claims"
    MAX_ROUNDS_EXHAUSTED = "max_rounds_exhausted"
    OUTPUT_BUDGET_CLOSEOUT = "output_budget_closeout"

    def __str__(self) -> str:
        # Logs and persisted reasons must use the same status value.
        return self.value


_DEFAULT_SKILLS = [
    "kernel-verification.md",
    "evidence-driven-review.md",
    "claim-lifecycle.md",
    "experiment-design.md",
    "adversarial-precision.md",
    "metric-selection.md",
    "scope-policy.md",
    "convergence.md",
]
_FINAL_ROUND_TURNS = 3


class Agent(Protocol):
    role: Role | str

    def act(self, *, state: RunState, tools: list[dict]) -> AgentResponse:
        """Return the agent's next JSON-protocol action."""
        ...


@dataclass(slots=True)
class LoopResult:
    outputs: list[dict]
    rounds_completed: int
    stop_reason: StopReason | str


@dataclass(slots=True)
class AgenticOrchestrator:
    state: RunState = field(default_factory=RunState)
    registry: ToolRegistry = field(default_factory=build_core_registry)
    dataset_dir: Path | None = None
    run_dir: Path = Path("agentic_runs") / "adhoc"
    round_index: int = 0
    _closeout_tools: frozenset[str] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        if self.state.skills == []:
            self.state.skills = list(_DEFAULT_SKILLS)
        else:
            pass
        if self.round_index == 0 and self.state.history:
            self.round_index = max(turn.round for turn in self.state.history)
        else:
            pass

    def apply_agent_response(self, *, role: Role | str, response: AgentResponse) -> list[dict]:
        self.round_index += 1
        current_turn = self.round_index
        self.state.history.append(
            Turn(
                role=role,
                round=current_turn,
                text=response.message,
                tool_calls=response.tool_calls,
                duration_s=response.duration_s,
                usage=response.usage,
            )
        )

        context = ToolContext(
            state=self.state,
            dataset_dir=self.dataset_dir,
            run_dir=self.run_dir,
            current_role=enum_value(role),
            current_turn=current_turn,
        )
        outputs = []
        for call in response.tool_calls:
            if self._closeout_tools is not None and call.tool not in self._closeout_tools:
                output = {"error_type": "CloseoutToolError", "message":
                          "Only evidence consumption, review, and a verdict are allowed during budget closeout."}
                self.state.tool_events.append(ToolEvent(
                    id=f"t{len(self.state.tool_events) + 1}", tool=call.tool, args=call.args,
                    status="error", output=output,
                ))
                outputs.append({"tool": call.tool, "output": output})
                continue
            else:
                pass
            output = self.registry.call(call.tool, call.args, context=context)
            outputs.append({"tool": call.tool, "output": output})
        return outputs

    def run_agent_once(self, agent: Agent) -> list[dict]:
        tools = self.registry.list_tools(role=agent.role)
        if self._closeout_tools is not None:
            tools = [tool for tool in tools if tool["name"] in self._closeout_tools]
        else:
            pass
        response = agent.act(state=self.state, tools=tools)
        return self.apply_agent_response(role=agent.role, response=response)

    def run_solo(self, agent: Agent, *, max_rounds: int, tool_budget: int | None = None) -> LoopResult:
        """Investigate for max_rounds - 1 rounds, then use the final round for a verdict."""
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        else:
            pass
        outputs: list[dict] = []
        start_tool_events = len(self.state.tool_events)
        for round_no in range(1, max_rounds):
            if self.tool_budget_exhausted(start_tool_events, tool_budget):
                return LoopResult(outputs, round_no - 1, StopReason.TOOL_BUDGET_EXHAUSTED)
            else:
                pass
            outputs.extend(self.run_agent_once(agent))
            if self.state.verdict is not None:
                return LoopResult(outputs, round_no, StopReason.VERDICT_RECORDED)
            else:
                pass
            if self.tool_budget_exhausted(start_tool_events, tool_budget):
                return LoopResult(outputs, round_no, StopReason.TOOL_BUDGET_EXHAUSTED)
            else:
                pass

        # Without a reserved decision round, Solo can spend its whole budget investigating and record nothing.
        notice = self.close_out_for_forced_verdict()
        forced_context: dict[str, JsonValue] = {
            "unresolved_claims": notice["unresolved_claims"],
            "skeptic_signed_off": notice["skeptic_signed_off"],
        }
        # Allow context-reading turns before the final decision.
        for _ in range(_FINAL_ROUND_TURNS):
            before_tool_events = len(self.state.tool_events)
            outputs.extend(self.run_agent_once(agent))
            if self.state.verdict is not None:
                # Preserve budget exhaustion after record_verdict clears convergence.
                self.state.verdict["forced_final_round"] = cast(JsonValue, forced_context)
                return LoopResult(outputs, max_rounds, StopReason.VERDICT_RECORDED)
            else:
                pass
            if len(self.state.tool_events) == before_tool_events:
                # Stop spending turns when the agent makes no tool progress.
                break
            else:
                pass
        return LoopResult(outputs, max_rounds, StopReason.MAX_ROUNDS_EXHAUSTED)

    def close_out_for_forced_verdict(self, *, skeptic_signed_off: bool = False) -> dict[str, JsonValue]:
        """Mark unresolved claims as inconclusive before a forced decision. Budget exhaustion is not evidence that a claim is false."""
        ledger = ClaimLedger(self.state)
        unresolved = self.open_claim_ids()
        for claim_id in unresolved:
            ledger.append_evidence(
                claim_id=claim_id,
                kind="agent_analysis",
                summary=(
                    "Debate budget was exhausted before this claim was resolved. It is recorded "
                    "as inconclusive so the Judge can weigh it as an open question, not because "
                    "any evidence settled it."
                ),
                supports=ClaimStatus.INCONCLUSIVE,
                data={"unresolved_at_budget_exhaustion": True},
            )
            ledger.update_claim_status(claim_id=claim_id, status=ClaimStatus.INCONCLUSIVE)

        notice: dict[str, JsonValue] = {
            "request": "final_verdict_required",
            "reason": (
                "This is the final debate round: a verdict must be recorded now. The claims "
                "listed in unresolved_claims were never settled by evidence, and "
                "skeptic_signed_off reports whether the Skeptic ever confirmed it had no "
                "further concerns. Weigh both when choosing the verdict and say so in the reason."
            ),
            "unresolved_claims": cast(JsonValue, unresolved),
            "skeptic_signed_off": skeptic_signed_off,
            "created_at": utc_now_iso(),
        }
        self.state.convergence = notice
        return notice

    def open_claim_ids(self) -> list[str]:
        return [
            claim.id
            for claim in self.state.claims
            if enum_value(claim.status) == ClaimStatus.OPEN.value
        ]

    def tool_budget_exhausted(self, start_tool_events: int, tool_budget: int | None) -> bool:
        return tool_budget is not None and len(self.state.tool_events) - start_tool_events >= tool_budget

    def persist(self, *, stop_reason: str | None = None) -> PersistedRun:
        return persist_run(self.state, self.run_dir, stop_reason=stop_reason)


def build_context_response(entry: str) -> AgentResponse:
    """Load verification inputs without making a correctness decision."""
    return AgentResponse(
        message="Loading artifact context for the agent.",
        tool_calls=[
            ToolCall(tool="load_artifact", args={"entry": entry}),
            ToolCall(tool="inspect_problem", args={"entry": entry}),
            # Expose available files to avoid a separate discovery turn.
            ToolCall(tool="list_artifact_files", args={"entry": entry}),
            ToolCall(tool="read_artifact_file", args={"entry": entry, "path": "meta.json"}),
            # load_artifact already supplies source, so another read would duplicate it in the prompt.
        ],
    )
