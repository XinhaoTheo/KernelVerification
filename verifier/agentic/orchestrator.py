"""Minimal orchestrator for agentic tool-call execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol, Sequence, cast

from .llm import OutputTokenReserveReached, _OutputTokenBudget
from .persistence import PersistedRun, persist_run
from .protocol import AgentResponse
from .state import ClaimStatus, DescriptionTaskStatus, JsonValue, Role, RunState, ToolCall, ToolEvent, Turn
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
    _debate_round: int = field(default=0, init=False, repr=False)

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
            current_role=role_name(role),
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

    def run_pending_description_tasks(self, describer: Agent | None, *, max_turns: int = 3) -> list[dict]:
        if describer is None:
            return []
        else:
            pass
        outputs: list[dict] = []
        for _ in range(max_turns):
            if not self.has_open_description_tasks():
                break
            else:
                pass
            before = self.description_progress_signature()
            outputs.extend(self.run_agent_once(describer))
            if self.description_progress_signature() == before:
                break
            else:
                pass
        return outputs

    def run_agent_and_check_verdict(
        self,
        agent: Agent,
        *,
        outputs: list[dict],
        describer: Agent | None,
        stop_on_verdict: bool,
    ) -> StopReason | None:
        """Run one agent turn, then drain any description tasks it triggered.

        Extends `outputs` in place. Returns a StopReason if the caller should stop
        immediately (a verdict was just recorded), or None to keep looping.
        """
        outputs.extend(self.run_agent_once(agent))
        if stop_on_verdict and self.state.verdict is not None:
            return StopReason.VERDICT_RECORDED
        else:
            pass
        if role_name(agent.role) != Role.DESCRIBER.value:
            outputs.extend(self.run_pending_description_tasks(describer))
            if stop_on_verdict and self.state.verdict is not None:
                return StopReason.VERDICT_RECORDED
            else:
                pass
        else:
            pass
        return None

    def run_agents_sequential(
        self,
        agents: Sequence[Agent],
        *,
        max_rounds: int,
        tool_budget: int | None = None,
        stop_on_verdict: bool = True,
        stop_when_no_open_claims: bool = False,
        require_claim_coverage: bool = False,
        force_verdict_on_last_round: bool = False,
    ) -> LoopResult:
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        else:
            pass
        outputs: list[dict] = []
        start_tool_events = len(self.state.tool_events)

        skipped_judge_for_coverage = False
        describer = first_agent_with_role(agents, Role.DESCRIBER)

        for round_no in range(1, max_rounds + 1):
            # Reserve the final round for a decision instead of more investigation.
            final_round = force_verdict_on_last_round and round_no == max_rounds
            if final_round:
                notice = self.close_out_for_forced_verdict()
                forced_context: dict[str, JsonValue] = {
                    "unresolved_claims": notice["unresolved_claims"],
                    "skeptic_signed_off": notice["skeptic_signed_off"],
                }
                # Allow context-reading turns before the final decision.
                for agent in agents:
                    stop_reason = self.run_judge_until_decision(
                        agent, outputs=outputs, describer=describer,
                        stop_on_verdict=stop_on_verdict,
                    )
                    if self.state.verdict is not None:
                        # Preserve budget exhaustion after record_verdict clears convergence.
                        self.state.verdict["forced_final_round"] = cast(JsonValue, forced_context)
                    else:
                        pass
                    if stop_reason is not None:
                        return LoopResult(outputs, round_no, stop_reason)
                    else:
                        pass
                continue
            else:
                pass
            for agent in agents:
                if self.tool_budget_exhausted(start_tool_events, tool_budget):
                    return LoopResult(outputs, round_no - 1, StopReason.TOOL_BUDGET_EXHAUSTED)
                else:
                    pass
                if (
                    require_claim_coverage
                    and role_name(agent.role) == Role.JUDGE.value
                    and self.open_claim_ids()
                ):
                    skipped_judge_for_coverage = True
                    continue
                else:
                    pass
                stop_reason = self.run_agent_and_check_verdict(
                    agent, outputs=outputs, describer=describer, stop_on_verdict=stop_on_verdict,
                )
                if stop_reason is not None:
                    return LoopResult(outputs, round_no, stop_reason)
                else:
                    pass
                if self.tool_budget_exhausted(start_tool_events, tool_budget):
                    return LoopResult(outputs, round_no, StopReason.TOOL_BUDGET_EXHAUSTED)
                else:
                    pass
            if stop_when_no_open_claims and self.state.claims and not self.has_open_claims():
                return LoopResult(outputs, round_no, StopReason.NO_OPEN_CLAIMS)
            else:
                pass

        if skipped_judge_for_coverage:
            return LoopResult(outputs, max_rounds, StopReason.CLAIM_COVERAGE_REQUIRED)
        else:
            pass
        return LoopResult(outputs, max_rounds, StopReason.MAX_ROUNDS_EXHAUSTED)

    def run_verification_workflow(
        self,
        agents: Sequence[Agent],
        *,
        max_debate_rounds: int,
        max_claim_rounds: int,
        max_claim_rounds_per_claim: int = 3,
        min_debate_rounds_before_judge: int = 1,
        tool_budget: int | None = None,
        stop_on_verdict: bool = True,
        stop_when_no_open_claims: bool = False,
        require_claim_coverage: bool = True,
    ) -> LoopResult:
        """Run debate with optional reserved tokens for a final decision."""
        kwargs = dict(max_debate_rounds=max_debate_rounds, max_claim_rounds=max_claim_rounds,
                      max_claim_rounds_per_claim=max_claim_rounds_per_claim,
                      min_debate_rounds_before_judge=min_debate_rounds_before_judge,
                      tool_budget=tool_budget, stop_on_verdict=stop_on_verdict,
                      stop_when_no_open_claims=stop_when_no_open_claims,
                      require_claim_coverage=require_claim_coverage)
        start = len(self.state.tool_events)
        budget = next((getattr(getattr(agent, "llm_client", None), "_output_budget", None)
                       for agent in agents
                       if getattr(getattr(agent, "llm_client", None), "_output_budget", None)
                       is not None), None)
        if budget is None or not budget.debate_closeout:
            return self.execute_verification_workflow(agents, **kwargs)
        else:
            pass
        judge = first_agent_with_role(agents, Role.JUDGE)
        if judge is None:
            raise ValueError("Debate budget closeout requires a Judge")
        else:
            pass
        try:
            result = self.execute_verification_workflow(agents, **kwargs)
        except OutputTokenReserveReached:
            result = None
        if result is not None and (self.state.verdict is not None or budget.remaining > 8192
                                   or result.stop_reason == StopReason.TOOL_BUDGET_EXHAUSTED):
            return result
        else:
            pass
        outputs = [{"tool": event.tool, "output": event.output}
                   for event in self.state.tool_events[start:]]
        return self.run_budget_closeout(agents, budget=budget, outputs=outputs)

    def run_budget_closeout(
        self, agents: Sequence[Agent], *, budget: _OutputTokenBudget, outputs: list[dict],
    ) -> LoopResult:
        """Spend reserved tokens on existing evidence, never additional probes."""
        experimenter = first_agent_with_role(agents, Role.EXPERIMENTER)
        skeptic = first_agent_with_role(agents, Role.SKEPTIC)
        judge = first_agent_with_role(agents, Role.JUDGE)
        assert judge is not None
        started_remaining = budget.remaining
        try:
            if experimenter is not None and self.has_unconsumed_probe_events():
                budget.debate_phase = "evidence"
                self.state.convergence = {
                    "request": "budget_evidence_consumption",
                    "reason": "Output budget reserved for closeout. Consume the existing probe results now, "
                              "checking input legality and whether each probe actually tested its claim. "
                              "Record evidence and status in this turn. Do not run new probes. "
                              "A failed or insufficient probe is inconclusive, not rebutted.",
                }
                self._closeout_tools = frozenset({"finalize_probe_evidence", "append_evidence",
                    "update_claim_status", "read_claim_ledger", "retrieve_experiment_history"})
                outputs.extend(self.run_agent_once(experimenter))
            else:
                pass
            if skeptic is not None:
                budget.debate_phase = "review"
                self.record_skeptic_final_review_request()
                self.state.convergence["reason"] += (
                    " This is budget closeout: audit whether the evidence really addresses each claim "
                    "and is in-domain; do not treat missing evidence as a pass.")
                self._closeout_tools = frozenset({"record_no_new_claims", "record_claim",
                                                 "read_claim_ledger", "retrieve_experiment_history"})
                outputs.extend(self.run_agent_once(skeptic))
            else:
                pass
            notice = self.close_out_for_forced_verdict()
            notice["reason"] = ("The output-token exploration allowance is spent. Record a verdict now "
                                "using only the existing evidence. Material unresolved questions require "
                                "needs_more_evidence; budget exhaustion is never evidence for trust or reject.")
            notice["output_budget_closeout"] = True
            budget.debate_phase = "judge"
            self._closeout_tools = frozenset({"record_verdict"})
            outputs.extend(self.run_agent_once(judge))
            if self.state.verdict is not None:
                self.state.verdict["output_budget_closeout"] = {
                    "started_remaining_tokens": started_remaining,
                    "unresolved_claims": notice["unresolved_claims"],
                    "skeptic_signed_off": notice["skeptic_signed_off"],
                }
                return LoopResult(outputs, self._debate_round, StopReason.VERDICT_RECORDED)
            else:
                pass
            return LoopResult(outputs, self._debate_round, StopReason.OUTPUT_BUDGET_CLOSEOUT)
        finally:
            self._closeout_tools = None

    def execute_verification_workflow(
        self,
        agents: Sequence[Agent],
        *,
        max_debate_rounds: int,
        max_claim_rounds: int,
        max_claim_rounds_per_claim: int = 3,
        min_debate_rounds_before_judge: int = 1,
        tool_budget: int | None = None,
        stop_on_verdict: bool = True,
        stop_when_no_open_claims: bool = False,
        require_claim_coverage: bool = True,
    ) -> LoopResult:
        if max_debate_rounds < 1:
            raise ValueError("max_debate_rounds must be >= 1")
        else:
            pass
        if max_claim_rounds < 1:
            raise ValueError("max_claim_rounds must be >= 1")
        else:
            pass
        if max_claim_rounds_per_claim < 1:
            raise ValueError("max_claim_rounds_per_claim must be >= 1")
        else:
            pass
        if min_debate_rounds_before_judge < 1:
            raise ValueError("min_debate_rounds_before_judge must be >= 1")
        else:
            pass

        outputs: list[dict] = []
        start_tool_events = len(self.state.tool_events)
        debate_agents = [
            agent
            for agent in agents
            if role_name(agent.role) not in {Role.EXPERIMENTER.value, Role.JUDGE.value}
        ]
        experimenter = first_agent_with_role(agents, Role.EXPERIMENTER)
        judge = first_agent_with_role(agents, Role.JUDGE)
        skeptic = first_agent_with_role(agents, Role.SKEPTIC)
        describer = first_agent_with_role(agents, Role.DESCRIBER)

        for debate_round in range(1, max_debate_rounds + 1):
            self._debate_round = debate_round
            for agent in debate_agents:
                if self.tool_budget_exhausted(start_tool_events, tool_budget):
                    return LoopResult(outputs, debate_round - 1, StopReason.TOOL_BUDGET_EXHAUSTED)
                else:
                    pass
                stop_reason = self.run_agent_and_check_verdict(
                    agent, outputs=outputs, describer=describer, stop_on_verdict=stop_on_verdict,
                )
                if stop_reason is not None:
                    return LoopResult(outputs, debate_round, stop_reason)
                else:
                    pass
                if self.tool_budget_exhausted(start_tool_events, tool_budget):
                    return LoopResult(outputs, debate_round, StopReason.TOOL_BUDGET_EXHAUSTED)
                else:
                    pass

            claim_rounds = 0
            claim_round_budget = self.compute_claim_round_budget(
                max_claim_rounds=max_claim_rounds,
                max_claim_rounds_per_claim=max_claim_rounds_per_claim,
            )
            # On the last round, disclose unresolved claims to the Judge instead of stopping.
            can_force_verdict = judge is not None and debate_round >= max_debate_rounds

            def coverage_stop(reason: StopReason) -> LoopResult | None:
                return None if can_force_verdict else LoopResult(outputs, debate_round, reason)

            while require_claim_coverage and self.open_claim_ids():
                if experimenter is None:
                    result = coverage_stop(StopReason.CLAIM_COVERAGE_REQUIRED)
                    if result is not None:
                        return result
                    else:
                        pass
                    break
                else:
                    pass
                force_probe_consumption = claim_rounds >= claim_round_budget and self.has_unconsumed_probe_events()
                if claim_rounds >= claim_round_budget and not force_probe_consumption:
                    result = coverage_stop(StopReason.CLAIM_COVERAGE_REQUIRED)
                    if result is not None:
                        return result
                    else:
                        pass
                    break
                else:
                    pass
                # Tool limits remain hard limits during closeout.
                if self.tool_budget_exhausted(start_tool_events, tool_budget):
                    return LoopResult(outputs, debate_round, StopReason.TOOL_BUDGET_EXHAUSTED)
                else:
                    pass

                before_claims = self.claim_progress_signature()
                before_description = self.description_progress_signature()
                before_tool_events = len(self.state.tool_events)
                stop_reason = self.run_agent_and_check_verdict(
                    experimenter, outputs=outputs, describer=describer, stop_on_verdict=stop_on_verdict,
                )
                claim_rounds += 1

                if stop_reason is not None:
                    return LoopResult(outputs, debate_round, stop_reason)
                else:
                    pass
                if self.tool_budget_exhausted(start_tool_events, tool_budget):
                    return LoopResult(outputs, debate_round, StopReason.TOOL_BUDGET_EXHAUSTED)
                else:
                    pass
                claims_changed = self.claim_progress_signature() != before_claims
                description_changed = self.description_progress_signature() != before_description
                probe_output_added = self.has_new_probe_event_since(before_tool_events)
                if force_probe_consumption and not claims_changed:
                    result = coverage_stop(StopReason.PROBE_OUTPUT_UNCONSUMED)
                    if result is not None:
                        return result
                    else:
                        pass
                    break
                else:
                    pass
                if not claims_changed and not probe_output_added and not description_changed:
                    result = coverage_stop(StopReason.CLAIM_COVERAGE_STALLED)
                    if result is not None:
                        return result
                    else:
                        pass
                    break
                else:
                    pass

            if judge is not None:
                # The final decision must disclose unresolved evidence after review gates stop blocking.
                final_round = debate_round >= max_debate_rounds

                if require_claim_coverage and self.open_claim_ids() and not final_round:
                    continue
                else:
                    pass
                if debate_round < min_debate_rounds_before_judge:
                    self.record_internal_more_debate_request(
                        reason="minimum debate rounds before Judge not reached",
                    )
                    continue
                else:
                    pass

                # The Skeptic must review evidence produced after its opening turn.
                if skeptic is not None and not self.skeptic_review_current():
                    # Review requires claims or probes; an empty ledger still needs investigation.
                    if self.state.claims or self.has_new_probe_event_since(0):
                        self.record_skeptic_final_review_request()
                    else:
                        pass
                    stop_reason = self.run_agent_and_check_verdict(
                        skeptic, outputs=outputs, describer=describer, stop_on_verdict=stop_on_verdict,
                    )
                    if stop_reason is not None:
                        return LoopResult(outputs, debate_round, stop_reason)
                    else:
                        pass
                    if self.tool_budget_exhausted(start_tool_events, tool_budget):
                        return LoopResult(outputs, debate_round, StopReason.TOOL_BUDGET_EXHAUSTED)
                    else:
                        pass
                    if require_claim_coverage and self.open_claim_ids() and not final_round:
                        continue
                    else:
                        pass
                else:
                    pass

                if skeptic is not None and not self.skeptic_review_current() and not final_round:
                    self.record_internal_more_debate_request(
                        reason="Skeptic must review the latest evidence and call record_no_new_claims before Judge",
                    )
                    continue
                else:
                    pass

                forced_context: dict[str, JsonValue] | None = None
                if final_round:
                    # Unresolved claims must remain visible when the Judge is forced to decide.
                    notice = self.close_out_for_forced_verdict()
                    forced_context = {
                        "unresolved_claims": notice["unresolved_claims"],
                        "skeptic_signed_off": notice["skeptic_signed_off"],
                    }
                else:
                    self.state.convergence = None
                stop_reason = self.run_judge_until_decision(
                    judge, outputs=outputs, describer=describer, stop_on_verdict=stop_on_verdict,
                )
                if forced_context is not None and self.state.verdict is not None:
                    # Preserve budget exhaustion after record_verdict clears convergence.
                    self.state.verdict["forced_final_round"] = cast(JsonValue, forced_context)
                else:
                    pass
                if stop_reason is not None:
                    return LoopResult(outputs, debate_round, stop_reason)
                else:
                    pass
                if self.tool_budget_exhausted(start_tool_events, tool_budget):
                    return LoopResult(outputs, debate_round, StopReason.TOOL_BUDGET_EXHAUSTED)
                else:
                    pass
                if self.more_debate_requested():
                    if debate_round < max_debate_rounds:
                        continue
                    else:
                        pass
                    return LoopResult(outputs, debate_round, StopReason.MORE_DEBATE_REQUESTED)
                else:
                    pass
            elif stop_when_no_open_claims and self.state.claims and not self.has_open_claims():
                return LoopResult(outputs, debate_round, StopReason.NO_OPEN_CLAIMS)
            else:
                pass

        if require_claim_coverage and self.open_claim_ids():
            return LoopResult(outputs, max_debate_rounds, StopReason.CLAIM_COVERAGE_REQUIRED)
        else:
            pass
        return LoopResult(outputs, max_debate_rounds, StopReason.MAX_ROUNDS_EXHAUSTED)

    def run_judge_until_decision(
        self,
        judge: Agent,
        *,
        outputs: list[dict],
        describer: Agent | None,
        stop_on_verdict: bool,
        max_turns: int = 3,
    ) -> StopReason | None:
        """Allow context-reading turns before a decision. Stop when the agent decides, requests another round, or makes no tool progress."""
        for _ in range(max_turns):
            before_tool_events = len(self.state.tool_events)
            stop_reason = self.run_agent_and_check_verdict(
                judge, outputs=outputs, describer=describer, stop_on_verdict=stop_on_verdict,
            )
            if stop_reason is not None:
                return stop_reason
            else:
                pass
            if self.state.verdict is not None or self.more_debate_requested():
                return None
            else:
                pass
            if len(self.state.tool_events) == before_tool_events:
                # Stop spending turns when the agent makes no tool progress.
                return None
            else:
                pass
        return None

    def close_out_for_forced_verdict(self) -> dict[str, JsonValue]:
        """Mark unresolved claims as inconclusive before a forced decision. Budget exhaustion is not evidence that a claim is false."""
        from .ledger import ClaimLedger
        from .state import utc_now_iso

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
            "skeptic_signed_off": self.skeptic_review_current(),
            "created_at": utc_now_iso(),
        }
        self.state.convergence = notice
        return notice

    def record_skeptic_final_review_request(self) -> None:
        """Signal the Skeptic that this turn is a review, not a new attack round."""
        from .state import utc_now_iso

        self.state.convergence = {
            "request": "skeptic_final_review",
            "reason": (
                "This round's probes are finished and the Judge is waiting. Review the new "
                "evidence and call record_no_new_claims unless it exposes a material, testable, "
                "in-scope problem that existing claims do not already cover."
            ),
            "focus_claims": [],
            "created_at": utc_now_iso(),
        }

    def record_internal_more_debate_request(self, *, reason: str) -> None:
        from .state import utc_now_iso

        self.state.convergence = {
            "request": "more_debate",
            "reason": reason,
            "focus_claims": [],
            "created_at": utc_now_iso(),
        }

    def more_debate_requested(self) -> bool:
        return bool(self.state.convergence and self.state.convergence.get("request") == "more_debate")

    def skeptic_review_current(self) -> bool:
        review = self.state.skeptic_review
        if not review or review.get("decision") != "no_new_claims":
            return False
        else:
            pass
        reviewed_count = review.get("reviewed_tool_event_count")
        if not isinstance(reviewed_count, int) or reviewed_count < 0:
            return False
        else:
            pass

        # New runtime or claim evidence invalidates the review. Description responses do not,
        # because they can answer a request made during the review turn itself.
        stale_tools = {
            "record_claim",
            "append_evidence",
            "update_claim_status",
            "run_python_probe",
            "run_claim_probe",
            "finalize_probe_evidence",
        }
        return not any(event.tool in stale_tools for event in self.state.tool_events[reviewed_count:])

    def has_open_claims(self) -> bool:
        return any(status_value(claim.status) == ClaimStatus.OPEN.value for claim in self.state.claims)

    def has_open_description_tasks(self) -> bool:
        return any(
            status_value(task.status) == DescriptionTaskStatus.OPEN.value
            for task in self.state.description_tasks
        )

    def open_claim_ids(self) -> list[str]:
        return [
            claim.id
            for claim in self.state.claims
            if status_value(claim.status) == ClaimStatus.OPEN.value
        ]

    def has_unconsumed_probe_events(self) -> bool:
        return bool(self.unconsumed_probe_event_ids())

    def compute_claim_round_budget(self, *, max_claim_rounds: int, max_claim_rounds_per_claim: int) -> int:
        open_claim_count = len(self.open_claim_ids())
        return max(max_claim_rounds, open_claim_count * max_claim_rounds_per_claim)

    def unconsumed_probe_event_ids(self) -> set[str]:
        consumed_event_ids = {
            evidence.tool_event_id
            for claim in self.state.claims
            for evidence in claim.evidence
            if evidence.tool_event_id
        }
        return {
            event.id
            for event in self.state.tool_events
            if event.tool == "run_claim_probe"
            and status_value(event.status) == "ok"
            and event.output.get("claim_id")
            and event.id not in consumed_event_ids
        }

    def tool_budget_exhausted(self, start_tool_events: int, tool_budget: int | None) -> bool:
        return tool_budget is not None and len(self.state.tool_events) - start_tool_events >= tool_budget

    def claim_progress_signature(self) -> tuple[tuple[str, str, int], ...]:
        return tuple(
            (claim.id, status_value(claim.status), len(claim.evidence))
            for claim in self.state.claims
        )

    def description_progress_signature(self) -> tuple[tuple[tuple[str, str, str], ...], int, tuple[int, ...]]:
        return (
            tuple((task.id, status_value(task.status), task.response_summary) for task in self.state.description_tasks),
            len(self.state.description_updates),
            (
                len(self.state.description_model.contract_model),
                len(self.state.description_model.kernel_model),
                len(self.state.description_model.risk_map),
                len(self.state.description_model.scope_notes),
                len(self.state.description_model.open_questions),
            ),
        )

    def has_new_probe_event_since(self, start_index: int) -> bool:
        return any(event.tool in {"run_python_probe", "run_claim_probe"} for event in self.state.tool_events[start_index:])

    def persist(self, *, stop_reason: str | None = None) -> PersistedRun:
        return persist_run(self.state, self.run_dir, stop_reason=stop_reason)


def first_agent_with_role(agents: Sequence[Agent], role: Role) -> Agent | None:
    for agent in agents:
        if role_name(agent.role) == role.value:
            return agent
        else:
            pass
    return None


def role_name(role) -> str:
    return role.value if hasattr(role, "value") else str(role)


def status_value(status) -> str:
    return status.value if hasattr(status, "value") else str(status)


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
