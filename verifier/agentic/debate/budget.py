"""Output-token closeout reserve for Debate.

Solo spends the shared client budget without a reserve. Debate can hold back an allowance so that the Experimenter, Skeptic and Judge can still finish from existing evidence after exploration spends the rest.
"""

from __future__ import annotations

from typing import Any

from verifier.agentic.llm import OutputTokenBudget, OutputTokenBudgetAccountingError, OutputTokenBudgetExhausted
from verifier.agentic.state import Role

_DEBATE_ROLES = frozenset({Role.DESCRIBER.value, Role.SKEPTIC.value, Role.EXPERIMENTER.value, Role.JUDGE.value})
_NORMAL_TURN_CAP = 8192
_CLOSEOUT_RESERVE = 8192
# Per closeout phase: the turn cap, and the allowance left for the phases after it.
_CLOSEOUT_PHASE_LIMITS = {"evidence": (4096, 4096), "review": (1024, 3072), "judge": (3072, 0)}


class OutputTokenReserveReached(RuntimeError):
    """The optional debate closeout allowance must now be used to finish."""

    def __init__(self, budget: OutputTokenBudget) -> None:
        self.budget = budget
        super().__init__("Debate output allowance reached its reserved closeout budget")


def debate_turn_limit(budget: OutputTokenBudget, requested: int, role: str) -> int:
    """Keep the existing client-level accounting, reserving only in debate."""
    if not budget.debate_closeout or role not in _DEBATE_ROLES:
        return budget.limit(requested)
    else:
        pass
    if budget.accounting_error:
        raise OutputTokenBudgetAccountingError(budget.accounting_error)
    else:
        pass
    if budget.debate_phase == "normal":
        available = budget.remaining - _CLOSEOUT_RESERVE
        if available <= 0:
            raise OutputTokenReserveReached(budget)
        else:
            pass
        return min(requested, _NORMAL_TURN_CAP, available)
    else:
        pass
    cap, leave = _CLOSEOUT_PHASE_LIMITS[budget.debate_phase]
    available = budget.remaining - leave
    if available <= 0:
        raise OutputTokenBudgetExhausted("No output allowance remains for this closeout stage")
    else:
        pass
    return min(requested, cap, available)


def budget_notice(budget: OutputTokenBudget) -> dict[str, Any]:
    return {"total_output_tokens": budget.total, "used_output_tokens": budget.used,
            "remaining_output_tokens": budget.remaining, "debate_phase": budget.debate_phase,
            "normal_turn_cap": _NORMAL_TURN_CAP, "closeout_reserve": _CLOSEOUT_RESERVE}
