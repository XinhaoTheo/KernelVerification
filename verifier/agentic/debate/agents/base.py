"""Debate role agent: the shared LLM agent plus the optional Debate output-token reserve."""

from __future__ import annotations

import json

from verifier.agentic.agents.base import LLMAgent
from verifier.agentic.debate.budget import budget_notice, debate_turn_limit
from verifier.agentic.state import RunState, enum_value


class DebateAgent(LLMAgent):
    # LLMAgent uses slots; an empty declaration keeps instances free of a __dict__.
    __slots__ = ()

    def turn_max_tokens(self) -> int:
        budget = getattr(self.llm_client, "output_budget", None)
        return (debate_turn_limit(budget, self.max_tokens, enum_value(self.role))
                if budget is not None else self.max_tokens)

    def build_user_prompt(self, *, state: RunState) -> str:
        prompt = super().build_user_prompt(state=state)
        budget = getattr(self.llm_client, "output_budget", None)
        if budget is not None and budget.debate_closeout:
            prompt += "\n\n=== Output budget ===\n" + json.dumps(budget_notice(budget))
            prompt += ("\nOutput usage includes reasoning. Keep this turn focused; do not spend "
                       "the entire allowance planning a large probe before obtaining evidence.")
        else:
            pass
        return prompt
