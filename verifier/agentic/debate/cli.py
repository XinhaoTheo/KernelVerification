"""Command line for the optional Debate method (kv-agentic-debate).

Debate runs four role agents through a gated workflow. Any other roster of roles runs once per round, in order.
"""

from __future__ import annotations

import argparse

from verifier.agentic.cli import (
    add_entry_arguments,
    new_orchestrator,
    report_entry,
    resolve_entries,
    resolve_max_rounds,
    run_dir_for_entry,
    run_entries,
)
from verifier.agentic.llm import build_llm_client
from verifier.agentic.orchestrator import build_context_response
from verifier.agentic.state import Role

from .agents import build_describer_agent, build_experimenter_agent, build_judge_agent, build_skeptic_agent
from .workflow import DebateOrchestrator

_ROLE_BUILDERS = {
    "describer": build_describer_agent,
    "skeptic": build_skeptic_agent,
    "experimenter": build_experimenter_agent,
    "judge": build_judge_agent,
}
_DEBATE_ROSTER = ["describer", "skeptic", "experimenter", "judge"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the optional Debate verification method.")
    add_entry_arguments(parser)
    roster = parser.add_mutually_exclusive_group()
    roster.add_argument("--agent", choices=sorted(_ROLE_BUILDERS), default=None, help="run one role agent")
    roster.add_argument(
        "--agents",
        default=None,
        help="comma-separated role agents to run in order; defaults to describer,skeptic,experimenter,judge",
    )
    parser.add_argument(
        "--max-rounds",
        "--max-debate-rounds",
        "--max-turns",
        dest="max_rounds",
        type=int,
        default=None,
        help="max debate rounds; final closeout may use additional model calls. "
             "Defaults to $AGENTIC_MAX_ROUNDS when set, else 4 for Debate or 1 for a custom role roster",
    )
    parser.add_argument("--max-claim-rounds", type=int, default=3, help="minimum Experimenter rounds per debate round for claim coverage")
    parser.add_argument(
        "--min-debate-rounds-before-judge",
        type=int,
        default=1,
        help="minimum outer debate rounds that must complete before Judge can run",
    )
    parser.add_argument(
        "--max-claim-rounds-per-claim",
        type=int,
        default=3,
        help="dynamic Experimenter rounds per uncovered claim",
    )
    parser.add_argument("--stop-when-no-open-claims", action="store_true", help="stop loop after a round resolves all claims")
    parser.add_argument(
        "--no-require-claim-coverage",
        action="store_true",
        help="allow Judge to run even when open claims have no evidence",
    )
    args = parser.parse_args(argv)

    names = parse_role_names(parser, args.agent, args.agents)
    resolve_max_rounds(parser, args, fallback=4 if uses_workflow(names) else 1)
    for option in ("max_claim_rounds", "min_debate_rounds_before_judge", "max_claim_rounds_per_claim"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be >= 1")
        else:
            pass
    entries = resolve_entries(parser, args)
    return run_entries(entries, args, lambda entry: run_one_entry(entry, args, names))


def run_one_entry(entry: str, args: argparse.Namespace, names: list[str]) -> dict:
    mode = "+".join(names)
    orchestrator = new_orchestrator(DebateOrchestrator, args, run_dir_for_entry(entry, args, mode))
    try:
        if args.replay_run:
            outputs = []
        else:
            outputs = orchestrator.apply_agent_response(role=Role.ORCHESTRATOR, response=build_context_response(entry))
        agents = build_agents(names, provider=args.provider, model=args.model, max_tokens=args.max_tokens)
        if uses_workflow(names):
            loop_result = orchestrator.run_verification_workflow(
                agents,
                max_debate_rounds=args.max_rounds,
                max_claim_rounds=args.max_claim_rounds,
                max_claim_rounds_per_claim=args.max_claim_rounds_per_claim,
                min_debate_rounds_before_judge=args.min_debate_rounds_before_judge,
                tool_budget=args.tool_budget,
                stop_when_no_open_claims=args.stop_when_no_open_claims,
                require_claim_coverage=not args.no_require_claim_coverage,
            )
        else:
            loop_result = orchestrator.run_agents_sequential(
                agents,
                max_rounds=args.max_rounds,
                tool_budget=args.tool_budget,
                stop_when_no_open_claims=args.stop_when_no_open_claims,
                require_claim_coverage=not args.no_require_claim_coverage,
            )
        outputs.extend(loop_result.outputs)
    except Exception:
        orchestrator.persist(stop_reason="fatal_workflow_error")
        raise
    return report_entry(entry, args, mode=mode, orchestrator=orchestrator, outputs=outputs, loop_result=loop_result)


def parse_role_names(parser: argparse.ArgumentParser, agent: str | None, agents: str | None) -> list[str]:
    if agent is not None:
        return [agent]
    else:
        pass
    if agents is None:
        return list(_DEBATE_ROSTER)
    else:
        pass
    names = [name.strip() for name in agents.split(",") if name.strip()]
    if not names:
        parser.error("--agents must contain at least one agent name")
    else:
        pass
    invalid = [name for name in names if name not in _ROLE_BUILDERS]
    if invalid:
        parser.error(f"unsupported agent(s): {', '.join(invalid)}")
    else:
        pass
    return names


def uses_workflow(names: list[str]) -> bool:
    return "experimenter" in names and "judge" in names


def build_agents(names: list[str], *, provider: str | None, model: str | None, max_tokens: int):
    llm_client = build_llm_client(provider=provider, model=model)
    return [_ROLE_BUILDERS[name](llm_client, max_tokens=max_tokens) for name in names]


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
