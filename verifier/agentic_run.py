"""Command line for the default verifier: one tool-using agent (Solo) decides each kernel.

The optional Debate method has its own command, kv-agentic-debate.
"""

from __future__ import annotations

import argparse

from verifier.agentic.agents.solo import build_solo_agent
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
from verifier.agentic.orchestrator import AgenticOrchestrator, build_context_response
from verifier.agentic.state import Role


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a kernel with one tool-using agent (Solo).")
    add_entry_arguments(parser)
    parser.add_argument("--dry-run", action="store_true", help="execute deterministic protocol/tool plumbing")
    parser.add_argument(
        "--max-rounds",
        "--max-turns",
        dest="max_rounds",
        type=int,
        default=None,
        help="max agent rounds; the last round is reserved for the verdict. "
             "Defaults to $AGENTIC_MAX_ROUNDS when set, else 10",
    )
    args = parser.parse_args(argv)
    resolve_max_rounds(parser, args, fallback=10)
    entries = resolve_entries(parser, args)
    mode = "dry_run" if args.dry_run else "solo"
    return run_entries(entries, args, lambda entry: run_one_entry(entry, args, mode))


def run_one_entry(entry: str, args: argparse.Namespace, mode: str) -> dict:
    orchestrator = new_orchestrator(AgenticOrchestrator, args, run_dir_for_entry(entry, args, mode))
    try:
        loop_result = None
        if args.dry_run or not args.replay_run:
            outputs = orchestrator.apply_agent_response(role=Role.ORCHESTRATOR, response=build_context_response(entry))
        else:
            outputs = []
        if not args.dry_run:
            agent = build_agent(provider=args.provider, model=args.model, max_tokens=args.max_tokens)
            loop_result = orchestrator.run_solo(agent, max_rounds=args.max_rounds, tool_budget=args.tool_budget)
            outputs.extend(loop_result.outputs)
        else:
            pass
    except Exception:
        orchestrator.persist(stop_reason="fatal_workflow_error")
        raise
    return report_entry(entry, args, mode=mode, orchestrator=orchestrator, outputs=outputs, loop_result=loop_result)


def build_agent(*, provider: str | None, model: str | None, max_tokens: int):
    return build_solo_agent(build_llm_client(provider=provider, model=model), max_tokens=max_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
