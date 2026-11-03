"""CLI entry point for the agentic verifier."""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path

from verifier import dataset
from verifier.agentic.agents import build_describer_agent, build_experimenter_agent, build_judge_agent, build_skeptic_agent
from verifier.agentic.agents.solo import build_solo_agent
from verifier.agentic.llm import build_llm_client, default_provider
from verifier.agentic.persistence import load_run_state, usage_totals
from verifier.agentic.orchestrator import AgenticOrchestrator, build_context_response
from verifier.agentic.state import Role

_print = partial(print, flush=True)

def env_int(name: str, fallback: int) -> int:
    """Read an int from the environment, ignoring unset/blank/garbage values."""
    raw = (os.getenv(name) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return fallback
    return value if value >= 1 else fallback


_AGENT_BUILDERS = {
    "describer": build_describer_agent,
    "skeptic": build_skeptic_agent,
    "experimenter": build_experimenter_agent,
    "judge": build_judge_agent,
    "solo": build_solo_agent,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the agentic kernel verification orchestrator.")
    parser.add_argument("entry", nargs="?", help="dataset entry name")
    parser.add_argument("--all", action="store_true", help="run all dataset entries")
    parser.add_argument("--dataset-dir", default="dataset", help="dataset root directory")
    parser.add_argument("--run-dir", default=None, help="directory for run artifacts")
    parser.add_argument("--replay-run", default=None, help="path to an existing run.json to load before continuing")
    parser.add_argument("--dry-run", action="store_true", help="execute deterministic protocol/tool plumbing")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--method", choices=["solo", "debate"], default=None,
                           help="verification method; defaults to solo with tools")
    selection.add_argument("--agent", choices=sorted(_AGENT_BUILDERS), default=None, help="run one real LLM agent role")
    selection.add_argument(
        "--agents",
        default=None,
        help="comma-separated real LLM agent roles to run in order, e.g. describer,skeptic,experimenter,judge",
    )
    parser.add_argument("--provider", choices=["anthropic", "openai", "chatgpt", "openrouter", "fireworks"], default=None, help="LLM provider")
    parser.add_argument(
        "--max-turns",
        "--max-debate-rounds",
        "--max-rounds",
        dest="max_debate_rounds",
        type=int,
        default=None,
        help="max investigation rounds; final closeout may use additional model calls. "
             "Defaults to $AGENTIC_MAX_ROUNDS when set, else 10 for Solo, "
             "4 for Debate, or 1 for a custom role roster",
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
    parser.add_argument("--model", default=None, help="override AGENTIC_MODEL for this run")
    parser.add_argument("--max-tokens", type=int, default=4096, help="max tokens per LLM agent call")
    parser.add_argument("--tool-budget", type=int, default=None, help="max tool calls during the LLM agent loop")
    parser.add_argument("--stop-when-no-open-claims", action="store_true", help="stop loop after a round resolves all claims")
    parser.add_argument(
        "--no-require-claim-coverage",
        action="store_true",
        help="allow Judge to run even when open claims have no evidence",
    )
    args = parser.parse_args(argv)

    if args.dry_run and any(value is not None for value in (args.method, args.agent, args.agents)):
        parser.error("--dry-run cannot be combined with --method, --agent, or --agents")
    else:
        pass
    agent_names = [] if args.dry_run else parse_agent_names(args.agent, args.agents, args.method, parser)
    if args.max_debate_rounds is None:
        fallback = 10 if agent_names == ["solo"] else 4 if uses_workflow(agent_names) else 1
        args.max_debate_rounds = env_int("AGENTIC_MAX_ROUNDS", fallback)
    else:
        pass
    if args.max_debate_rounds < 1:
        parser.error("--max-turns / --max-debate-rounds / --max-rounds must be >= 1")
    else:
        pass
    if args.max_claim_rounds < 1:
        parser.error("--max-claim-rounds must be >= 1")
    else:
        pass
    if args.min_debate_rounds_before_judge < 1:
        parser.error("--min-debate-rounds-before-judge must be >= 1")
    else:
        pass
    if args.max_claim_rounds_per_claim < 1:
        parser.error("--max-claim-rounds-per-claim must be >= 1")
    else:
        pass
    if args.all and args.entry:
        parser.error("provide either an entry or --all, not both")
    else:
        pass
    if not args.all and not args.entry:
        parser.error("provide an entry or --all")
    else:
        pass
    if args.replay_run and args.all:
        parser.error("--replay-run is only supported for a single entry")
    else:
        pass

    entries = list(dataset.iter_entries(dataset_dir=Path(args.dataset_dir))) if args.all else [args.entry]
    if not entries:
        parser.error("no dataset entries found")
    else:
        pass

    failures = 0
    batch_duration_s = 0.0
    batch_input_tokens = 0
    batch_output_tokens = 0
    batch_cache_write_tokens = 0
    batch_cache_read_tokens = 0
    for entry in entries:
        try:
            totals = run_one_entry(entry, args, agent_names)
            batch_duration_s += totals["total_duration_s"]
            batch_input_tokens += totals["input_tokens"]
            batch_output_tokens += totals["output_tokens"]
            batch_cache_write_tokens += totals["cache_creation_input_tokens"]
            batch_cache_read_tokens += totals["cache_read_input_tokens"]
        except Exception as exc:
            failures += 1
            _print(f"entry: {entry}")
            _print(f"error: {type(exc).__name__}: {exc}")
            if not args.all:
                raise
            else:
                pass
        _print("")

    if len(entries) > 1:
        _print(f"=== batch totals across {len(entries)} entries ({failures} failed) ===")
        _print(f"llm_time_s: {round(batch_duration_s, 3)}")
        _print(f"tokens_in: {batch_input_tokens} tokens_out: {batch_output_tokens} "
               f"total: {batch_input_tokens + batch_output_tokens}")
        _print(f"cache_write: {batch_cache_write_tokens} cache_read: {batch_cache_read_tokens}")
    else:
        pass
    return 1 if failures else 0


def run_one_entry(entry: str, args, agent_names: list[str]) -> dict:
    mode = "dry_run" if args.dry_run else "+".join(agent_names)
    run_dir = run_dir_for_entry(entry, args, mode)
    state = load_run_state(Path(args.replay_run)) if args.replay_run else None
    orchestrator = (
        AgenticOrchestrator(state=state, dataset_dir=Path(args.dataset_dir), run_dir=run_dir)
        if state
        else AgenticOrchestrator(dataset_dir=Path(args.dataset_dir), run_dir=run_dir)
    )

    try:
        return run_one_entry_unsafe(entry, args, agent_names, orchestrator)
    except Exception:
        orchestrator.persist(stop_reason="fatal_workflow_error")
        raise


def run_one_entry_unsafe(
    entry: str,
    args,
    agent_names: list[str],
    orchestrator: AgenticOrchestrator,
) -> dict:
    mode = "dry_run" if args.dry_run else "+".join(agent_names)

    if args.dry_run:
        outputs = orchestrator.apply_agent_response(
            role=Role.ORCHESTRATOR,
            response=build_context_response(entry),
        )
        loop_result = None
    else:
        outputs = []
        if not args.replay_run:
            outputs = orchestrator.apply_agent_response(
                role=Role.ORCHESTRATOR,
                response=build_context_response(entry),
            )
        else:
            pass
        agents = build_agents(
            agent_names,
            provider=args.provider,
            model=args.model,
            max_tokens=args.max_tokens,
        )
        if uses_workflow(agent_names):
            loop_result = orchestrator.run_verification_workflow(
                agents,
                max_debate_rounds=args.max_debate_rounds,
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
                max_rounds=args.max_debate_rounds,
                tool_budget=args.tool_budget,
                stop_when_no_open_claims=args.stop_when_no_open_claims,
                require_claim_coverage=not args.no_require_claim_coverage,
                # Only the solo arm. It is the one sequential configuration
                # that is supposed to answer on its own, and without this it
                # spends its whole budget investigating and records nothing.
                force_verdict_on_last_round=agent_names == ["solo"],
            )
        outputs.extend(loop_result.outputs)

    persisted = orchestrator.persist(stop_reason=loop_result.stop_reason if loop_result is not None else None)

    _print(f"entry: {entry}")
    _print(f"mode: {mode}")
    if not args.dry_run:
        _print(f"provider: {args.provider or default_provider()}")
    else:
        pass
    _print(f"tools_executed: {len(outputs)}")
    _print(f"turns: {len(orchestrator.state.history)}")
    _print(f"claims: {len(orchestrator.state.claims)}")
    if loop_result is not None:
        _print(f"stop_reason: {loop_result.stop_reason}")
    else:
        pass
    totals = usage_totals(orchestrator.state)
    if totals["llm_calls"]:
        # tokens_in excludes cached tokens, so the cache columns are needed to
        # read this line correctly (and to tell a cache hit from a cache miss).
        _print(
            f"llm_time_s: {totals['total_duration_s']} "
            f"tokens_in: {totals['input_tokens']} tokens_out: {totals['output_tokens']} "
            f"cache_write: {totals['cache_creation_input_tokens']} "
            f"cache_read: {totals['cache_read_input_tokens']}"
        )
    else:
        pass
    _print(f"run_dir: {persisted.run_dir}")
    _print(f"run_json: {persisted.run_json}")
    _print(f"transcript_md: {persisted.transcript_md}")
    if persisted.verdict_json is not None:
        _print(f"verdict_json: {persisted.verdict_json}")
    else:
        pass
    return totals


def run_dir_for_entry(entry: str, args, mode: str) -> Path:
    if args.run_dir:
        base = Path(args.run_dir)
        return base / entry if args.all else base
    else:
        pass
    return Path(args.dataset_dir) / entry / "agentic_runs" / str(mode)


def parse_agent_names(agent: str | None, agents: str | None, method: str | None,
                      parser: argparse.ArgumentParser) -> list[str]:
    if method == "debate":
        return ["describer", "skeptic", "experimenter", "judge"]
    else:
        pass
    if agent is not None:
        return [agent]
    else:
        pass
    if agents is None:
        return ["solo"]
    else:
        pass

    names = [name.strip() for name in agents.split(",") if name.strip()]
    if not names:
        parser.error("--agents must contain at least one agent name")
    else:
        pass
    invalid = [name for name in names if name not in _AGENT_BUILDERS]
    if invalid:
        parser.error(f"unsupported agent(s): {', '.join(invalid)}")
    else:
        pass
    return names


def uses_workflow(agent_names: list[str]) -> bool:
    return "experimenter" in agent_names and "judge" in agent_names


def build_agents(names: list[str], *, provider: str | None, model: str | None, max_tokens: int):
    llm_client = build_llm_client(provider=provider, model=model)
    return [_AGENT_BUILDERS[name](llm_client, max_tokens=max_tokens) for name in names]


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
