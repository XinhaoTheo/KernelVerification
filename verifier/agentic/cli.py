"""Command-line parts that the Solo and Debate commands share: entry selection, the per-entry loop, and the run summary."""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path
from typing import Callable, TypeVar

from verifier import dataset
from verifier.agentic.llm import default_provider
from verifier.agentic.orchestrator import AgenticOrchestrator, LoopResult
from verifier.agentic.persistence import load_run_state, usage_totals

OrchestratorT = TypeVar("OrchestratorT", bound=AgenticOrchestrator)

PROVIDERS = ["anthropic", "openai", "chatgpt", "openrouter", "fireworks"]

print_line = partial(print, flush=True)


def env_int(name: str, fallback: int) -> int:
    """Read an int from the environment, ignoring unset/blank/garbage values."""
    raw = (os.getenv(name) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return fallback
    return value if value >= 1 else fallback


def add_entry_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("entry", nargs="?", help="dataset entry name")
    parser.add_argument("--all", action="store_true", help="run all dataset entries")
    parser.add_argument("--dataset-dir", default="dataset", help="dataset root directory")
    parser.add_argument("--run-dir", default=None, help="directory for run artifacts")
    parser.add_argument("--replay-run", default=None, help="path to an existing run.json to load before continuing")
    parser.add_argument("--provider", choices=PROVIDERS, default=None, help="LLM provider")
    parser.add_argument("--model", default=None, help="override AGENTIC_MODEL for this run")
    parser.add_argument("--max-tokens", type=int, default=4096, help="max tokens per LLM agent call")
    parser.add_argument("--tool-budget", type=int, default=None, help="max tool calls during the LLM agent loop")


def resolve_max_rounds(parser: argparse.ArgumentParser, args: argparse.Namespace, *, fallback: int) -> None:
    if args.max_rounds is None:
        args.max_rounds = env_int("AGENTIC_MAX_ROUNDS", fallback)
    else:
        pass
    if args.max_rounds < 1:
        parser.error("--max-rounds must be >= 1")
    else:
        pass


def resolve_entries(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[str]:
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
    return entries


def run_entries(entries: list[str], args: argparse.Namespace, run_entry: Callable[[str], dict]) -> int:
    failures = 0
    batch_duration_s = 0.0
    batch_input_tokens = 0
    batch_output_tokens = 0
    batch_cache_write_tokens = 0
    batch_cache_read_tokens = 0
    for entry in entries:
        try:
            totals = run_entry(entry)
            batch_duration_s += totals["total_duration_s"]
            batch_input_tokens += totals["input_tokens"]
            batch_output_tokens += totals["output_tokens"]
            batch_cache_write_tokens += totals["cache_creation_input_tokens"]
            batch_cache_read_tokens += totals["cache_read_input_tokens"]
        except Exception as exc:
            failures += 1
            print_line(f"entry: {entry}")
            print_line(f"error: {type(exc).__name__}: {exc}")
            if not args.all:
                raise
            else:
                pass
        print_line("")

    if len(entries) > 1:
        print_line(f"=== batch totals across {len(entries)} entries ({failures} failed) ===")
        print_line(f"llm_time_s: {round(batch_duration_s, 3)}")
        print_line(f"tokens_in: {batch_input_tokens} tokens_out: {batch_output_tokens} "
                   f"total: {batch_input_tokens + batch_output_tokens}")
        print_line(f"cache_write: {batch_cache_write_tokens} cache_read: {batch_cache_read_tokens}")
    else:
        pass
    return 1 if failures else 0


def run_dir_for_entry(entry: str, args: argparse.Namespace, mode: str) -> Path:
    if args.run_dir:
        base = Path(args.run_dir)
        return base / entry if args.all else base
    else:
        pass
    return Path(args.dataset_dir) / entry / "agentic_runs" / str(mode)


def new_orchestrator(orchestrator_class: type[OrchestratorT], args: argparse.Namespace,
                     run_dir: Path) -> OrchestratorT:
    state = load_run_state(Path(args.replay_run)) if args.replay_run else None
    if state:
        return orchestrator_class(state=state, dataset_dir=Path(args.dataset_dir), run_dir=run_dir)
    else:
        pass
    return orchestrator_class(dataset_dir=Path(args.dataset_dir), run_dir=run_dir)


def report_entry(
    entry: str,
    args: argparse.Namespace,
    *,
    mode: str,
    orchestrator: AgenticOrchestrator,
    outputs: list[dict],
    loop_result: LoopResult | None,
) -> dict:
    """Persist the run, print its summary, and return its usage totals for the batch summary."""
    persisted = orchestrator.persist(stop_reason=loop_result.stop_reason if loop_result is not None else None)

    print_line(f"entry: {entry}")
    print_line(f"mode: {mode}")
    # Only a dry run has no loop result; it calls no model, so it has no provider.
    if loop_result is not None:
        print_line(f"provider: {args.provider or default_provider()}")
    else:
        pass
    print_line(f"tools_executed: {len(outputs)}")
    print_line(f"turns: {len(orchestrator.state.history)}")
    print_line(f"claims: {len(orchestrator.state.claims)}")
    if loop_result is not None:
        print_line(f"stop_reason: {loop_result.stop_reason}")
    else:
        pass
    totals = usage_totals(orchestrator.state)
    if totals["llm_calls"]:
        # tokens_in excludes cached tokens, so the cache columns are needed to
        # read this line correctly (and to tell a cache hit from a cache miss).
        print_line(
            f"llm_time_s: {totals['total_duration_s']} "
            f"tokens_in: {totals['input_tokens']} tokens_out: {totals['output_tokens']} "
            f"cache_write: {totals['cache_creation_input_tokens']} "
            f"cache_read: {totals['cache_read_input_tokens']}"
        )
    else:
        pass
    print_line(f"run_dir: {persisted.run_dir}")
    print_line(f"run_json: {persisted.run_json}")
    print_line(f"transcript_md: {persisted.transcript_md}")
    if persisted.verdict_json is not None:
        print_line(f"verdict_json: {persisted.verdict_json}")
    else:
        pass
    return totals
