"""Check every captured trace for the failure modes found by reading them.

Each check here exists because the defect it looks for was already shipped once
and was only caught by reading a trace line by line. Reading does not scale to
32 cases times three arms, so the checks run themselves.

Usage (from repo root):
    python benchmark_fn_fp/eval_scripts/audit_traces.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCHMARK = REPO / "benchmark_fn_fp"


def audit(run_dir: Path) -> list[str]:
    problems: list[str] = []
    run = json.loads((run_dir / "run.json").read_text())
    events = [json.loads(l) for l in (run_dir / "tool_events.jsonl").read_text().splitlines() if l.strip()]

    # Failed tools consume the investigation budget without establishing evidence.
    for e in events:
        if e.get("status") == "error":
            problems.append(f"tool error: {e['tool']} -- {(e.get('output') or {}).get('message','')[:90]}")
        else:
            pass

    # The agent cannot judge compliance after the problem statement leaves its context.
    artifact = run.get("artifact") or {}
    if not (artifact.get("problem_text") or "").strip():
        problems.append("artifact.problem_text is empty: the contract is not pinned into the prompt")
    else:
        pass

    # Coercing an unknown test result to False can cause an unsupported rejection.
    if artifact.get("passed") is False and artifact.get("status") == "under_test":
        problems.append("artifact.passed is False on an under_test case: unknown rendered as failure")
    else:
        pass

    # Repeated turns without tool calls can exhaust the budget before a verdict.
    for i, t in enumerate(run.get("history") or []):
        role = t.get("role")
        if role == "orchestrator":
            continue
        else:
            pass
        if not (t.get("tool_calls") or []):
            out = (t.get("usage") or {}).get("output_tokens") or 0
            problems.append(f"turn {i+1} ({role}) called no tool, output_tokens={out}")
        else:
            pass

    # Fetching preloaded material spends a turn without adding evidence.
    preloaded = {"load_artifact", "inspect_problem", "list_artifact_files"}
    for i, t in enumerate(run.get("history") or []):
        if t.get("role") == "orchestrator":
            continue
        else:
            pass
        for c in t.get("tool_calls") or []:
            if c.get("tool") in preloaded:
                problems.append(f"turn {i+1} ({t.get('role')}) re-fetched {c.get('tool')}, already in the prompt")
            else:
                pass

    if not (run.get("verdict") or {}).get("verdict"):
        problems.append("no verdict recorded")
    else:
        pass

    # Open claims leave the final decision without a recorded resolution.
    for c in run.get("claims") or []:
        if c.get("status") in (None, "open"):
            problems.append(f"claim {c.get('id')} left open")
        else:
            pass

    # An out-of-scope failure cannot justify rejecting the kernel.
    verdict = run.get("verdict") or {}
    if verdict.get("verdict") == "reject":
        decisive = set(verdict.get("decisive_claims") or [])
        for c in run.get("claims") or []:
            if c.get("id") in decisive and c.get("scope") != "in_scope":
                problems.append(f"reject rests on {c.get('id')} with scope={c.get('scope')}")
            else:
                pass
    else:
        pass

    return problems


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from traces import iter_trace_records
    records = [record for record in iter_trace_records(benchmark_dir=BENCHMARK)
               if (Path(record["path"]) / "run.json").exists()]
    dirs = [Path(record["path"]) for record in records]
    if not dirs:
        print(f"no traces under {BENCHMARK}/traces_*", file=sys.stderr)
        return 1
    else:
        pass
    total = 0
    for d in dirs:
        name = str(d.relative_to(BENCHMARK))
        found = audit(d)
        total += len(found)
        if found:
            print(f"### {name}: {len(found)} issue(s)")
            for p in found:
                print(f"    - {p}")
        else:
            print(f"### {name}: clean")
    print(f"\n{total} issue(s) across {len(dirs)} trace(s)")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
