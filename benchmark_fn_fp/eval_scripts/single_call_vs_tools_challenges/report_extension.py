"""Derive the case_113–case_118 extension report from canonical traces, without API calls.

Updates only README.md's EXTENSION RESULTS block; --json also exports a scoreboard under private_data/reports/. Existing cases,
traces, protocols and the earlier results block are read-only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2] / "archive" / "input_specific" / "single_call_vs_tools_challenges"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from single_call_vs_tools_challenges.archive_paths import benchmark_root, canonical_case_id, public_case_dir, trace_link
from case_registry import load_registry, remap_validation_cases
from summarize_traces import build_report
from generated_results import compact_results, replace_results
from traces import iter_trace_records, experiment_trial, trial_sort_key

CASES = tuple(f"case_{i:02d}" for i in range(113, 119))
ARMS = ("single_call", "solo", "debate")
MODEL = "accounts/fireworks/models/glm-5p3"
DATASET = "numerical_challenges"
LOW_TRIALS = ("extension_low32_r1", "extension_low32_r2", "extension_low32_r3")
PLANNED = {
    LOW_TRIALS[0]: {"reasoning_effort": "low", "max_tokens": 32768, "arms": ARMS},
    LOW_TRIALS[1]: {"reasoning_effort": "low", "max_tokens": 32768, "arms": ARMS},
    LOW_TRIALS[2]: {"reasoning_effort": "low", "max_tokens": 32768, "arms": ("single_call",)},
    "extension_default64_r1": {"reasoning_effort": "default", "max_tokens": 65536,
                               "arms": ("single_call",)},
}
OUTCOMES = ("correct", "wrong_verdict", "abstention", "token_limit", "no_verdict", "unscored", "pending")
TERMINAL = {"completed", "error", "failed", "aborted", "cancelled", "timeout"}


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def summarize_counts(rows):
    counts = Counter(row["outcome"] for row in rows)
    return {name: counts[name] for name in OUTCOMES}


def cost(rows):
    priced = [row for row in rows if row.get("usd") is not None]
    return {
        "recorded_api_estimate_usd": round(sum(row["usd"] for row in priced), 6) if priced else None,
        "unpriced_attempts": sum(row.get("usd") is None for row in rows),
        "partial_cost_attempts": sum(bool(row.get("usd_is_partial")) for row in rows),
        "input_tokens_recorded": sum(row.get("input_tokens", 0) for row in rows),
        "output_tokens_recorded": sum(row.get("output_tokens", 0) for row in rows),
        "raw_coverage_counts": dict(Counter(row["raw_coverage"] for row in rows)),
        "captured_calls": sum(row.get("usage_coverage", {}).get("captured_calls", 0) for row in rows),
        "responses_saved": sum(row.get("usage_coverage", {}).get("responses_saved", 0) for row in rows),
        "responses_with_usage": sum(row.get("usage_coverage", {}).get("responses_with_usage", 0) for row in rows),
    }


def collect_labels(root, cases=CASES):
    cases = tuple(canonical_case_id(root, DATASET, case) for case in cases)
    registry = load_registry(benchmark_root(root))
    gpu = remap_validation_cases(
        read(root / "private_data" / "validation_gpu.json").get("cases", {}),
        DATASET, registry)
    cpu = {}
    for path in sorted((root / "private_data").glob("answer_key_*.json")):
        data = read(path)
        for case, row in remap_validation_cases(data.get("cases", {}), DATASET, registry).items():
            if case in cases:
                if case in cpu:
                    raise ValueError(f"Duplicate CPU key: {case}")
                else:
                    pass
                cpu[case] = {**row, "family": data["family"]}
            else:
                pass
    labels = {}
    for case in cases:
        candidate, validated = cpu.get(case, {}), gpu.get(case, {})
        if validated and not candidate:
            raise ValueError(f"GPU label without CPU key: {case}")
        else:
            pass
        for kind in ("kernel", "problem"):
            path = public_case_dir(root, case) / ("kernel.py" if kind == "kernel" else "problem.txt")
            key = f"{kind}_sha256"
            actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
            if candidate.get(key) and actual != candidate[key]:
                raise ValueError(f"Frozen public source changed: {case}/{kind}")
            else:
                pass
            if validated and validated.get(key) != candidate.get(key):
                raise ValueError(f"CPU/GPU source mismatch: {case}/{kind}")
            else:
                pass
        if validated and validated.get("ground_truth") != candidate.get("cpu_ground_truth"):
            raise ValueError(f"CPU/GPU label mismatch: {case}")
        else:
            pass
        if validated and validated.get("input_sha256") != candidate.get("input_sha256"):
            raise ValueError(f"CPU/GPU input mismatch: {case}")
        else:
            pass
        labels[case] = {
            "family": candidate.get("family", "pending"),
            "truth": validated.get("ground_truth", candidate.get("cpu_ground_truth")),
            "truth_status": "gpu_verified" if validated else "cpu_only" if candidate else "pending",
            "budget": candidate.get("budget"), "cpu_error": candidate.get("error"),
            "gpu_errors": validated.get("errors", []),
            "gpu_max_error": max(validated["errors"]) if validated.get("errors") else None,
            "kernel_sha256": candidate.get("kernel_sha256"),
            "problem_sha256": candidate.get("problem_sha256"),
            "gpu_bitwise_repeatable": validated.get("bitwise_repeatable"),
            "gpu_environment": validated.get("environment"),
        }
    return labels


def request_config(path, metadata):
    requests = sorted((path / "llm_calls").glob("*/request.json"))
    if not requests and (path / "request.json").exists():
        requests = [path / "request.json"]
    else:
        pass
    configs = []
    for source in requests:
        request = read(source)
        configs.append({"reasoning_effort": request.get("reasoning_effort", "default"),
                        "max_tokens": request.get("max_tokens"), "model": request.get("model")})
    unique = {json.dumps(config, sort_keys=True) for config in configs}
    if len(unique) == 1:
        return configs[0], configs
    else:
        pass
    if unique:
        return {"reasoning_effort": "mixed", "max_tokens": "mixed", "model": "mixed"}, configs
    else:
        pass
    return {"reasoning_effort": metadata.get("reasoning_effort", "unknown"),
            "max_tokens": metadata.get("max_tokens"), "model": metadata.get("model")}, configs


def protocol_issues(row, frozen, planned=PLANNED):
    expected = planned.get(experiment_trial(row))
    issues = []
    if not expected:
        issues.append("outside prespecified extension trials")
    elif row["arm"] not in expected["arms"]:
        issues.append("arm outside planned trial")
    else:
        pass
    if row["model"] != MODEL or row["provider"] != "fireworks":
        issues.append("model/provider mismatch")
    else:
        pass
    if expected:
        for key in ("reasoning_effort", "max_tokens"):
            if row[key] != expected[key]:
                issues.append(f"{key} differs from {expected[key]}")
            else:
                pass
    else:
        pass
    if row["arm"] in {"solo", "debate"}:
        rounds = 10 if row["arm"] == "solo" else 4
        if row.get("max_rounds") != rounds:
            issues.append(f"max_rounds differs from {rounds}")
        else:
            pass
    else:
        pass
    for key in ("kernel_sha256", "problem_sha256"):
        if not frozen.get(key) or row.get(key) != frozen[key]:
            issues.append(f"unverified or changed {key}")
        else:
            pass
    if any(config["model"] != row["model"] for config in row["request_configs"]):
        issues.append("captured request model mismatch")
    else:
        pass
    if row["status"] == "completed" and not row["request_configs"]:
        issues.append("completed run has no raw request")
    else:
        pass
    return issues


def valid(row):
    if not row:
        return False
    else:
        pass
    coverage = row.get("usage_coverage", {})
    captured = coverage.get("captured_calls", 0)
    capture_complete = (coverage.get("status") == "complete" and captured > 0
                        and coverage.get("responses_saved") == captured
                        and coverage.get("responses_with_usage") == captured
                        and len(row.get("request_configs", [])) == captured)
    return bool(row["status"] == "completed" and not row["protocol_issues"]
                and not row.get("runner_error") and capture_complete)


def replication_gate(rows, labels, *, cases=CASES, low_trials=LOW_TRIALS, required_families=2):
    slots = defaultdict(list)
    for row in rows:
        if experiment_trial(row) in low_trials:
            slots[(row["case"], row["arm"], experiment_trial(row))].append(row)
        else:
            pass
    details = {}
    for case in cases:
        windows = {arm: [slots[(case, arm, trial)] for trial in
                         (low_trials if arm == "single_call" else low_trials[:2])]
                   for arm in ARMS}
        unique = {arm: [slot[0] if len(slot) == 1 else None for slot in window]
                  for arm, window in windows.items()}
        finished = all(row and row["status"] in TERMINAL for window in unique.values() for row in window)
        source_valid = all(valid(row) and row["outcome"] in {"correct", "wrong_verdict"}
                           for row in unique["single_call"])
        wrong = sum(valid(row) and row["outcome"] == "wrong_verdict" for row in unique["single_call"])
        tool_correct = {arm: sum(valid(row) and row["outcome"] == "correct" for row in unique[arm])
                        for arm in ("solo", "debate")}
        verified = labels[case]["truth_status"] == "gpu_verified"
        passed = verified and source_valid and wrong >= 2 and all(value == 2 for value in tool_correct.values())
        duplicate = any(len(slot) > 1 for window in windows.values() for slot in window)
        details[case] = {
            "family": labels[case]["family"], "passed": passed,
            "status": "passed" if passed else "invalid_duplicate_slot" if duplicate else
                      "failed" if finished and verified else "pending",
            "source_explicit_errors_first_three": wrong,
            "source_all_three_protocol_valid": source_valid,
            "tool_correct_first_two": tool_correct,
            "window_attempts": {arm: [[row["attempt_id"] for row in slot] for slot in window]
                                for arm, window in windows.items()},
        }
    families = sorted({row["family"] for row in details.values() if row["passed"]})
    return {"cases": details, "qualifying_cases": [case for case, row in details.items() if row["passed"]],
            "qualifying_families": families, "required_families": required_families,
            "passed": len(families) >= required_families,
            "definition": "For each GPU-verified case, the fixed low32 r1/r2/r3 source slots must all complete under the protocol and contain at least two explicit wrong verdicts; the fixed low32 r1/r2 slots must both be correct for each tool arm. Failed, missing, exhausted, or abstaining slots are never replaced.",
            "interpretation": "Exploratory replication of selected fixed workloads; not a generalization or statistical-significance claim. Default64 is reported separately and cannot qualify the low32 gate."}


def derive(root=ROOT, *, cases=CASES, low_trials=LOW_TRIALS, planned=PLANNED,
           required_families=2, case_range="case_113–case_118"):
    root = Path(root)
    cases = tuple(canonical_case_id(root, DATASET, case) for case in cases)
    labels = collect_labels(root, cases)
    benchmark = benchmark_root(root)
    records = [record for record in iter_trace_records(benchmark_dir=benchmark, include_archived=True)
               if record["dataset"] == DATASET and record["case"] in cases]
    common = build_report(records=records, benchmark_dir=benchmark, include_archived=True,
                          labels={DATASET: {case: row["truth"] for case, row in labels.items()
                                            if row["truth"] is not None}})
    metadata_by_path = {str(Path(record["path"]).resolve()): record["metadata"] for record in records}
    rows = []
    for group in common["arms"].values():
        for source in group["per_case"].values():
            row = dict(source)
            path = benchmark / row["path"]
            metadata = metadata_by_path[str(path.resolve())]
            config, captured = request_config(path, metadata)
            row.update({"attempt_id": "/".join(str(row[key]) for key in
                                               ("case", "arm", "trial", "provider", "model")),
                        "status": metadata.get("status", "unknown"),
                        "created_at": metadata.get("created_at"),
                        "reasoning_effort": config["reasoning_effort"], "max_tokens": config["max_tokens"],
                        "max_rounds": metadata.get("max_rounds"), "request_configs": captured,
                        "kernel_sha256": metadata.get("kernel_sha256"),
                        "problem_sha256": metadata.get("problem_sha256"),
                        "raw_coverage": row.get("usage_coverage", {}).get("status", "unknown"),
                        "truth_status": labels[row["case"]]["truth_status"]})
            row["observed_outcome"] = row["outcome"]
            if row["status"] in {"running", "queued", "reserved", "started"}:
                row["outcome"], row["correct"] = "pending", None
            else:
                pass
            row["protocol_issues"] = protocol_issues(row, labels[row["case"]], planned)
            row["trace_link"] = trace_link(root, path,
                "transcript.md" if (path / "transcript.md").exists() else "trace_meta.json")
            row["provider_errors"] = [{"call": failure.parent.name, "details": read(failure)}
                                      for failure in sorted((path / "llm_calls").glob("*/error.json"))]
            rows.append(row)
    rows.sort(key=lambda row: (row["case"], row["arm"], trial_sort_key(row["trial"]), row["attempt_id"]))
    grouped = defaultdict(list)
    for row in rows:
        key = (experiment_trial(row), row["provider"], row["model"], row["reasoning_effort"], row["max_tokens"], row["arm"], row["max_rounds"],
               (row.get("protocol") or {}).get("total_output_token_budget"))
        grouped[key].append(row)
    for trial, config in planned.items():
        for arm in config["arms"]:
            rounds = 10 if arm == "solo" else 4 if arm == "debate" else None
            grouped.setdefault((trial, "fireworks", MODEL, config["reasoning_effort"], config["max_tokens"], arm, rounds, None), [])
    groups = []
    for key, attempts in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        trial, provider, model, reasoning, tokens, arm, rounds, total_output_budget = key
        counts = summarize_counts(attempts)
        groups.append({"trial": trial, "original_trial": trial, "provider": provider, "model": model, "reasoning_effort": reasoning,
                       "total_output_token_budget": total_output_budget,
                       "max_tokens": tokens, "max_rounds": rounds, "arm": arm, "attempts": len(attempts), "outcomes": counts,
                       "missing_cases": [case for case in cases if case not in {row["case"] for row in attempts}],
                       "no_result": sum(counts[name] for name in ("abstention", "token_limit", "no_verdict")),
                       "protocol_invalid_attempts": sum(bool(row["protocol_issues"]) for row in attempts),
                       **cost(attempts)})
    pairs = defaultdict(dict)
    for row in rows:
        if row["arm"] in {"solo", "debate"}:
            key = (row["case"], experiment_trial(row), row["provider"], row["model"], row["reasoning_effort"], row["max_tokens"],
                   (row.get("protocol") or {}).get("total_output_token_budget"))
            if row["arm"] in pairs[key]:
                raise ValueError(f"Duplicate experiment arm: {key}/{row['arm']}")
            else:
                pass
            pairs[key][row["arm"]] = row
        else:
            pass
    comparisons = []
    for key, pair in sorted(pairs.items(), key=lambda item: tuple(map(str, item[0]))):
        if set(pair) != {"solo", "debate"}:
            continue
        else:
            pass
        solo, debate = pair["solo"], pair["debate"]
        usable = valid(solo) and valid(debate) and labels[key[0]]["truth_status"] == "gpu_verified"
        comparisons.append({"case": key[0], "trial": key[1], "config": list(key[2:]),
                            "solo_outcome": solo["outcome"], "debate_outcome": debate["outcome"],
                            "usable": usable, "both_correct": usable and solo["outcome"] == debate["outcome"] == "correct",
                            "debate_corrects_solo_wrong": usable and solo["outcome"] == "wrong_verdict" and debate["outcome"] == "correct",
                            "solo_corrects_debate_wrong": usable and solo["outcome"] == "correct" and debate["outcome"] == "wrong_verdict"})
    return {"generated_at": datetime.now(timezone.utc).isoformat(), "dataset": DATASET, "cases": labels,
            "case_range": case_range, "planned_trials": planned, "rows": rows, "groups": groups,
            "replication_gate": replication_gate(rows, labels, cases=cases, low_trials=low_trials,
                                                  required_families=required_families),
            "matched_tool_comparisons": comparisons,
            "cost_note": "Project profile API estimates, not invoices. Unknown or unrecorded charges and Modal GPU charges are excluded. Group accuracy is never pooled across different trial configurations.",
            **cost(rows)}


def cell(value):
    return "—" if value is None else str(value).replace("|", "\\|").replace("\n", " ")


def money(value):
    return "unknown" if value is None else f"${value:.6f}"


def render(report):
    """Keep configuration groups and replication decisions without raw excerpts."""
    gate = report["replication_gate"]
    return "\n".join([
        f"生成时间：{report['generated_at']}；题目范围：{report['case_range']}。", "",
        compact_results(report["rows"]),
        f"指定窗口复验门槛： **{'通过' if gate['passed'] else '未达到'}**; "
        f"达到门槛的题目： {', '.join(gate['qualifying_cases']) or 'none'}.", "",
        "缺失实验保持缺失，后续重试不替换原定记录。只有 CPU 标签不能满足 GPU 校验门槛。"
        "完整计划、逐题审核和配对比较可通过可选 JSON 导出查看。",
    ]) + "\n"


def main(*, export_json=False):
    report = derive()
    replace_results(ROOT, "EXTENSION RESULTS", render(report))
    if export_json:
        output = ROOT / "private_data" / "reports" / "extension_scoreboard.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    else:
        pass
    print(f"Recorded attempts: {len(report['rows'])}; 达到门槛的题目： {report['replication_gate']['qualifying_cases']}")
    print(f"API estimate: {money(report['recorded_api_estimate_usd'])}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Also export JSON under private_data/reports/")
    main(export_json=parser.parse_args().json)
else:
    pass
