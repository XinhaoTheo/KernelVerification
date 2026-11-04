"""Local execution tools for agent-generated probes."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from verifier.agentic.ledger import ClaimLedger, LedgerError
from verifier.agentic.state import ClaimStatus, EvidenceKind

from .registry import ToolContext

_DEFAULT_TIMEOUT_S = 60
_MAX_TIMEOUT_S = 600
_SANITIZER_MODES = ("none", "memcheck", "initcheck")
_SANITIZER_FINDINGS_EXIT_CODE = 86
_CLAIM_PROBE_SUPPORTS = [
    ClaimStatus.CONFIRMED.value,
    ClaimStatus.REBUTTED.value,
    ClaimStatus.INCONCLUSIVE.value,
]

# Resource limits reduce the impact of generated probe code; they are not a full sandbox.
# CPU time is a backup to the wall timeout, with headroom for probe startup.
_CPU_LIMIT_HEADROOM_S = 30
_DEFAULT_PROBE_MEMORY_MB = int(os.getenv("AGENTIC_PROBE_MEMORY_MAX_MB", "8192"))
_DEFAULT_PROBE_CPU_QUOTA_PCT = int(os.getenv("AGENTIC_PROBE_CPU_QUOTA_PCT", "400"))
_SANDBOX_DISABLED = os.getenv("AGENTIC_PROBE_SANDBOX", "").strip().lower() in {"off", "0", "false"}

# Remove credentials even when network isolation is unavailable.
_SENSITIVE_ENV_VARS = {
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_ORG_ID",
    "OPENROUTER_API_KEY",
    "FIREWORKS_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_TOKEN",
    "GITHUB_TOKEN",
    "GITLAB_TOKEN",
    "NPM_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
}


@functools.lru_cache(maxsize=1)
def systemd_scope_available() -> bool:
    """Check whether cgroups can limit resident memory without limiting CUDA virtual address reservations."""
    if _SANDBOX_DISABLED or not sys.platform.startswith("linux"):
        return False
    else:
        pass
    if shutil.which("systemd-run") is None:
        return False
    else:
        pass
    try:
        result = subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=64M", "--", "true"],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def netns_available() -> bool:
    """True if an unprivileged network-namespace unshare works here (blocks real network,
    leaves loopback usable)."""
    if _SANDBOX_DISABLED or not sys.platform.startswith("linux"):
        return False
    else:
        pass
    if shutil.which("unshare") is None:
        return False
    else:
        pass
    try:
        result = subprocess.run(
            ["unshare", "--net", "--map-root-user", "true"],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except Exception:
        return False


def build_sandboxed_argv(inner_argv: list[str], *, timeout_s: int) -> tuple[list[str], dict[str, Any]]:
    """Apply available process limits and report which limits took effect. Use resident memory limits because CUDA reserves a large virtual address range."""
    argv = list(inner_argv)
    meta: dict[str, Any] = {
        "cpu_limit_s": None,
        "memory_limit_mb": None,
        "cpu_quota_pct": None,
        "network_isolated": False,
    }

    if os.name == "posix":
        cpu_limit_s = min(timeout_s + _CPU_LIMIT_HEADROOM_S, _MAX_TIMEOUT_S + _CPU_LIMIT_HEADROOM_S)
        argv = ["/bin/sh", "-c", f'ulimit -t {cpu_limit_s} 2>/dev/null; exec "$@"', "probe-runner", *argv]
        meta["cpu_limit_s"] = cpu_limit_s
    else:
        pass

    if netns_available():
        argv = ["unshare", "--net", "--map-root-user", *argv]
        meta["network_isolated"] = True
    else:
        pass

    if systemd_scope_available():
        argv = [
            "systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "-p",
            f"MemoryMax={_DEFAULT_PROBE_MEMORY_MB}M",
            "-p",
            f"CPUQuota={_DEFAULT_PROBE_CPU_QUOTA_PCT}%",
            "--",
            *argv,
        ]
        meta["memory_limit_mb"] = _DEFAULT_PROBE_MEMORY_MB
        meta["cpu_quota_pct"] = _DEFAULT_PROBE_CPU_QUOTA_PCT
    else:
        pass

    modes = []
    if meta["memory_limit_mb"] is not None:
        modes.append("cgroup_memory")
    else:
        pass
    if meta["network_isolated"]:
        modes.append("netns")
    else:
        pass
    modes.append("cpu_ulimit" if meta["cpu_limit_s"] is not None else "none")
    meta["mode"] = "+".join(modes)
    return argv, meta


def strip_sensitive_env(env: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in env.items() if key not in _SENSITIVE_ENV_VARS}


def run_python_probe_schema() -> dict:
    return {
        "type": "object",
        "required": ["code"],
        "properties": {
            "code": {"type": "string"},
            "timeout_s": {"type": ["integer", "null"], "minimum": 1, "maximum": _MAX_TIMEOUT_S},
            "use_gpu": {"type": ["boolean", "null"], "default": True},
            "sanitizer": sanitizer_schema(),
        },
        "additionalProperties": False,
    }


def run_claim_probe_schema() -> dict:
    return {
        "type": "object",
        "required": ["claim_id", "code"],
        "properties": {
            "claim_id": {"type": "string"},
            "code": {"type": "string"},
            "expected_signal": {"type": ["string", "null"]},
            "timeout_s": {"type": ["integer", "null"], "minimum": 1, "maximum": _MAX_TIMEOUT_S},
            "use_gpu": {"type": ["boolean", "null"], "default": True},
            "sanitizer": sanitizer_schema(),
        },
        "additionalProperties": False,
    }


def finalize_probe_evidence_schema() -> dict:
    return {
        "type": "object",
        "required": ["event_id", "supports", "summary"],
        "properties": {
            "event_id": {"type": "string"},
            "supports": {"type": "string", "enum": _CLAIM_PROBE_SUPPORTS},
            "summary": {"type": "string"},
            "status": {"type": ["string", "null"], "enum": _CLAIM_PROBE_SUPPORTS + [None]},
            "data": {"type": ["object", "null"]},
        },
        "additionalProperties": False,
    }


def sanitizer_schema() -> dict:
    return {
        "type": "string", "enum": list(_SANITIZER_MODES), "default": "none",
        "description": "Optional Compute Sanitizer diagnostic: memcheck checks device memory accesses; initcheck checks uninitialized device memory reads. Requires use_gpu=true. Findings require interpretation and attribution; a clean diagnostic does not establish kernel correctness.",
    }


def run_python_probe(context: ToolContext, args: dict) -> dict:
    return execute_python_probe(context, args)


def run_claim_probe(context: ToolContext, args: dict) -> dict:
    claim_id = str(args["claim_id"])
    claim = ClaimLedger(context.state).get_claim(claim_id)
    reject_reprobe_of_unconsumed_success(context, claim_id)
    result = execute_python_probe(context, args)
    expected_signal = optional_str(args.get("expected_signal"))
    result.update(
        {
            "claim_id": claim.id,
            "claim_statement": claim.statement,
            "expected_signal": expected_signal,
            "evidence_draft": {
                "claim_id": claim.id,
                "kind": EvidenceKind.RUNTIME_PROBE.value,
                "tool_event_id": result["event_id"],
                "supports": "needs_interpretation",
                "summary": draft_summary(result),
                "data": probe_evidence_data(result, expected_signal),
            },
        }
    )
    return result


def reject_reprobe_of_unconsumed_success(context: ToolContext, claim_id: str) -> None:
    """Require interpretation of a successful probe before another probe of the same claim. Failed probes can be rewritten and retried."""
    for event in reversed(context.state.tool_events):
        if event.tool != "run_claim_probe":
            continue
        else:
            pass
        output = event.output or {}
        if str(output.get("claim_id") or "") != claim_id:
            continue
        else:
            pass
        if not probe_completed(output):
            return  # last probe for this claim failed; a rewrite is the point
        else:
            pass
        if probe_event_consumed(context, event.id):
            return  # already turned into evidence; a new experiment is fine
        else:
            pass
        raise LedgerError(
            f"claim {claim_id} already has a successful probe you have not "
            f"interpreted: event {event.id}. Call finalize_probe_evidence("
            f"event_id={event.id!r}, supports=..., summary=...) first. Re-running "
            f"the same experiment cannot tell you anything its result does not "
            f"already say. If you need a genuinely different experiment, finalize "
            f"{event.id} first and then probe again."
        )


def finalize_probe_evidence(context: ToolContext, args: dict) -> dict:
    event_id = str(args["event_id"])
    reject_claim_id_as_event_id(context, event_id)
    event = tool_event_by_id(context, event_id)
    if event.tool != "run_claim_probe":
        raise LedgerError(f"tool event {event_id} is not a run_claim_probe event")
    else:
        pass
    output = event.output
    claim_id = str(output.get("claim_id") or "")
    if not claim_id:
        raise LedgerError(f"run_claim_probe event {event_id} has no claim_id")
    else:
        pass
    if probe_event_consumed(context, event_id):
        raise LedgerError(f"probe event {event_id} already has evidence")
    else:
        pass

    data = args.get("data") or {}
    if not isinstance(data, dict):
        raise LedgerError("data must be an object")
    else:
        pass
    supports = str(args["supports"])
    if supports in {"confirmed", "rebutted"} and not data and output.get("json_result") is None:
        # Explicit result fields preserve decisive measurements when a probe does not emit JSON.
        raise LedgerError(
            f"this probe produced no json_result, so a {supports} verdict on it "
            f"must name its decisive measurements in `data` as key/value pairs; "
            f"raw stdout is trimmed and may not survive to the Judge"
        )
    else:
        pass
    # Validate status before appending evidence so a rejected call has no side effects.
    status = str(args.get("status") or supports)
    if status != supports:
        claim_for_status = ClaimLedger(context.state).get_claim(claim_id)
        if not any(evidence_supports(e) == status for e in claim_for_status.evidence):
            raise LedgerError(
                f"`supports` and `status` disagree: this probe's evidence supports "
                f"{supports!r}, but you asked to set claim {claim_id} to {status!r}, "
                f"and no existing evidence on it supports {status!r}. Decide which the "
                f"probe actually shows: pass status={supports!r} (or omit `status`), or "
                f"if you believe the probe shows something else, set `supports` to that "
                f"instead. Nothing was recorded."
            )
        else:
            pass
    else:
        pass

    merged_data = probe_evidence_data(output, optional_str(output.get("expected_signal")))
    merged_data.update(data)

    ledger = ClaimLedger(context.state)
    evidence = ledger.append_evidence(
        claim_id=claim_id,
        kind=EvidenceKind.RUNTIME_PROBE.value,
        summary=str(args["summary"]),
        supports=str(args["supports"]),
        tool_event_id=event_id,
        data=merged_data,
    )
    claim = ledger.update_claim_status(claim_id=claim_id, status=status)
    return {"claim": claim.to_dict(), "evidence": evidence.to_dict()}


def execute_python_probe(context: ToolContext, args: dict) -> dict:
    code = str(args["code"])
    if not code.strip():
        raise ValueError("probe code must be non-empty")
    else:
        pass

    timeout_s = optional_int(args.get("timeout_s")) or _DEFAULT_TIMEOUT_S
    if timeout_s < 1 or timeout_s > _MAX_TIMEOUT_S:
        raise ValueError(f"timeout_s must be between 1 and {_MAX_TIMEOUT_S}")
    else:
        pass
    use_gpu = bool(args.get("use_gpu", True))
    sanitizer_mode = args.get("sanitizer", "none")
    if sanitizer_mode not in _SANITIZER_MODES:
        raise ValueError(f"sanitizer must be one of: {', '.join(_SANITIZER_MODES)}")
    else:
        pass
    sanitizer_executable = None
    if sanitizer_mode != "none":
        if not use_gpu:
            raise ValueError("sanitizer requires use_gpu=true")
        else:
            pass
        sanitizer_executable = shutil.which("compute-sanitizer")
        if sanitizer_executable is None:
            raise FileNotFoundError("compute-sanitizer is not available on PATH; the requested diagnostic was not run")
        else:
            sanitizer_executable = str(Path(sanitizer_executable).resolve())
    else:
        pass

    event_id = context.current_tool_event_id or f"t{len(context.state.tool_events) + 1}"
    run_dir = resolve_run_dir(context)
    probes_dir = run_dir / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)

    probe_path = probes_dir / f"{event_id}_probe.py"
    stdout_path = probes_dir / f"{event_id}_stdout.txt"
    stderr_path = probes_dir / f"{event_id}_stderr.txt"
    json_path = probes_dir / f"{event_id}_json_result.json"

    probe_path.write_text(code, encoding="utf-8")

    cwd = probe_cwd(context, run_dir)
    env = probe_env(context, cwd=cwd, use_gpu=use_gpu)
    command = [sys.executable, str(probe_path)]
    sanitizer_dir = probes_dir / f"{event_id}_sanitizer"
    if sanitizer_executable is not None:
        # A fresh directory prevents old diagnostics from being counted in a new probe.
        sanitizer_dir.mkdir(exist_ok=False)
        log_pattern = str(sanitizer_dir).replace("%", "%%") + "/compute_%p.log"
        command = [sanitizer_executable, "--tool", sanitizer_mode,
                   "--error-exitcode", str(_SANITIZER_FINDINGS_EXIT_CODE),
                   "--target-processes", "all", "--log-file", log_pattern, *command]
        # Cached allocations can hide uninitialized reads from the checker.
        env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    else:
        pass
    argv, sandbox_meta = build_sandboxed_argv(command, timeout_s=timeout_s)

    started = time.monotonic()
    timed_out = False
    proc = subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # own process group, so a timeout can kill the whole tree
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        exit_code = None
        kill_process_group(proc)
        stdout, stderr = proc.communicate()
    stdout = coerce_output(stdout)
    stderr = coerce_output(stderr)
    duration_s = time.monotonic() - started

    stdout_path.write_text(stdout, encoding="utf-8")
    stderr_path.write_text(stderr, encoding="utf-8")

    json_result, json_parse_error = parse_last_stdout_json(stdout)
    if json_result is not None:
        json_path.write_text(json.dumps(json_result, indent=2, sort_keys=True), encoding="utf-8")
    else:
        pass

    artifacts = [
        artifact_ref(run_dir, probe_path, "probe_code", "Python probe code executed by local runtime."),
        artifact_ref(run_dir, stdout_path, "stdout", "Captured stdout from the probe process."),
        artifact_ref(run_dir, stderr_path, "stderr", "Captured stderr from the probe process."),
    ]
    if json_result is not None:
        artifacts.append(
            artifact_ref(run_dir, json_path, "json_result", "Parsed JSON object from the last non-empty stdout line.")
        )
    else:
        pass

    sanitizer = {"mode": "none", "status": "disabled", "completed": False}
    if sanitizer_mode != "none":
        sanitizer, diagnostic_artifacts = collect_sanitizer_result(
            mode=sanitizer_mode, command=command, log_dir=sanitizer_dir,
            run_dir=run_dir, exit_code=exit_code, timed_out=timed_out,
        )
        artifacts.extend(diagnostic_artifacts)
    else:
        pass

    return {
        "event_id": event_id,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "timeout_s": timeout_s,
        "duration_s": round(duration_s, 6),
        "use_gpu": use_gpu,
        "cwd": str(cwd),
        "stdout": stdout,
        "stderr": stderr,
        "json_result": json_result,
        "json_parse_error": json_parse_error,
        "artifacts": artifacts,
        "sandbox": sandbox_meta,
        "sanitizer": sanitizer,
    }


def collect_sanitizer_result(
    *, mode: str, command: list[str], log_dir: Path, run_dir: Path,
    exit_code: int | None, timed_out: bool,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    logs = []
    artifacts = []
    summary_counts = []
    unprinted_counts = []
    for path in sorted(log_dir.glob("compute_*.log")):
        content = path.read_text(encoding="utf-8", errors="replace")
        logs.append({"path": path.relative_to(run_dir).as_posix(), "content": content})
        summary_counts.extend(int(count) for count in re.findall(
            r"ERROR SUMMARY:\s*(\d+)\s+errors?\b(?!\s+were not printed)", content,
        ))
        unprinted_counts.extend(int(count) for count in re.findall(
            r"ERROR SUMMARY:\s*(\d+)\s+errors?\s+were not printed\b", content,
        ))
        artifacts.append(artifact_ref(run_dir, path, "other", f"Raw Compute Sanitizer {mode} log."))
    error_count = sum(summary_counts) if summary_counts else None
    has_findings = error_count > 0 if error_count is not None else None
    completed = not timed_out and bool(summary_counts) and (
        (exit_code == 0 and has_findings is False)
        or (exit_code == _SANITIZER_FINDINGS_EXIT_CODE and has_findings is True)
    )
    if timed_out:
        status = "timed_out"
    elif completed:
        status = "completed_with_findings" if has_findings else "completed_no_findings"
    elif exit_code == 0:
        status = "incomplete"
    else:
        status = "failed"
    return {
        "mode": mode, "status": status, "completed": completed,
        "error_count": error_count, "summary_counts": summary_counts,
        "unprinted_error_counts": unprinted_counts,
        "unprinted_error_count": sum(unprinted_counts),
        "has_findings": has_findings, "logs": logs, "command": command,
        "error_exitcode": _SANITIZER_FINDINGS_EXIT_CODE,
        "environment_overrides": {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"},
        "interpretation": "Findings require input legality and kernel attribution. No findings cover only the selected checker and executed probe, not full kernel correctness.",
    }, artifacts


def probe_completed(result: dict[str, Any]) -> bool:
    if result.get("timed_out"):
        return False
    else:
        pass
    sanitizer = result.get("sanitizer") or {}
    if sanitizer.get("mode", "none") != "none":
        return sanitizer.get("completed") is True
    else:
        return result.get("exit_code") == 0


def kill_process_group(proc: subprocess.Popen) -> None:
    """Kill child workers too when a probe times out."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def resolve_run_dir(context: ToolContext) -> Path:
    if context.run_dir is not None:
        run_dir = Path(context.run_dir)
    else:
        run_dir = Path("agentic_runs") / (context.state.entry or "adhoc")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir.resolve()


def probe_cwd(context: ToolContext, run_dir: Path) -> Path:
    artifact = context.state.artifact or {}
    session_dir = artifact.get("session_dir")
    if isinstance(session_dir, str) and session_dir:
        path = Path(session_dir)
        if path.is_dir():
            return path.resolve()
        else:
            pass
    else:
        pass
    return run_dir


def probe_env(context: ToolContext, *, cwd: Path, use_gpu: bool) -> dict[str, str]:
    env = strip_sensitive_env(os.environ.copy())
    if not use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        pass

    repo_root = Path(__file__).resolve().parents[3]
    existing_pythonpath = env.get("PYTHONPATH")
    pythonpath_parts = [str(cwd), str(repo_root)]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    else:
        pass
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    env["KV_AGENTIC_RUN_DIR"] = str(resolve_run_dir(context))
    return env


def parse_last_stdout_json(stdout: str) -> tuple[dict[str, Any] | None, str | None]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        return None, "stdout has no non-empty lines"
    else:
        pass

    last_line = lines[-1]
    try:
        value = json.loads(last_line)
    except json.JSONDecodeError as exc:
        return None, f"last stdout line is not JSON: {exc.msg}"
    if not isinstance(value, dict):
        return None, "last stdout JSON value is not an object"
    else:
        pass
    return value, None


def artifact_ref(run_dir: Path, path: Path, kind: str, description: str) -> dict[str, str]:
    return {
        "kind": kind,
        "path": path.relative_to(run_dir).as_posix(),
        "sha256": sha256(path),
        "description": description,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def draft_summary(result: dict[str, Any]) -> str:
    if result.get("timed_out"):
        return "Probe timed out and needs Experimenter interpretation."
    else:
        pass
    sanitizer = result.get("sanitizer") or {}
    if sanitizer.get("mode", "none") != "none":
        return (
            f"Compute Sanitizer {sanitizer['mode']}: {sanitizer['status']}; "
            f"reported error count={sanitizer.get('error_count')}. "
            "The diagnostic requires interpretation and does not decide the claim."
        )
    else:
        pass
    if result.get("json_result") is not None:
        return "Probe produced a JSON result that needs Experimenter interpretation."
    else:
        pass
    if result.get("exit_code") == 0:
        return "Probe completed successfully and needs Experimenter interpretation."
    else:
        pass
    return "Probe failed or produced nonzero exit and needs Experimenter interpretation."


def probe_evidence_data(result: dict[str, Any], expected_signal: str | None) -> dict[str, Any]:
    return {
        "expected_signal": expected_signal,
        "exit_code": result.get("exit_code"),
        "timed_out": result.get("timed_out"),
        "timeout_s": result.get("timeout_s"),
        "duration_s": result.get("duration_s"),
        "stdout": result.get("stdout"),
        "stderr": result.get("stderr"),
        "json_result": result.get("json_result"),
        "json_parse_error": result.get("json_parse_error"),
        "artifacts": result.get("artifacts", []),
        "sanitizer": result.get("sanitizer", {"mode": "none", "status": "disabled", "completed": False}),
    }


def evidence_supports(evidence) -> str:
    supports = getattr(evidence, "supports", None)
    return getattr(supports, "value", supports)


def reject_claim_id_as_event_id(context: ToolContext, event_id: str) -> None:
    """Identify claim/event ID confusion so the caller can select the actual probe result."""
    if not any(claim.id == event_id for claim in context.state.claims):
        return
    else:
        pass
    probes = [
        e.id for e in context.state.tool_events
        if e.tool == "run_claim_probe" and str((e.output or {}).get("claim_id") or "") == event_id
    ]
    hint = (f"its probe event(s): {', '.join(probes)}" if probes
            else "no probe has been run for that claim yet")
    raise LedgerError(
        f"{event_id} is a claim id, not a tool event id. `event_id` must name the "
        f"run_claim_probe event whose output you are interpreting -- {hint}."
    )


def tool_event_by_id(context: ToolContext, event_id: str):
    for event in context.state.tool_events:
        if event.id == event_id:
            return event
        else:
            pass
    raise LedgerError(f"unknown tool event id: {event_id}")


def probe_event_consumed(context: ToolContext, event_id: str) -> bool:
    return any(
        evidence.tool_event_id == event_id
        for claim in context.state.claims
        for evidence in claim.evidence
    )


def optional_str(value) -> str | None:
    if value is None:
        return None
    else:
        pass
    text = str(value).strip()
    return text or None

def optional_int(value: Any) -> int | None:
    if value is None:
        return None
    else:
        pass
    return int(value)


def coerce_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    else:
        pass
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    else:
        pass
    return value
