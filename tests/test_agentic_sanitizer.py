from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from verifier.agentic.ledger import ClaimLedger
from verifier.agentic.state import Role, RunState, ToolStatus
from verifier.agentic.tools import execution
from verifier.agentic.tools.registry import ToolContext, build_core_registry


@pytest.fixture
def fake_sanitizer(tmp_path, monkeypatch):
    executable = tmp_path / "compute-sanitizer"
    executable.write_text(
        f"#!{sys.executable}\n" + '''import argparse
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--tool")
parser.add_argument("--error-exitcode")
parser.add_argument("--target-processes")
parser.add_argument("--log-file")
options, command = parser.parse_known_args()
log = Path(options.log_file.replace("%p", str(os.getpid())).replace("%%", "%"))
if os.getenv("FAKE_SANITIZER_NO_LOG") != "1":
    log.write_text(os.getenv("FAKE_SANITIZER_REPORT", "========= ERROR SUMMARY: 0 errors\\n"))
else:
    pass
process = subprocess.run(command)
sys.exit(process.returncode or int(os.getenv("FAKE_SANITIZER_EXIT", "0")))
''', encoding="utf-8",
    )
    executable.chmod(0o755)
    original_which = execution.shutil.which
    monkeypatch.setattr(execution.shutil, "which", lambda name: str(executable) if name == "compute-sanitizer" else original_which(name))
    monkeypatch.setattr(execution, "build_sandboxed_argv", lambda argv, timeout_s: (argv, {"mode": "test"}))
    return executable


def probe_context(tmp_path, state=None):
    return ToolContext(state=state or RunState(), run_dir=tmp_path / "run", current_role=Role.SOLO.value)


@pytest.mark.parametrize("tool", ["run_python_probe", "run_claim_probe"])
def test_sanitizer_modes_are_visible_in_both_tool_schemas(tool):
    schema = build_core_registry().get(tool).input_schema["properties"]["sanitizer"]
    assert schema["enum"] == ["none", "memcheck", "initcheck"]
    assert schema["default"] == "none"
    assert "does not establish kernel correctness" in schema["description"]


@pytest.mark.parametrize("mode", ["memcheck", "initcheck"])
def test_sanitizer_findings_preserve_process_output_and_raw_logs(tmp_path, monkeypatch, fake_sanitizer, mode):
    report = "========= Uninitialized __global__ memory read of size 4 bytes\n========= ERROR SUMMARY: 2 errors\n"
    monkeypatch.setenv("FAKE_SANITIZER_REPORT", report)
    monkeypatch.setenv("FAKE_SANITIZER_EXIT", "86")
    context = probe_context(tmp_path)
    result = build_core_registry().call("run_python_probe", {
        "code": "import json, os, sys\nprint('application stderr', file=sys.stderr)\nprint(json.dumps({'no_cache': os.getenv('PYTORCH_NO_CUDA_MEMORY_CACHING')}))\n",
        "sanitizer": mode,
    }, context=context)

    assert result["exit_code"] == 86
    assert result["stderr"] == "application stderr\n"
    assert result["json_result"] == {"no_cache": "1"}
    diagnostic = result["sanitizer"]
    assert diagnostic["status"] == "completed_with_findings"
    assert diagnostic["completed"] is True
    assert diagnostic["error_count"] == 2
    assert diagnostic["environment_overrides"] == {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}
    assert diagnostic["logs"][0]["content"] == report
    assert diagnostic["command"][:7] == [str(fake_sanitizer), "--tool", mode, "--error-exitcode", "86", "--target-processes", "all"]
    log_path = context.run_dir / diagnostic["logs"][0]["path"]
    assert log_path.read_text() == report
    log_artifact = next(item for item in result["artifacts"] if item["path"] == diagnostic["logs"][0]["path"])
    assert log_artifact["sha256"] == hashlib.sha256(log_path.read_bytes()).hexdigest()
    assert context.state.tool_events[-1].status == ToolStatus.OK
    assert context.state.verdict is None


@pytest.mark.parametrize("exit_code,report,status,count", [
    (0, "========= ERROR SUMMARY: 0 errors\n", "completed_no_findings", 0),
    (86, "========= ERROR SUMMARY: 0 errors\n", "failed", 0),
    (86, "checker did not finish\n", "failed", None),
    (7, "========= ERROR SUMMARY: 1 error\n", "failed", 1),
    (0, "checker did not finish\n", "incomplete", None),
    (0, "========= ERROR SUMMARY: 1 error\n", "incomplete", 1),
    (86, "========= ERROR SUMMARY: 3 errors\n========= ERROR SUMMARY: 0 errors\n", "completed_with_findings", 3),
])
def test_sanitizer_completion_requires_exit_and_summary(tmp_path, monkeypatch, fake_sanitizer, exit_code, report, status, count):
    monkeypatch.setenv("FAKE_SANITIZER_EXIT", str(exit_code))
    monkeypatch.setenv("FAKE_SANITIZER_REPORT", report)
    context = probe_context(tmp_path)
    result = build_core_registry().call("run_python_probe", {
        "code": "print('application output')", "sanitizer": "memcheck",
    }, context=context)

    assert result["exit_code"] == exit_code
    assert result["stdout"] == "application output\n"
    assert result["sanitizer"]["status"] == status
    assert result["sanitizer"]["error_count"] == count
    assert result["sanitizer"]["completed"] is status.startswith("completed_")
    assert context.state.verdict is None


def test_unprinted_errors_are_not_counted_twice(tmp_path, monkeypatch, fake_sanitizer):
    monkeypatch.setenv("FAKE_SANITIZER_EXIT", "86")
    monkeypatch.setenv("FAKE_SANITIZER_REPORT", "========= ERROR SUMMARY: 192 errors\n========= ERROR SUMMARY: 168 errors were not printed\n")
    result = build_core_registry().call("run_python_probe", {
        "code": "print('application output')", "sanitizer": "initcheck",
    }, context=probe_context(tmp_path))
    diagnostic = result["sanitizer"]
    assert diagnostic["error_count"] == 192
    assert diagnostic["summary_counts"] == [192]
    assert diagnostic["unprinted_error_counts"] == [168]
    assert diagnostic["unprinted_error_count"] == 168
    assert diagnostic["status"] == "completed_with_findings"


def test_missing_sanitizer_never_runs_the_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(execution.shutil, "which", lambda name: None)
    marker = tmp_path / "probe-ran"
    result = build_core_registry().call("run_python_probe", {
        "code": f"from pathlib import Path\nPath({str(marker)!r}).touch()",
        "sanitizer": "initcheck",
    }, context=probe_context(tmp_path))

    assert result["error_type"] == "FileNotFoundError"
    assert "requested diagnostic was not run" in result["message"]
    assert not marker.exists()


@pytest.mark.parametrize("args", [{"sanitizer": "unknown"}, {"sanitizer": "initcheck", "use_gpu": False}])
def test_invalid_sanitizer_request_does_not_run(tmp_path, args):
    context = probe_context(tmp_path)
    result = build_core_registry().call("run_python_probe", {"code": "raise AssertionError('must not run')", **args}, context=context)
    assert result["error_type"] == "ValueError"
    assert context.state.tool_events[-1].status == ToolStatus.ERROR


def test_disabled_sanitizer_does_not_change_child_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTORCH_NO_CUDA_MEMORY_CACHING", raising=False)
    monkeypatch.setattr(execution.shutil, "which", lambda name: None)
    result = build_core_registry().call("run_python_probe", {
        "code": "import json, os\nprint(json.dumps({'no_cache': os.getenv('PYTORCH_NO_CUDA_MEMORY_CACHING')}))",
        "use_gpu": False,
    }, context=probe_context(tmp_path))
    assert result["exit_code"] == 0
    assert result["json_result"] == {"no_cache": None}
    assert result["sanitizer"]["status"] == "disabled"


def test_sanitizer_findings_wait_for_claim_interpretation(tmp_path, monkeypatch, fake_sanitizer):
    monkeypatch.setenv("FAKE_SANITIZER_REPORT", "========= ERROR SUMMARY: 1 error\n")
    monkeypatch.setenv("FAKE_SANITIZER_EXIT", "86")
    state = RunState()
    claim = ClaimLedger(state).record_claim(statement="A memory read needs checking.", rationale="Runtime attribution is required.")
    context = probe_context(tmp_path, state)
    registry = build_core_registry()
    args = {"claim_id": claim.id, "code": "print('finished')", "sanitizer": "initcheck"}
    result = registry.call("run_claim_probe", args, context=context)

    assert result["exit_code"] == 86
    assert result["evidence_draft"]["supports"] == "needs_interpretation"
    assert "completed_with_findings" in result["evidence_draft"]["summary"]
    assert result["evidence_draft"]["data"]["sanitizer"]["error_count"] == 1
    assert claim.status == "open"
    assert claim.evidence == []
    repeated = registry.call("run_claim_probe", args, context=context)
    assert repeated["error_type"] == "LedgerError"
    assert "not interpreted" in repeated["message"]
    finalized = registry.call("finalize_probe_evidence", {
        "event_id": result["event_id"], "supports": "inconclusive",
        "summary": "The report requires attribution to the candidate kernel.",
    }, context=context)
    assert finalized["claim"]["status"] == "inconclusive"
    assert finalized["evidence"]["data"]["sanitizer"]["error_count"] == 1
    assert state.verdict is None


def test_timeout_preserves_partial_sanitizer_log_without_completion(tmp_path, monkeypatch, fake_sanitizer):
    monkeypatch.setenv("FAKE_SANITIZER_REPORT", "========= ERROR SUMMARY: 1 error\n")
    result = build_core_registry().call("run_python_probe", {
        "code": "import time\nprint('started', flush=True)\ntime.sleep(20)",
        "sanitizer": "memcheck", "timeout_s": 1,
    }, context=probe_context(tmp_path))
    assert result["timed_out"] is True
    assert result["exit_code"] is None
    assert "started" in result["stdout"]
    assert result["sanitizer"]["status"] == "timed_out"
    assert result["sanitizer"]["completed"] is False
    assert result["sanitizer"]["error_count"] == 1
