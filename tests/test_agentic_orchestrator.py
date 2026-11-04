from __future__ import annotations

import json
from pathlib import Path

import pytest

from verifier.agentic.debate.workflow import DebateOrchestrator
from verifier.agentic.orchestrator import AgenticOrchestrator, build_context_response
from verifier.agentic.protocol import AgentResponse
from verifier.agentic.state import DescriptionTask, Role, ToolCall
from verifier.agentic_run import main as agentic_main


def test_orchestrator_applies_dry_run_agent_response_and_persists(tmp_path) -> None:
    dataset_root = tmp_path / "dataset"
    write_artifact(dataset_root)
    run_dir = tmp_path / "run"

    orchestrator = AgenticOrchestrator(dataset_dir=dataset_root, run_dir=run_dir)
    outputs = orchestrator.apply_agent_response(
        role=Role.ORCHESTRATOR,
        response=build_context_response("toy"),
    )
    persisted = orchestrator.persist()

    # inspect_kernel_source is absent on purpose: load_artifact already carries
    # the whole file and the prompt numbers it, so preloading both put two copies
    # of the same source in every later prompt. The file list and meta.json are
    # here instead, so an agent never has to spend a turn discovering them.
    assert [item["tool"] for item in outputs] == [
        "load_artifact",
        "inspect_problem",
        "list_artifact_files",
        "read_artifact_file",
    ]
    assert orchestrator.state.entry == "toy"
    assert len(orchestrator.state.history) == 1
    assert len(orchestrator.state.tool_events) == 4
    assert persisted.run_json.exists()
    assert persisted.tool_events_jsonl.exists()
    assert persisted.claims_json.exists()

    run_data = json.loads(persisted.run_json.read_text())
    assert run_data["entry"] == "toy"
    assert run_data["history"][0]["tool_calls"][0]["tool"] == "load_artifact"
    assert "adversarial-precision.md" in run_data["skills"]
    assert "metric-selection.md" in run_data["skills"]
    assert "scope-policy.md" in run_data["skills"]


def test_agentic_run_dry_run_cli_writes_run_json(tmp_path, capsys) -> None:
    dataset_root = tmp_path / "dataset"
    write_artifact(dataset_root)
    run_dir = tmp_path / "cli-run"

    exit_code = agentic_main([
        "toy",
        "--dataset-dir",
        str(dataset_root),
        "--run-dir",
        str(run_dir),
        "--dry-run",
    ])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "tools_executed: 4" in captured.out
    assert (run_dir / "run.json").exists()
    assert (run_dir / "tool_events.jsonl").exists()


class StaticAgent:
    def __init__(self, role, responses):
        self.role = role
        self.responses = list(responses)

    def act(self, *, state, tools):
        _ = state, tools
        if not self.responses:
            raise AssertionError(f"no response left for {self.role}")
        else:
            pass
        return self.responses.pop(0)


@pytest.mark.parametrize("has_task,max_turns", [(False, 3), (True, 0)])
def test_pending_descriptions_do_not_run_without_work_or_turns(tmp_path, has_task, max_turns) -> None:
    orchestrator = DebateOrchestrator(run_dir=tmp_path / "run")
    task = DescriptionTask(
        id="d1", reason_kind="contract_scope", question="Which shapes are allowed?", requested_by=Role.SKEPTIC,
    )
    orchestrator.state.description_tasks = [task] if has_task else []
    describer = StaticAgent(Role.DESCRIBER, [])

    assert orchestrator.run_pending_description_tasks(describer, max_turns=max_turns) == []
    assert orchestrator.state.history == []
    assert orchestrator.state.tool_events == []
    assert orchestrator.state.description_tasks == ([task] if has_task else [])


def test_orchestrator_inserts_describer_for_pending_description_task(tmp_path) -> None:
    orchestrator = DebateOrchestrator(run_dir=tmp_path / "run")
    describer = StaticAgent(
        Role.DESCRIBER,
        [
            AgentResponse(message="Initial description.", tool_calls=[]),
            AgentResponse(
                message="Clarify requested scope.",
                tool_calls=[
                    ToolCall(
                        tool="record_description_update",
                        args={
                            "summary": "The benchmark contract needs test.py evidence.",
                            "task_id": "d1",
                            "scope_notes": ["Do not reject on cases absent from test.py/get_inputs."],
                        },
                    )
                ],
            ),
        ],
    )
    skeptic = StaticAgent(
        Role.SKEPTIC,
        [
            AgentResponse(
                message="Need contract clarification before raising a claim.",
                tool_calls=[
                    ToolCall(
                        tool="request_description",
                        args={
                            "reason_kind": "contract_scope",
                            "question": "Is zero feature size benchmark-covered?",
                            "source_refs": ["test.py"],
                        },
                    )
                ],
            )
        ],
    )

    result = orchestrator.run_agents_sequential([describer, skeptic], max_rounds=1)

    assert result.stop_reason == "max_rounds_exhausted"
    assert [turn.role for turn in orchestrator.state.history] == [Role.DESCRIBER, Role.SKEPTIC, Role.DESCRIBER]
    assert [event.tool for event in orchestrator.state.tool_events] == [
        "request_description",
        "record_description_update",
    ]
    assert orchestrator.state.description_tasks[0].status == "resolved"
    assert orchestrator.state.description_model.scope_notes == [
        "Do not reject on cases absent from test.py/get_inputs."
    ]


def write_artifact(dataset_root: Path) -> None:
    entry_dir = dataset_root / "toy"
    entry_dir.mkdir(parents=True)
    (entry_dir / "meta.json").write_text(
        json.dumps({"name": "toy", "passed": True, "status": "passed", "rounds": 1})
    )
    (entry_dir / "problem.txt").write_text("Add one to every element.\n")
    (entry_dir / "kernel.py").write_text("def kernel(x):\n    return x + 1\n")
    (entry_dir / "test.py").write_text("def test():\n    pass\n")
