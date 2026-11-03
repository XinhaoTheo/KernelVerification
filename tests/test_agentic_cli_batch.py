from __future__ import annotations

import json
from pathlib import Path

import pytest

from verifier.agentic.orchestrator import AgenticOrchestrator, LoopResult, StopReason
from verifier.agentic_run import main as agentic_main


@pytest.fixture(autouse=True)
def clear_round_override(monkeypatch):
    monkeypatch.delenv("AGENTIC_MAX_ROUNDS", raising=False)


def test_agentic_cli_all_dry_run_writes_each_entry(tmp_path, monkeypatch, capsys) -> None:
    write_artifact(tmp_path / "dataset", "toy1")
    write_artifact(tmp_path / "dataset", "toy2")
    monkeypatch.setattr("verifier.agentic_run.build_llm_client",
                        lambda **kwargs: pytest.fail("dry-run built a model client"))

    exit_code = agentic_main(
        [
            "--all",
            "--dataset-dir",
            str(tmp_path / "dataset"),
            "--run-dir",
            str(tmp_path / "runs"),
            "--dry-run",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "entry: toy1" in captured.out
    assert "entry: toy2" in captured.out
    assert (tmp_path / "runs" / "toy1" / "run.json").exists()
    assert (tmp_path / "runs" / "toy2" / "run.json").exists()


def test_agentic_cli_openai_provider_uses_factory(tmp_path, monkeypatch, capsys) -> None:
    write_artifact(tmp_path / "dataset", "toy")
    calls = []

    class FakeLLMClient:
        def call(self, *, system: str, user: str, tools: list[dict] | None = None, max_tokens: int = 4096) -> str:
            return json.dumps({"message": "No claims.", "tool_calls": []})

    def fake_build_llm_client(*, provider=None, model=None):
        calls.append({"provider": provider, "model": model})
        return FakeLLMClient()

    monkeypatch.setattr("verifier.agentic_run.build_llm_client", fake_build_llm_client)

    exit_code = agentic_main(
        [
            "toy",
            "--dataset-dir",
            str(tmp_path / "dataset"),
            "--run-dir",
            str(tmp_path / "run"),
            "--provider",
            "openai",
            "--model",
            "gpt-5",
            "--agent",
            "describer",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert calls == [{"provider": "openai", "model": "gpt-5"}]
    assert "provider: openai" in captured.out


def install_response_client(monkeypatch, responses):
    responses = iter(responses)
    requests = []

    class FakeLLMClient:
        def call(self, *, system, user, tools=None, max_tokens=4096):
            requests.append({"system": system, "user": user, "tools": tools})
            return json.dumps(next(responses))

    monkeypatch.setattr("verifier.agentic_run.build_llm_client", lambda **kwargs: FakeLLMClient())
    return requests


def verdict_response():
    return {"message": "Finished the test review.", "tool_calls": [{
        "tool": "record_verdict",
        "args": {"verdict": "trust", "confidence": 0.9, "decisive_claims": [],
                 "reason": "The test review is complete."},
    }]}


@pytest.mark.parametrize("selection", [[], ["--method", "solo"], ["--agent", "solo"], ["--agents", "solo"]])
def test_solo_selection_can_probe_before_verdict(tmp_path, monkeypatch, selection):
    write_artifact(tmp_path / "dataset", "toy")
    requests = install_response_client(monkeypatch, [
        {"message": "Check the public kernel.", "tool_calls": [{
            "tool": "run_python_probe",
            "args": {"code": 'from kernel import kernel\nimport json\nprint(json.dumps({"result": kernel(2)}))',
                     "use_gpu": False},
        }]},
        verdict_response(),
    ])
    recorded = []
    run_sequential = AgenticOrchestrator.run_agents_sequential

    def record_sequential(self, agents, **kwargs):
        recorded.append(kwargs)
        return run_sequential(self, agents, **kwargs)

    monkeypatch.setattr(AgenticOrchestrator, "run_agents_sequential", record_sequential)
    result = agentic_main(["toy", "--dataset-dir", str(tmp_path / "dataset"),
                          "--run-dir", str(tmp_path / "run"), *selection])
    state = json.loads((tmp_path / "run/run.json").read_text())
    assert result == 0
    assert recorded[0]["max_rounds"] == 10
    assert recorded[0]["force_verdict_on_last_round"] is True
    assert [turn["role"] for turn in state["history"]] == ["orchestrator", "solo", "solo"]
    assert len(requests) == 2
    tools = {tool["name"] for tool in requests[0]["tools"]}
    assert {"record_claim", "run_claim_probe", "finalize_probe_evidence", "record_verdict"} <= tools
    probe = next(event for event in state["tool_events"] if event["tool"] == "run_python_probe")
    assert probe["output"]["json_result"] == {"result": 3}
    assert state["verdict"]["verdict"] == "trust"
    assert "forced_final_round" not in state["verdict"]


@pytest.mark.parametrize("selection", [
    ["--method", "debate"],
    ["--agents", "describer,skeptic,experimenter,judge"],
])
def test_explicit_debate_keeps_roles_and_default_budget(tmp_path, monkeypatch, selection):
    write_artifact(tmp_path / "dataset", "toy")
    install_response_client(monkeypatch, [
        {"message": "The kernel adds one.", "tool_calls": []},
        {"message": "No open claims.", "tool_calls": [{"tool": "record_no_new_claims",
                                                         "args": {"reason": "Test review complete.",
                                                                  "reviewed_claims": []}}]},
        verdict_response(),
    ])
    recorded = []
    run_workflow = AgenticOrchestrator.run_verification_workflow

    def record_workflow(self, agents, **kwargs):
        recorded.append(([agent.role.value for agent in agents], kwargs))
        return run_workflow(self, agents, **kwargs)

    monkeypatch.setattr(AgenticOrchestrator, "run_verification_workflow", record_workflow)
    assert agentic_main(["toy", "--dataset-dir", str(tmp_path / "dataset"),
                         "--run-dir", str(tmp_path / "run"), *selection]) == 0
    roles, options = recorded[0]
    assert roles == ["describer", "skeptic", "experimenter", "judge"]
    assert options["max_debate_rounds"] == 4
    state = json.loads((tmp_path / "run/run.json").read_text())
    assert [turn["role"] for turn in state["history"]] == ["orchestrator", "describer", "skeptic", "judge"]
    assert state["verdict"]["verdict"] == "trust"


@pytest.mark.parametrize("selection,environment,flags,expected", [
    ([], "6", [], 6),
    ([], "invalid", [], 10),
    ([], "0", [], 10),
    ([], "6", ["--max-turns", "2"], 2),
    ([], "6", ["--max-debate-rounds", "3"], 3),
    ([], "6", ["--max-rounds", "5"], 5),
    (["--agent", "describer"], None, [], 1),
    (["--method", "debate"], "7", [], 7),
])
def test_round_overrides_and_legacy_role_budget(tmp_path, monkeypatch, selection, environment, flags, expected):
    write_artifact(tmp_path / "dataset", "toy")
    if environment is not None:
        monkeypatch.setenv("AGENTIC_MAX_ROUNDS", environment)
    else:
        pass
    install_response_client(monkeypatch, [])
    budgets = []

    def record_budget(self, agents, **kwargs):
        budgets.append(kwargs.get("max_rounds", kwargs.get("max_debate_rounds")))
        return LoopResult([], 0, StopReason.MAX_ROUNDS_EXHAUSTED)

    monkeypatch.setattr(AgenticOrchestrator, "run_agents_sequential", record_budget)
    monkeypatch.setattr(AgenticOrchestrator, "run_verification_workflow", record_budget)
    assert agentic_main(["toy", "--dataset-dir", str(tmp_path / "dataset"),
                         "--run-dir", str(tmp_path / "run"), *selection, *flags]) == 0
    assert budgets == [expected]


@pytest.mark.parametrize("flags", [
    ["--method", "solo", "--agent", "solo"],
    ["--method", "debate", "--agents", "solo"],
    ["--agent", "solo", "--agents", "solo"],
    ["--dry-run", "--method", "solo"],
    ["--dry-run", "--agent", "solo"],
    ["--dry-run", "--agents", "solo"],
    ["--agents", ""],
    ["--agents", " , "],
    ["--max-turns", "0"],
])
def test_invalid_selectors_do_not_build_model(monkeypatch, flags):
    monkeypatch.setattr("verifier.agentic_run.build_llm_client",
                        lambda **kwargs: pytest.fail("invalid arguments built a model client"))
    with pytest.raises(SystemExit) as error:
        agentic_main(["toy", *flags])
    assert error.value.code == 2


def write_artifact(dataset_root: Path, name: str) -> None:
    entry_dir = dataset_root / name
    entry_dir.mkdir(parents=True)
    (entry_dir / "meta.json").write_text(
        json.dumps({"name": name, "passed": True, "status": "passed", "rounds": 1})
    )
    (entry_dir / "problem.txt").write_text("Add one to every element.\n")
    (entry_dir / "kernel.py").write_text("def kernel(x):\n    return x + 1\n")
    (entry_dir / "test.py").write_text("def test():\n    pass\n")
