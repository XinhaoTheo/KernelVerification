"""New active cases must not rename or relabel archived evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from benchmark_fn_fp.eval_scripts.case_registry import (
    archived_case_groups, case_directory_name, case_public_dir, case_sort_key,
    resolve_trace_case, validation_cases,
)
from benchmark_fn_fp.eval_scripts.traces import iter_trace_records


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def archive_registry():
    return {"cases": {}, "case_details": {
        "case_103": {"dataset": "real_kernel_challenges", "status": "active",
                     "validation_case_id": "memory_control", "public_dir": "triton_eval_cases/case_103"},
        "archive/input_specific/case_103": {
            "dataset": "real_kernel_challenges", "status": "archived",
            "archive_root": "archive/input_specific", "validation_case_id": "old_103",
            "public_dir": "archive/input_specific/triton_eval_cases/case_103",
        },
        "archive/input_specific/case_105": {
            "dataset": "real_kernel_challenges", "status": "archived",
            "archive_root": "archive/input_specific", "validation_case_id": "old_105",
            "public_dir": "archive/input_specific/triton_eval_cases/case_105",
        },
    }}


def test_archive_scope_selects_the_correct_case_with_the_same_dataset_and_number():
    registry = archive_registry()
    metadata = {"case": "case_103", "dataset": "real_kernel_challenges"}
    assert resolve_trace_case("case_103", metadata, registry) == (
        "case_103", "case_103", "real_kernel_challenges")
    assert resolve_trace_case("case_103", metadata, registry, archive_root="archive/input_specific") == (
        "archive/input_specific/case_103", "case_103", "real_kernel_challenges")
    with pytest.raises(ValueError, match="dataset mismatch"):
        resolve_trace_case("case_103", {**metadata, "dataset": "benchmark_fn_fp"}, registry,
                           archive_root="archive/input_specific")
    with pytest.raises(ValueError, match="absent"):
        resolve_trace_case("case_103", metadata, registry, archive_root="archive/numerical_pilot")


def test_archive_names_stay_numeric_and_do_not_allocate_active_numbers():
    registry = archive_registry()
    assert archived_case_groups(registry["case_details"]) == {
        "archive/input_specific": ["case_103", "case_105"]}
    assert case_directory_name("archive/input_specific/case_103") == "case_103"
    assert sorted(["archive/input_specific/case_105", "case_104", "case_09",
                   "archive/input_specific/case_103"], key=case_sort_key) == [
        "case_09", "case_104", "archive/input_specific/case_103", "archive/input_specific/case_105"]


def test_new_active_numbers_preserve_archived_paths_labels_and_trace_bytes(tmp_path):
    registry = archive_registry()
    write_json(tmp_path / "case_map.json", registry)
    labels = {"memory_control": {"ground_truth": "trust"},
              "old_103": {"ground_truth": "reject"}, "old_105": {"ground_truth": "trust"}}
    write_json(tmp_path / "real_kernel_challenges/private_data/validation_gpu.json", {"cases": labels})
    traces = []
    for prefix, case in (("", "case_103"), ("archive/input_specific", "case_103"),
                         ("archive/input_specific", "case_105")):
        trace = tmp_path / prefix / "traces_glm" / case / "solo/r1"
        write_json(trace / "trace_meta.json", {"case": case, "dataset": "real_kernel_challenges",
                   "arm": "solo", "trial": "r1", "model": "accounts/fireworks/models/glm-5p3"})
        write_json(trace / "run.json", {"history": [], "artifact": {"entry": f"/root/cases/{case}"}})
        traces.append(trace)
    frozen = {path: hashlib.sha256(path.read_bytes()).hexdigest()
              for trace in traces for path in trace.iterdir()}
    archived_labels = {case: value for case, value in validation_cases(tmp_path, "real_kernel_challenges").items()
                       if case.startswith("archive/")}
    paths = {case: case_public_dir(tmp_path, case, detail) for case, detail in registry["case_details"].items()
             if case.startswith("archive/")}
    for number in (105, 106):
        case = f"case_{number}"
        registry["case_details"][case] = {"dataset": "real_kernel_challenges", "status": "active",
                                          "validation_case_id": f"new_{number}"}
        labels[f"new_{number}"] = {"ground_truth": "reject"}
    write_json(tmp_path / "case_map.json", registry)
    write_json(tmp_path / "real_kernel_challenges/private_data/validation_gpu.json", {"cases": labels})
    rows = list(iter_trace_records(tmp_path, include_archived=True))
    assert {row["case"] for row in rows} == {
        "case_103", "archive/input_specific/case_103", "archive/input_specific/case_105"}
    assert [row["case"] for row in iter_trace_records(tmp_path)] == ["case_103"]
    assert {case: value for case, value in validation_cases(tmp_path, "real_kernel_challenges").items()
            if case.startswith("archive/")} == archived_labels
    assert {case: case_public_dir(tmp_path, case, registry["case_details"][case]) for case in paths} == paths
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen} == frozen


def test_legacy_flat_archive_registry_remains_readable():
    registry = {"case_details": {"case_93": {
        "dataset": "correlation_pair", "status": "archived", "archive_root": "archive/input_specific",
        "previous_id": "case_a",
    }}}
    assert resolve_trace_case("case_93", {"case": "case_a", "dataset": "correlation_pair"}, registry,
                              archive_root="archive/input_specific") == (
        "case_93", "case_a", "correlation_pair")


def test_archive_author_paths_select_frozen_files_and_preserve_evidence_keys(tmp_path):
    from benchmark_fn_fp.eval_scripts.single_call_vs_tools_challenges.archive_paths import (
        canonical_case_id, canonical_case_rows, frozen_case_id, frozen_case_rows, public_case_dir,
    )

    registry = archive_registry()
    write_json(tmp_path / "case_map.json", registry)
    collection = tmp_path / "archive/input_specific/real_kernel_challenges"
    frozen = {"old_103": {"ground_truth": "reject"}, "old_105": {"ground_truth": "trust"}}
    key = collection / "private_data/validation_gpu.json"
    write_json(key, {"cases": frozen})
    before = key.read_bytes()
    current = canonical_case_id(collection, "real_kernel_challenges", "case_103")
    assert current == "archive/input_specific/case_103"
    assert canonical_case_id(collection, "real_kernel_challenges", current) == current
    assert public_case_dir(collection, current) == tmp_path / "archive/input_specific/triton_eval_cases/case_103"
    mapped = canonical_case_rows(collection, "real_kernel_challenges", frozen)
    assert mapped[current] == {"ground_truth": "reject"}
    assert frozen_case_id(collection, "real_kernel_challenges", current) == "old_103"
    assert frozen_case_rows(collection, "real_kernel_challenges", mapped) == frozen
    assert key.read_bytes() == before
