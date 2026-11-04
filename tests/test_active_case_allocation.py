"""Adding active cases must preserve archive identities and recorded bytes."""
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def builder():
    source = Path(__file__).resolve().parents[1] / "benchmark_fn_fp/generation/generators/build_eval_cases.py"
    spec = importlib.util.spec_from_file_location("active_case_builder", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def qualified_registry():
    details = {f"case_{number:02}": {"dataset": "real_kernel_challenges"}
               for number in range(1, 105)}
    details.update({f"archive/input_specific/case_{number}": {
        "dataset": "numerical_challenges", "status": "archived",
        "archive_root": "archive/input_specific",
        "public_dir": f"archive/input_specific/triton_eval_cases/case_{number}"}
        for number in range(103, 175)})
    return {"cases": {}, "case_details": details, "retired_ids": [],
            "next_case_number": 175, "next_active_case_number": 105}


@pytest.mark.parametrize("explicit_active_counter", [True, False])
def test_qualified_archives_do_not_raise_the_active_counter(builder, explicit_active_counter):
    registry = qualified_registry()
    if not explicit_active_counter:
        del registry["next_active_case_number"]
    else:
        pass
    before = json.dumps(registry, sort_keys=True)
    assert builder.next_case_number(registry) == 105
    assert json.dumps(registry, sort_keys=True) == before


def test_legacy_flat_archive_key_stays_reserved(builder):
    registry = {"cases": {"case_01": "case_01"}, "case_details": {
        "case_104": {"dataset": "real_kernel_challenges"},
        "case_174": {"dataset": "numerical_pilot", "status": "archived"}},
        "next_case_number": 175}
    assert builder.next_case_number(registry) == 175


def test_retired_active_id_is_not_reused(builder):
    registry = qualified_registry()
    registry["retired_ids"] = ["case_105"]
    assert builder.next_case_number(registry) == 106


def test_append_case_105_preserves_archive_entries_and_bytes(builder, tmp_path, monkeypatch):
    root = tmp_path / "benchmark_fn_fp"
    source = root / "triton"
    output = root / "triton_eval_cases"
    mapping = root / "case_map.json"
    for attribute, value in {"REPO": tmp_path, "SOURCE_DIR": source,
                             "EVAL_DIR": output, "MAP_PATH": mapping}.items():
        monkeypatch.setattr(builder, attribute, value)
    registry = qualified_registry()
    registry["cases"] = {"case_01": "case_01"}
    registry["case_details"]["case_01"] = {
        "dataset": "benchmark_fn_fp", "source_name": "existing_source",
        "public_dir": "triton_eval_cases/case_01", "answer_dir": "triton/case_01"}
    archived = {name: detail.copy() for name, detail in registry["case_details"].items()
                if name.startswith("archive/")}
    for name, detail in archived.items():
        directory = root / detail["public_dir"]
        directory.mkdir(parents=True)
        (directory / "kernel.py").write_bytes(b"historical source\x00" + name.encode())
        trace = root / detail["archive_root"] / "traces_glm" / Path(name).name / "solo/r1"
        trace.mkdir(parents=True)
        (trace / "response.json").write_bytes(b'{"historical_id":"' + name.encode() + b'"}\n')
    before = {path.relative_to(root): path.read_bytes()
              for path in (root / "archive").rglob("*") if path.is_file()}
    for folder, original, value in (("case_01", "existing_source", 1),
                                    ("new_source", "new_source", 2)):
        directory = source / folder
        directory.mkdir(parents=True)
        (directory / "meta.json").write_text(json.dumps({"name": original, "kernel_family": "constant"}))
        (directory / "kernel.py").write_text(f'"""Triton kernel under test: {original}."""\n\ndef run(): return {value}\n')
        (directory / "problem.txt").write_text(f"Return {value}.\n")
    mapping.write_text(json.dumps(registry))

    assert builder.main() == 0

    updated = json.loads(mapping.read_text())
    assert updated["cases"] == {"case_01": "case_01", "case_105": "case_105"}
    assert updated["next_active_case_number"] == updated["next_case_number"] == 106
    assert updated["case_details"]["case_105"]["source_name"] == "new_source"
    assert {name: updated["case_details"][name] for name in archived} == archived
    assert {path.relative_to(root): path.read_bytes()
            for path in (root / "archive").rglob("*") if path.is_file()} == before
    assert (output / "case_105/kernel.py").read_text() == "def run(): return 2\n"
    assert (source / "case_105/meta.json").is_file()
    assert not (source / "new_source").exists()


@pytest.fixture
def case_paths(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "benchmark_fn_fp/generation/generators/_case_paths.py"
    spec = importlib.util.spec_from_file_location("active_source_paths", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "generation/generators/_case_paths.py"))
    return module


@pytest.mark.parametrize("source_name", ["case_01", "fn2_vllm_rejection_sampler_missing_clip"])
def test_original_builder_keeps_active_source_paths(case_paths, tmp_path, source_name):
    registry = {"case_details": {"case_01": {"dataset": "benchmark_fn_fp",
                "source_name": "fn2_vllm_rejection_sampler_missing_clip"}}}
    (tmp_path / "case_map.json").write_text(json.dumps(registry))
    assert case_paths.source_case_path(tmp_path / "triton", source_name) == tmp_path / "triton/case_01"


@pytest.mark.parametrize("archive_key", ["archive/input_specific/case_103", "case_103"])
def test_original_builder_refuses_archived_sources(case_paths, tmp_path, archive_key):
    registry = {"case_details": {archive_key: {"dataset": "benchmark_fn_fp",
                "source_name": "fn22_fp32_atomic_bitwise", "status": "archived"}}}
    (tmp_path / "case_map.json").write_text(json.dumps(registry))
    archived = tmp_path / "archive/input_specific/triton/case_103/kernel.py"
    archived.parent.mkdir(parents=True)
    archived.write_bytes(b"frozen kernel bytes\n")
    with pytest.raises(ValueError, match="archived; frozen cases cannot be regenerated"):
        case_paths.source_case_path(tmp_path / "triton", "fn22_fp32_atomic_bitwise")
    assert archived.read_bytes() == b"frozen kernel bytes\n"
    assert not (tmp_path / "triton").exists()
