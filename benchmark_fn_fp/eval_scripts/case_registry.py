"""Canonical numeric identities without rewriting historical experiment bytes."""
from __future__ import annotations

import json
from pathlib import Path
import re

DATASET_DIRECTORIES = {
    "correlation_pair": "single_call_vs_tools_challenges",
    "numerical_challenges": "single_call_vs_tools_challenges",
    "evidence_challenges": "solo_vs_debate_challenges",
    "numerical_pilot": "archive/numerical_pilot",
}
COLLECTION_DATASETS = {
    "single_call_vs_tools_challenges": ("correlation_pair", "numerical_challenges"),
    "solo_vs_debate_challenges": ("evidence_challenges",),
}


def canonical_dataset(dataset: str) -> str:
    """Keep trace identities stable while accepting readable directory names."""
    return {"single_call_vs_tools_challenges": "numerical_challenges",
            "solo_vs_debate_challenges": "evidence_challenges"}.get(dataset, dataset)


def dataset_members(dataset: str) -> tuple[str, ...]:
    """A user-facing collection can contain several historical experiment sources."""
    return COLLECTION_DATASETS.get(dataset, (canonical_dataset(dataset),))


def case_collection(detail: dict) -> str:
    dataset = detail["dataset"]
    return detail.get("collection") or next(
        (name for name, members in COLLECTION_DATASETS.items() if dataset in members), dataset)


def is_active_case(detail: dict) -> bool:
    return detail.get("status", "active") == "active"


def case_archive_root(detail: dict) -> str | None:
    """Locate historical storage without changing the case's dataset identity."""
    if is_active_case(detail):
        return None
    else:
        pass
    return detail.get("archive_root") or (
        "archive/numerical_pilot" if detail.get("dataset") == "numerical_pilot" else None)


def archived_case_groups(details: dict) -> dict[str, list[str]]:
    groups = {}
    for case, detail in sorted(details.items(), key=lambda item: case_sort_key(item[0])):
        if not is_active_case(detail):
            groups.setdefault(case_archive_root(detail) or "archive", []).append(case_directory_name(case))
        else:
            pass
    return groups


def case_directory_name(case: str) -> str:
    """Archive keys include storage scope so active numbers can grow independently."""
    return Path(case).name


def case_public_dir(benchmark: Path, case: str, detail: dict | None = None) -> Path:
    """Resolve current or archived public files from their registered location."""
    benchmark = Path(benchmark)
    if detail is None:
        detail = load_registry(benchmark).get("case_details", {}).get(case, {})
    else:
        pass
    public = detail.get("public_dir")
    if public:
        return benchmark / str(public).removeprefix("benchmark_fn_fp/")
    else:
        pass
    if detail.get("dataset") == "numerical_pilot":
        return dataset_root(benchmark, "numerical_pilot") / "eval_cases" / case_directory_name(case)
    else:
        pass
    return benchmark / "triton_eval_cases" / case


def dataset_root(benchmark: Path, dataset: str) -> Path:
    identity = canonical_dataset(dataset)
    root = Path(benchmark) / DATASET_DIRECTORIES.get(identity, identity)
    legacy = Path(benchmark) / identity
    # Historical checkouts and test fixtures can still use their original layout.
    if not root.exists() and legacy.exists():
        return legacy
    else:
        pass
    archived = Path(benchmark) / "archive/input_specific" / root.name
    return archived if not root.exists() and archived.exists() else root


def case_sort_key(name: str):
    match = re.fullmatch(r"case_(\d+)", name)
    if match:
        return (0, int(match.group(1)))
    else:
        pass
    archived = re.fullmatch(r"(archive/[^/]+)/case_(\d+)", name)
    return (1, archived.group(1), int(archived.group(2))) if archived else (1, name)


def load_registry(benchmark: Path) -> dict:
    path = Path(benchmark) / "case_map.json"
    return json.loads(path.read_text()) if path.exists() else {}


def case_aliases(case: str, detail: dict) -> set[str]:
    """Authenticate old identifiers without changing historical trace payloads."""
    return {name for name in (case, case_directory_name(case), detail.get("previous_id"), detail.get("source_name"),
                              *detail.get("aliases", [])) if isinstance(name, str)}


def remap_validation_cases(cases: dict, dataset: str, registry: dict) -> dict:
    """Read frozen validation IDs through the current, dataset-scoped registry.

    A validation file is historical evidence. Its case keys need not match the
    current directory names. Each migrated registry row identifies the exact
    historical key; numeric coincidences in another dataset are never aliases.
    """
    details = registry.get("case_details", {})
    if not details:
        return dict(cases)
    else:
        pass
    dataset = canonical_dataset(dataset)
    return {case: cases[detail.get("validation_case_id", case)]
            for case, detail in details.items()
            if detail["dataset"] == dataset
            and detail.get("validation_case_id", case) in cases}


def validation_cases(benchmark: Path, dataset: str, *, registry: dict | None = None) -> dict:
    """Return frozen evidence under current IDs while preserving its file bytes."""
    registry = load_registry(benchmark) if registry is None else registry
    payload = json.loads(validation_path(benchmark, dataset).read_text())
    return remap_validation_cases(payload["cases"], dataset, registry)


def validation_path(benchmark: Path, dataset: str) -> Path:
    dataset = canonical_dataset(dataset)
    root = dataset_root(benchmark, dataset)
    if dataset == "correlation_pair" and root.name != "correlation_pair":
        private = root / "private_data/correlation_pair/validation_gpu.json"
        if private.exists() or not (Path(benchmark) / "correlation_pair").exists():
            return private
        else:
            pass
        # Historical fixtures may still retain a separate pair beside the group.
        root = Path(benchmark) / "correlation_pair"
    else:
        pass
    if dataset == "numerical_pilot":
        # The pilot's answer key already contains its T4 measurements and
        # frozen public-file hashes; no new GPU result is implied by this route.
        return root / "answer_key.json"
    else:
        pass
    if dataset in {"correlation_pair", "numerical_challenges", "evidence_challenges", "real_kernel_challenges"}:
        private = root / "private_data" / "validation_gpu.json"
        if private.exists():
            return private
        else:
            pass
    else:
        pass
    # Read-only compatibility for old checkouts and isolated legacy fixtures.
    return root / "validation_gpu.json"


def resolve_trace_case(path_case: str, metadata: dict, registry: dict, *,
                       archive_root: str | None = None) -> tuple[str, str, str]:
    """The directory determines identity; registered aliases authenticate old metadata.

    Metadata and API transcripts are immutable historical artifacts. In migrated
    trees their old IDs remain valid aliases only for the registered dataset.
    Unregistered old fixtures preserve the former reader behavior.
    """
    original = metadata.get("case", path_case)
    dataset = metadata.get("dataset", "benchmark_fn_fp")
    details = registry.get("case_details", {})
    if not details:
        return original, original, dataset
    else:
        pass
    canonical = f"{archive_root}/{case_directory_name(path_case)}" if archive_root else path_case
    detail = details.get(canonical)
    if detail is None and archive_root:
        legacy = details.get(path_case)
        if legacy is not None and case_archive_root(legacy) == archive_root:
            canonical, detail = path_case, legacy
        else:
            pass
    else:
        pass
    if detail is None:
        matches = [(name, row) for name, row in details.items()
                   if path_case in case_aliases(name, row) and row.get("dataset") == dataset
                   and case_archive_root(row) == archive_root]
        if len(matches) == 1:
            canonical, detail = matches[0]
        elif path_case in registry.get("retired_ids", []):
            if original != path_case:
                raise ValueError(f"Retired trace case mismatch: {path_case} / {original}")
            else:
                pass
            return path_case, original, dataset
        else:
            raise ValueError(f"Trace case is absent from case_map.json: {path_case} ({dataset})")
    else:
        pass
    if archive_root is not None and case_archive_root(detail) != archive_root:
        raise ValueError(f"Trace archive mismatch for {canonical}: {archive_root}")
    else:
        pass
    expected_dataset = detail["dataset"]
    if "dataset" in metadata and dataset != expected_dataset:
        raise ValueError(f"Trace dataset mismatch for {canonical}: {dataset} != {expected_dataset}")
    else:
        pass
    aliases = case_aliases(canonical, detail)
    if original not in aliases:
        raise ValueError(f"Trace case mismatch for {canonical}: historical metadata names {original}")
    else:
        pass
    return canonical, original, expected_dataset
