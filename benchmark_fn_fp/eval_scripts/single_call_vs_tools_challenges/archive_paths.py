"""Paths for the retired input-specific authoring and reporting programs."""
from pathlib import Path
import os


BENCHMARK = Path(__file__).resolve().parents[2]
ARCHIVE = BENCHMARK / "archive" / "input_specific"
COLLECTIONS = {"single_call_vs_tools_challenges", "solo_vs_debate_challenges"}


def archived_collection(root):
    """Redirect old project defaults; preserve explicit external test fixtures."""
    root = Path(root)
    if root.name in COLLECTIONS and root.parent.resolve() == BENCHMARK:
        return ARCHIVE / root.name
    else:
        pass
    return root


def benchmark_root(collection):
    """Reports use the central registry even when their data are archived."""
    root = Path(collection)
    if root.parent.name == "input_specific" and root.parent.parent.name == "archive":
        return root.parents[2]
    else:
        pass
    return root.parent


def trace_link(collection, path, filename):
    return Path(os.path.relpath(Path(path) / filename, collection)).as_posix()


def canonical_case_id(collection, dataset, case):
    """A numeric archive selection must not resolve to a later active case."""
    from benchmark_fn_fp.eval_scripts.case_registry import (
        canonical_dataset, case_archive_root, case_directory_name, load_registry,
    )

    benchmark = benchmark_root(collection)
    details = load_registry(benchmark).get("case_details", {})
    if not details:
        return case
    else:
        pass
    scope = Path(collection).parent.relative_to(benchmark).as_posix()
    scope = None if scope == "." else scope
    candidates = [name for name, detail in details.items()
                  if detail["dataset"] == canonical_dataset(dataset)
                  and case_archive_root(detail) == scope
                  and (name == case or case_directory_name(name) == case)]
    if len(candidates) != 1:
        raise ValueError(f"Unregistered or ambiguous case in archive scope: {case}/{dataset}")
    else:
        pass
    return candidates[0]


def public_case_dir(collection, case):
    """Registered public paths separate archive identities from directory names."""
    from benchmark_fn_fp.eval_scripts.case_registry import case_public_dir, load_registry

    benchmark = benchmark_root(collection)
    details = load_registry(benchmark).get("case_details", {})
    if details:
        return case_public_dir(benchmark, case, details[case])
    else:
        return Path(collection).parent / "triton_eval_cases" / Path(case).name


def canonical_case_rows(collection, dataset, rows):
    """Read historical answer keys through the registry without rewriting them."""
    from benchmark_fn_fp.eval_scripts.case_registry import load_registry, remap_validation_cases

    registry = load_registry(benchmark_root(collection))
    mapped = remap_validation_cases(rows, dataset, registry)
    if len(mapped) != len(rows):
        raise ValueError(f"Unresolved or ambiguous frozen case IDs for {dataset}")
    else:
        pass
    return mapped


def frozen_case_id(collection, dataset, case):
    """Keep names of frozen JSON keys and NPZ files separate from public paths."""
    from benchmark_fn_fp.eval_scripts.case_registry import canonical_dataset, load_registry

    details = load_registry(benchmark_root(collection)).get("case_details", {})
    if not details:
        return case
    else:
        pass
    detail = details.get(case, {})
    if detail.get("dataset") != canonical_dataset(dataset):
        raise ValueError(f"Unregistered case or dataset mismatch: {case}/{dataset}")
    else:
        pass
    return detail.get("validation_case_id", case)


def frozen_case_rows(collection, dataset, rows):
    """Serialize new validation rows under the exact registered evidence keys."""
    output = {frozen_case_id(collection, dataset, case): row for case, row in rows.items()}
    if len(output) != len(rows):
        raise ValueError(f"Ambiguous frozen case ownership for {dataset}")
    else:
        pass
    return output
