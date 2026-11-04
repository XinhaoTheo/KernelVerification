"""Resolve historical source names to the single registered numeric case ID."""
import json
from pathlib import Path


def source_case_path(root, source_name):
    registry = Path(__file__).resolve().parents[2] / "case_map.json"
    details = json.loads(registry.read_text())["case_details"]
    matches = [case for case, row in details.items()
               if row["dataset"] == "benchmark_fn_fp"
               and source_name in {case, row.get("source_name")}]
    if len(matches) != 1:
        raise ValueError(
            f"Source {source_name!r} is unregistered or retired; register a new "
            "active case ID before generating it. Retired IDs must not be reused."
        )
    else:
        pass
    case = matches[0]
    if details[case].get("status", "active") != "active" or case.startswith("archive/"):
        raise ValueError(
            f"Source {source_name!r} is archived; frozen cases cannot be regenerated. "
            "Register a new active case ID for a new implementation."
        )
    else:
        pass
    return Path(root) / case
