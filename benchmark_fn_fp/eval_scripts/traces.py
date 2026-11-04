"""Lossless trace storage; every trial has its own directory.

GLM runs share traces_glm/<case>/<arm>/<trial>/. Metadata preserves exact
model IDs and datasets. Existing flat traces remain readable; writes never
replace differing files from an earlier run.
"""
from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import re
from pathlib import Path, PurePosixPath
import tarfile
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BENCHMARK_DIR = REPO_ROOT / "benchmark_fn_fp"
TRACES_GLOB = "traces_*"


def new_trial_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    return f"{timestamp}_{uuid4().hex}"


def next_trial_id(case_ids: list[str], arms: list[str], *, traces_dir: str) -> str:
    """Choose the next numeric batch label; reserve_trace remains the collision guard."""
    highest = 0
    for case_id in case_ids:
        for arm in arms:
            parent = trace_path(case_id, arm, traces_dir=traces_dir, trial="r1").parent
            if not parent.is_dir():
                continue
            else:
                pass
            for child in parent.iterdir():
                match = re.fullmatch(r"r([1-9][0-9]*)", child.name)
                if child.is_dir() and match:
                    highest = max(highest, int(match.group(1)))
                else:
                    pass
    return f"r{highest + 1}"


def experiment_trial_id(requested_trial: str | None = None) -> str:
    """Keep a batch identity in metadata independent of its numeric directory."""
    if requested_trial and not re.fullmatch(r"r[1-9][0-9]*", requested_trial):
        return requested_trial
    else:
        pass
    return new_trial_id()


def relative(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a relative trace path: {value!r}")
    else:
        pass
    return path


def traces_root(traces_dir: str) -> Path:
    return BENCHMARK_DIR / relative(traces_dir)


def all_traces_roots() -> list[Path]:
    return sorted(p for p in BENCHMARK_DIR.glob(TRACES_GLOB) if p.is_dir() and not p.is_symlink())


def trace_path(case_id: str, arm: str, *, traces_dir: str, trial: str) -> Path:
    for part in (case_id, arm, trial):
        if len(relative(part).parts) != 1:
            raise ValueError(f"Trace identity components must be single names: {part!r}")
        else:
            pass
    return traces_root(traces_dir) / case_id / arm / trial


def update_trace_metadata(dest: Path, **updates: Any) -> None:
    path = dest / "trace_meta.json"
    metadata = json.loads(path.read_text()) if path.exists() else {}
    metadata.update(updates)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def reserve_trace(case_id: str, arm: str, *, traces_dir: str, trial: str,
                  metadata: dict[str, Any] | None = None) -> Path:
    try:
        from .models import pricing_snapshot
    except ImportError:
        from models import pricing_snapshot
    metadata = dict(metadata or {})
    if traces_dir == "traces_glm":
        metadata.setdefault("original_trial", experiment_trial_id(trial))
    else:
        pass
    if metadata.get("model") and "pricing_snapshot" not in metadata:
        metadata["pricing_snapshot"] = pricing_snapshot(metadata["model"])
    else:
        pass
    dest = trace_path(case_id, arm, traces_dir=traces_dir, trial=trial)
    dest.mkdir(parents=True, exist_ok=False)
    update_trace_metadata(dest, **{"schema_version": 2, "case": case_id, "arm": arm,
        "trial": trial, "dataset": "benchmark_fn_fp", "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(), **metadata})
    return dest


def pack_run_dir(run_dir: Path) -> bytes | None:
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return None
    else:
        pass
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w:gz") as tar:
        tar.add(str(run_dir), arcname=".")
    return blob.getvalue()


def write_trace(case_id: str, arm: str, *, traces_dir: str, tar: bytes | None = None,
                files: dict[str, str] | None = None, trial: str | None = None,
                metadata: dict[str, Any] | None = None) -> Path:
    """Save a whole run, including raw LLM calls and all probe files.

    A caller may reserve the trial before the paid call, then append its results.
    Identical files are idempotent; differing files raise instead of overwriting.
    Archive paths and all collisions are checked before any payload is written.
    """
    auto_allocated = not trial
    trial = trial or (next_trial_id([case_id], [arm], traces_dir=traces_dir)
                      if traces_dir == "traces_glm" else new_trial_id())
    dest = trace_path(case_id, arm, traces_dir=traces_dir, trial=trial)
    payload: dict[Path, bytes] = {}
    if tar:
        with tarfile.open(fileobj=io.BytesIO(tar), mode="r:gz") as archive:
            for member in archive.getmembers():
                rel = PurePosixPath(member.name)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe trace archive member: {member.name}")
                else:
                    pass
                if member.isdir():
                    continue
                else:
                    pass
                if not member.isfile():
                    raise ValueError(f"Non-regular trace archive member: {member.name}")
                else:
                    pass
                key = Path(*rel.parts)
                if not key.parts:
                    raise ValueError("Archive file cannot name the trace directory")
                else:
                    pass
                data = archive.extractfile(member).read()
                if key in payload and payload[key] != data:
                    raise ValueError(f"Conflicting archive members: {key}")
                else:
                    pass
                payload[key] = data
    else:
        pass
    for name, value in (files or {}).items():
        key = relative(name)
        data = (value or "").encode("utf-8")
        if key in payload and payload[key] != data:
            raise ValueError(f"Conflicting trace payload: {key}")
        else:
            pass
        payload[key] = data
    if Path("trace_meta.json") in payload:
        raise ValueError("Trace metadata is managed separately from payload files")
    else:
        pass
    for name in payload:
        if any(parent in payload for parent in name.parents):
            raise ValueError(f"A trace file is also used as a directory: {name}")
        else:
            pass
    for name, value in payload.items():
        path = dest / name
        for parent in (path, *path.parents):
            if parent.is_symlink():
                raise FileExistsError(f"Refusing a symlink in trace destination: {parent}")
            else:
                pass
            if parent == dest:
                break
            else:
                pass
            if parent != path and parent.exists() and not parent.is_dir():
                raise FileExistsError(f"Trace parent is not a directory: {parent}")
            else:
                pass
        if path.exists() and path.read_bytes() != value:
            raise FileExistsError(f"Refusing to overwrite trace: {path}")
        else:
            pass
    # A concurrently allocated numeric trial must fail before any payload write.
    # Only an explicit trial may append to a directory reserved by the caller.
    dest.mkdir(parents=True, exist_ok=not auto_allocated)
    for name, value in payload.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(value)
        else:
            pass
    metadata = dict(metadata or {})
    if traces_dir == "traces_glm" and not (dest / "trace_meta.json").exists():
        metadata.setdefault("original_trial", experiment_trial_id(trial))
    else:
        pass
    update_trace_metadata(dest, **{"schema_version": 2, "case": case_id, "arm": arm,
        "trial": trial, **metadata})
    return dest


def write_json(case_id: str, arm: str, name: str, payload: Any, *, traces_dir: str,
               trial: str | None = None) -> Path:
    dest = write_trace(case_id, arm, traces_dir=traces_dir, trial=trial,
        files={name: json.dumps(payload, indent=2, ensure_ascii=False, default=str)})
    return dest / name


def single_call_readable_files(*, system: str, user: str, response: str,
                               thinking: str = "", usage: dict | None = None) -> dict[str, str]:
    """Human transcript plus verdict view; raw response remains authoritative."""
    try:
        verdict = json.loads(response)
        if not isinstance(verdict, dict):
            verdict = {"verdict": None, "status": "invalid_response"}
        else:
            pass
    except ValueError:
        verdict = {"verdict": None, "status": "no_final_verdict"}
    return {"response_thinking.txt": thinking,
        "verdict.json": json.dumps(verdict, indent=2, ensure_ascii=False),
        "transcript.md": "\n\n".join(["# Single-call trace", "## System prompt", system,
            "## User prompt", user, "## Provider reasoning (verbatim)", thinking or "(not supplied)",
            "## Final response (verbatim)", response or "(no final text)",
            "## Verdict", json.dumps(verdict, indent=2, ensure_ascii=False),
            "## Usage and stop reason", json.dumps(usage or {}, indent=2, ensure_ascii=False)]) + "\n"}


def experiment_trial(record: dict) -> str:
    """Return the experiment batch, independent of its local rN directory name."""
    metadata = record.get("metadata") or {}
    return (record.get("original_trial") or metadata.get("original_trial")
            or record.get("trial") or metadata.get("trial") or "legacy")


def trace_selection_key(record: dict, metadata: dict | None = None) -> tuple[str, str]:
    """Preserve chronological selection, including the pre-migration tie break."""
    metadata = metadata if metadata is not None else record.get("metadata") or {}
    saved = record.get("selection_sort_key") or metadata.get("selection_sort_key")
    if isinstance(saved, (list, tuple)) and len(saved) == 2:
        return str(saved[0] or ""), str(saved[1])
    else:
        pass
    return (str(metadata.get("created_at") or record.get("created_at") or ""),
            str(record.get("original_trace_path") or metadata.get("original_trace_path")
                or record["path"]))


def trial_sort_key(trial: str) -> tuple[int, int | str]:
    """Sort canonical r1, r2, ... numerically; retain legacy readability."""
    return (0, int(trial[1:])) if trial.startswith("r") and trial[1:].isdigit() else (1, trial)


def iter_trace_records(benchmark_dir: Path | None = None, *, include_archived: bool = False):
    """Read active cases by default; archived storage is an explicit opt-in."""
    try:
        from .models import PROFILES
        from .case_registry import (archived_case_groups, case_aliases, is_active_case,
                                    load_registry, resolve_trace_case)
    except ImportError:
        from models import PROFILES
        from case_registry import (archived_case_groups, case_aliases, is_active_case,
                                   load_registry, resolve_trace_case)
    benchmark = Path(benchmark_dir) if benchmark_dir is not None else BENCHMARK_DIR
    registry = load_registry(benchmark)
    legacy_models = {"traces_glm": "z-ai/glm-5.3-flash",
                     "traces_glm_fireworks": "accounts/fireworks/models/glm-5p3",
                     "traces_opus5": "claude-opus-5"}
    roots = set(benchmark.glob(TRACES_GLOB))
    if include_archived:
        archive_roots = {benchmark / path for path in archived_case_groups(registry.get("case_details", {}))}
        # Also read older archived trees that predate archive_root registry fields.
        archive_roots.update(path for path in (benchmark / "archive").glob("*") if path.is_dir())
        for archive in archive_roots:
            roots.update(archive.glob(TRACES_GLOB))
    else:
        pass
    for root in sorted(roots):
        if not root.is_dir() or root.is_symlink():
            continue
        else:
            pass
        candidates = {p.parent for name in ("run.json", "usage.json", "trace_meta.json")
                      for p in root.rglob(name)}
        for directory in sorted(candidates):
            # The archive scope prevents old case numbers from selecting new active cases.
            parts = (root.name, *directory.relative_to(root).parts)
            indexes = [i for i, part in enumerate(parts) if part in ("solo", "debate", "single_call")]
            if not indexes:
                continue
            else:
                pass
            arm_index = indexes[0]
            if arm_index < 2 or len(parts) > arm_index + 2:
                continue  # nested API/probe files are not separate trials
            else:
                pass
            if len(parts)>arm_index+1 and parts[arm_index+1] in {"probes", "llm_calls"}:
                continue
            else:
                pass
            meta_path = directory / "trace_meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            model = meta.get("model")
            if not model:
                # Only historical layouts identify a provider without metadata.
                if root.name == "traces_glm" and len(parts) > 1 and parts[1] in {"fireworks", "openrouter"}:
                    model = {"fireworks": "accounts/fireworks/models/glm-5p3",
                             "openrouter": "z-ai/glm-5.3-flash"}[parts[1]]
                elif len(parts) == arm_index + 1:
                    model = legacy_models.get(root.name)
                else:
                    pass
            else:
                pass
            if not model:
                logical_path = benchmark / Path(*parts)
                matches = [p for p in PROFILES.values()
                           if logical_path.is_relative_to(benchmark / p.traces_dir)]
                # A shared family path alone cannot choose an API model or price.
                model = matches[0].model if len(matches) == 1 else None
            else:
                pass
            profile = PROFILES.get(model)
            archive_root = root.parent.relative_to(benchmark).as_posix() if root.parent != benchmark else None
            case, original_case, dataset = resolve_trace_case(parts[arm_index-1], meta, registry,
                                                               archive_root=archive_root)
            if not include_archived and not is_active_case(registry.get("case_details", {}).get(case, {})):
                continue
            else:
                pass
            leaf_trial = parts[arm_index+1] if len(parts)>arm_index+1 else "legacy"
            trial = leaf_trial if leaf_trial.startswith("r") and leaf_trial[1:].isdigit() else meta.get("trial", leaf_trial)
            yield {"path": directory, "metadata": meta,
                "case": case, "original_case": original_case,
                "case_aliases": sorted(case_aliases(case, registry.get("case_details", {}).get(case, {}))),
                "arm": meta.get("arm", parts[arm_index]),
                "trial": trial,
                "original_trial": meta.get("original_trial") or meta.get("trial") or leaf_trial,
                "original_trace_path": meta.get("original_trace_path"),
                "selection_sort_key": meta.get("selection_sort_key"),
                "dataset": dataset, "model": model,
                "provider": meta.get("provider", profile.provider if profile else None)}
