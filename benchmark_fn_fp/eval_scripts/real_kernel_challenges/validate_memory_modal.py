"""Keep diagnostic qualification separate from model evaluation and case registration."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import modal


SANITIZER_VERSION = "12.8.93"
SANITIZER_URL = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_sanitizer_api/linux-x86_64/cuda_sanitizer_api-linux-x86_64-12.8.93-archive.tar.xz"
SANITIZER_SHA256 = "ae3574f052c0e06c95305962668eb1fe6ab571dfbb58b305fdb14d523bb1b240"
HERE = Path(__file__).resolve().parent
app = modal.App("kv-memory-pair-qualification")


def install_sanitizer():
    import io
    import tarfile
    import urllib.request

    payload = urllib.request.urlopen(SANITIZER_URL, timeout=120).read()
    if hashlib.sha256(payload).hexdigest() != SANITIZER_SHA256:
        raise ValueError("Compute Sanitizer archive hash mismatch")
    else:
        pass
    root = Path("/opt/kv-sanitizer")
    root.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:xz") as archive:
        archive.extractall(root, filter="data")
    binary = root / f"cuda_sanitizer_api-linux-x86_64-{SANITIZER_VERSION}-archive/compute-sanitizer/compute-sanitizer"
    Path("/usr/local/bin/compute-sanitizer").symlink_to(binary)


image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", "triton==3.4.0", "numpy==1.26.4")
         .run_function(install_sanitizer))


@app.function(image=image, gpu="T4", timeout=1800, max_containers=1,
              single_use_containers=True)
def qualify(helper_source: str) -> dict:
    import platform
    import tempfile
    import torch
    import triton
    import numpy as np

    started = time.monotonic()
    version = subprocess.run(["compute-sanitizer", "--version"], capture_output=True,
                             text=True, check=True)
    result = {
        "environment": {"gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__, "triton": triton.__version__,
            "numpy": np.__version__, "python": platform.python_version(),
            "sanitizer": version.stdout + version.stderr},
        "sanitizer_archive": {"url": SANITIZER_URL, "sha256": SANITIZER_SHA256},
        "helper_source": helper_source,
        "helper_sha256": hashlib.sha256(helper_source.encode()).hexdigest(),
        "draft_only": True, "model_calls": 0,
    }
    with tempfile.TemporaryDirectory(prefix="kv-memory-pair-") as tmp:
        root = Path(tmp)
        helper = root / "memory_pair.py"
        helper.write_text(helper_source)
        spec = importlib.util.spec_from_file_location("memory_qualification", helper)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        draft_ids = ("initialized", "skipped_store")
        sources = module.build_sources(draft_ids)
        result["sources"] = sources
        result["source_sha256"] = {
            name: {filename: hashlib.sha256(text.encode()).hexdigest()
                   for filename, text in files.items()}
            for name, files in sources.items()
        }
        for name, files in sources.items():
            case = root / name
            case.mkdir()
            for filename, text in files.items():
                (case / filename).write_text(text)
        try:
            result["validation"] = module.validate(root, case_ids=draft_ids)
        except Exception:
            result["validation"] = {"qualification_passed": False,
                                    "error": traceback.format_exc()}
    result["duration_s"] = time.monotonic() - started
    return result


@app.local_entrypoint()
def main():
    helper = HERE / "memory_pair.py"
    source = helper.read_text()
    runner_source = Path(__file__).read_text()
    result = qualify.remote(source)
    result["runner_source"] = runner_source
    result["runner_sha256"] = hashlib.sha256(runner_source.encode()).hexdigest()
    result["recorded_at"] = datetime.now(timezone.utc).isoformat()
    directory = HERE.parents[1] / "real_kernel_challenges/private_data/qualification"
    directory.mkdir(parents=True, exist_ok=True)
    number = 1
    while (directory / f"memory_pair_r{number}.json").exists():
        number += 1
    destination = directory / f"memory_pair_r{number}.json"
    with destination.open("x") as output:
        json.dump(result, output, indent=2, ensure_ascii=False)
        output.write("\n")
    print(f"Evidence: {destination}", flush=True)
    validation = result["validation"]
    print(json.dumps({"environment": result["environment"],
                      "qualification_passed": validation["qualification_passed"],
                      "duration_s": result["duration_s"]}, indent=2), flush=True)
    for name, row in validation.get("cases", {}).items():
        print(name, "qualified=", row["qualification_passed"],
              "numeric=", f"{row['tests_passed']}/{row['tests_total']}",
              "diagnostics=", {tool: {key: report.get(key) for key in
                ("returncode", "clean", "error_counts", "decisive_initcheck_failure", "timeout")}
                for tool, report in row["diagnostics"].items()}, flush=True)
    if not validation["qualification_passed"]:
        raise RuntimeError(f"Pair did not qualify; full evidence saved in {destination}")
    else:
        pass
