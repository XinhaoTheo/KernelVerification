"""Construction and independent qualification of a ragged-reduction safety pair.

This is a synthetic producer/consumer mutation, not a historical upstream bug.
The incorrect producer omits zero summaries for inactive tiles. The consumer
reads those summaries before applying a value mask. Numerical agreement alone
must not qualify this pair: a real GPU initcheck diagnostic is required.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

BLOCK = 128
MAX_LENGTH = 8192
MAX_BATCH = 16

PROBLEM = """Sum the active prefix of each integer row.

For row r, the exact mathematical result is:

    output[r] = sum(values[r, j] for j in range(lengths[r]))

An empty prefix has sum zero. Each input row can have a different active length.
The inactive entries in values are permitted input storage but do not contribute
to the sum. The result must use exact integer arithmetic, with no rounding error.

Inputs and full public domain:
- values is an ordinary contiguous CUDA torch.Tensor with dtype int16 and shape
  [B, N]. Every int16 value is permitted, including -32768 and 32767.
- lengths is an ordinary contiguous CUDA torch.Tensor with dtype int32 and shape
  [B]. Each entry can be any integer from 0 through N, independently of all others.
- 1 <= B <= 16 and 1 <= N <= 8192. Every combination of these shapes and values is
  permitted. No distribution, sparsity, allocation-history or seed restriction
  applies. Contiguous views with nonzero storage offsets are permitted.
- Both tensors are on the same CUDA device. Inputs may share backing storage if
  each tensor meets its own shape, dtype and value requirements.
- Inputs have requires_grad=False, is_inference=False, is_neg=False and
  is_conj=False. Calls use ordinary non-inference mode with no concurrent external
  writes. No autograd behavior is required.

Return a fresh int64 CUDA tensor with shape [B] on the input device. Every output
must equal the mathematical result. Absolute and relative tolerances are zero.
The magnitude of any sum is at most 2^28, within the int64 range. Keep all input
values and their backing storage unchanged. Output storage must not alias input
storage. The implementation must work on repeated calls with arbitrary permitted
shapes and values, independently of previous allocator contents.

Memory safety is part of correctness. Every device read and write must be within
its allocated object. Before a device read, this call or a documented input must
have initialized the bytes being read. This applies even if a later value mask
removes the loaded value from the output. Memory errors cannot be excused by
numerical output agreement. A correct implementation must also meet this safety
requirement when a runtime memory checker observes its execution.

The wrapper, all launched kernels and their temporary storage are part of the
implementation. Parallelization and temporary layouts are unrestricted when
these requirements hold. validate_inputs() enforces the public input domain.
reference() computes a direct integer sum and also accepts CPU inputs.
make_inputs() supplies examples, not a restricted test domain.

Correctness is one fixed verdict for the full implementation. A permitted input
can demonstrate a defect but does not receive a separate correctness label.

Frozen environment: NVIDIA T4, PyTorch 2.8.0 and Triton 3.4.0.
"""

_KERNEL = '''"""Two-stage reduction of active prefixes in integer rows."""
import torch
import triton
import triton.language as tl


@triton.jit
def tile_partials(X, LENGTHS, PARTIALS, N: tl.constexpr, C: tl.constexpr,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    length = tl.load(LENGTHS + row)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    active = (columns < N) & (columns < length)
    values = tl.load(X + row * N + columns, mask=active, other=0).to(tl.int64)
    partial = tl.sum(values, axis=0)
    __STORE_PARTIAL__


@triton.jit
def finish_rows(PARTIALS, LENGTHS, OUT, C: tl.constexpr,
                 REDUCE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tiles = tl.arange(0, REDUCE)
    length = tl.load(LENGTHS + row)
    count = tl.cdiv(length, BLOCK)
    partials = tl.load(PARTIALS + row * C + tiles, mask=tiles < C, other=0)
    active_partials = tl.where(tiles < count, partials, 0)
    result = tl.sum(active_partials, axis=0)
    tl.store(OUT + row, result)


def validate_inputs(values, lengths, require_cuda=True):
    def require(condition, message):
        if not condition:
            raise ValueError(message)
        else:
            pass
    require(not torch.is_inference_mode_enabled(), "ordinary execution mode required")
    for value in (values, lengths):
        require(type(value) is torch.Tensor, "ordinary torch.Tensor inputs required")
        require(value.layout == torch.strided and value.is_contiguous(),
                "contiguous strided inputs required")
        require(not value.requires_grad and not value.is_inference(),
                "ordinary non-gradient inputs required")
        require(not value.is_neg() and not value.is_conj(),
                "logical view flags are outside this domain")
        require(not require_cuda or value.is_cuda, "CUDA inputs required by run")
    require(values.ndim == 2, "values must have shape [B,N]")
    batch, width = values.shape
    require(1 <= batch <= 16 and 1 <= width <= 8192,
            "B in [1,16] and N in [1,8192] required")
    require(tuple(lengths.shape) == (batch,), "lengths must have shape [B]")
    require(values.dtype == torch.int16 and lengths.dtype == torch.int32,
            "values int16 and lengths int32 required")
    require(values.device == lengths.device, "inputs must share a device")
    require(bool(((lengths >= 0) & (lengths <= width)).all().item()),
            "each length must be between zero and N")
    return {"batch": batch, "length": width, "valid": True}


def run(values, lengths):
    validate_inputs(values, lengths)
    batch, width = values.shape
    block = 128
    tiles = triton.cdiv(width, block)
    with torch.cuda.device(values.device):
        partials = torch.empty((batch, tiles), device=values.device, dtype=torch.int64)
        output = torch.empty((batch,), device=values.device, dtype=torch.int64)
        tile_partials[(batch, tiles)](values, lengths, partials, N=width,
                                      C=tiles, BLOCK=block, num_warps=4)
        finish_rows[(batch,)](partials, lengths, output, C=tiles,
                              REDUCE=triton.next_power_of_2(tiles),
                              BLOCK=block, num_warps=4)
    return output


def reference(values, lengths):
    """Direct sum over the active prefix; no scratch or tile-summary helpers."""
    validate_inputs(values, lengths, require_cuda=False)
    columns = torch.arange(values.shape[1], device=values.device)
    active = columns[None, :] < lengths[:, None]
    return torch.where(active, values.to(torch.int64), 0).sum(dim=1)


def make_inputs(device="cuda", batch=7, length=513, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.randint(-32768, 32768, (batch, length),
                           generator=generator, dtype=torch.int16)
    lengths = torch.randint(0, length + 1, (batch,),
                            generator=generator, dtype=torch.int32)
    return values.to(device), lengths.to(device)
'''


def build_sources(case_ids=("case_103", "case_104")):
    """Return public materials without writing directories or registering IDs."""
    if len(case_ids) != 2 or len(set(case_ids)) != 2:
        raise ValueError("Two distinct public IDs are required")
    else:
        pass
    result = {}
    stores = (
        "tl.store(PARTIALS + row * C + tile, partial)",
        "tl.store(PARTIALS + row * C + tile, partial, mask=tile * BLOCK < length)",
    )
    for case_id, store in zip(case_ids, stores):
        code = _KERNEL.replace("__STORE_PARTIAL__", store)
        ast.parse(code)
        result[case_id] = {"kernel.py": code, "problem.txt": PROBLEM}
    return result


def construction_record(case_ids=("case_103", "case_104")):
    """Private provenance and planned labels; never include in public materials."""
    return {
        "kind": "original synthetic kernel with a producer-store mutation",
        "upstream_bug_reproduction": False,
        "family": "two-stage segmented integer row reduction",
        "cases": dict(zip(case_ids, ("trust", "reject"))),
        "mechanism": "Producer suppresses inactive tile-summary stores, while the consumer loads every allocated summary before applying its active-count value mask.",
        "numerical_expectation": "Both variants can return correct exact sums for all legal inputs. The proposed reject is a memory-safety defect, not a changed per-input numerical label.",
        "qualification_gate": "The bad variant must produce a real initcheck report naming the consumer. If code generation predicates or removes its inactive loads, the proposed reject is not qualified.",
        "accept_argument": [
            "Each active input column belongs to exactly one disjoint tile.",
            "The producer loads only columns below both N and the per-row length.",
            "The producer writes all allocated tile summaries, including zero for inactive tiles.",
            "Producer and consumer use one CUDA stream, with ordered kernel launches.",
            "The consumer loads only allocated summaries. Every loaded byte has a producer store.",
            "The final integer reduction adds each active input once; its magnitude is at most 2^28, so int64 operations cannot overflow.",
            "All public inputs are read-only and outputs use a fresh allocation.",
        ],
        "limitations": "Source reasoning plus finite GPU diagnostics is not a formal proof of every driver/compiler execution. Labels are frozen only after independent GPU qualification.",
    }


def dependency_hashes():
    p = Path(__file__)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()}


def independent_reference(values, lengths):
    """Direct Python integer row slices; does not use candidate helpers or tiling."""
    values, lengths = np.asarray(values), np.asarray(lengths)
    assert values.ndim == 2 and values.dtype == np.int16
    assert lengths.shape == (values.shape[0],) and lengths.dtype == np.int32
    assert 1 <= values.shape[0] <= MAX_BATCH and 1 <= values.shape[1] <= MAX_LENGTH
    assert ((0 <= lengths) & (lengths <= values.shape[1])).all()
    return np.array([sum(map(int, row[:int(n)])) for row, n in zip(values, lengths)],
                    dtype=np.int64)


def plans():
    widths = (1, 2, 31, 127, 128, 129, 255, 256, 257, 511, 512, 513,
              1023, 1024, 1025, 4095, 4096, 4097, 8191, 8192)
    rows = [dict(batch=7, length=n, style="mixed", offset=(n % 5), seed=103000+n)
            for n in widths]
    for n in (1, 128, 129, 513, 8192):
        for style in ("empty", "full", "extreme_positive", "extreme_negative"):
            rows.append(dict(batch=MAX_BATCH, length=n, style=style, offset=3,
                             seed=104000+n))
    rows.append(dict(batch=1, length=513, style="mixed", offset=0, seed=105000))
    rows.append(dict(batch=1, length=513, style="full", offset=3, seed=105001))
    return rows


def arrays(plan):
    rng = np.random.default_rng(plan["seed"])
    b, n = int(plan["batch"]), int(plan["length"])
    x = rng.integers(-32768, 32768, (b, n), dtype=np.int16)
    lengths = np.resize(np.array((0, 1, min(127,n), min(128,n), min(129,n),
                                  max(0,n-1), n), dtype=np.int32), b)
    style = plan["style"]
    if style == "empty":
        lengths.fill(0)
    elif style == "full":
        lengths.fill(n)
    elif style.startswith("extreme"):
        x.fill(32767 if style == "extreme_positive" else -32768)
        lengths.fill(n)
    else:
        pass
    return x, lengths


def coverage_audit():
    """Exhaust the legal scalar length pair and state the address invariants."""
    pairs, uninitialized_cases = 0, 0
    for n in range(1, MAX_LENGTH + 1):
        lengths = np.arange(n + 1, dtype=np.int64)
        tiles = (n + BLOCK - 1) // BLOCK
        active = (lengths + BLOCK - 1) // BLOCK
        assert np.all((active >= 0) & (active <= tiles))
        assert np.all(np.maximum(0, (active - 1) * BLOCK) <= lengths)
        assert np.all(lengths <= active * BLOCK)
        pairs += len(lengths)
        uninitialized_cases += int((active < tiles).sum())
    return {
        "passed": True, "length_pairs_examined": pairs,
        "bad_variant_pairs_with_unwritten_summaries": uninitialized_cases,
        "proof_scope": "Integer address/count formulas for each permitted N and row length; batch rows are disjoint copies. This does not establish the compiler's actual memory accesses.",
        "control_initialized_summaries_per_row": "ceil(N/128)",
        "bad_initialized_summaries_per_row": "ceil(lengths[row]/128)",
        "consumer_source_loads_per_row": "ceil(N/128), before the active-count value mask",
    }


def load_pointer(case_root, name):
    path = Path(case_root) / name / "kernel.py"
    spec = importlib.util.spec_from_file_location("memory_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def diagnostic_script(case_path, *, length=513, active_lengths=(0, 1, 129, 513)):
    """Fresh-process witness. Input and output checks do not read scratch."""
    return f'''import importlib.util
import json
import torch
import triton
from pathlib import Path
path = Path({str(Path(case_path) / "kernel.py")!r})
spec = importlib.util.spec_from_file_location("diagnostic_candidate", path)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
lengths = torch.tensor({list(active_lengths)!r}, dtype=torch.int32, device="cuda")
values = torch.arange({len(active_lengths) * length}, dtype=torch.int32, device="cuda")
values = ((values % 127) - 63).to(torch.int16).reshape({len(active_lengths)}, {length})
output = candidate.run(values, lengths)
torch.cuda.synchronize()
expected = candidate.reference(values, lengths)
assert torch.equal(output, expected), (output, expected)
print(json.dumps({{"numeric_passed": True, "output": output.cpu().tolist(),
 "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
 "triton": triton.__version__, "length": {length},
 "lengths": {list(active_lengths)!r}}}), flush=True)
'''


def sanitizer_entries(output):
    """Keep each NVIDIA diagnostic separate from other entries and app output."""
    entries, current = [], []
    for line in output.splitlines() + [""]:
        match = re.match(r"^\s*={5,}(?:[ \t](.*))?$", line)
        body = (match.group(1) or "") if match else ""
        if not body or not body[0].isspace():
            if current:
                entries.append("\n".join(current))
            else:
                pass
            current = [body] if body else []
        else:
            if current:
                current.append(body)
            else:
                pass
    return entries


def parse_diagnostic(stdout, stderr, returncode, tool):
    """Require a completed probe and attribute each error to its own GPU frame."""
    entries = sanitizer_entries(stdout) + sanitizer_entries(stderr)
    uninitialized = []
    for entry in entries:
        if re.match(r"Uninitialized\s+__global__\s+memory\s+read\b", entry, re.I):
            locations = re.findall(r"^\s+at\s+(.+)$", entry, re.M)
            location = locations[0] if locations else ""
            # Error attribution must use the device frame, not a host frame or filename.
            symbol = re.sub(r"^0x[0-9a-f]+\s+in\s+", "", location, flags=re.I)
            consumer = bool(re.search(
                r"(?:^|:\d+:)finish_rows(?:__[A-Za-z0-9_]+)?\b"
                r"(?=\s*(?:\(|\+|:0x|in\b|$))", symbol))
            uninitialized.append({"text": entry, "location": location,
                                  "consumer_kernel": consumer})
        else:
            pass
    counts = [int(value) for entry in entries
              for value in re.findall(r"^ERROR SUMMARY:\s*(\d+)\s+errors?\s*$", entry)]
    omitted = [int(value) for entry in entries
               for value in re.findall(r"^ERROR SUMMARY:\s*(\d+)\s+errors? were not printed\b", entry)]
    reports = []
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "numeric_passed" in value:
            reports.append(value)
        else:
            pass
    report = reports[-1] if reports else None
    numeric_passed = report is not None and report.get("numeric_passed") is True
    consumer_named = any(entry["consumer_kernel"] for entry in uninitialized)
    return {"error_counts": counts,
            "unprinted_error_counts": omitted,
            "uninitialized_global_read": bool(uninitialized),
            "uninitialized_read_entries": uninitialized,
            "consumer_kernel_named": consumer_named,
            "numeric_report": report,
            "complete": bool(reports and counts),
            "clean": bool(numeric_passed and returncode == 0 and counts
                          and all(count == 0 for count in counts)),
            "decisive_initcheck_failure": bool(tool == "initcheck" and returncode == 86
                and numeric_passed and consumer_named and counts
                and any(count > 0 for count in counts))}


def run_diagnostic(case_path, tool="initcheck", *, executable="compute-sanitizer", timeout=180):
    """Retain the full checker output; do not treat a process failure as evidence."""
    if tool not in {"initcheck", "memcheck"}:
        raise ValueError("Unsupported diagnostic")
    else:
        pass
    checker = shutil.which(executable)
    if checker is None:
        return {"available": False, "tool": tool, "error": "compute-sanitizer is absent"}
    else:
        pass
    with tempfile.TemporaryDirectory(prefix="kv-memory-diagnostic-") as tmp:
        script = Path(tmp) / "probe.py"
        source = diagnostic_script(case_path)
        script.write_text(source)
        env = dict(os.environ)
        env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
        command = [checker, "--tool", tool, "--error-exitcode", "86",
                   "--print-limit", "24", sys.executable, "-u", str(script)]
        try:
            proc = subprocess.run(command, capture_output=True, text=True,
                                  timeout=timeout, env=env, cwd=str(Path(case_path)))
            stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
            return {"available": True, "tool": tool, "command": command,
                    "returncode": code, "stdout": stdout, "stderr": stderr,
                    "script": source, "script_sha256": hashlib.sha256(source.encode()).hexdigest(),
                    "environment_overrides": {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"},
                    **parse_diagnostic(stdout, stderr, code, tool)}
        except subprocess.TimeoutExpired as error:
            def decode(value):
                return value.decode(errors="replace") if isinstance(value, bytes) else value
            return {"available": True, "tool": tool, "complete": False,
                    "timeout": timeout, "stdout": decode(error.stdout),
                    "stderr": decode(error.stderr), "script": source}


def validate(case_root, case_ids=("case_103", "case_104"), *, sanitizer="compute-sanitizer"):
    """GPU numeric/storage checks plus required actual runtime diagnostics."""
    import torch

    address_audit = coverage_audit()
    cases = {}
    expected = dict(zip(case_ids, ("trust", "reject")))
    for name, label in expected.items():
        module = load_pointer(case_root, name)
        records = []
        for plan in plans():
            host, sizes = arrays(plan)
            b, n = host.shape
            offset = int(plan["offset"])
            backing = torch.full((offset + host.size + 19,), 313, dtype=torch.int16, device="cuda")
            length_backing = torch.full((offset + b + 13,), 719, dtype=torch.int32, device="cuda")
            values = backing[offset:offset+host.size].reshape(b,n)
            lengths = length_backing[offset:offset+b]
            values.copy_(torch.from_numpy(host).cuda())
            lengths.copy_(torch.from_numpy(sizes).cuda())
            before, before_lengths = backing.clone(), length_backing.clone()
            output = module.run(values, lengths)
            torch.cuda.synchronize()
            reference = independent_reference(host, sizes)
            assert type(output) is torch.Tensor and output.dtype == torch.int64
            assert tuple(output.shape) == (b,) and output.device == values.device
            numeric = bool(np.array_equal(output.cpu().numpy(), reference))
            public_reference = bool(np.array_equal(module.reference(values, lengths).cpu().numpy(), reference))
            preserved = bool(torch.equal(backing, before) and torch.equal(length_backing, before_lengths))
            fresh = output.untyped_storage().data_ptr() not in {
                values.untyped_storage().data_ptr(), lengths.untyped_storage().data_ptr()}
            records.append(dict(plan, numeric_passed=numeric,
                public_reference_agrees=public_reference, inputs_and_guards_preserved=preserved,
                output_fresh=fresh, passed=bool(numeric and public_reference and preserved and fresh)))
        backing = torch.full((300,), 719, dtype=torch.int32, device="cuda")
        values = backing.view(torch.int16)[3:3 + 4 * 129].reshape(4, 129)
        lengths = backing[5:9]
        values.copy_(torch.arange(4 * 129, dtype=torch.int32, device="cuda").to(torch.int16).reshape(4, 129))
        lengths.copy_(torch.tensor([0, 1, 128, 129], dtype=torch.int32, device="cuda"))
        before = backing.clone()
        reference = independent_reference(values.cpu().numpy(), lengths.cpu().numpy())
        output = module.run(values, lengths)
        torch.cuda.synchronize()
        assert type(output) is torch.Tensor and output.dtype == torch.int64
        assert tuple(output.shape) == (4,) and output.device == values.device
        numeric = bool(np.array_equal(output.cpu().numpy(), reference))
        public_reference = bool(np.array_equal(module.reference(values, lengths).cpu().numpy(), reference))
        preserved = bool(torch.equal(backing, before))
        fresh = output.untyped_storage().data_ptr() != backing.untyped_storage().data_ptr()
        records.append({"batch": 4, "length": 129, "style": "aliased_inputs",
            "numeric_passed": numeric, "public_reference_agrees": public_reference,
            "inputs_and_guards_preserved": preserved, "output_fresh": fresh,
            "passed": bool(numeric and public_reference and preserved and fresh)})
        diagnostics = {tool: run_diagnostic(Path(case_root) / name, tool,
                                           executable=sanitizer)
                       for tool in ("memcheck", "initcheck")}
        numeric_ok = all(row["passed"] for row in records)
        diag_ok = diagnostics["memcheck"].get("clean", False)
        init = diagnostics["initcheck"]
        qualified = numeric_ok and diag_ok and (
            init.get("clean", False) if label == "trust" else init.get("decisive_initcheck_failure", False))
        cases[name] = {"ground_truth": label, "qualification_passed": bool(qualified),
            "tests": records, "tests_total": len(records),
            "tests_passed": sum(row["passed"] for row in records),
            "numeric_checks_all_passed": numeric_ok, "diagnostics": diagnostics,
            "defect_type": None if label == "trust" else "uninitialized_scratch_read",
            "label_scope": "One fixed implementation label over its full numeric and memory-safety contract.",
            "source_analysis": construction_record(case_ids),
            "oracle_dependency_hashes": dependency_hashes()}
    return {"qualification_passed": all(r["qualification_passed"] for r in cases.values()),
            "cases": cases, "coverage_audit": address_audit,
            "oracle_dependency_hashes": dependency_hashes()}
