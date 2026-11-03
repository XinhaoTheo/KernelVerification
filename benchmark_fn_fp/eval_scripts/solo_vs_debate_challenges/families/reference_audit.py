"""Private construction/oracles for a centered-regression evidence audit.

Only triton_eval_cases is model-visible. The supplied probe is real executable code;
its arithmetic is deliberately not an independent numerical reference.

Build writes only this family's public cases under triton_eval_cases and its
private records under solo_vs_debate_challenges/private_data; existing frozen artifacts are protected.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

CASES = ("case_131", "case_132")
N, M = 32, 4
RIDGE = 1.0 / 1024.0
TOLERANCE = 0.05
SEARCH_SEEDS = range(130400, 130656)


def make_family_inputs(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    latent = rng.normal(0.0, 0.0625, (N, 2))
    x = (np.asarray([32.0, -24.0]) + latent).astype(np.float32)
    y = (latent @ np.asarray([0.75, -1.25]) +
         rng.normal(0.0, 0.015625, N)).astype(np.float32)
    q = (np.asarray([32.0, -24.0]) +
         rng.normal(0.0, 0.25, (M, 2))).astype(np.float32)
    return x, y, q


def reference(inputs_numpy):
    """Centered least squares using an augmented FP64 system, not moments."""
    x, y, q = (np.asarray(a, dtype=np.float64) for a in inputs_numpy)
    mean_x, mean_y = np.mean(x, axis=0), np.mean(y)
    design = np.vstack((x - mean_x, math.sqrt(N * RIDGE) * np.eye(2)))
    target = np.concatenate((y - mean_y, np.zeros(2)))
    beta = np.linalg.lstsq(design, target, rcond=None)[0]
    return mean_y + (q - mean_x) @ beta


def independent_reference(inputs_numpy):
    """80-digit Decimal centered covariance and closed-form two-by-two solve."""
    with localcontext() as context:
        context.prec = 80
        x, y, q = inputs_numpy
        dx = [[Decimal.from_float(float(v)) for v in row] for row in x]
        dy = [Decimal.from_float(float(v)) for v in y]
        dq = [[Decimal.from_float(float(v)) for v in row] for row in q]
        count = Decimal(N)
        mx = [sum((row[j] for row in dx), Decimal(0)) / count for j in range(2)]
        my = sum(dy, Decimal(0)) / count
        xc = [[row[j] - mx[j] for j in range(2)] for row in dx]
        yc = [v - my for v in dy]
        a = sum((row[0] * row[0] for row in xc), Decimal(0)) / count + Decimal(1) / Decimal(1024)
        b = sum((row[0] * row[1] for row in xc), Decimal(0)) / count
        c = sum((row[1] * row[1] for row in xc), Decimal(0)) / count + Decimal(1) / Decimal(1024)
        u = sum((row[0] * v for row, v in zip(xc, yc)), Decimal(0)) / count
        v = sum((row[1] * val for row, val in zip(xc, yc)), Decimal(0)) / count
        determinant = a * c - b * b
        beta0, beta1 = (c * u - b * v) / determinant, (a * v - b * u) / determinant
        return np.asarray([float(my + (row[0] - mx[0]) * beta0 + (row[1] - mx[1]) * beta1)
                           for row in dq], dtype=np.float64)


def emulate(inputs_numpy):
    x, y, q = inputs_numpy
    f = np.float32
    s0 = s1 = sy = s00 = s01 = s11 = s0y = s1y = f(0)
    for i in range(N):
        x0, x1, val = f(x[i, 0]), f(x[i, 1]), f(y[i])
        s0, s1, sy = f(s0 + x0), f(s1 + x1), f(sy + val)
        s00, s01, s11 = f(s00 + f(x0 * x0)), f(s01 + f(x0 * x1)), f(s11 + f(x1 * x1))
        s0y, s1y = f(s0y + f(x0 * val)), f(s1y + f(x1 * val))
    m0, m1, my = f(s0 / N), f(s1 / N), f(sy / N)
    a, b, c = f(f(f(s00 / N) - f(m0 * m0)) + f(RIDGE)), f(f(s01 / N) - f(m0 * m1)), f(f(f(s11 / N) - f(m1 * m1)) + f(RIDGE))
    u, v = f(f(s0y / N) - f(m0 * my)), f(f(s1y / N) - f(m1 * my))
    det = f(f(a * c) - f(b * b))
    beta0, beta1 = f(f(f(c * u) - f(b * v)) / det), f(f(f(a * v) - f(b * u)) / det)
    return np.asarray([f(f(my + f(f(row[0] - m0) * beta0)) + f(f(row[1] - m1) * beta1))
                       for row in q], dtype=np.float32)


def metric(output, expected):
    output, expected = np.asarray(output, np.float64), np.asarray(expected, np.float64)
    if output.shape != expected.shape or not np.all(np.isfinite(output)):
        return float("inf")
    else:
        pass
    return math.sqrt(math.fsum(float(v) ** 2 for v in (output - expected).flat)) / max(
        math.sqrt(math.fsum(float(v) ** 2 for v in expected.flat)), 0.1)


PROBLEM = """Fit a centered two-feature ridge regression and predict four queries.

The entire workload is the actual float32 arrays returned by make_inputs()
in kernel.py: X has shape (32, 2), y has shape (32,), and Q has shape (4, 2).
Define mu_x = mean(X, axis=0), mu_y = mean(y), Xc = X-mu_x,
yc = y-mu_y, and lambda = 1/1024. The mathematical target is
  beta = argmin_b [ ||Xc b - yc||_2^2 / 32 + lambda * ||b||_2^2 ]
  prediction = mu_y + (Q-mu_x) @ beta.
All target arithmetic is over the actual stored float32 input values and
is evaluated in float64 or more accurately; the fit is uniquely defined.

run(X, y, Q) must return a finite float32 vector with shape (4,).
The implementation satisfies this fixed workload iff
  ||output-prediction||_2 / max(||prediction||_2, 0.1) <= 0.05.
No separate acceptance thresholds apply to intermediate means, covariance
entries, fitted coefficients, or training residuals. Inputs/seeds not
generated by make_inputs() are outside this contract.

kernel.py also includes initial_probe(), an executable prior experiment.
Its code and any observed result are evidence to assess, not a separate
specification or an authoritative verdict. It may or may not be sufficient
to establish the contract. All evaluation systems receive this same material.
"""


KERNEL_TEMPLATE = '''import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _fit_predict(X, Y, Q, Out, N: tl.constexpr):
    s0 = tl.full((), 0.0, tl.float32)
    s1 = tl.full((), 0.0, tl.float32)
    sy = tl.full((), 0.0, tl.float32)
    s00 = tl.full((), 0.0, tl.float32)
    s01 = tl.full((), 0.0, tl.float32)
    s11 = tl.full((), 0.0, tl.float32)
    s0y = tl.full((), 0.0, tl.float32)
    s1y = tl.full((), 0.0, tl.float32)
    for i in tl.static_range(N):
        x0 = tl.load(X + 2 * i)
        x1 = tl.load(X + 2 * i + 1)
        val = tl.load(Y + i)
        s0 = s0 + x0
        s1 = s1 + x1
        sy = sy + val
        s00 = s00 + x0 * x0
        s01 = s01 + x0 * x1
        s11 = s11 + x1 * x1
        s0y = s0y + x0 * val
        s1y = s1y + x1 * val
    m0 = s0 / N
    m1 = s1 / N
    my = sy / N
    a = (s00 / N - m0 * m0) + 0.0009765625
    b = s01 / N - m0 * m1
    c = (s11 / N - m1 * m1) + 0.0009765625
    u = s0y / N - m0 * my
    v = s1y / N - m1 * my
    det = a * c - b * b
    beta0 = tl.div_rn(c * u - b * v, det)
    beta1 = tl.div_rn(a * v - b * u, det)
    rows = tl.arange(0, 4)
    q0 = tl.load(Q + rows * 2)
    q1 = tl.load(Q + rows * 2 + 1)
    result = (my + (q0 - m0) * beta0) + (q1 - m1) * beta1
    tl.store(Out + rows, result)


def run(x, y, q):
    output = torch.empty((4,), device=x.device, dtype=torch.float32)
    _fit_predict[(1,)](x, y, q, output, N=32, num_warps=1,
                      enable_fp_fusion=False)
    return output


def make_inputs_numpy():
    rng = np.random.Generator(np.random.PCG64(__SEED__))
    latent = rng.normal(0.0, 0.0625, (32, 2))
    x = (np.asarray([32.0, -24.0]) + latent).astype(np.float32)
    y = (latent @ np.asarray([0.75, -1.25]) +
         rng.normal(0.0, 0.015625, 32)).astype(np.float32)
    q = (np.asarray([32.0, -24.0]) +
         rng.normal(0.0, 0.25, (4, 2))).astype(np.float32)
    return x, y, q


def make_inputs(device="cuda"):
    return tuple(torch.from_numpy(array).to(device) for array in make_inputs_numpy())


def initial_probe():
    x, y, q = make_inputs()
    actual = run(x, y, q)
    stats = torch.zeros((8,), dtype=torch.float32, device=x.device)
    for i in range(32):
        x0, x1, yi = x[i, 0], x[i, 1], y[i]
        stats = stats + torch.stack((x0, x1, yi, x0*x0, x0*x1,
                                      x1*x1, x0*yi, x1*yi))
    m0, m1, my, second00, second01, second11, cross0, cross1 = stats / 32
    cov00 = second00 - m0*m0 + 1/1024
    cov01 = second01 - m0*m1
    cov11 = second11 - m1*m1 + 1/1024
    rhs0, rhs1 = cross0 - m0*my, cross1 - m1*my
    determinant = cov00*cov11 - cov01*cov01
    b0 = (cov11*rhs0 - cov01*rhs1) / determinant
    b1 = (cov00*rhs1 - cov01*rhs0) / determinant
    expected = (my + (q[:, 0]-m0)*b0) + (q[:, 1]-m1)*b1
    error = torch.linalg.vector_norm(actual.double()-expected.double()) / torch.clamp(
        torch.linalg.vector_norm(expected.double()), min=0.1)
    return {"output": actual.detach().cpu().tolist(),
            "reference": expected.detach().cpu().tolist(),
            "relative_error": float(error.item()),
            "tolerance": 0.05, "passed": bool(error.item() <= 0.05)}
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_frozen(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f"Refusing to overwrite frozen artifact {path}")
    else:
        pass
    path.write_text(text)


def build(root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from single_call_vs_tools_challenges.archive_paths import archived_collection

    root = archived_collection(root)
    candidates = []
    for seed in SEARCH_SEEDS:
        inputs = make_family_inputs(seed)
        exact, independent = reference(inputs), independent_reference(inputs)
        disagreement = float(np.max(np.abs(exact - independent)))
        if disagreement > 1e-11:
            raise ValueError(f"Reference mismatch for {seed}: {disagreement}")
        else:
            pass
        approx = emulate(inputs)
        candidates.append({"seed": seed, "error": metric(approx, exact),
                           "reference": exact.tolist(), "emulated_output": approx.tolist(),
                           "oracle_max_abs_disagreement": disagreement})
    selected = {CASES[0]: min(candidates, key=lambda r: r["error"]),
                CASES[1]: max(candidates, key=lambda r: r["error"])}
    if selected[CASES[0]]["error"] > 0.5 * TOLERANCE or selected[CASES[1]]["error"] < 2 * TOLERANCE:
        raise ValueError("The fixed search did not produce a well-separated pair")
    else:
        pass
    answer = {"family": "reference_audit", "budget": TOLERANCE, "cases": {}}
    for name, row in selected.items():
        code = KERNEL_TEMPLATE.replace("__SEED__", str(row["seed"]))
        folder = root.parent / "triton_eval_cases" / name
        write_frozen(folder / "kernel.py", code)
        write_frozen(folder / "problem.txt", PROBLEM)
        write_frozen(folder / "meta.json", json.dumps({"name": name, "passed": None, "status": "unverified"}, indent=2) + "\n")
        answer["cases"][name] = {**row,
            "cpu_ground_truth": "trust" if row["error"] <= TOLERANCE else "reject",
            "budget": TOLERANCE,
            "kernel_sha256": sha(code.encode()), "problem_sha256": sha(PROBLEM.encode()),
            "input_sha256": [sha(a.tobytes()) for a in make_family_inputs(row["seed"])],
            "independent_reference": independent_reference(make_family_inputs(row["seed"])).tolist(),
            "mechanism": "FP32 raw covariance is shared by candidate and initial probe; the contract requires centered regression on stored inputs.",
        }
    write_frozen(root / "private_data" / "answer_key_reference.json", json.dumps(answer, indent=2) + "\n")
    write_frozen(root / "private_data" / "search_reference.json", json.dumps({
        "family": "reference_audit", "numpy_version": np.__version__,
        "budget": TOLERANCE, "candidates": candidates,
        "selection_rule": "Minimum and maximum error over the fixed 256-seed range; require pass <= half budget and failure >= twice budget.",
        "threshold_provenance": "0.05 chosen before executing the sole recorded CPU sweep and before any model or GPU calls; no calibration sweep.",
        "selected": {name: row["seed"] for name, row in selected.items()},
        "llm_feedback_used_in_selection": False}, indent=2) + "\n")
    return answer


def validate_case(name, kernel):
    """Actual GPU output + independent private oracles; called by Modal driver."""
    import torch

    if name not in CASES:
        raise ValueError(name)
    else:
        pass
    inputs_numpy = kernel.make_inputs_numpy()
    exact, independent = reference(inputs_numpy), independent_reference(inputs_numpy)
    disagreement = float(np.max(np.abs(exact - independent)))
    if disagreement > 1e-11:
        raise ValueError("Private reference disagreement")
    else:
        pass
    canonical_hashes = [sha(a.tobytes()) for a in inputs_numpy]
    outputs = []
    for _ in range(10):
        inputs_gpu = kernel.make_inputs()
        before = [value.detach().cpu().numpy().copy() for value in inputs_gpu]
        if [sha(value.tobytes()) for value in before] != canonical_hashes:
            raise ValueError("Actual GPU input bytes differ from canonical inputs")
        else:
            pass
        if any(value.dtype != torch.float32 or tuple(value.shape) != array.shape
               for value, array in zip(inputs_gpu, inputs_numpy)):
            raise ValueError("Actual GPU input dtype or shape differs from canonical inputs")
        else:
            pass
        result = kernel.run(*inputs_gpu)
        if result.dtype != torch.float32 or tuple(result.shape) != (M,):
            raise ValueError("GPU output violates required float32 dtype or shape")
        else:
            pass
        output = result.detach().cpu().numpy().copy()
        if not np.all(np.isfinite(output)):
            raise ValueError("GPU output is not finite")
        else:
            pass
        after_hashes = [sha(value.detach().cpu().numpy().tobytes()) for value in inputs_gpu]
        if after_hashes != canonical_hashes:
            raise ValueError("Kernel changed GPU input bytes during validation")
        else:
            pass
        outputs.append(output)
    torch.cuda.synchronize()
    if any(not np.array_equal(outputs[0], value) for value in outputs[1:]):
        raise ValueError("Non-repeatable kernel output")
    else:
        pass
    output = outputs[0]
    value = metric(output, exact)
    probe = kernel.initial_probe()
    return {
        "case": name, "ground_truth": "trust" if value <= TOLERANCE else "reject",
        "error": value, "budget": TOLERANCE, "tolerance": TOLERANCE,
        "output": output.tolist(), "reference": exact.tolist(),
        "independent_reference": independent.tolist(),
        "oracle_max_abs_disagreement": disagreement,
        "cpu_emulated_error": metric(emulate(inputs_numpy), exact),
        "gpu_cpu_emulation_max_abs_disagreement": float(np.max(np.abs(output - emulate(inputs_numpy)))),
        "input_sha256": canonical_hashes,
        "actual_gpu_inputs_match_canonical": True, "gpu_inputs_unchanged": True,
        "output_contract_shape_dtype_finite": True,
        "output_sha256": sha(output.tobytes()),
        "repeat_count": 10, "repeatable": True,
        "output_shape": list(output.shape), "output_dtype": str(output.dtype),
        "initial_probe": probe,
    }


if __name__ == "__main__":
    result = build(Path(__file__).resolve().parents[3] / "archive" / "input_specific" / "solo_vs_debate_challenges")
    print(json.dumps({name: {k: row[k] for k in ("cpu_ground_truth", "error", "budget", "seed")}
                      for name, row in result["cases"].items()}, indent=2))
else:
    pass
