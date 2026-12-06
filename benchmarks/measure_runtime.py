"""Collect PennyLane forward and derivative timings against serial references."""

import argparse
import csv
import itertools
import json
import os
import platform
import resource
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import pennylane as qml

SEED = 20261206


def make_tape(width, depth, measurements, *, mixed):
    rng = np.random.default_rng(SEED)
    operations = [qml.H(wire) for wire in range(width)]
    for layer in range(depth):
        for wire in range(layer % 2, width - 1, 2):
            operations.append(qml.CNOT([wire, wire + 1]))
            if mixed:
                operations.append(qml.RY(rng.uniform(-0.4, 0.4), wire))
    if mixed and width == 1:
        operations.append(qml.RY(rng.uniform(-0.4, 0.4), 0))
    observables = []
    for _ in range(measurements):
        region = min(8, width)
        start = int(rng.integers(0, width - region + 1))
        factors = [
            qml.Z(start + int(index))
            for index in rng.choice(region, size=min(3, region), replace=False)
        ]
        observables.append(qml.expval(qml.prod(*factors)))
    slots = list(range(sum(len(op.data) for op in operations)))
    return qml.tape.QuantumScript(operations, observables, trainable_params=slots)


def run_case(device, operation, tape, samples, warmups, expected, exact):
    for _ in range(warmups):
        operation(tape)
    durations = []
    for _ in range(samples):
        started = time.perf_counter_ns()
        result = operation(tape)
        durations.append(time.perf_counter_ns() - started)

    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-13)
    actual = np.asarray(result).ravel()
    reference = expected.ravel()
    difference = actual - reference
    reference_norm = np.linalg.norm(reference)
    actual_norm = np.linalg.norm(actual)
    with qml.Tracker(device) as tracker:
        operation(tape)
    peak_workspace = max(tracker.history.get("peak_workspace_bytes", [0]))
    forward_stats = tracker.history.get("pauli_stats", [()])
    median = statistics.median(durations)
    return {
        "status": "ok",
        "resource_error": None,
        "median_ns": median,
        "median_absolute_deviation_ns": statistics.median(abs(item - median) for item in durations),
        "max_absolute_error": float(np.max(np.abs(difference))),
        "relative_l2_error": float(np.linalg.norm(difference) / reference_norm)
        if reference_norm
        else None,
        "direction_cosine": float(np.dot(actual, reference) / (actual_norm * reference_norm))
        if actual_norm and reference_norm
        else None,
        "max_absolute_error_vs_exact": (
            float(np.max(np.abs(actual - exact.ravel()))) if exact is not None else None
        ),
        "peak_workspace_bytes": peak_workspace or None,
        "peak_terms": max((row["peak_terms"] for row in forward_stats[0]), default=None),
        "discarded_l1": sum(row["discarded_l1"] for row in forward_stats[0]),
        "samples_ns": durations,
    }


def native_operation(device, mode, weights):
    if mode == "forward":
        return device.execute
    if mode == "jacobian":
        return lambda tape: device.execute_and_compute_derivatives(tape)[1]
    return lambda tape: device.execute_and_compute_vjp(tape, weights)[1]


def measurements(samples, warmups, widths):
    workloads = (
        ("clifford", "forward", "exact"),
        ("mixed", "forward", "exact"),
        ("mixed", "jacobian", "exact"),
        ("mixed", "vjp", "exact"),
        ("mixed", "jacobian", "local_truncated"),
        ("mixed", "vjp", "approximate_rewind"),
    )
    for width, (workload, mode, semantics) in itertools.product(widths, workloads):
        depth = 5 if workload == "clifford" else 3
        cutoff = 0.0 if semantics == "exact" else 0.04
        weights = tuple(np.linspace(-0.6, 0.7, 16))
        tape = make_tape(width, depth=depth, measurements=len(weights), mixed=workload == "mixed")
        serial = qml.device(
            "pauliprop.cpu", wires=width, min_abs_coeff=cutoff, gradient_semantics=semantics
        )
        baseline = native_operation(serial, mode, weights)
        expected = None
        exact = None
        backends = ("hash", "sorted") if mode == "forward" else ("hash",)
        for storage, threads in itertools.product(backends, (1, 2, 4, 8)):
            metadata = {
                "workload": workload,
                "mode": mode,
                "semantics": semantics,
                "min_abs_coeff": cutoff,
                "wires": width,
                "gates": len(tape.operations),
                "measurements": len(tape.measurements),
                "trainable_parameters": len(tape.trainable_params),
                "storage": storage if mode == "forward" else "gradient_hash",
                "threads": threads,
            }
            device = qml.device(
                "pauliprop.cpu",
                wires=width,
                storage=storage,
                threads=threads,
                min_abs_coeff=cutoff,
                gradient_semantics=semantics,
            )
            operation = native_operation(device, mode, weights)
            try:
                if expected is None:
                    expected = np.asarray(baseline(tape))
                    if cutoff:
                        exact_device = qml.device("pauliprop.cpu", wires=width)
                        exact = np.asarray(native_operation(exact_device, mode, weights)(tape))
                result = run_case(device, operation, tape, samples, warmups, expected, exact)
            except (MemoryError, RuntimeError) as error:
                if isinstance(error, RuntimeError) and "exceeded max_" not in str(error):
                    raise
                result = {
                    "status": "resource_limit",
                    "resource_error": str(error),
                    "samples_ns": [],
                }
            yield {**metadata, **result}
        if width <= 8 and mode == "forward" and expected is not None:
            dense = qml.device("default.qubit", wires=width)

            def dense_forward(tape, dense=dense):
                return qml.execute((tape,), dense, diff_method=None)[0]

            result = run_case(dense, dense_forward, tape, samples, warmups, expected, None)
            yield {**metadata, **result, "storage": "default.qubit", "threads": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output name without a file extension")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--widths", type=int, nargs="+", default=[8, 16, 65])
    parser.add_argument("--build", required=True, help="compiler, build type and relevant flags")
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0 or any(not 1 <= w <= 512 for w in args.widths):
        parser.error("samples must be positive, warmups nonnegative and widths between 1 and 512")

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    rows = list(measurements(args.samples, args.warmups, args.widths))
    payload = {
        "revision": revision,
        "dirty": dirty,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if platform.system() == "Darwin" else 1024),
        "python": platform.python_version(),
        "pennylane": qml.__version__,
        "build": args.build,
        "seed": SEED,
        "warmups": args.warmups,
        "samples_per_case": args.samples,
        "cases": rows,
    }
    args.output.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    columns = list(dict.fromkeys(key for row in rows for key in row if key != "samples_ns"))
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*columns, "sample", "elapsed_ns"])
        writer.writeheader()
        for row in rows:
            summary = {key: row.get(key) for key in columns}
            if not row["samples_ns"]:
                writer.writerow(summary)
            for index, duration in enumerate(row["samples_ns"]):
                writer.writerow({**summary, "sample": index, "elapsed_ns": duration})


if __name__ == "__main__":
    main()
