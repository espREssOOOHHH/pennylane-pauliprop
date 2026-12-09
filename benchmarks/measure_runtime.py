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
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import PackageNotFoundError, version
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


def process_peak_rss_bytes():
    units = 1 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * units


def sample_case(device, operation, tape, samples, warmups):
    # Use the same Tracker/PMR path for timing and workspace statistics. Reset the
    # tracker per call so retained histories cannot accumulate across samples.
    durations = []
    workspace = []
    for index in range(warmups + samples):
        with qml.Tracker(device) as tracker:
            started = time.perf_counter_ns()
            result = operation(tape)
            elapsed = time.perf_counter_ns() - started
        if index >= warmups:
            durations.append(elapsed)
            workspace.append(max(tracker.history.get("peak_workspace_bytes", [0])))
    forward_stats = tracker.history.get("pauli_stats", [()])[0]
    median = statistics.median(durations)
    return np.asarray(result), {
        "median_ns": median,
        "measurements_per_second": len(tape.measurements) * 1e9 / median,
        "median_absolute_deviation_ns": statistics.median(abs(item - median) for item in durations),
        "peak_workspace_bytes": max(workspace) or None,
        "workspace_samples_bytes": workspace if any(workspace) else None,
        "peak_terms": max((row["peak_terms"] for row in forward_stats), default=None),
        "discarded_l1": sum(row["discarded_l1"] for row in forward_stats)
        if forward_stats
        else None,
        "samples_ns": durations,
    }


def accuracy(actual, expected, reference):
    actual = actual.ravel()
    expected = expected.ravel()
    difference = actual - expected
    expected_norm = np.linalg.norm(expected)
    actual_norm = np.linalg.norm(actual)
    return {
        f"max_absolute_error_vs_{reference}": float(np.max(np.abs(difference))),
        f"relative_l2_error_vs_{reference}": (
            float(np.linalg.norm(difference) / expected_norm) if expected_norm else None
        ),
        f"direction_cosine_vs_{reference}": (
            float(np.dot(actual, expected) / (actual_norm * expected_norm))
            if actual_norm and expected_norm
            else None
        ),
        f"zero_vector_vs_{reference}": (
            "both"
            if not (actual_norm or expected_norm)
            else "reference"
            if not expected_norm
            else "actual"
            if not actual_norm
            else None
        ),
    }


def native_operation(device, mode, weights):
    if mode == "forward":
        return device.execute
    if mode == "jacobian":
        return lambda tape: device.execute_and_compute_derivatives(tape)[1]
    return lambda tape: device.execute_and_compute_vjp(tape, weights)[1]


def measure_case(width, workload, mode, semantics, storage, threads, samples, warmups):
    depth = 5 if workload == "clifford" else 3
    cutoff = 0.0 if semantics == "exact" else 0.04
    weights = tuple(np.linspace(-0.6, 0.7, 16))
    tape = make_tape(width, depth=depth, measurements=len(weights), mixed=workload == "mixed")
    native = storage in ("hash", "sorted")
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
        "timing_path": "device_api_tracker_active",
    }
    options = dict(wires=width, min_abs_coeff=cutoff, gradient_semantics=semantics)
    device = (
        qml.device("pauliprop.cpu", **options, storage=storage, threads=threads)
        if native
        else qml.device(storage, wires=width)
    )
    operation = native_operation(device, mode, weights)
    phase = "timed_device"
    case_rss = None
    try:
        actual, result = sample_case(device, operation, tape, samples, warmups)
        # Read before running either reference so they cannot affect case RSS.
        case_rss = process_peak_rss_bytes()
        phase = "serial_same_semantics_reference"
        serial = qml.device("pauliprop.cpu", **options)
        baseline = native_operation(serial, mode, weights)
        expected = np.asarray(baseline(tape))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
        result.update(accuracy(actual, expected, "serial_same_semantics"))
        if cutoff:
            phase = "untruncated_exact_reference"
            exact = qml.device("pauliprop.cpu", wires=width)
            exact_result = np.asarray(native_operation(exact, mode, weights)(tape))
            result.update(accuracy(actual, exact_result, "exact"))
    except (MemoryError, RuntimeError) as error:
        if isinstance(error, RuntimeError) and "exceeded max_" not in str(error):
            raise
        return {
            **metadata,
            "status": "resource_limit",
            "resource_phase": phase,
            "resource_error": str(error),
            "case_process_peak_rss_bytes": case_rss or process_peak_rss_bytes(),
            "samples_ns": [],
        }
    return {**metadata, **result, "status": "ok", "case_process_peak_rss_bytes": case_rss}


def measurements(samples, warmups, widths, statevector):
    workloads = (
        ("clifford", "forward", "exact"),
        ("mixed", "forward", "exact"),
        ("mixed", "jacobian", "exact"),
        ("mixed", "vjp", "exact"),
        ("mixed", "jacobian", "local_truncated"),
        ("mixed", "vjp", "approximate_rewind"),
    )
    # One fresh process per row gives a case-specific high-water mark. Only one
    # case runs at a time so benchmark processes do not compete for CPU.
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as workers:
        for width, (workload, mode, semantics) in itertools.product(widths, workloads):
            if width > 128 and mode != "forward":
                continue
            backends = ("hash", "sorted") if mode == "forward" else ("hash",)
            cases = list(itertools.product(backends, (1, 2, 4, 8)))
            if width <= 8 and mode == "forward":
                cases.extend((device, None) for device in statevector)
            for storage, threads in cases:
                yield workers.submit(
                    measure_case,
                    width,
                    workload,
                    mode,
                    semantics,
                    storage,
                    threads,
                    samples,
                    warmups,
                ).result()


def write_results(output, payload):
    output.with_suffix(".json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    rows = payload["cases"]
    columns = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
            if key not in ("samples_ns", "workspace_samples_bytes")
        )
    )
    with output.with_suffix(".csv").open("w", newline="") as stream:
        fields = [*columns, "sample", "elapsed_ns", "sample_peak_workspace_bytes"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            summary = {key: row.get(key) for key in columns}
            if not row["samples_ns"]:
                writer.writerow(summary)
            for index, duration in enumerate(row["samples_ns"]):
                workspace = row.get("workspace_samples_bytes")
                writer.writerow(
                    {
                        **summary,
                        "sample": index,
                        "elapsed_ns": duration,
                        "sample_peak_workspace_bytes": workspace[index] if workspace else None,
                    }
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output name without a file extension")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--widths", type=int, nargs="+", default=[8, 16, 65, 129, 257, 512])
    parser.add_argument("--build", required=True, help="compiler, build type and relevant flags")
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0 or any(not 1 <= w <= 512 for w in args.widths):
        parser.error("samples must be positive, warmups nonnegative and widths between 1 and 512")

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    statevector = {"default.qubit": qml.__version__}
    try:
        lightning = version("pennylane-lightning")
        qml.device("lightning.qubit", wires=1)
    except (PackageNotFoundError, ImportError, qml.exceptions.DeviceError):
        pass
    else:
        statevector["lightning.qubit"] = lightning
    rows = list(measurements(args.samples, args.warmups, args.widths, statevector))
    payload = {
        "revision": revision,
        "dirty": dirty,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "process_peak_rss_bytes": process_peak_rss_bytes(),
        "statevector_versions": statevector,
        "thread_environment": {
            name: os.getenv(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "python": platform.python_version(),
        "pennylane": qml.__version__,
        "build": args.build,
        "seed": SEED,
        "warmups": args.warmups,
        "samples_per_case": args.samples,
        "cases": rows,
    }
    write_results(args.output, payload)


if __name__ == "__main__":
    main()
