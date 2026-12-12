"""Measure full trace and checkpoint on the same installed Release device."""

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path


def measure(semantics, wires, rotations, slots, measurements, threads, interval):
    import numpy as np
    import pennylane as qml

    local = semantics == "local"
    gates = []
    trainable = []
    for index in range(rotations):
        wire = index % wires
        if index < slots:
            trainable.append(len(gates))
        gates.append(qml.RY(0.31 + 0.013 * (index % 7), wire))
        if local:
            gates.append(qml.PhaseDamping(0.08, wire))
    observables = []
    for index in range(measurements):
        factors = [
            qml.Z(wire) if index == 0 or wire != index - 1 else qml.X(wire) for wire in range(wires)
        ]
        observables.append(qml.expval(qml.prod(*factors)))
    tape = qml.tape.QuantumScript(gates, observables, trainable_params=trainable)
    device = qml.device(
        "pauliprop.cpu",
        wires=wires,
        threads=threads,
        checkpoint_interval=interval or None,
        gradient_semantics="local_truncated" if local else "exact",
        min_abs_coeff=1e-5 if local else 0.0,
    )
    rows = []
    for sample in range(-2, 7):
        with qml.Tracker(device) as tracker:
            start = time.perf_counter_ns()
            output = device.execute_and_compute_derivatives(tape)
            elapsed = time.perf_counter_ns() - start
        if sample < 0:
            continue
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            rss *= 1024
        leaves, _ = qml.pytrees.flatten(output)
        numbers = np.asarray([float(x) for x in leaves], dtype="<f8")
        rows.append(
            [
                sample,
                elapsed,
                tracker.history["peak_workspace_bytes"][0],
                rss,
                tracker.history.get("recomputed_steps", [0])[0],
                hashlib.sha256(numbers.tobytes()).hexdigest(),
            ]
        )
    print(json.dumps(rows))


def summarize(rows):
    elapsed = [row[1] for row in rows]
    median = statistics.median(elapsed)
    return {
        "median_ns": median,
        "mad_ns": statistics.median(abs(value - median) for value in elapsed),
        "pmr_peak_bytes": max(row[2] for row in rows),
        "rss_peak_bytes": max(row[3] for row in rows),
    }


def run(args):
    print(platform.platform(), file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "semantics",
            "wires",
            "rotations",
            "slots",
            "measurements",
            "threads",
            "interval",
            "status",
            "sample",
            "elapsed_ns",
            "pmr_peak_bytes",
            "rss_peak_bytes",
            "recomputed_steps",
            "output_sha256",
            "detail",
        ]
    )
    base = [(n, depth, depth, 1, 1) for n, depth in itertools.product((4, 8, 10), (32, 128, 256))]
    shapes = [
        (8, 128, 16, 1, 1),
        (8, 128, 128, 4, 1),
        (8, 128, 16, 4, 1),
        (8, 128, 128, 4, 4),
        (8, 128, 16, 4, 4),
    ]
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1"
    )
    success = True
    reports = []
    serial_hashes = {}
    for semantics, shape in itertools.product(("exact", "local"), base + shapes):
        expected = None
        full = None
        for interval in (0, 16, 32):
            case = (semantics, *shape, interval)
            report = dict(
                zip(
                    (
                        "semantics",
                        "wires",
                        "rotations",
                        "slots",
                        "measurements",
                        "threads",
                        "interval",
                    ),
                    case,
                    strict=True,
                )
            )
            reports.append(report)
            command = [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                "--case",
                *map(str, case),
            ]
            try:
                result = subprocess.run(
                    command, env=env, capture_output=True, text=True, timeout=90, check=False
                )
            except subprocess.TimeoutExpired:
                report.update(status="timeout", detail="Case exceeded 90 seconds")
                writer.writerow([*case, "timeout"])
                success = False
                continue
            if result.returncode:
                report.update(status="failed", detail=result.stderr.strip())
                writer.writerow([*case, "failed", "", "", "", "", "", "", result.stderr.strip()])
                success = False
                continue
            rows = json.loads(result.stdout)
            hashes = {row[-1] for row in rows}
            if interval == 0:
                serial_key = (semantics, *shape[:-1])
                expected = serial_hashes.setdefault(serial_key, hashes)
            recomputed = shape[1] * shape[3] * (2 if semantics == "local" else 1) if interval else 0
            exact = (
                [row[0] for row in rows] == list(range(7))
                and len(hashes) == 1
                and hashes == expected
                and all(row[-2] == recomputed for row in rows)
            )
            status = "ok" if exact else "mismatch"
            detail = "" if exact else "Sample count, numeric output or replay count mismatch"
            report.update(status=status, detail=detail)
            if exact:
                metrics = summarize(rows)
                report.update(metrics)
                if interval == 0:
                    full = metrics
                elif full is not None:
                    reduction = 1 - metrics["pmr_peak_bytes"] / full["pmr_peak_bytes"]
                    ratio = metrics["median_ns"] / full["median_ns"]
                    report.update(pmr_reduction=reduction, runtime_ratio=ratio)
                    if shape == (10, 256, 256, 1, 1):
                        passed = reduction >= 0.25 and ratio <= 2.5
                        report["acceptance"] = "passed" if passed else "failed"
                        if not passed:
                            status = "regression"
                            detail = "Expected at least 25% PMR reduction and at most 2.5x runtime"
                            report.update(status=status, detail=detail)
            success &= status == "ok"
            for row in rows:
                writer.writerow([*case, status, *row, detail])
    if args.summary:
        import pennylane_pauliprop
        from pennylane_pauliprop import _core

        artifact = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "build": args.build,
            "native_sha256": hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
            "device_sha256": hashlib.sha256(
                Path(pennylane_pauliprop.__file__).with_name("device.py").read_bytes()
            ).hexdigest(),
            "cases": reports,
        }
        args.summary.write_text(json.dumps(artifact, indent=2) + "\n")
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--case"]:
        measure(sys.argv[2], *map(int, sys.argv[3:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--summary", type=Path)
        parser.add_argument("--build", help="Build revision, compiler and Release flags")
        args = parser.parse_args()
        if args.summary and not args.build:
            parser.error("--summary requires --build")
        run(args)
