"""Measure repeated noisy entangling layers against a dense Kraus reference."""

import argparse
import hashlib
import itertools
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane_pauliprop import CorrelatedXXFlip, _channels, _core


def make_tape(channel, wires, layers, probability):
    operations = []
    for layer in range(layers):
        for wire in range(wires):
            operations.append(qml.RY(0.13 + 0.02 * ((wire + layer) % 7), wire))
        for first in range(layer % 2, wires, 2):
            pair = [first, (first + 1) % wires]
            operations.extend((qml.CNOT(pair), channel(probability, pair)))
    measurements = [
        qml.expval(qml.Z(0)),
        qml.expval(qml.Z(1)),
        qml.expval(qml.Z(0) @ qml.Z(1)),
        qml.expval(qml.X(0) @ qml.X(1)),
        qml.probs(wires=[1, 0]),
    ]
    return qml.tape.QuantumScript(operations, measurements, trainable_params=[])


def dense_channel(p, wires):
    identity = np.eye(4)
    return qml.QubitChannel(
        [np.sqrt(1 - p) * identity, np.sqrt(p) * np.flip(identity, axis=1)], wires
    )


def flatten(values):
    return np.concatenate([np.atleast_1d(item) for item in values])


def reference_error(actual, expected):
    if actual.shape != expected.shape:
        raise RuntimeError(
            f"Dense-reference shape mismatch: {actual.shape} versus {expected.shape}"
        )
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        raise RuntimeError("Dense reference and device results must be finite")
    error = float(np.max(np.abs(actual - expected)))
    if not np.isfinite(error) or error > 1e-12:
        raise RuntimeError(f"Dense-reference error {error:.3g} exceeds 1e-12")
    return error


def measure(wires, layers, probability, threads):
    native = make_tape(CorrelatedXXFlip, wires, layers, probability)
    reference = make_tape(dense_channel, wires, layers, probability)
    expected = flatten(qml.device("default.mixed", wires=wires).execute(reference))
    device = qml.device("pauliprop.cpu", wires=wires, threads=threads)
    samples = []
    for sample in range(-2, 7):
        with qml.Tracker(device) as tracker:
            start = time.perf_counter_ns()
            values = device.execute(native)
            elapsed = time.perf_counter_ns() - start
        actual = flatten(values)
        error = reference_error(actual, expected)
        if sample < 0:
            continue
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats = tracker.history["pauli_stats"][0]
        samples.append(
            {
                "elapsed_ns": elapsed,
                "max_abs_error": error,
                "output_sha256": hashlib.sha256(actual.astype("<f8").tobytes()).hexdigest(),
                "pmr_peak_bytes": tracker.history["peak_workspace_bytes"][0],
                "rss_peak_bytes": rss if sys.platform == "darwin" else rss * 1024,
                "generated_terms": sum(item["generated_terms"] for item in stats),
                "peak_terms": max(item["peak_terms"] for item in stats),
            }
        )
    median = statistics.median(sample["elapsed_ns"] for sample in samples)
    return {
        "wires": wires,
        "layers": layers,
        "probability": probability,
        "threads": threads,
        "median_ns": median,
        "mad_ns": statistics.median(abs(s["elapsed_ns"] - median) for s in samples),
        "samples": samples,
    }


def run(build):
    cases = []
    for (wires, layers), probability in itertools.product(((2, 12), (4, 12), (6, 8)), (0.25, 0.5)):
        expected = None
        for threads in (1, 4):
            command = [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                "--case",
                str(wires),
                str(layers),
                str(probability),
                str(threads),
            ]
            row = json.loads(subprocess.check_output(command, text=True, timeout=90))
            samples = row["samples"]
            fingerprints = {
                (x["output_sha256"], x["generated_terms"], x["peak_terms"]) for x in samples
            }
            if len(samples) != 7 or len(fingerprints) != 1:
                raise RuntimeError("Incomplete samples or nondeterministic measurement results")
            if expected is not None and fingerprints != expected:
                raise RuntimeError("Output or propagation statistics differed by thread count")
            expected = fingerprints
            cases.append(row)
    if len(cases) != 12:
        raise RuntimeError("Expected 12 benchmark configurations")
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pennylane": qml.__version__,
        "numpy": np.__version__,
        "build": build,
        "native_sha256": hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
        "channel_sha256": hashlib.sha256(Path(_channels.__file__).read_bytes()).hexdigest(),
        "device_sha256": hashlib.sha256(
            Path(_channels.__file__).with_name("device.py").read_bytes()
        ).hexdigest(),
        "cases": cases,
    }


if __name__ == "__main__":
    if sys.argv[1:2] == ["--case"]:
        wires, layers, p, threads = sys.argv[2:]
        output = measure(int(wires), int(layers), float(p), int(threads))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--build", required=True, help="Compiler and build configuration")
        args = parser.parse_args()
        output = run(args.build)
    print(json.dumps(output, indent=2, allow_nan=False))
