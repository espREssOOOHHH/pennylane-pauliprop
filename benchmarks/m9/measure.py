import json
import platform
import statistics
import sys
import time

import numpy as np
import pennylane as qml


def measure(m9a):
    channels = (qml.DepolarizingChannel, qml.AmplitudeDamping, qml.BitFlip, qml.PhaseFlip)
    if not m9a:
        channels += (qml.PhaseDamping,)
    rows = []
    for channel in channels:
        parameters = [0.075 * (layer + 1) for layer in range(8)]
        gates = [qml.H(wire) for wire in range(8)]
        slots = []
        for layer, theta in enumerate(parameters):
            slots.append(2 * layer)
            gates.extend(
                [qml.RY(theta, layer), qml.CNOT([layer, (layer + 1) % 8]), channel(0.25, layer)]
            )
        measurements = [
            qml.expval(pauli(a) @ qml.Z((a + 1) % 8)) for pauli in (qml.X, qml.Z) for a in range(8)
        ]
        tape = qml.tape.QuantumScript(gates, measurements, trainable_params=slots)
        cotangents = [(-1) ** i / (i + 1) for i in range(len(measurements))]
        serial = None
        for threads in (1, 4):
            device = qml.device("pauliprop.cpu", wires=8, threads=threads, storage="sorted")
            with qml.Tracker(device) as tracker:
                expected = device.execute_and_compute_vjp(tape, cotangents)
            if threads == 1:
                serial = expected
            np.testing.assert_equal(expected, serial)
            for _ in range(2):
                device.execute_and_compute_vjp(tape, cotangents)
            samples = []
            for _ in range(21):
                start = time.perf_counter_ns()
                device.execute_and_compute_vjp(tape, cotangents)
                samples.append((time.perf_counter_ns() - start) / 1e6)
            median = statistics.median(samples)
            rows.append(
                {
                    "channel": channel.__name__,
                    "threads": threads,
                    "milliseconds": samples,
                    "median_ms": median,
                    "mad_ms": statistics.median(abs(x - median) for x in samples),
                    "peak_workspace_bytes": tracker.history["peak_workspace_bytes"][0],
                }
            )
    return rows


if __name__ == "__main__":
    result = {"platform": platform.platform(), "cases": measure("--m9a" in sys.argv)}
    print(json.dumps(result, indent=2))
