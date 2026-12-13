"""Small synthetic encoding stress case. No real training data or timing claims."""

import json

import numpy as np
import pennylane as qml


def probe(width=10):
    inputs = [qml.RY(0.17 + i * 0.03, i) for i in range(width)]
    tape = qml.tape.QuantumScript(
        [*inputs, qml.RY(0.23, 0)],
        [qml.expval(qml.prod(*(qml.Z(i) for i in range(width))))],
        trainable_params=[width],
    )
    rows = []
    for prefix in (0, width):
        dev = qml.device("pauliprop.cpu", product_prefix=prefix)
        with qml.Tracker(dev) as tracker:
            result = dev.execute_and_compute_derivatives(tape)
        h = tracker.history
        rows.append(
            dict(
                prefix=prefix,
                gates=h["native_gate_count"][0],
                peak_terms=h["pauli_stats"][0][0]["peak_terms"],
                pmr=h["peak_workspace_bytes"][0],
                result=np.asarray(result).tolist(),
            )
        )
    np.testing.assert_allclose(rows[0]["result"], rows[1]["result"], atol=1e-12, rtol=1e-10)
    return rows


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
