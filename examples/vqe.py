"""A small analytic VQE using the installed PauliProp PennyLane plugin."""

import pennylane as qml
from pennylane import numpy as np


def main():
    device = qml.device("pauliprop.cpu", wires=2)
    hamiltonian = 0.7 * qml.Z(0) + 0.2 * qml.Z(1) + 0.1 * (qml.X(0) @ qml.X(1))

    @qml.qnode(device, diff_method="parameter-shift")
    def energy(angles):
        qml.RY(angles[0], wires=0)
        qml.RY(angles[1], wires=1)
        qml.CNOT(wires=[0, 1])
        return qml.expval(hamiltonian)

    angles = np.array([0.2, -0.1], requires_grad=True)
    initial = float(energy(angles))
    for _ in range(10):
        angles = angles - 0.2 * qml.grad(energy)(angles)
    final = float(energy(angles))
    print(f"initial={initial:.8f} final={final:.8f}")
    if final >= initial:
        raise RuntimeError("VQE energy did not decrease")


if __name__ == "__main__":
    main()
