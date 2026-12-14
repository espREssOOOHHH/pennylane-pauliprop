"""T35/T36 acceptance check for an installed native wheel."""

import math
import os
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path

LICENSE_FILES = ("LICENSE", "NOTICE", "licenses/nanobind.txt", "licenses/robin-map.txt")


def reject_external_calls(event, _args):
    if event in {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.exec",
        "socket.connect",
        "socket.getaddrinfo",
    }:
        raise RuntimeError(f"Unexpected external call during wheel smoke test: {event}")


def main():
    assert sys.prefix != sys.base_prefix, "Run the smoke test in an isolated virtual environment"
    installed = distribution("pennylane-pauliprop")
    assert "Root-Is-Purelib: false" in (installed.read_text("WHEEL") or "")
    assert installed.metadata.get("License-Expression") == "Apache-2.0 AND BSD-3-Clause AND MIT"
    assert set(installed.metadata.get_all("License-File", [])) == set(LICENSE_FILES)
    license_dir = next(item.parent / "licenses" for item in installed.files if item.name == "WHEEL")
    for name in LICENSE_FILES:
        assert installed.locate_file(license_dir / name).stat().st_size > 0

    # Expose only the isolated environment's executables during the runtime check.
    os.environ["PATH"] = str(Path(sys.executable).parent)
    assert shutil.which("julia") is None
    sys.addaudithook(reject_external_calls)

    import pennylane as qml
    import pennylane_pauliprop as plugin
    from pennylane_pauliprop import _core

    assert installed.version == plugin.__version__ == _core.__version__
    assert Path(_core.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    device = qml.device("pauliprop.cpu", wires=["control", "target"], storage="sorted", threads=2)

    @qml.qnode(device, diff_method="device")
    def circuit(theta):
        qml.RY(theta, "control")
        qml.CNOT(["control", "target"])
        return qml.expval(qml.Z("target")), qml.expval(qml.Z("control"))

    angle = qml.numpy.array(0.4, requires_grad=True)
    values = circuit(angle)
    for value in values:
        assert math.isclose(value, math.cos(0.4), rel_tol=1e-12)
    for measurement in (0, 1):
        actual = qml.grad(lambda theta, index=measurement: circuit(theta)[index])(angle)
        assert math.isclose(actual, -math.sin(0.4), rel_tol=1e-12)

    @qml.qnode(device, diff_method="device")
    def noisy(theta):
        qml.RY(theta, "control")
        qml.AmplitudeDamping(0.25, "control")
        return qml.expval(qml.Z("control"))

    assert math.isclose(noisy(angle), 0.75 * math.cos(0.4) + 0.25, rel_tol=1e-12)
    assert math.isclose(qml.grad(noisy)(angle), -0.75 * math.sin(0.4), rel_tol=1e-12)
    assert math.isclose(noisy(math.pi), -0.5, rel_tol=1e-12)

    @qml.qnode(device, diff_method="device")
    def probabilities(theta):
        qml.RY(theta, "control")
        return qml.probs(wires=["control"])

    distribution_values = probabilities(angle)
    jacobian = qml.jacobian(probabilities)(angle)
    assert distribution_values.shape == jacobian.shape == (2,)
    assert math.isclose(distribution_values[0], math.cos(0.2) ** 2, rel_tol=1e-12)
    assert math.isclose(distribution_values[1], math.sin(0.2) ** 2, rel_tol=1e-12)
    assert math.isclose(jacobian[0], -math.sin(0.4) / 2, rel_tol=1e-12)
    assert math.isclose(jacobian[1], math.sin(0.4) / 2, rel_tol=1e-12)

    @qml.qnode(device, diff_method=None)
    def variance():
        return qml.var(1e8 * qml.Z("control") + qml.X("control"))

    assert math.isclose(variance(), 1.0, rel_tol=1e-12)

    @qml.qnode(device, diff_method="device")
    def dephasing(theta):
        qml.RY(theta, "control")
        qml.PhaseDamping(0.75, "control")
        return qml.expval(qml.X("control"))

    @qml.qnode(device, diff_method=None)
    def pauli_flips():
        qml.Hadamard("control")
        qml.PhaseFlip(0.25, "control")
        qml.BitFlip(0.25, "target")
        return qml.expval(qml.X("control")), qml.expval(qml.Z("target"))

    assert math.isclose(dephasing(angle), 0.5 * math.sin(0.4), rel_tol=1e-12)
    assert math.isclose(qml.grad(dephasing)(angle), 0.5 * math.cos(0.4), rel_tol=1e-12)
    for value in pauli_flips():
        assert math.isclose(value, 0.5, rel_tol=1e-12)

    shared = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=2)
    suffix = qml.tape.QuantumScript(
        [qml.RY(0.4, 0), plugin.CorrelatedXXFlip(0.25, [0, 1])],
        [qml.expval(qml.Z(0))],
        trainable_params=[0],
    )
    data = [[0.0, 0.0], [0.2, 0.0]]
    values = shared.shared_forward(suffix, data)
    for row, theta in enumerate((0.4, 0.6)):
        assert math.isclose(values[row, 0], 0.5 * math.cos(theta), abs_tol=1e-12)
    grad = shared.shared_vjp(suffix, data, [[1.0], [-1.0]])
    assert math.isclose(grad[0], 0.5 * (math.sin(0.6) - math.sin(0.4)), abs_tol=1e-12)
    dx, dw = shared.shared_vjp(suffix, data, [[1.0], [-1.0]], return_input_grad=True)
    solo = shared.shared_input_vjp(suffix, data, [[1.0], [-1.0]])
    assert dx.shape == solo.shape == (2, 2)
    assert math.isclose(dw[0], grad[0], abs_tol=1e-12)
    for result in (dx, solo):
        assert math.isclose(result[0, 0], -0.5 * math.sin(0.4), abs_tol=1e-12)
        assert math.isclose(result[1, 0], 0.5 * math.sin(0.6), abs_tol=1e-12)
        assert result[0, 1] == result[1, 1] == 0.0
    folded = qml.device("pauliprop.cpu", wires=1, product_prefix=2)
    tape = qml.tape.QuantumScript(
        [qml.H(0), qml.RY(0.2, 0)], [qml.expval(qml.Z(0))], trainable_params=[]
    )
    assert math.isclose(folded.execute(tape), -math.sin(0.2), abs_tol=1e-12)

    print(f"Verified pennylane-pauliprop {installed.version} on Python {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
