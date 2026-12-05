"""M4 native first-order differentiation through PennyLane and the Device API."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest
from pennylane.devices import ExecutionConfig


def test_zero_primal_retains_derivative():
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, diff_method="device")
    def circuit(theta):
        qml.RX(theta, 0)
        return qml.expval(qml.Y(0))

    theta = qml.numpy.array(0.0, requires_grad=True)
    assert circuit(theta) == pytest.approx(0)
    assert qml.grad(circuit)(theta) == pytest.approx(-1)


def test_native_products_and_sparse_slots():
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.2, 0), qml.RY(0.3, 0), qml.RY(0.4, 0)],
        [qml.expval(qml.Z(0)), qml.expval(qml.X(0))],
        trainable_params=[0, 2],
    )
    jacobian = np.repeat([[-np.sin(0.9)], [np.cos(0.9)]], 2, axis=1)
    direction = np.array([0.4, 0.7])
    weights = np.array([-0.2, 0.3])
    values, jac = device.execute_and_compute_derivatives(tape)
    np.testing.assert_allclose(values, [np.cos(0.9), np.sin(0.9)])
    np.testing.assert_allclose(jac, jacobian)
    np.testing.assert_allclose(device.compute_jvp(tape, direction), jacobian @ direction)
    np.testing.assert_allclose(device.compute_vjp(tape, weights), jacobian.T @ weights)


@pytest.mark.parametrize("method", ["device", "best"])
def test_native_qnode_differentiates_decomposed_shared_parameter(method):
    def circuit(theta):
        qml.H(0)
        qml.CRY(theta**2, [0, 1])
        qml.adjoint(qml.RY)(theta, 1)
        return qml.expval(qml.Z(1))

    theta = qml.numpy.array(0.4, requires_grad=True)
    native = qml.QNode(circuit, qml.device("pauliprop.cpu", wires=2), diff_method=method)
    reference = qml.QNode(circuit, qml.device("default.qubit", wires=2))
    assert qml.grad(native)(theta) == pytest.approx(qml.grad(reference)(theta), abs=1e-12)


def test_local_gradient_uses_independent_measurement_masks():
    device = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.5, gradient_semantics="local_truncated"
    )

    def tape(angle):
        return qml.tape.QuantumScript(
            [qml.RY(angle, 0)],
            [qml.expval(qml.Z(0)), qml.expval(0.4 * qml.X(0))],
            trainable_params=[0],
        )

    theta = 0.3
    step = 1e-5
    finite_diff = (
        np.asarray(device.execute(tape(theta + step), ExecutionConfig(gradient_method=None)))
        - np.asarray(device.execute(tape(theta - step), ExecutionConfig(gradient_method=None)))
    ) / (2 * step)
    np.testing.assert_allclose(device.compute_derivatives(tape(theta)), finite_diff, atol=1e-10)
    np.testing.assert_allclose(device.compute_vjp(tape(theta), (2.0, 3.0)), [2 * finite_diff[0]])


def test_random_directions_match_independent_statevector_and_duality():
    rng = np.random.default_rng(7621)
    device = qml.device("pauliprop.cpu", wires=3)
    reference = qml.device("default.qubit", wires=3)

    def circuit(angles):
        qml.RX(angles[0], 0)
        qml.CNOT([0, 1])
        qml.PauliRot(angles[1], "XY", [2, 0])
        qml.RZ(angles[2], 1)
        qml.CY([1, 2])
        qml.RY(angles[3], 2)
        return qml.expval(qml.Z(0) @ qml.Z(2)), qml.expval(qml.Y(1) + 0.7 * qml.X(2))

    dense = qml.QNode(circuit, reference)

    def stacked(angles):
        return qml.math.stack(dense(angles))

    for _ in range(5):
        angles = qml.numpy.array(rng.uniform(-np.pi, np.pi, 4), requires_grad=True)
        tape = qml.tape.make_qscript(circuit)(angles).copy(trainable_params=[0, 1, 2, 3])
        direction, weights = rng.normal(size=4), rng.normal(size=2)
        jacobian = qml.jacobian(stacked)(angles)
        actual = device.compute_derivatives(tape)
        jvp = device.compute_jvp(tape, direction)
        vjp = device.compute_vjp(tape, weights)
        np.testing.assert_allclose(actual, jacobian, atol=3e-13)
        np.testing.assert_allclose(jvp, jacobian @ direction, atol=3e-13)
        np.testing.assert_allclose(vjp, jacobian.T @ weights, atol=3e-13)
        assert np.dot(weights, jvp) == pytest.approx(np.dot(direction, vjp), abs=3e-13)
        np.testing.assert_array_equal(device.compute_vjp(tape, [0.0, 0.0]), np.zeros(4))


@pytest.mark.parametrize("device_vjp", [False, True])
@pytest.mark.parametrize("grad_on_execution", [False, True])
def test_autograd_execution_config_paths(device_vjp, grad_on_execution):
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(
        device,
        diff_method="device",
        device_vjp=device_vjp,
        grad_on_execution=grad_on_execution,
    )
    def circuit(theta):
        qml.RY(theta, 0)
        return qml.expval(qml.X(0)), qml.expval(qml.Z(0))

    def stacked(theta):
        return qml.math.stack(circuit(theta))

    theta = qml.numpy.array(0.3, requires_grad=True)
    np.testing.assert_allclose(qml.jacobian(stacked)(theta), [np.cos(0.3), -np.sin(0.3)])


def test_native_broadcast_preserves_classical_jacobian():
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, diff_method="device")
    def circuit(theta):
        qml.RY(theta, 0)
        return qml.expval(qml.Z(0))

    angles = qml.numpy.array([0.0, 0.3, -0.4], requires_grad=True)
    np.testing.assert_allclose(qml.jacobian(circuit)(angles), np.diag(-np.sin(angles)), atol=1e-12)


def test_torch_gradient_and_jacobian():
    torch = pytest.importorskip("torch")
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, interface="torch", diff_method="device", device_vjp=True)
    def circuit(theta):
        qml.RY(theta**2, 0)
        return qml.expval(qml.X(0)), qml.expval(qml.Z(0))

    theta = torch.tensor(0.3, requires_grad=True, dtype=torch.float64)
    jacobian = torch.autograd.functional.jacobian(circuit, theta)
    assert float(jacobian[0]) == pytest.approx(0.6 * np.cos(0.09))
    assert float(jacobian[1]) == pytest.approx(-0.6 * np.sin(0.09))


def test_jax_non_jit_gradient_and_jacobian():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    experimental = pytest.importorskip("jax.experimental")
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, interface="jax", diff_method="device")
    def circuit(theta):
        qml.RY(theta**2, 0)
        return qml.expval(qml.X(0)), qml.expval(qml.Z(0))

    with experimental.enable_x64():
        theta = jnp.array(0.3)
        np.testing.assert_allclose(
            jax.jacobian(circuit)(theta), [0.6 * np.cos(0.09), -0.6 * np.sin(0.09)]
        )
        assert float(jax.grad(lambda x: circuit(x)[1])(theta)) == pytest.approx(-0.6 * np.sin(0.09))


def test_derivative_batch_shapes_tracker_and_validation():
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.expval(qml.Z(0))], trainable_params=[0])
    fixed = tape.copy(trainable_params=[])
    no_measurements = tape.copy(measurements=[], trainable_params=[0])
    assert device.compute_derivatives(()) == ()
    assert device.compute_derivatives(fixed) == ()
    assert device.compute_derivatives((fixed, no_measurements)) == ((), ())
    assert device.compute_jvp(fixed, ()) == 0.0
    assert device.compute_vjp(no_measurements, ()).tolist() == [0.0]
    assert device.compute_vjp(fixed, 1.0).shape == (0,)
    with qml.Tracker(device) as tracker:
        values, products = device.execute_and_compute_jvp((tape, tape), ((1.0,), (2.0,)))
    assert values == pytest.approx((np.cos(0.3), np.cos(0.3)))
    assert products == pytest.approx((-np.sin(0.3), -2 * np.sin(0.3)))
    assert tracker.totals["executions"] == 2
    assert tracker.totals["native_propagations"] == 2
    assert tracker.totals["execute_and_jvp_batches"] == 1
    assert tracker.history["near_truncation_boundary"] == [(False,), (False,)]
    with pytest.raises(ValueError, match="batch"):
        device.compute_jvp((tape,), ())
    with pytest.raises(ValueError, match="shape"):
        device.compute_vjp(tape, ())
    with pytest.raises(ValueError, match="finite"):
        device.compute_jvp(tape, (np.inf,))
    with pytest.raises(ValueError, match="real"):
        device.compute_vjp(tape, (1j,))
    config = ExecutionConfig(gradient_method="device")
    effective = device.setup_execution_config(config)
    assert effective.gradient_method == "device"
    assert effective.use_device_gradient is True
    assert effective.grad_on_execution is False
    assert config.use_device_gradient is None
    assert not device.supports_jvp(ExecutionConfig(gradient_method="device", derivative_order=2))


def test_weight_cutoff_preserves_zero_primal_supported_word():
    tape = qml.tape.QuantumScript(
        [qml.IsingXX(0.0, [0, 1])], [qml.expval(qml.Y(0))], trainable_params=[0]
    )
    # The derivative word ZX has weight two. An initial X flip on wire 1 would
    # not change its zero overlap; rotate the basis of wire 1 with Hadamard.
    tape = tape.copy(operations=[qml.H(1), *tape.operations], trainable_params=[0])
    for weight, expected in ((1, 0.0), (2, -1.0)):
        device = qml.device(
            "pauliprop.cpu", wires=2, max_weight=weight, gradient_semantics="local_truncated"
        )
        assert device.compute_derivatives(tape) == pytest.approx(expected)
        assert device.compute_jvp(tape, 1.0) == pytest.approx(expected)


_REWIND_ORACLE = json.loads(
    (Path(__file__).parent / "fixtures/julia/rewind_v0.9.2.json").read_text()
)


def test_rewind_oracle_provenance():
    export = Path(__file__).parents[1] / "reference/julia/export_gradients.jl"
    assert hashlib.sha256(export.read_bytes()).hexdigest() == _REWIND_ORACLE["exporter_sha256"]
    assert _REWIND_ORACLE["upstream_commit"] == "26d7f2d33c0ee986c876727901f7e196b08c55e8"


@pytest.mark.parametrize("case", _REWIND_ORACLE["cases"], ids=lambda case: case["id"])
def test_rewind_matches_pinned_julia(case):
    wires = list(range(case["width"]))
    operations, slots = [], []
    if case["one_bits"]:
        operations.append(qml.BasisState([int(w in case["one_bits"]) for w in wires], wires))
    parameter_index = len(operations)
    for gate in case["gates"]:
        angle = gate["angle"]
        targets = gate["wires"]
        if angle is None:
            operations.append(getattr(qml, gate["word"])(wires=targets))
        else:
            operations.append(qml.PauliRot(angle, gate["word"], targets))
            slots.append(parameter_index)
            parameter_index += 1
    paulis = {"I": qml.I, "X": qml.X, "Y": qml.Y, "Z": qml.Z}
    observable = qml.sum(
        *(
            term["coeff"]
            * qml.prod(*(paulis[letter](wire) for wire, letter in enumerate(term["word"])))
            for term in case["terms"]
        )
    )
    tape = qml.tape.QuantumScript(operations, [qml.expval(observable)], trainable_params=slots)
    device = qml.device(
        "pauliprop.cpu",
        wires=wires,
        gradient_semantics="approximate_rewind",
        min_abs_coeff=case["threshold"],
        max_weight=case["weight"],
    )
    config = ExecutionConfig(gradient_method="device")
    assert device.supports_derivatives(config, tape)
    assert device.supports_vjp(config, tape)
    assert not device.supports_jvp(config, tape)
    with pytest.raises(ValueError, match="Rewind"):
        device.compute_jvp(tape, np.ones(len(slots)))
    value, gradient = device.execute_and_compute_derivatives(tape)
    assert value == pytest.approx(device.execute(tape), abs=1e-12)
    assert value == pytest.approx(case["value"], abs=1e-12)
    np.testing.assert_allclose(np.atleast_1d(gradient), case["gradient"], atol=1e-12)
    np.testing.assert_array_equal(device.compute_vjp(tape, -0.5), -0.5 * np.atleast_1d(gradient))

    exact = qml.device("pauliprop.cpu", wires=wires).compute_derivatives(tape)
    np.testing.assert_allclose(np.atleast_1d(exact), case["exact_parameter_shift"], atol=1e-12)
    if case["id"] == "truncated-zero":
        assert not np.allclose(gradient, exact)


def test_local_and_rewind_gradients_have_distinct_semantics_and_diagnostics():
    theta = 1.2
    tape = qml.tape.QuantumScript([qml.RY(theta, 0)], [qml.expval(qml.X(0))], trainable_params=[0])
    with pytest.raises(ValueError, match="Rewind requires"):
        qml.device("pauliprop.cpu", wires=1, gradient_engine="rewind", gradient_semantics="exact")
    options = {"wires": 1, "min_abs_coeff": 0.5}
    with pytest.raises(ValueError, match="lossless"):
        qml.device("pauliprop.cpu", **options).compute_derivatives(tape)
    local = qml.device("pauliprop.cpu", gradient_semantics="local_truncated", **options)
    rewind = qml.device(
        "pauliprop.cpu",
        gradient_engine="rewind",
        gradient_semantics="approximate_rewind",
        **options,
    )
    with qml.Tracker(rewind) as tracker:
        value, derivative = rewind.execute_and_compute_derivatives(tape)
    assert value == pytest.approx(np.sin(theta))
    assert derivative == 0.0
    assert local.compute_derivatives(tape) == pytest.approx(np.cos(theta))
    assert tracker.totals["native_propagations"] == 1
    assert tracker.history["rewind_stats"][0][0]["discarded_l1"] > 0


def test_native_derivative_support_checks_preconditions():
    device = qml.device("pauliprop.cpu", wires=1)
    config = ExecutionConfig(gradient_method="device")
    tape = qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.expval(qml.Z(0))], trainable_params=[0])
    assert not device.supports_derivatives(config, tape.copy(shots=4))
    assert not device.supports_derivatives(
        config, tape.copy(operations=[qml.AmplitudeDamping(0.2, 0)])
    )
    observable = tape.copy(measurements=[qml.expval(0.3 * qml.Z(0))], trainable_params=[0, 1])
    assert not device.supports_derivatives(config, observable)
    with pytest.raises(ValueError, match="trainable observable"):
        device.compute_derivatives(observable)
    phase = tape.copy(operations=[qml.GlobalPhase(0.1)], trainable_params=[0])
    assert device.compute_derivatives(phase) == 0.0
