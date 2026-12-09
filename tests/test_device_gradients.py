"""M4 native first-order differentiation through PennyLane and the Device API."""

import hashlib
import json
import tomllib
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
    reference = Path(__file__).parents[1] / "reference/julia"
    for field, filename in (
        ("exporter_sha256", "export_gradients.jl"),
        ("project_sha256", "Project.toml"),
        ("manifest_sha256", "Manifest.toml"),
    ):
        assert (
            hashlib.sha256((reference / filename).read_bytes()).hexdigest() == _REWIND_ORACLE[field]
        )
    manifest = tomllib.loads((reference / "Manifest.toml").read_text())
    (upstream,) = manifest["deps"]["PauliPropagation"]
    assert _REWIND_ORACLE["upstream_commit"] == upstream["repo-rev"]
    assert _REWIND_ORACLE["upstream_tree"] == upstream["git-tree-sha1"]
    assert _REWIND_ORACLE["schema"] == 2
    assert len({case["id"] for case in _REWIND_ORACLE["cases"]}) == len(_REWIND_ORACLE["cases"])


@pytest.mark.parametrize("case", _REWIND_ORACLE["cases"], ids=lambda case: case["id"])
def test_rewind_matches_pinned_julia(case):
    wires = list(range(case["width"]))
    operations, slots = [], []
    if case["one_bits"]:
        operations.append(qml.BasisState([int(w in case["one_bits"]) for w in wires], wires))
    parameter_index = len(operations)
    rotation_index = 0
    for gate in case["gates"]:
        angle = gate["angle"]
        targets = gate["wires"]
        if angle is None:
            operations.append(getattr(qml, gate["word"])(wires=targets))
        else:
            operations.append(qml.PauliRot(angle, gate["word"], targets))
            if rotation_index in case["trainable"]:
                slots.append(parameter_index)
            rotation_index += 1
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
    with qml.Tracker(device) as tracker:
        value, gradient = device.execute_and_compute_derivatives(tape)
    normalized = case["sds_normalized"]
    assert value == pytest.approx(device.execute(tape), abs=1e-12)
    assert value == pytest.approx(normalized["value"], abs=1e-12)
    np.testing.assert_allclose(np.atleast_1d(gradient), normalized["gradient"], atol=1e-12)
    np.testing.assert_array_equal(device.compute_vjp(tape, -0.5), -0.5 * np.atleast_1d(gradient))
    for direction, key in (("forward_trace", "pauli_stats"), ("undo_trace", "rewind_stats")):
        trace = normalized[direction]
        expected_order = list(range(len(case["gates"])))
        assert [step["gate"] for step in trace] == (
            expected_order[::-1] if direction == "forward_trace" else expected_order
        )
        for step in trace:
            assert {row["word"] for row in step["retained"]} <= set(step["support"])
            if direction == "undo_trace":
                assert {row["word"] for row in step["dual"]} <= set(step["support"])
        (stats,) = tracker.history[key][0]
        for field in ("discarded_l1", "discarded_l2_squared"):
            assert stats[field] == pytest.approx(sum(step[field] for step in trace), abs=1e-12)
        # Exact cancelled zeros and FP64 residues can differ across reduction orders.
        if case["id"] in {"undo-loss", "truncated-zero", "combined-crossing"}:
            assert stats["discarded_terms"] == sum(step["discarded_terms"] for step in trace)

    exact_device = qml.device("pauliprop.cpu", wires=wires)
    exact_value, exact = exact_device.execute_and_compute_derivatives(tape)
    assert exact_value == pytest.approx(case["exact"]["value"], abs=1e-12)
    np.testing.assert_allclose(np.atleast_1d(exact), case["exact"]["gradient"], atol=1e-12)
    local_device = qml.device(
        "pauliprop.cpu",
        wires=wires,
        gradient_semantics="local_truncated",
        min_abs_coeff=case["threshold"],
        max_weight=case["weight"],
    )
    local_value, local = local_device.execute_and_compute_derivatives(tape)
    assert local_value == pytest.approx(value, abs=1e-12)
    np.testing.assert_allclose(np.atleast_1d(local), normalized["local_gradient"], atol=1e-12)

    native = case["julia_native"]
    if case["id"] == "clifford-shortcut-nothing":
        assert native["value"] == pytest.approx(0.05)
        assert value == 0.0
    else:
        assert native["value"] == pytest.approx(value, abs=1e-12)
        np.testing.assert_allclose(native["gradient"], np.atleast_1d(gradient), atol=1e-12)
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


@pytest.mark.parametrize("method", ["device", "best"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_broadcast_phase_shift_preserves_classical_chain_rule(method, adjoint):
    @qml.qnode(qml.device("pauliprop.cpu", wires=1), diff_method=method)
    def circuit(theta):
        qml.H(0)
        gate = qml.adjoint(qml.PhaseShift) if adjoint else qml.PhaseShift
        gate(theta, 0)
        return qml.expval(qml.X(0)), qml.expval(qml.Y(0))

    theta = qml.numpy.array([0.1, 0.4], requires_grad=True)
    sign = -1 if adjoint else 1
    values = circuit(theta)
    assert isinstance(values, tuple)
    assert [value.shape for value in values] == [(2,), (2,)]
    np.testing.assert_allclose(values, [np.cos(theta), sign * np.sin(theta)])
    jacobian = qml.jacobian(lambda x: qml.math.stack(circuit(x)))(theta)
    np.testing.assert_allclose(jacobian, [np.diag(-np.sin(theta)), sign * np.diag(np.cos(theta))])


def test_rewind_rejects_jax_device_products_at_configuration():
    device = qml.device("pauliprop.cpu", wires=1, gradient_semantics="approximate_rewind")
    config = ExecutionConfig(
        gradient_method="device", interface="jax", use_device_jacobian_product=True
    )
    with pytest.raises(ValueError, match="Rewind.*JVP"):
        device.setup_execution_config(config)


def test_device_options_cannot_silently_override_limits():
    device = qml.device("pauliprop.cpu", wires=1)
    config = ExecutionConfig(gradient_method="device", device_options={"max_gradient_terms": 0})
    with pytest.raises(ValueError, match="device_options"):
        device.compute_derivatives((), config)


@pytest.mark.parametrize("joint", [False, True])
def test_rewind_jax_workflow_requires_jvp_only_for_device_products(joint):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    device = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.5, gradient_semantics="approximate_rewind"
    )

    def circuit(theta):
        qml.RY(theta, 0)
        return qml.expval(qml.X(0))

    theta = jnp.array(1.2)
    accepted = qml.QNode(
        circuit,
        device,
        interface="jax",
        diff_method="device",
        device_vjp=False,
        grad_on_execution=joint,
    )
    assert float(jax.grad(accepted)(theta)) == 0.0
    assert float(jax.jvp(accepted, (theta,), (jnp.ones_like(theta),))[1]) == 0.0
    rejected = qml.QNode(
        circuit,
        device,
        interface="jax",
        diff_method="device",
        device_vjp=True,
        grad_on_execution=joint,
    )
    for differentiate in (
        lambda: jax.grad(rejected)(theta),
        lambda: jax.jvp(rejected, (theta,), (jnp.ones_like(theta),)),
    ):
        with pytest.raises((ValueError, qml.exceptions.QuantumFunctionError), match="device|JVP"):
            differentiate()


@pytest.mark.parametrize("interface", ["autograd", "torch", "jax"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_partially_trainable_compound_coordinates(interface, adjoint):
    def circuit(theta):
        qml.H(0)
        gate = qml.adjoint(qml.Rot) if adjoint else qml.Rot
        gate(theta, 0.31, theta**2, 0)
        qml.CRX(theta, [0, 1])
        qml.CRZ(theta**2, [0, 1])
        return qml.expval(qml.X(0)), qml.expval(qml.Y(0)), qml.expval(qml.Z(0))

    native = qml.QNode(
        circuit, qml.device("pauliprop.cpu", wires=2), diff_method="device", interface=interface
    )
    reference = qml.QNode(
        circuit, qml.device("default.qubit", wires=2), diff_method="backprop", interface=interface
    )
    if interface == "autograd":
        theta = qml.numpy.array(0.37, requires_grad=True)
        for index in range(3):
            assert qml.grad(lambda x, index=index: native(x)[index])(theta) == pytest.approx(
                qml.grad(lambda x, index=index: reference(x)[index])(theta), abs=1e-12
            )
    elif interface == "torch":
        torch = pytest.importorskip("torch")
        theta = torch.tensor(0.37, requires_grad=True, dtype=torch.float64)
        actual = torch.autograd.functional.jacobian(native, theta)
        expected = torch.autograd.functional.jacobian(reference, theta)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    else:
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        experimental = pytest.importorskip("jax.experimental")
        with experimental.enable_x64():
            theta = jnp.array(0.37)
            np.testing.assert_allclose(
                jax.jacobian(native)(theta), jax.jacobian(reference)(theta), atol=1e-12
            )


@pytest.mark.parametrize("parameters", range(3))
@pytest.mark.parametrize("measurements", range(3))
def test_all_derivative_entry_points_preserve_tape_shapes(parameters, measurements):
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.2, 0), qml.RY(0.3, 0)],
        [qml.expval(qml.X(0)), qml.expval(qml.Z(0))][:measurements],
        trainable_params=list(range(parameters)),
    )
    direction = np.ones(parameters)
    weights = np.arange(1, measurements + 1)

    base = np.array([np.cos(0.5), -np.sin(0.5)])[:measurements]
    expected = np.tile(base[:, None], (1, parameters))
    value, jac = device.execute_and_compute_derivatives(tape)
    assert value == device.execute(tape)
    np.testing.assert_array_equal(jac, device.compute_derivatives(tape))
    np.testing.assert_allclose(np.asarray(jac).reshape(measurements, parameters), expected)
    if parameters == measurements == 1:
        assert isinstance(jac, np.ndarray) and jac.shape == ()
    if measurements > 1:
        assert isinstance(jac, tuple) and len(jac) == measurements
    value_jvp, jvp = device.execute_and_compute_jvp((tape,), (direction,))
    assert value_jvp == (value,)
    np.testing.assert_array_equal(jvp, device.compute_jvp((tape,), (direction,)))
    np.testing.assert_allclose(np.asarray(jvp[0]).reshape(measurements), expected @ direction)
    value_vjp, vjp = device.execute_and_compute_vjp((tape,), (weights,))
    assert value_vjp == (value,)
    assert vjp[0].shape == (parameters,)
    np.testing.assert_array_equal(vjp, device.compute_vjp((tape,), (weights,)))
    np.testing.assert_allclose(vjp[0], expected.T @ weights)
    assert device.execute_and_compute_vjp((), ()) == ((), ())


def test_invalid_second_tape_preserves_completed_tracker_entries():
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.expval(qml.Z(0))], trainable_params=[0])
    invalid = tape.copy(shots=5)
    with qml.Tracker(device) as tracker:
        with pytest.raises(ValueError, match="Finite shots"):
            device.execute_and_compute_vjp((tape, invalid), ((1.0,), (1.0,)))
    assert tracker.totals["executions"] == 1
    assert "execute_and_vjp_batches" not in tracker.totals
    assert device.compute_vjp(tape, 1.0) == pytest.approx([-np.sin(0.3)])


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_local_signed_threshold_equality_and_neighbor(sign):
    theta = 0.4
    tape = qml.tape.QuantumScript(
        [qml.RY(theta, 0)], [qml.expval(sign * qml.X(0))], trainable_params=[0]
    )
    from math import nextafter, sin

    for threshold, kept in ((sin(theta), True), (nextafter(sin(theta), np.inf), False)):
        device = qml.device(
            "pauliprop.cpu", wires=1, min_abs_coeff=threshold, gradient_semantics="local_truncated"
        )
        with qml.Tracker(device) as tracker:
            value, jac = device.execute_and_compute_derivatives(tape)
            jvp_value, jvp = device.execute_and_compute_jvp(tape, 1.0)
        assert tracker.history["near_truncation_boundary"] == [(True,), (True,)]
        assert value == jvp_value == device.execute(tape)
        assert jac == pytest.approx(sign * np.cos(theta) if kept else 0.0, abs=1e-12)
        assert jvp == pytest.approx(jac, abs=1e-12)


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_jvp_budget_counts_distinct_keys_after_duplicate_contributions(budget):
    device = qml.device("pauliprop.cpu", wires=1, max_gradient_terms=budget)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0)], [qml.expval(qml.X(0) + qml.Z(0))], trainable_params=[0]
    )
    if budget < 2:
        with pytest.raises(RuntimeError, match="max_gradient_terms"):
            device.execute_and_compute_jvp(tape, 1.0)
    else:
        _, jvp = device.execute_and_compute_jvp(tape, 1.0)
        assert jvp == pytest.approx(np.cos(0.4) - np.sin(0.4))


@pytest.mark.parametrize(
    ("limit", "value"),
    [("max_terms", 1), ("max_input_contributions", 0), ("max_gradient_terms", 1)],
)
def test_zero_cotangent_respects_each_budget(limit, value):
    tape = qml.tape.QuantumScript([qml.RY(0.4, 0)], [qml.expval(qml.X(0))], trainable_params=[0])
    device = qml.device("pauliprop.cpu", wires=1, **{limit: value})
    with pytest.raises((ValueError, RuntimeError), match=limit):
        device.execute_and_compute_vjp(tape, 0.0)


def test_local_products_have_independent_masks_and_stable_finite_difference():
    device = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.5, gradient_semantics="local_truncated"
    )

    def tape(theta):
        return qml.tape.QuantumScript(
            [qml.RY(theta, 0)],
            [qml.expval(qml.Z(0)), qml.expval(0.4 * qml.X(0))],
            trainable_params=[0],
        )

    theta = 0.4
    inputs = tape(theta)
    value, local = device.execute_and_compute_derivatives(inputs)
    np.testing.assert_allclose(value, [np.cos(theta), 0])
    np.testing.assert_allclose(local, [-np.sin(theta), 0])
    for step in (1e-4, 1e-5, 1e-6):
        left = np.asarray(device.execute(tape(theta - step)))
        right = np.asarray(device.execute(tape(theta + step)))
        np.testing.assert_allclose(local, (right - left) / (2 * step), atol=1e-9)
    _, jvp = device.execute_and_compute_jvp(inputs, 2)
    _, vjp = device.execute_and_compute_vjp(inputs, (2, 3))
    np.testing.assert_allclose(jvp, [-2 * np.sin(theta), 0])
    np.testing.assert_allclose(vjp, [-2 * np.sin(theta)])


@pytest.mark.parametrize("width", [65, 129, 257, 512])
def test_zero_tangent_across_pauli_limbs_and_weight_masks(width):
    a, b = width - 2, width - 1
    tape = qml.tape.QuantumScript(
        [qml.BasisState([1], b), qml.H(a), qml.IsingXX(0.0, [a, b])],
        [qml.expval(qml.Y(b))],
        trainable_params=[1],
    )
    for weight, derivative in ((1, 0.0), (2, 1.0)):
        device = qml.device(
            "pauliprop.cpu", wires=width, max_weight=weight, gradient_semantics="local_truncated"
        )
        assert device.compute_derivatives(tape) == pytest.approx(derivative)
        assert device.compute_jvp(tape, 1.0) == pytest.approx(derivative)


def test_shared_opposite_rotations_cancel_user_derivative():
    @qml.qnode(qml.device("pauliprop.cpu", wires=1), diff_method="device")
    def circuit(theta):
        qml.RY(theta, 0)
        qml.RY(-theta, 0)
        return qml.expval(qml.X(0))

    angle = qml.numpy.array(0.4, requires_grad=True)
    assert circuit(angle) == pytest.approx(0.0, abs=1e-12)
    assert qml.grad(circuit)(angle) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("kind", ["U1", "U2", "U3", "GlobalPhase"])
def test_mixed_scalar_and_fixed_singleton_broadcast(kind):
    def circuit(theta):
        qml.H(0)
        fixed = np.array([0.45])
        qml.RY(fixed, 0)
        if kind == "U2":
            qml.U2(theta, 0.12, 0)
        elif kind == "U3":
            qml.U3(theta, 0.12, theta**2, 0)
        elif kind == "GlobalPhase":
            qml.adjoint(qml.GlobalPhase)(theta**2)
            qml.RZ(theta, 0)
        else:
            qml.U1(theta, 0)
        return qml.expval(qml.X(0)), qml.expval(qml.Z(0))

    native = qml.QNode(circuit, qml.device("pauliprop.cpu", wires=1), diff_method="device")
    reference = qml.QNode(circuit, qml.device("default.qubit", wires=1), diff_method="backprop")
    theta = qml.numpy.array(0.43, requires_grad=True)
    assert [item.shape for item in native(theta)] == [(1,), (1,)]
    np.testing.assert_allclose(native(theta), reference(theta), atol=1e-12)
    native_jac = qml.jacobian(lambda x: qml.math.stack(native(x)))(theta)
    expected_jac = qml.jacobian(lambda x: qml.math.stack(reference(x)))(theta)
    assert native_jac.shape == (2, 1)
    np.testing.assert_allclose(native_jac, expected_jac, atol=1e-12)


def test_native_qml_execute_preserves_lowered_compound_slots():
    device = qml.device("pauliprop.cpu", wires=1)
    theta = qml.numpy.array(0.43, requires_grad=True)

    def workflow(x):
        tape = qml.tape.QuantumScript(
            [qml.H(0), qml.PhaseShift(x, 0)], [qml.expval(qml.X(0))], trainable_params=[0]
        )
        return qml.execute((tape,), device, diff_method="device", interface="autograd")[0]

    assert workflow(theta) == pytest.approx(np.cos(theta))
    assert qml.grad(workflow)(theta) == pytest.approx(-np.sin(theta))
    with pytest.raises(ValueError, match="preprocessed"):
        device.compute_derivatives(
            qml.tape.QuantumScript(
                [qml.PhaseShift(theta, 0)], [qml.expval(qml.X(0))], trainable_params=[0]
            )
        )


@pytest.mark.parametrize("joint", [False, True])
def test_autograd_rewind_native_vjp_tracker(joint):
    device = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.5, gradient_semantics="approximate_rewind"
    )

    @qml.qnode(
        device, interface="autograd", diff_method="device", device_vjp=True, grad_on_execution=joint
    )
    def circuit(theta):
        qml.RY(theta, 0)
        return qml.expval(qml.X(0)), qml.expval(2.0 * qml.X(0))

    theta = qml.numpy.array(1.2, requires_grad=True)
    with qml.Tracker(device) as tracker:
        actual = qml.grad(lambda x: 2 * circuit(x)[0] - 3 * circuit(x)[1])(theta)
    expected = -6 * np.cos(theta)
    assert actual == pytest.approx(expected)
    assert tracker.totals["vjps"] >= 1
    assert tracker.history["rewind_stats"]


def test_rewind_joint_vjp_preserves_independent_observable_diagnostics():
    theta = 1.2
    tape = qml.tape.QuantumScript(
        [qml.RY(theta, 0)],
        [qml.expval(qml.X(0)), qml.expval(2.0 * qml.X(0))],
        trainable_params=[0],
    )
    device = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.5, gradient_semantics="approximate_rewind"
    )
    with qml.Tracker(device) as tracker:
        values, product = device.execute_and_compute_vjp(tape, (2.0, -3.0))
        standalone = device.compute_vjp(tape, (2.0, -3.0))
    assert values == pytest.approx([np.sin(theta), 2 * np.sin(theta)])
    np.testing.assert_array_equal(product, standalone)
    np.testing.assert_allclose(product, [-6 * np.cos(theta)])
    assert tracker.totals["executions"] == 1
    assert tracker.totals["native_propagations"] == 2
    assert tracker.history["rewind_stats"][0] == tracker.history["rewind_stats"][1]
    (forward,) = tracker.history["pauli_stats"]
    assert forward[0]["discarded_l1"] == pytest.approx(np.cos(theta))
    assert forward[1]["discarded_l1"] == 0.0


def test_torch_rewind_uses_estimated_native_vjp():
    torch = pytest.importorskip("torch")
    device = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.5, gradient_semantics="approximate_rewind"
    )

    @qml.qnode(device, interface="torch", diff_method="device", device_vjp=True)
    def circuit(theta):
        qml.RY(theta, 0)
        return qml.expval(qml.X(0)), qml.expval(2.0 * qml.X(0))

    theta = torch.tensor(1.2, requires_grad=True, dtype=torch.float64)
    with qml.Tracker(device) as tracker:
        first, second = circuit(theta)
        (gradient,) = torch.autograd.grad(2 * first - 3 * second, theta)
    assert float(gradient) == pytest.approx(-6 * np.cos(1.2))
    assert tracker.totals["vjps"] == 1
