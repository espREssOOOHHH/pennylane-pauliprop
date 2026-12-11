import numpy as np
import pennylane as qml
import pytest
from pennylane.devices import ExecutionConfig


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("noisy", [False, True])
def test_marginals_preserve_requested_wire_order_and_mixed_measurements(storage, noisy):
    wires = ["left", 44, "right"]
    ours = qml.device("pauliprop.cpu", wires=wires, storage=storage, threads=4)
    dense = qml.device("default.mixed" if noisy else "default.qubit", wires=wires)

    def circuit():
        qml.RY(0.73, "left")
        qml.CNOT(["left", "right"])
        qml.X(44)
        qml.RX(-0.2, "right")
        if noisy:
            qml.AmplitudeDamping(0.35, "right")
        return (
            qml.probs(wires=["right", 44]),
            qml.expval(qml.Z("left")),
            qml.probs(),
        )

    actual = qml.QNode(circuit, ours, diff_method=None)()
    expected = qml.QNode(circuit, dense, diff_method=None)()
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference, atol=1e-10, rtol=1e-9)
    assert np.sum(actual[0]) == pytest.approx(1.0)


def test_sparse_probabilities_at_wire_limit_and_tracker_counts():
    device = qml.device("pauliprop.cpu", wires=512, threads=4)
    tape = qml.tape.QuantumScript(
        [qml.X(511)], [qml.probs(wires=[511, 0]), qml.probs(wires=[64]), qml.expval(qml.Z(0))]
    )
    with qml.Tracker(device) as tracker:
        two_wires, one_wire, expectation = device.execute(tape)
    np.testing.assert_array_equal(two_wires, [0, 0, 1, 0])
    np.testing.assert_array_equal(one_wire, [1, 0])
    assert expectation == 1.0
    assert tracker.totals["native_propagations"] == 5
    assert len(tracker.history["pauli_stats"][0]) == 5
    np.testing.assert_array_equal(tracker.history["results"][0][0], two_wires)


def test_broadcast_probability_and_dynamic_wires():
    @qml.qnode(qml.device("pauliprop.cpu"), diff_method=None)
    def circuit(theta):
        qml.RY(theta, "b")
        qml.X("a")
        return qml.probs(wires=["a", "b"])

    theta = np.array([0.0, 0.8])
    expected = np.column_stack(
        [np.zeros(2), np.zeros(2), np.cos(theta / 2) ** 2, np.sin(theta / 2) ** 2]
    )
    np.testing.assert_allclose(circuit(theta), expected, atol=1e-12)


def test_parallel_batch_preserves_dynamic_all_wire_order_and_result_shapes():
    device = qml.device("pauliprop.cpu", threads=2)
    all_wires = qml.tape.QuantumScript([qml.X("last"), qml.Identity("first")], [qml.probs()])
    expectation = qml.tape.QuantumScript([], [qml.expval(qml.Z("first"))])
    vector, scalar = device.execute((all_wires, expectation))
    np.testing.assert_array_equal(vector, [0, 0, 1, 0])
    assert scalar == 1


def test_probability_cap_is_checked_on_resolved_wires():
    device = qml.device("pauliprop.cpu", wires=9)
    allowed = qml.tape.QuantumScript([qml.X(0)], [qml.probs(wires=range(8))])
    too_wide = qml.tape.QuantumScript([], [qml.probs()])
    actual = device.execute(allowed)
    assert actual.shape == (256,)
    assert actual[128] == 1
    assert np.count_nonzero(actual) == 1
    with pytest.raises(ValueError, match="between 1 and 8"):
        device.execute(too_wide)


def test_probabilities_require_lossless_computational_basis_and_respect_budget():
    tape = qml.tape.QuantumScript([qml.H(0)], [qml.probs(wires=0)])
    rotated = tape.copy(measurements=[qml.probs(op=qml.X(0))])
    with pytest.raises(ValueError, match="computational basis"):
        qml.device("pauliprop.cpu").execute(rotated)
    with pytest.raises(ValueError, match="lossless"):
        qml.device("pauliprop.cpu", max_weight=1).execute(tape)
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        qml.device("pauliprop.cpu", max_workspace_bytes=0).execute(tape)
    with pytest.raises(ValueError, match="Finite shots"):
        qml.device("pauliprop.cpu").execute(tape.copy(shots=100))


@pytest.mark.parametrize("method", ["device", "best", "parameter-shift", "finite-diff"])
def test_qnode_probability_jacobian_matches_dense_reference(method):
    def circuit(params):
        qml.RY(params[0], "a")
        qml.CNOT(["a", "b"])
        qml.RX(params[1], "b")
        return qml.probs(wires=["b", "a"])

    ours = qml.QNode(circuit, qml.device("pauliprop.cpu"), diff_method=method)
    dense = qml.QNode(circuit, qml.device("default.qubit"), diff_method="backprop")
    angles = qml.numpy.array([0.42, -0.7], requires_grad=True)
    np.testing.assert_allclose(qml.jacobian(ours)(angles), qml.jacobian(dense)(angles), atol=1e-7)


@pytest.mark.parametrize(
    ("channel", "zero_input", "one_input"),
    [
        (qml.AmplitudeDamping, [1, 0, 0, 0], [0, 0.2, 0, 0.8]),
        (qml.BitFlip, [0.8, 0, 0.2, 0], [0, 0.2, 0, 0.8]),
        (qml.PhaseFlip, [1, 0, 0, 0], [0, 0, 0, 1]),
        (qml.PhaseDamping, [1, 0, 0, 0], [0, 0, 0, 1]),
    ],
)
@pytest.mark.parametrize("width", [None, 65, 129, 257, 512])
def test_native_probability_products_match_mixed_measurement_analytic_oracle(
    channel, zero_input, one_input, width
):
    wires = None if width is None else [0, *range(2, width), 1]
    device = qml.device("pauliprop.cpu", threads=4, wires=wires)
    angle = 0.37
    tape = qml.tape.QuantumScript(
        [qml.RY(angle, 0), qml.CNOT([0, 1]), channel(0.2, 1)],
        [qml.expval(qml.Z(0)), qml.probs(wires=[1, 0])],
        trainable_params=[0],
    )
    excited = np.sin(angle / 2) ** 2
    expected_p = (1 - excited) * np.asarray(zero_input) + excited * np.asarray(one_input)
    expected_jac = np.sin(angle) / 2 * (np.asarray(one_input) - np.asarray(zero_input))
    scalar_jac = -np.sin(angle)
    jacobian = device.compute_derivatives(tape)
    assert jacobian[0] == pytest.approx(scalar_jac)
    np.testing.assert_allclose(jacobian[1], expected_jac, atol=1e-12)
    with qml.Tracker(device) as tracker:
        values, jvp = device.execute_and_compute_jvp(tape, 0.4)
    assert values[0] == pytest.approx(np.cos(angle))
    np.testing.assert_allclose(values[1], expected_p, atol=1e-12)
    assert jvp[0] == pytest.approx(0.4 * scalar_jac)
    np.testing.assert_allclose(jvp[1], 0.4 * expected_jac, atol=1e-12)
    assert tracker.totals["native_propagations"] == 4
    weights = np.array([0.1, -0.3, 0.2, 0.7])
    _, vjp = device.execute_and_compute_vjp(tape, (0.6, weights))
    np.testing.assert_allclose(vjp, [0.6 * scalar_jac + weights @ expected_jac], atol=1e-12)
    with pytest.raises(ValueError, match="Cotangent"):
        device.compute_vjp(tape, (0.6, [1.0, 2.0]))


def test_probability_jacobian_without_trainable_slots_and_rewind_refusal():
    tape = qml.tape.QuantumScript([qml.X(0)], [qml.probs(wires=0)], trainable_params=[])
    device = qml.device("pauliprop.cpu")
    assert device.compute_derivatives(tape) == ()
    np.testing.assert_array_equal(device.compute_jvp(tape, []), [0, 0])
    assert device.compute_vjp(tape, [0.1, 0.2]).size == 0
    rewind = qml.device("pauliprop.cpu", gradient_semantics="approximate_rewind")
    config = ExecutionConfig(gradient_method="device")
    assert not rewind.supports_derivatives(config, tape)
    with pytest.raises(ValueError, match="Rewind"):
        rewind.compute_derivatives(tape)


def test_autograd_native_vjp_accepts_nested_probability_cotangents():
    @qml.qnode(qml.device("pauliprop.cpu"), diff_method="device", device_vjp=True)
    def circuit(theta):
        qml.RY(theta, 0)
        return qml.probs(wires=0), qml.expval(qml.Z(0))

    def loss(theta):
        probabilities, expectation = circuit(theta)
        return probabilities[1] + 0.2 * expectation

    theta = qml.numpy.array(0.41, requires_grad=True)
    assert qml.grad(loss)(theta) == pytest.approx(0.3 * np.sin(theta), abs=1e-12)


@pytest.mark.parametrize("interface", ["jax", "torch"])
def test_optional_interfaces_native_probability_weighted_gradient(interface):
    framework = pytest.importorskip(interface)
    circuit = qml.QNode(
        mixed_probability_circuit,
        qml.device("pauliprop.cpu"),
        interface=interface,
        diff_method="device",
        device_vjp=True,
    )
    dense = qml.QNode(
        mixed_probability_circuit, qml.device("default.qubit"), diff_method="backprop"
    )
    angles = [0.31, -0.47]
    reference = qml.grad(lambda p: mixed_probability_loss(dense, p))(
        qml.numpy.array(angles, requires_grad=True)
    )

    def loss(params):
        return mixed_probability_loss(circuit, params)

    if interface == "jax":
        with framework.experimental.enable_x64():
            derivative = framework.grad(loss)(framework.numpy.array(angles))
    else:
        params = framework.tensor(angles, dtype=framework.float64, requires_grad=True)
        derivative = framework.autograd.grad(loss(params), params)[0]
    np.testing.assert_allclose(derivative, reference, atol=1e-10)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize(("threads", "noisy"), [(1, False), (4, True)])
def test_eight_active_probability_wires_consume_all_moments(storage, threads, noisy):
    requested = [7, 0, 5, 1, 6, 2, 4, 3]

    def circuit():
        for wire in range(8):
            qml.RY(0.13 + 0.04 * wire, wire)
        for wire in range(7):
            qml.CNOT([wire, wire + 1])
        if noisy:
            qml.AmplitudeDamping(0.23, 5)
        return qml.probs(wires=requested)

    device = qml.device("pauliprop.cpu", wires=8, storage=storage, threads=threads)
    dense = qml.device("default.mixed" if noisy else "default.qubit", wires=8)
    with qml.Tracker(device) as tracker:
        actual = qml.QNode(circuit, device, diff_method=None)()
    reference = qml.QNode(circuit, dense, diff_method=None)()
    np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=1e-9)
    assert np.sum(actual) == pytest.approx(1.0, abs=1e-12)
    assert tracker.totals["native_propagations"] == 255


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_probability_moment_limits_and_retry(storage):
    tape = qml.tape.QuantumScript([qml.RY(0.4, 0)], [qml.probs(wires=0)], trainable_params=[0])
    device = qml.device("pauliprop.cpu", storage=storage, max_terms=1)
    with pytest.raises(RuntimeError, match="max_terms"):
        device.execute(tape)
    with pytest.raises(RuntimeError, match="max_terms"):
        device.compute_derivatives(tape)
    np.testing.assert_array_equal(device.execute(tape.copy(operations=[qml.H(0)])), [0.5, 0.5])
    with pytest.raises(RuntimeError, match="max_input_contributions"):
        qml.device("pauliprop.cpu", storage=storage, max_input_contributions=0).execute(tape)
    enough = qml.device("pauliprop.cpu", storage=storage, max_terms=2, max_input_contributions=1)
    assert np.sum(enough.execute(tape)) == pytest.approx(1)


def test_wide_entangled_probability_orders_and_rewind_forward():
    tape = qml.tape.QuantumScript(
        [qml.H(511), qml.CNOT([511, 64]), qml.X(0)],
        [qml.probs(wires=[64, 0, 511]), qml.probs(wires=[0, 511, 64])],
        trainable_params=[],
    )
    device = qml.device("pauliprop.cpu", wires=512, gradient_semantics="approximate_rewind")
    first, second = device.execute(tape)
    np.testing.assert_array_equal(first, [0, 0, 0.5, 0, 0, 0, 0, 0.5])
    np.testing.assert_array_equal(second, [0, 0, 0, 0, 0.5, 0, 0, 0.5])
    for method, args in (
        (device.compute_derivatives, ()),
        (device.execute_and_compute_derivatives, ()),
        (device.compute_vjp, ((np.ones(8), np.ones(8)),)),
        (device.execute_and_compute_vjp, ((np.ones(8), np.ones(8)),)),
    ):
        with pytest.raises(ValueError, match="Rewind"):
            method(tape, *args)


def mixed_probability_circuit(params):
    qml.RY(params[0], 0)
    qml.CNOT([0, 1])
    qml.Rot(params[0], params[1], -params[0], 1)
    return qml.probs(wires=[1, 0]), qml.expval(qml.Z(0)), qml.probs(wires=[1])


def mixed_probability_loss(qnode, params):
    full, scalar, marginal = qnode(params)
    return full[0] - 0.2 * full[3] + 0.3 * scalar + 0.7 * marginal[1]


@pytest.mark.parametrize("method", ["device", "best", "parameter-shift", "finite-diff"])
def test_ragged_qnode_gradients_with_shared_composite_parameters(method):
    ours = qml.QNode(
        mixed_probability_circuit,
        qml.device("pauliprop.cpu"),
        diff_method=method,
        device_vjp=method in ("device", "best"),
    )
    dense = qml.QNode(
        mixed_probability_circuit, qml.device("default.qubit"), diff_method="backprop"
    )
    params = qml.numpy.array([0.31, -0.47], requires_grad=True)
    for result, expected in zip(ours(params), dense(params), strict=True):
        np.testing.assert_allclose(result, expected, atol=1e-12)
    actual = qml.grad(lambda p: mixed_probability_loss(ours, p))(params)
    expected = qml.grad(lambda p: mixed_probability_loss(dense, p))(params)
    np.testing.assert_allclose(actual, expected, atol=1e-7 if method == "finite-diff" else 1e-10)


@pytest.mark.parametrize("method", ["device", "best"])
def test_differentiated_probability_broadcast_preserves_block_jacobian(method):
    def circuit(theta):
        qml.RY(theta, 0)
        return qml.probs(wires=0)

    ours = qml.QNode(circuit, qml.device("pauliprop.cpu"), diff_method=method)
    dense = qml.QNode(circuit, qml.device("default.qubit"), diff_method="backprop")
    params = qml.numpy.array([0.1, 0.4, -0.7], requires_grad=True)
    np.testing.assert_allclose(qml.jacobian(ours)(params), qml.jacobian(dense)(params), atol=1e-10)


def test_probability_workspace_and_derivative_tracker_accounting():
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0), qml.CNOT([0, 2])],
        [qml.probs(wires=[0, 1, 2]), qml.expval(qml.Z(0)), qml.probs(wires=[2])],
        trainable_params=[0],
    )
    device = qml.device("pauliprop.cpu")
    with qml.Tracker(device) as tracker:
        device.execute(tape)
    peak = tracker.history["peak_workspace_bytes"][0]
    assert tracker.totals["native_propagations"] == 9
    assert len(tracker.history["pauli_stats"][0]) == 9
    enough = qml.device("pauliprop.cpu", max_workspace_bytes=peak)
    capped = qml.device("pauliprop.cpu", max_workspace_bytes=peak - 1)
    assert enough.execute(tape)[1] == pytest.approx(np.cos(0.4))
    with qml.Tracker(capped) as tracker, pytest.raises(RuntimeError, match="max_workspace_bytes"):
        capped.execute(tape)
    assert "tape_executions" not in tracker.totals
    smaller = qml.tape.QuantumScript([], [qml.expval(qml.Z(0))])
    assert capped.execute(smaller) == 1.0
    with qml.Tracker(device) as tracker:
        device.compute_derivatives(tape)
        zero = device.compute_vjp(tape, (np.ones(8), 0.0, np.ones(2)))
        assert zero == pytest.approx([0.0])
        assert "native_propagations" not in tracker.totals
        device.execute_and_compute_jvp(tape, 0.5)
        assert tracker.totals["native_propagations"] == 9


@pytest.mark.parametrize(
    "bad_cotangents",
    [
        1.0,
        ([1.0, 0.0],),
        (1.0, 0.0),
        ([[1.0, 0.0]], 0.0),
        ([float("inf"), 0.0], 0.0),
        ([1j, 0.0], 0.0),
        ([1.0, 0.0], [1.0]),
    ],
)
def test_mixed_probability_rejects_malformed_cotangents(bad_cotangents):
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0)], [qml.probs(wires=0), qml.expval(qml.Z(0))], trainable_params=[0]
    )
    with pytest.raises(ValueError, match="Cotangent"):
        qml.device("pauliprop.cpu").compute_vjp(tape, bad_cotangents)


def test_noisy_mixed_qnode_gradient_and_zero_rotation_match_dense():
    def circuit(params):
        qml.H(0)
        qml.RY(params[0], 0)
        qml.AmplitudeDamping(0.23, 0)
        qml.RY(params[1], 0)
        return qml.probs(wires=0), qml.expval(qml.X(0))

    params = qml.numpy.array([0.0, 0.21], requires_grad=True)
    actual = qml.QNode(circuit, qml.device("pauliprop.cpu"), diff_method="device")
    dense = qml.QNode(circuit, qml.device("default.mixed"), diff_method="backprop")
    for measurement in (0, 1):
        reference = qml.jacobian(lambda p, index=measurement: dense(p)[index])(params)
        np.testing.assert_allclose(
            qml.jacobian(lambda p, index=measurement: actual(p)[index])(params),
            reference,
            atol=1e-10,
        )
    assert abs(qml.jacobian(lambda p: actual(p)[0])(params)[0, 0]) > 0.2


@pytest.mark.parametrize("fixed", [False, True])
def test_qnode_probability_limit_and_per_call_shots(fixed):
    def circuit(subset):
        qml.X(8)
        return qml.probs(wires=range(8) if subset else None)

    device = qml.device("pauliprop.cpu", wires=9 if fixed else None)
    if fixed:
        qnode = qml.QNode(circuit, device, diff_method=None)
    else:

        def dynamic(subset):
            for wire in range(8):
                qml.Identity(wire)
            return circuit(subset)

        qnode = qml.QNode(dynamic, device, diff_method=None)
    with pytest.raises(ValueError, match="between 1 and 8"):
        qnode(False)
    assert qnode(True)[0] == 1
    with pytest.raises(ValueError, match="Finite shots"):
        qml.set_shots(qnode, shots=5)(True)
    with pytest.raises(ValueError, match="lossless"):
        qml.QNode(circuit, qml.device("pauliprop.cpu", min_abs_coeff=0.1), diff_method=None)(True)


def test_heterogeneous_batch_probability_products_match_separate_calls():
    device = qml.device("pauliprop.cpu", threads=2)
    differentiated = qml.tape.QuantumScript(
        [qml.RY(0.31, 0), qml.CNOT([0, 1]), qml.RX(-0.47, 1)],
        [qml.probs(wires=[1, 0]), qml.expval(qml.Z(0)), qml.probs(wires=[1])],
        trainable_params=[0, 1],
    )
    fixed = differentiated.copy(operations=[qml.X(0)], trainable_params=[])
    tapes = (differentiated, fixed)

    def assert_leaves(actual, expected):
        for result, target in zip(
            qml.pytrees.flatten(actual)[0], qml.pytrees.flatten(expected)[0], strict=True
        ):
            np.testing.assert_allclose(result, target, atol=1e-12)

    cases = (
        (device.compute_derivatives, device.execute_and_compute_derivatives, ((), ())),
        (device.compute_jvp, device.execute_and_compute_jvp, (([0.4, -0.3],), ([],))),
        (
            device.compute_vjp,
            device.execute_and_compute_vjp,
            ((([0.2, 0.3, -0.4, 0.7], 0.3, [-0.5, 0.2]),), ((np.ones(4), 0.2, np.ones(2)),)),
        ),
    )
    for separate, joint, args in cases:
        products = (tuple(item[0] for item in args),) if args[0] else ()
        values, derivatives = joint(tapes, *products)
        assert_leaves(values, device.execute(tapes))
        assert_leaves(
            derivatives, tuple(separate(tape, *arg) for tape, arg in zip(tapes, args, strict=True))
        )
    assert device.execute_and_compute_derivatives(()) == ((), ())
