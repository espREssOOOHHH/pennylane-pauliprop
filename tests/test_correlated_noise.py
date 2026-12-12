import itertools

import numpy as np
import pennylane as qml
import pytest


def correlated_flip(probability, wires):
    from pennylane_pauliprop import CorrelatedXXFlip

    return CorrelatedXXFlip(probability, wires=wires)


def kraus(probability):
    xx = np.fliplr(np.eye(4))
    return [np.sqrt(1 - probability) * np.eye(4), np.sqrt(probability) * xx]


PAULIS = (
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
)


@pytest.mark.parametrize("probability", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize(
    "wires", [(0, 1), (0, 63), (64, 63), (0, 127), (127, 128), (255, 0), (256, 255), (511, 1)]
)
def test_correlated_xx_all_local_paulis(probability, storage, wires):
    from pennylane_pauliprop import _core

    width = max(wires) + 1
    gates = [("CorrelatedXXFlip", list(wires), probability)]
    matrices = kraus(probability)
    # The binding maps each word on its own. Basis expectations after local
    # Clifford preparation resolve each input Pauli eigenvalue, including Y.
    for left, right in itertools.product(range(4), repeat=2):
        preparation = []
        word = ["I"] * width
        for wire, factor in zip(wires, (left, right), strict=True):
            word[wire] = "IXYZ"[factor]
            if factor in (1, 2):
                preparation.append(("Hadamard", [wire], 0.0))
            if factor == 2:
                preparation.append(("S", [wire], 0.0))
        op = np.kron(PAULIS[left], PAULIS[right])
        mapped = sum(k.conj().T @ op @ k for k in matrices)
        scale = np.trace(op @ mapped).real / 4
        np.testing.assert_allclose(mapped, scale * op, atol=1e-14)
        values, stats, _ = _core.execute_native_with_stats(
            width,
            [],
            preparation + gates,
            [[("".join(word), 1.0)]],
            0.0,
            None,
            None,
            None,
            storage,
        )
        np.testing.assert_allclose(values, [scale], atol=1e-14)
        assert stats[0][3] == (len(preparation) + 1 if scale else 0)


def test_correlated_xx_bell_parity_distinguishes_independent_noise():
    ours = qml.device("pauliprop.cpu", wires=["control", "target"])
    reference = qml.device("default.mixed", wires=["control", "target"])

    def circuit(noise):
        qml.RY(0.4, "control")
        qml.CNOT(["control", "target"])
        noise()
        return (
            qml.expval(qml.Z("control")),
            qml.expval(qml.Z("control") @ qml.Z("target")),
            qml.probs(wires=["target", "control"]),
            qml.var(qml.Z("control") @ qml.Z("target")),
        )

    with_corr = qml.QNode(circuit, ours, diff_method=None)(
        lambda: correlated_flip(0.25, ["target", "control"])
    )
    independent = qml.QNode(circuit, reference, diff_method=None)(
        lambda: (qml.BitFlip(0.25, "control"), qml.BitFlip(0.25, "target"))
    )
    assert with_corr[0] == pytest.approx(independent[0])
    assert with_corr[1] == pytest.approx(1.0)
    assert independent[1] == pytest.approx(0.25)
    assert with_corr[3] == pytest.approx(0.0, abs=1e-14)
    assert independent[3] == pytest.approx(1.0 - 0.25**2)
    np.testing.assert_allclose(with_corr[2][1:3], 0, atol=1e-14)


def entangled_tape(first, second, noise, wires):
    control, target = wires
    return qml.tape.QuantumScript(
        [qml.RY(first, control), qml.CNOT(wires), noise, qml.RY(second, target)],
        [
            qml.expval(qml.Z(target)),
            qml.expval(qml.X(control) @ qml.X(target)),
            qml.probs(wires=[target, control]),
        ],
        trainable_params=[0, 2],
    )


def flatten_measurements(items):
    return np.concatenate([np.atleast_1d(item) for item in items])


@pytest.mark.parametrize("interval", [None, 1, 2, 99])
def test_correlated_xx_exact_products_match_mixed_oracle(interval):
    control, target = 64, 0
    args = (0.41, -0.37)
    device = qml.device("pauliprop.cpu", wires=65, checkpoint_interval=interval, threads=4)
    oracle = qml.device("default.mixed", wires=[control, target])
    tape = entangled_tape(*args, correlated_flip(0.25, [target, control]), [control, target])

    def expectation(angles):
        ref = entangled_tape(
            *angles, qml.QubitChannel(kraus(0.25), [target, control]), [control, target]
        )
        return flatten_measurements(oracle.execute(ref))

    gradient = np.column_stack(
        [
            (expectation(np.array(args) + step) - expectation(np.array(args) - step)) / 2e-6
            for step in (np.array([1e-6, 0]), np.array([0, 1e-6]))
        ]
    )
    values, jacobian = device.execute_and_compute_derivatives(tape)
    got = np.vstack([np.asarray(row).reshape(2, -1).T for row in jacobian])
    np.testing.assert_allclose(flatten_measurements(values), expectation(args), atol=1e-13)
    np.testing.assert_allclose(got, gradient, atol=2e-9, rtol=0)
    direction = np.array([0.3, -0.1])
    cotangent = (0.1, 0.3, np.array([0.2, 0.4, -0.3, 0.5]))
    np.testing.assert_allclose(
        flatten_measurements(device.compute_jvp(tape, direction)), gradient @ direction, atol=2e-9
    )
    np.testing.assert_allclose(
        device.compute_vjp(tape, cotangent),
        gradient.T @ flatten_measurements(cotangent),
        atol=2e-9,
    )


@pytest.mark.parametrize("interval", [None, 1, 2, 99])
@pytest.mark.parametrize("probability", [0.0, 0.25, 0.5, 1.0])
def test_correlated_xx_local_fixed_mask(interval, probability):
    a, b = 0.35, 0.2
    device = qml.device(
        "pauliprop.cpu",
        wires=65,
        max_weight=2,
        min_abs_coeff=0.3,
        gradient_semantics="local_truncated",
        checkpoint_interval=interval,
    )

    def tape(angles):
        return qml.tape.QuantumScript(
            [
                qml.H(63),
                qml.RY(angles[0], 64),
                qml.CNOT([63, 64]),
                correlated_flip(probability, [64, 63]),
                qml.RY(angles[1], 64),
            ],
            [qml.expval(qml.Z(63) @ qml.Z(64)), qml.expval(0.25 * qml.Z(63) @ qml.Z(64))],
            trainable_params=[0, 2],
        )

    with qml.Tracker(device) as tracker:
        values, gradient = device.execute_and_compute_derivatives(tape([a, b]))
    assert tracker.history["pauli_stats"][0][0]["discarded_terms"] == 1
    if interval is not None:
        assert tracker.history["recomputed_steps"] == [10]
    expected = -np.array([np.sin(a) * np.cos(b), np.cos(a) * np.sin(b)])
    np.testing.assert_allclose(values, [np.cos(a) * np.cos(b), 0.0], atol=1e-14)
    np.testing.assert_allclose(gradient, [expected, [0, 0]], atol=1e-14)
    direction = np.array([0.4, -0.2])
    for step in (1e-3, 1e-4, 1e-5):
        forward = np.asarray(device.execute(tape(np.array([a, b]) + step * direction)))
        backward = np.asarray(device.execute(tape(np.array([a, b]) - step * direction)))
        np.testing.assert_allclose(
            (forward - backward) / (2 * step), [expected @ direction, 0], atol=2e-8
        )
    np.testing.assert_allclose(
        device.compute_jvp(tape([a, b]), direction), [expected @ direction, 0], atol=1e-14
    )
    np.testing.assert_allclose(
        device.compute_vjp(tape([a, b]), [0.4, 2]), 0.4 * expected, atol=1e-14
    )

    np.testing.assert_array_equal(device.compute_vjp(tape([a, b]), [0, 0]), [0, 0])


@pytest.mark.parametrize("probability", [-0.1, 1.1, np.inf, np.nan, True, 0.2j, [0.1, 0.2]])
def test_correlated_xx_rejects_invalid_probability(probability):
    device = qml.device("pauliprop.cpu", wires=2)

    @qml.qnode(device, diff_method=None)
    def circuit():
        correlated_flip(probability, [0, 1])
        return qml.expval(qml.Z(0))

    with pytest.raises(ValueError, match="probability"):
        circuit()


@pytest.mark.parametrize("wires", [[0], [0, 0], [0, 2]])
def test_correlated_xx_rejects_invalid_wire_pairs(wires):
    from pennylane_pauliprop import _core

    with pytest.raises(ValueError, match="wire"):
        _core.execute_native(
            2, [], [("CorrelatedXXFlip", wires, 0.3)], [[("IZ", 1.0)]], 0.0, None, None, None
        )


def test_correlated_xx_rejects_trainable_probability_and_rewind():
    operation = correlated_flip(0.25, [0, 1])
    measurement = qml.expval(qml.Z(0))
    trainable = qml.tape.QuantumScript([operation], [measurement], trainable_params=[0])
    fixed = qml.tape.QuantumScript([operation], [measurement], trainable_params=[])
    device = qml.device("pauliprop.cpu", wires=2)
    for method, params in [
        ("compute_derivatives", (trainable,)),
        ("execute_and_compute_derivatives", (trainable,)),
        ("compute_jvp", (trainable, [1.0])),
        ("execute_and_compute_jvp", (trainable, [1.0])),
        ("compute_vjp", (trainable, 1.0)),
        ("execute_and_compute_vjp", (trainable, 1.0)),
    ]:
        with pytest.raises(ValueError, match="Trainable noise probability"):
            getattr(device, method)(*params)
    rewind = qml.device("pauliprop.cpu", wires=2, gradient_semantics="approximate_rewind")
    with pytest.raises(ValueError, match="Rewind.*noise"):
        rewind.compute_derivatives(fixed)
    general = qml.tape.QuantumScript([qml.QubitChannel(kraus(0.25), [0, 1])], [measurement])
    with pytest.raises(ValueError, match="Unsupported operation"):
        device.execute(general)


def test_correlated_xx_zero_probability_and_workspace_retry():
    tape = qml.tape.QuantumScript(
        [correlated_flip(0.0, [0, 1])], [qml.expval(0.1 * qml.Z(0))], trainable_params=[]
    )
    device = qml.device("pauliprop.cpu", wires=2, min_abs_coeff=0.2)
    with qml.Tracker(device) as tracker:
        assert device.execute(tape) == 0
    assert tracker.history["pauli_stats"][0][0]["discarded_terms"] == 1
    (peak,) = tracker.history["peak_workspace_bytes"]
    device.max_workspace_bytes = peak - 1
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        device.execute(tape)
    device.max_workspace_bytes = peak
    assert device.execute(tape) == 0


@pytest.mark.parametrize("noise_first", [False, True])
def test_correlated_xx_strict_zero_map_and_structural_zero_derivative(noise_first):
    rotation = qml.RY(0.0, 0)
    noise = correlated_flip(0.5, [1, 0])
    tape = qml.tape.QuantumScript(
        [noise, rotation] if noise_first else [rotation, noise],
        [qml.expval(qml.X(0) @ qml.Z(1))],
        trainable_params=[int(noise_first)],
    )
    for interval in (None, 1):
        device = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=interval)
        value, gradient = device.execute_and_compute_derivatives(tape)
        assert value == 0.0
        assert gradient == pytest.approx(float(noise_first))
        assert device.compute_jvp(tape, (1.0,)) == pytest.approx(gradient)


@pytest.mark.parametrize("method", ["device", "parameter-shift", "finite-diff"])
def test_correlated_xx_qnode_rotation_gradient(method):
    device = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=2)
    oracle = qml.device("default.mixed", wires=2)

    def circuit(theta, channel):
        qml.RY(theta[0], 0)
        qml.CNOT([0, 1])
        channel()
        qml.RY(theta[1], 1)
        return qml.expval(qml.Z(1))

    def native(theta):
        return circuit(theta, lambda: correlated_flip(0.25, [1, 0]))

    def dense(theta):
        return circuit(theta, lambda: qml.QubitChannel(kraus(0.25), [1, 0]))

    expected = qml.QNode(dense, oracle, diff_method="backprop")
    kwargs = (
        {"gradient_kwargs": {"h": 1e-5, "approx_order": 2, "strategy": "center"}}
        if method == "finite-diff"
        else {}
    )
    actual = qml.QNode(native, device, diff_method=method, **kwargs)
    theta = qml.numpy.array([0.41, -0.37], requires_grad=True)
    np.testing.assert_allclose(actual(theta), expected(theta), atol=1e-13)
    np.testing.assert_allclose(qml.grad(actual)(theta), qml.grad(expected)(theta), atol=5e-10)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_correlated_xx_parallel_candidate_count_and_limits(storage):
    from pennylane_pauliprop import _core

    terms = [
        ("".join("Z" if mask >> wire & 1 else "I" for wire in range(11)) + factor + "I", 1.0)
        for mask, factor in itertools.product(range(2048), ("I", "Z"))
    ]
    args = (13, [], [("CorrelatedXXFlip", [11, 12], 0.5)], [terms], 0.0, None)
    serial = _core.execute_native_with_stats(*args, 4096, None, storage, threads=1)
    for threads in (2, 4, 8):
        parallel = _core.execute_native_with_stats(*args, 4096, None, storage, threads=threads)
        assert serial[:2] == parallel[:2]
    assert serial[0] == [2048.0]
    assert serial[1][0][3:] == (2048, 0, 0)
    with pytest.raises(RuntimeError, match="max_terms"):
        _core.execute_native(*args, 4095, None, storage, threads=4)


@pytest.mark.parametrize("probability", [0.0, 0.25, 0.5, 1.0])
def test_correlated_xx_public_kraus_contract(probability):
    operation = correlated_flip(probability, ["right", "left"])
    matrices = operation.kraus_matrices()
    np.testing.assert_array_equal(matrices, kraus(probability))
    np.testing.assert_allclose(sum(k.conj().T @ k for k in matrices), np.eye(4), atol=1e-14)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("probability", [[0.2], [0.2, 0.3]])
@pytest.mark.parametrize("bad_first", [False, True])
def test_correlated_xx_rejects_batch_probability_before_expansion(threads, probability, bad_first):
    from pennylane.devices import ExecutionConfig

    device = qml.device("pauliprop.cpu", wires=2, threads=threads)
    valid = correlated_flip(0.25, [0, 1])
    invalid = correlated_flip(0.25, [0, 1])
    # Tape tools can replace an operator's data without calling its constructor.
    invalid.data = (np.array(probability),)
    tapes = tuple(
        qml.tape.QuantumScript([op], [qml.expval(qml.Z(0))], trainable_params=[])
        for op in ((invalid, valid) if bad_first else (valid, invalid))
    )
    transforms = device.preprocess_transforms(ExecutionConfig(gradient_method=None))
    with pytest.raises(ValueError, match="probability.*scalar"):
        transforms(tapes)
    with pytest.raises(ValueError, match="probability.*scalar"):
        qml.execute(tapes, device, diff_method=None, interface=None)


@pytest.mark.parametrize("threads", [1, 4])
def test_correlated_xx_allows_broadcasted_rotation_not_probability(threads):
    device = qml.device("pauliprop.cpu", wires=2, threads=threads)

    @qml.qnode(device, diff_method=None)
    def circuit(theta):
        qml.RY(theta, 0)
        correlated_flip(0.25, [0, 1])
        return qml.expval(qml.Z(0))

    theta = np.array([0.1, 0.4])
    np.testing.assert_allclose(circuit(theta), 0.5 * np.cos(theta), atol=1e-14)


@pytest.mark.parametrize("method", ["device", "best", "parameter-shift", "finite-diff"])
def test_correlated_xx_real_qnode_trainable_probability_rejected(method):
    device = qml.device("pauliprop.cpu", wires=2)

    @qml.qnode(device, interface="autograd", diff_method=method)
    def circuit(p):
        correlated_flip(p, [0, 1])
        return qml.expval(qml.Z(0))

    with pytest.raises(
        (ValueError, qml.exceptions.QuantumFunctionError),
        match="(noise|differentiation|requested circuit)",
    ):
        qml.grad(circuit)(qml.numpy.array(0.25, requires_grad=True))


@pytest.mark.parametrize("interface", ["jax", "torch"])
def test_correlated_xx_framework_checkpoint_gradient(interface):
    framework = pytest.importorskip(interface)
    device = qml.device("pauliprop.cpu", wires=["control", "target"], checkpoint_interval=2)

    @qml.qnode(device, diff_method="device", interface=interface)
    def circuit(theta):
        qml.RY(theta, "control")
        qml.CNOT(["control", "target"])
        correlated_flip(0.25, ["target", "control"])
        return qml.expval(qml.Z("target"))

    with qml.Tracker(device) as tracker:
        if interface == "jax":
            with framework.experimental.enable_x64():
                gradient = framework.grad(circuit)(framework.numpy.asarray(0.4))
        else:
            dtype = framework.get_default_dtype()
            try:
                framework.set_default_dtype(framework.float64)
                parameter = framework.tensor(0.4, requires_grad=True)
                circuit(parameter).backward()
                gradient = parameter.grad
            finally:
                framework.set_default_dtype(dtype)
    assert 3 in tracker.history["recomputed_steps"]
    np.testing.assert_allclose(float(gradient), -0.5 * np.sin(0.4), atol=1e-14)


@pytest.mark.parametrize("method", ["compute_derivatives", "compute_vjp"])
def test_correlated_xx_checkpoint_active_budget_and_retry(method):
    tape = entangled_tape(0.41, -0.37, correlated_flip(0.25, [1, 0]), [0, 1])
    device = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=2)
    action = getattr(device, method)
    extras = ((0.1, 0.3, [0.2, 0.4, -0.3, 0.5]),) if method == "compute_vjp" else ()
    with qml.Tracker(device) as tracker:
        expected = action(tape, *extras)
    (peak,) = tracker.history["peak_workspace_bytes"]
    assert tracker.history["recomputed_steps"] == [20]
    for threads, budget in [(1, peak), (4, 16 * peak)]:
        device.threads = threads
        device.max_workspace_bytes = peak - 1 if threads == 1 else 1
        with pytest.raises(RuntimeError, match="max_workspace_bytes"):
            action(tape, *extras)
        device.max_workspace_bytes = budget
        actual = action(tape, *extras)
        for value, reference in zip(
            qml.pytrees.flatten(actual)[0], qml.pytrees.flatten(expected)[0], strict=True
        ):
            np.testing.assert_array_equal(value, reference)


@pytest.mark.parametrize("label_pair", [[0], [0, 0]])
def test_correlated_xx_constructor_rejects_bad_wire_pair(label_pair):
    with pytest.raises((ValueError, qml.exceptions.WireError), match="[Ww]ire"):
        correlated_flip(0.25, label_pair)


@pytest.mark.parametrize("wrapper", [qml.adjoint, lambda op: qml.ctrl(op, control=2)])
def test_correlated_xx_wrappers_are_rejected(wrapper):
    tape = qml.tape.QuantumScript([wrapper(correlated_flip(0.25, [0, 1]))], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError, match="Unsupported operation"):
        qml.device("pauliprop.cpu", wires=3).execute(tape)
