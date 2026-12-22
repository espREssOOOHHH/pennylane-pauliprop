"""M5 execution, deterministic measurement parallelism, and native lifetimes."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pennylane as qml
import pytest


def _tape():
    return qml.tape.QuantumScript(
        [qml.H(0), qml.IsingXX(0.31, [0, 1]), qml.RY(-0.23, 1), qml.CY([1, 0])],
        [
            qml.expval(obs)
            for obs in (
                qml.Z(0),
                qml.X(0),
                qml.Y(1),
                qml.Z(1),
                qml.X(0) @ qml.Y(1),
                qml.Z(0) @ qml.Z(1),
                qml.X(1),
                qml.Y(0),
            )
        ],
        trainable_params=[0, 1],
    )


@pytest.mark.parametrize("threads", [1, 2, 4, 8])
@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_native_thread_counts_preserve_order_and_statistics(threads, storage):
    options = dict(wires=2, min_abs_coeff=0.07, gradient_semantics="local_truncated")
    serial = qml.device("pauliprop.cpu", **options)
    device = qml.device("pauliprop.cpu", **options, threads=threads, storage=storage)
    tape = _tape()
    with qml.Tracker(serial) as baseline:
        expected_value = serial.execute(tape)
        expected_jac = serial.compute_derivatives(tape)
    with qml.Tracker(device) as tracker:
        for _ in range(3):
            assert device.execute(tape) == expected_value
            np.testing.assert_array_equal(device.compute_derivatives(tape), expected_jac)
        assert device.execute(()) == ()
    stats = baseline.history["pauli_stats"][0]
    for actual in tracker.history["pauli_stats"]:
        for row, expected in zip(actual, stats, strict=True):
            assert row == pytest.approx(expected, rel=1e-14, abs=1e-15)


def test_concurrent_device_calls_own_results_and_recover_after_native_errors():
    device = qml.device("pauliprop.cpu", wires=2, threads=4, max_terms=8)
    tape = _tape()
    expected = device.execute(tape)

    def execute(index):
        if index % 3:
            return device.execute(tape)
        hamiltonian = qml.sum(
            *(qml.prod(a(0), b(1)) for a in (qml.I, qml.X, qml.Y) for b in (qml.I, qml.X, qml.Y))
        )
        invalid = tape.copy(
            measurements=[qml.expval(qml.Z(0)), qml.expval(hamiltonian)],
            trainable_params=[0, 1],
        )
        with pytest.raises(RuntimeError, match="max_terms"):
            device.execute(invalid)
        return device.execute(tape)

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(execute, range(12))) == [expected] * 12


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_invalid_thread_count_is_rejected(threads):
    with pytest.raises(ValueError, match="threads"):
        qml.device("pauliprop.cpu", wires=1, threads=threads)


@pytest.mark.parametrize("width", [1, 64, 65, 128, 129, 256, 257, 512])
def test_forward_width_dispatch_preserves_wide_wire_mapping(width):
    edge = width - 1
    fixed = qml.device("pauliprop.cpu", wires=width, threads=2, storage="sorted")
    tape = qml.tape.QuantumScript(
        [qml.BasisState([1], edge), qml.RY(0.31, edge), qml.adjoint(qml.S)(edge)],
        [qml.expval(qml.Z(edge)), qml.expval(qml.Y(edge))],
        trainable_params=[1],
    )
    value = fixed.execute(tape)
    np.testing.assert_allclose(value, [-np.cos(0.31), np.sin(0.31)], atol=1e-14)
    joint, _ = fixed.execute_and_compute_derivatives(tape)
    assert value == joint


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("method", ["execute", "compute_derivatives", "compute_jvp", "compute_vjp"])
def test_native_workspace_budget_covers_all_derivative_entry_points(storage, method):
    tape = _tape()
    args = {
        "execute": (),
        "compute_derivatives": (),
        "compute_jvp": ((0.7, -0.4),),
        "compute_vjp": (tuple(range(8)),),
    }[method]
    reference = qml.device("pauliprop.cpu", wires=2, storage=storage, threads=4)
    bounded = qml.device(
        "pauliprop.cpu", wires=2, storage=storage, threads=4, max_workspace_bytes=1_000_000
    )
    denied = qml.device("pauliprop.cpu", wires=2, storage=storage, threads=4, max_workspace_bytes=0)
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        getattr(denied, method)(tape, *args)
    assert denied.execute(()) == ()
    np.testing.assert_array_equal(
        getattr(bounded, method)(tape, *args), getattr(reference, method)(tape, *args)
    )


@pytest.mark.parametrize("threads", [1, 2, 4, 8])
@pytest.mark.parametrize("semantics", ["exact", "local_truncated", "approximate_rewind"])
def test_parallel_vjp_keeps_serial_measurement_reduction_order(threads, semantics):
    options = dict(
        wires=2, gradient_semantics=semantics, min_abs_coeff=0 if semantics == "exact" else 0.07
    )
    serial = qml.device("pauliprop.cpu", **options)
    device = qml.device("pauliprop.cpu", **options, threads=threads)
    tape = _tape()
    weights = (1e12, -0.4, 0.2, -1e12, -1.2, 0.003, 0.0, 4.0)
    expected_values, expected_vjp = serial.execute_and_compute_vjp(tape, weights)
    for _ in range(3):
        actual_values, actual_vjp = device.execute_and_compute_vjp(tape, weights)
        np.testing.assert_array_equal(actual_values, expected_values)
        np.testing.assert_array_equal(actual_vjp, expected_vjp)


def test_parallel_tapes_share_thread_limit_without_nested_workers(monkeypatch):
    from threading import Barrier

    from pennylane_pauliprop import _core

    native = _core.execute_native
    barrier = Barrier(4)

    def record(*args):
        assert args[-4] == 1
        assert args[-2] == 0
        assert args[-1] in range(4)
        barrier.wait(timeout=10)
        return native(*args)

    tapes = tuple(
        qml.tape.QuantumScript([qml.RY(angle, 0)], [qml.expval(qml.Z(0))], trainable_params=[0])
        for angle in (0.1, 0.3, 0.2, 0.4)
    )
    serial = qml.device("pauliprop.cpu", wires=1)
    expected = serial.execute(tapes)
    monkeypatch.setattr(_core, "execute_native", record)
    device = qml.device("pauliprop.cpu", wires=1, threads=4)
    assert device.execute(tapes) == expected
    np.testing.assert_allclose(device.compute_derivatives(tapes), serial.compute_derivatives(tapes))


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("mode", ["forward", "jacobian"])
def test_single_worker_workspace_limit_at_measured_peak(storage, mode):
    tape = _tape()
    kwargs = {"wires": 2, "storage": storage}

    def run(device):
        return device.execute(tape) if mode == "forward" else device.compute_derivatives(tape)

    device = qml.device("pauliprop.cpu", **kwargs)
    with qml.Tracker(device) as tracker:
        expected = run(device)
    (peak,) = tracker.history["peak_workspace_bytes"]
    assert peak > 1
    exact = qml.device("pauliprop.cpu", **kwargs, max_workspace_bytes=peak)
    np.testing.assert_array_equal(run(exact), expected)
    denied = qml.device("pauliprop.cpu", **kwargs, max_workspace_bytes=peak - 1)
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        run(denied)


def test_narrow_gradient_dispatch_reduces_allocated_workspace():
    peaks = []
    for width in (2, 65, 129, 257, 512):
        device = qml.device("pauliprop.cpu", wires=width)
        with qml.Tracker(device) as tracker:
            value, jacobian = device.execute_and_compute_derivatives(_tape())
        assert len(value) == len(jacobian) == 8
        (peak,) = tracker.history["peak_workspace_bytes"]
        peaks.append(peak)
    assert peaks[:4] == sorted(set(peaks[:4]))
    assert peaks[3] == peaks[4]


@pytest.mark.parametrize("width", [1, 64, 65, 128, 129, 256, 257, 512])
@pytest.mark.parametrize("semantics", ["exact", "local_truncated", "approximate_rewind"])
def test_dispatched_vjp_matches_generic_width_for_independent_observables(width, semantics):
    edge, neighbor = width - 1, max(0, width - 2)
    joint = qml.Z(edge) @ qml.Z(neighbor) if edge != neighbor else qml.Z(edge)
    tape = qml.tape.QuantumScript(
        [qml.BasisState([1], edge), qml.RY(0.4, edge), qml.RX(0.2, neighbor)],
        [qml.expval(qml.X(edge)), qml.expval(0.2 * joint), qml.expval(joint)],
        trainable_params=[1, 2],
    )
    options = {
        "gradient_semantics": semantics,
        "min_abs_coeff": 0.0 if semantics == "exact" else 0.3,
    }
    narrow = qml.device("pauliprop.cpu", wires=width, threads=2, **options)
    generic = qml.device("pauliprop.cpu", wires=512, **options)
    weights = (0.7, -0.4, 0.2)
    expected_values, expected = generic.execute_and_compute_vjp(tape, weights)
    actual_values, actual = narrow.execute_and_compute_vjp(tape, weights)
    np.testing.assert_array_equal(actual_values, expected_values)
    np.testing.assert_array_equal(actual, expected)
    jacobian = np.asarray(generic.compute_derivatives(tape))
    np.testing.assert_allclose(actual, weights @ jacobian, atol=1e-14)
    if semantics != "exact":
        # The scaled observable and its unscaled counterpart use different masks.
        assert actual_values[1] == 0
        assert actual_values[2] != 0


@pytest.mark.parametrize("mode", ["forward", "vjp"])
def test_concurrent_workspace_cap_and_same_device_recovery(mode):
    width = 12
    terms = []
    for index in range(512):
        word = {wire + 1: "Z" for wire in range(9) if index & (1 << wire)}
        terms.append(qml.pauli.PauliWord({0: "X", **word}))
    observable = qml.pauli.PauliSentence(dict.fromkeys(terms, 0.1)).operation()
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0)],
        [qml.expval(0.7 * observable), qml.expval(qml.Z(0)), qml.expval(observable)],
        trainable_params=[0],
    )
    small = tape.copy(measurements=[qml.expval(qml.Z(0))], trainable_params=[0])

    def run(device, circuit):
        if mode == "forward":
            return device.execute(circuit)
        return device.compute_vjp(circuit, (0.6, 0.8, 0.2)[: len(circuit.measurements)])

    options = {
        "wires": width,
        "threads": 4,
        "min_abs_coeff": 0.07,
        "gradient_semantics": "local_truncated",
    }
    # The low cap fits a simple tape and is below even the large observable's
    # decoded term buffer. The higher cap deliberately leaves scheduling headroom.
    constrained = qml.device("pauliprop.cpu", **options, max_workspace_bytes=4096)
    budget = 2**20
    roomy = qml.device("pauliprop.cpu", **options, max_workspace_bytes=budget)
    expected = run(qml.device("pauliprop.cpu", **(options | {"threads": 1})), tape)
    with qml.Tracker(roomy) as tracker:
        for _ in range(3):
            np.testing.assert_array_equal(run(roomy, tape), expected)
    assert len(tracker.history["peak_workspace_bytes"]) == 3
    assert all(4096 < peak <= budget for peak in tracker.history["peak_workspace_bytes"])
    for _ in range(3):
        with pytest.raises(RuntimeError, match="max_workspace_bytes"):
            run(constrained, tape)
        np.testing.assert_array_equal(run(constrained, small), run(roomy, small))


@pytest.mark.parametrize(
    "mode", ["forward", "vjp", "shared_forward", "shared_vjp", "shared_input", "shared_joint"]
)
def test_another_native_call_completes_during_a_native_call_with_gil_released(mode):
    import sys
    from threading import Event

    from pennylane_pauliprop import _core

    small = [("Z" + "I" * 12, 1.0)]
    large = [
        ("X" + "".join("Z" if number & (1 << bit) else "I" for bit in range(12)), 1.0)
        for number in range(4096)
    ]
    gates = [("RY", [0], 0.4)] * 4

    def native(terms):
        if mode.startswith("shared"):
            kernel = {
                "shared_input": _core.shared_input_native,
                "shared_joint": _core.shared_joint_native,
            }.get(mode, _core.shared_native)
            return kernel(
                13,
                gates,
                [terms, terms],
                [0, 1, 2, 3],
                [[0.0] * 13],
                False,
                [[1.0, 1.0]] if mode != "shared_forward" else None,
                (0.0, None, None, None),
                (1000000, 2, None, 2),
            )[:2]
        if mode == "forward":
            return _core.execute_native(13, [], gates, [terms], 0.0, None, None, None)
        packet = _core.differentiate_native(
            13,
            [],
            gates,
            [terms],
            [0, 1, 2, 3],
            (0.0, None, None, None),
            "exact",
            1_000_000,
            None,
            [1.0],
        )
        return packet[:2]

    expected_small = native(small)
    expected_large = native(large)

    def overlap_once(pool):
        ready = Event()
        start = Event()
        finished = Event()

        def peer():
            ready.set()
            assert start.wait(timeout=10)
            result = native(small)
            finished.set()
            return result

        other = pool.submit(peer)
        assert ready.wait(timeout=10)
        original_interval = sys.getswitchinterval()
        try:
            # Suppress ordinary Python time slicing across the call. The peer
            # can complete its native call in this window if the binding releases GIL.
            sys.setswitchinterval(100.0)
            start.set()
            result = native(large)
            overlapped = finished.is_set()
        finally:
            sys.setswitchinterval(original_interval)
        peer_result = other.result(timeout=10)
        assert native(small) == expected_small
        assert result == expected_large
        assert peer_result == expected_small
        return overlapped

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert any(overlap_once(pool) for _ in range(3))


def test_vjp_workspace_recovers_after_parallel_gradient_allocation_failure():
    measurements = [
        qml.expval(qml.X(0)),
        qml.expval(qml.Y(0)),
        qml.expval(qml.Z(0)),
        qml.expval(qml.Identity(0)),
    ]
    deep = qml.tape.QuantumScript([qml.RY(0.01, 0) for _ in range(256)], measurements)
    shallow = qml.tape.QuantumScript([qml.RY(0.01, 0)], measurements)
    weights = (0.7, -0.2, 0.3, 0.4)
    reference = qml.device("pauliprop.cpu", wires=1)
    bounded = qml.device("pauliprop.cpu", wires=1, threads=4, max_workspace_bytes=8192)

    # Both calls open a four-row window and decode exactly the same one-term
    # measurements. Only the deeper circuit's derivative scratch exceeds the cap.
    expected_small = reference.compute_vjp(shallow, weights)
    np.testing.assert_array_equal(bounded.compute_vjp(shallow, weights), expected_small)
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        bounded.compute_vjp(deep, weights)
    np.testing.assert_array_equal(bounded.compute_vjp(shallow, weights), expected_small)
    assert np.linalg.norm(reference.compute_vjp(deep, weights)) > 0
