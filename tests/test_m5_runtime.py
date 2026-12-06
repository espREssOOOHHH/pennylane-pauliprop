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
        assert args[-2] == 1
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
