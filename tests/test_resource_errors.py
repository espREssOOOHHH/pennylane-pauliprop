import re

import numpy as np
import pennylane as qml
import pytest
from pennylane_pauliprop import ResourceLimitError, _core


def _fields(message):
    payload = message.split(": ", 1)[1]
    matches = re.findall(r"([a-z_]+)=([^ ]+)", payload)
    keys = [key for key, _ in matches]
    assert len(keys) == len(set(keys)), f"duplicate diagnostic fields: {keys}"
    return dict(matches)


def _assert_fields(message, expected):
    parsed = _fields(message)
    for name, value in expected.items():
        assert parsed[name] == str(value)
    return parsed


def test_resource_limit_error_is_a_runtime_error_export():
    assert ResourceLimitError is _core.ResourceLimitError
    assert issubclass(ResourceLimitError, RuntimeError)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_forward_term_limit_reports_gate_resource_and_thread_context(storage):
    gates = [("RY", [0], 0.3)]
    observables = [[("X", 1.0)]]
    messages = []
    for threads in (1, 2, 4, 8):
        with pytest.raises(ResourceLimitError) as caught:
            _core.execute_native(
                1,
                [],
                gates,
                observables,
                0.0,
                None,
                1,
                None,
                storage=storage,
                threads=threads,
                max_workspace_bytes=1 << 30,
            )
        error = caught.value
        assert isinstance(error, RuntimeError)
        message = str(error)
        assert message.startswith("Propagation exceeded max_terms before expansion: ")
        parsed = _assert_fields(
            message,
            {
                "candidates": 2,
                "limit": 1,
                "gate_index": 0,
                "reverse_index": 0,
                "gates": 1,
                "current_terms": 1,
                "peak_terms": 1,
                "generated_terms": 0,
                "measurement_index": 0,
                "tape_index": 0,
            },
        )
        assert set(parsed) == {
            "candidates",
            "limit",
            "gate_index",
            "reverse_index",
            "gates",
            "current_terms",
            "peak_terms",
            "generated_terms",
            "measurement_index",
            "tape_index",
            "peak_workspace_bytes",
        }
        peak = int(parsed.pop("peak_workspace_bytes"))
        assert peak > 0
        messages.append(parsed)
    assert all(message == messages[0] for message in messages)


def test_later_reverse_gate_reports_indices_and_prior_statistics():
    gates = [("RY", [0], 0.4), ("RX", [0], 0.3)]
    with pytest.raises(ResourceLimitError) as caught:
        _core.execute_native(1, [], gates, [[("Z", 1.0)]], 0.0, None, 2, None)
    message = str(caught.value)
    assert message.startswith("Propagation exceeded max_terms before expansion: ")
    _assert_fields(
        message,
        {
            "candidates": 3,
            "limit": 2,
            "gate_index": 0,
            "reverse_index": 1,
            "gates": 2,
            "current_terms": 2,
            "peak_terms": 2,
            "generated_terms": 2,
            "measurement_index": 0,
            "tape_index": 0,
        },
    )


def test_initial_observable_limit_uses_initial_stage_context():
    with pytest.raises(ResourceLimitError) as caught:
        _core.execute_native(
            1,
            [],
            [],
            [[("X", 1.0), ("Z", 1.0)]],
            0.0,
            None,
            1,
            None,
            max_workspace_bytes=1 << 30,
        )
    message = str(caught.value)
    assert message.startswith("Propagation exceeded max_terms before expansion: ")
    parsed = _assert_fields(
        message,
        {
            "stage": "initial",
            "candidates": 2,
            "limit": 1,
            "current_terms": 2,
            "peak_terms": 2,
            "generated_terms": 0,
        },
    )
    assert "gate_index" not in parsed
    assert int(parsed["peak_workspace_bytes"]) > 0


def test_measurement_failure_index_is_ordered_and_stable_across_threads():
    messages = []
    for threads in (1, 2, 4, 8):
        with pytest.raises(ResourceLimitError) as caught:
            _core.execute_native(
                1,
                [],
                [("RY", [0], 0.3)],
                [[("Y", 1.0)], [("X", 1.0)]],
                0.0,
                None,
                1,
                None,
                threads=threads,
            )
        parsed = _assert_fields(
            str(caught.value),
            {
                "candidates": 2,
                "gate_index": 0,
                "measurement_index": 1,
                "tape_index": 0,
            },
        )
        parsed.pop("peak_workspace_bytes")
        messages.append(parsed)
    assert all(message == messages[0] for message in messages)


def test_workspace_limit_reports_requested_live_limit_and_peak():
    with pytest.raises(ResourceLimitError) as caught:
        _core.execute_native(
            1,
            [],
            [],
            [[("Z", 1.0)]],
            0.0,
            None,
            None,
            None,
            max_workspace_bytes=0,
        )
    message = str(caught.value)
    assert message.startswith("Execution exceeded max_workspace_bytes: ")
    parsed = _assert_fields(
        message,
        {
            "live": 0,
            "limit": 0,
            "measurement_index": 0,
            "tape_index": 0,
            "peak_workspace_bytes": 0,
        },
    )
    assert int(parsed["requested"]) > 0


def test_gradient_limit_reports_step_count_limit_and_cached():
    with pytest.raises(ResourceLimitError) as caught:
        _core.differentiate_native(
            1,
            [],
            [("RY", [0], 0.4)],
            [[("X", 1.0)]],
            [0],
            (0.0, None, None, None),
            "exact",
            3,
            None,
            None,
            track_workspace=True,
        )
    message = str(caught.value)
    assert message.startswith("Differentiation exceeded max_gradient_terms: ")
    parsed = _assert_fields(
        message,
        {
            "count": 2,
            "limit": 3,
            "cached": 2,
            "step_index": 0,
            "gate_index": 0,
            "reverse_index": 0,
            "gates": 1,
            "stage": "reverse_trace",
            "measurement_index": 0,
            "tape_index": 0,
        },
    )
    assert int(parsed["peak_workspace_bytes"]) > 0


def test_untracked_default_path_reports_unavailable_workspace_peak():
    with pytest.raises(ResourceLimitError) as caught:
        _core.execute_native(
            1,
            [],
            [("RY", [0], 0.3)],
            [[("X", 1.0)]],
            0.0,
            None,
            1,
            None,
        )
    assert _fields(str(caught.value))["peak_workspace_bytes"] == "unavailable"

    with pytest.raises(ResourceLimitError) as caught:
        _core.differentiate_native(
            1,
            [],
            [("RY", [0], 0.4)],
            [[("X", 1.0)]],
            [0],
            (0.0, None, None, None),
            "exact",
            3,
            None,
            None,
        )
    assert _fields(str(caught.value))["peak_workspace_bytes"] == "unavailable"


def test_input_contribution_limit_reports_count_limit_and_measurement():
    with pytest.raises(ResourceLimitError) as caught:
        _core.execute_native(
            1,
            [],
            [],
            [[("Z", 1.0), ("Z", 1.0)]],
            0.0,
            None,
            None,
            1,
        )
    message = str(caught.value)
    assert message.startswith("Observable exceeded max_input_contributions: ")
    _assert_fields(
        message,
        {
            "contributions": 2,
            "limit": 1,
            "measurement_index": 0,
            "tape_index": 0,
            "peak_workspace_bytes": "unavailable",
        },
    )


def test_device_input_contribution_limit_is_typed_with_native_context():
    device = qml.device("pauliprop.cpu", wires=1, max_input_contributions=1)
    tape = qml.tape.QuantumScript([], [qml.expval(qml.Z(0) + qml.X(0))])
    with pytest.raises(ResourceLimitError) as caught:
        device.execute(tape)
    _assert_fields(
        str(caught.value),
        {
            "contributions": 2,
            "limit": 1,
            "measurement_index": 0,
            "tape_index": 0,
            "peak_workspace_bytes": "unavailable",
        },
    )


def test_device_variance_input_contribution_error_has_full_native_context():
    device = qml.device("pauliprop.cpu", wires=2, max_input_contributions=3)
    observable = qml.Z(0) + qml.Z(1) + qml.Z(0) @ qml.Z(1) + qml.I(0)
    tape = qml.tape.QuantumScript([], [qml.expval(qml.Z(0)), qml.var(observable)])
    expected = {
        "contributions": 4,
        "limit": 3,
        "measurement_index": 1,
        "tape_index": 0,
        "peak_workspace_bytes": "unavailable",
    }
    with pytest.raises(ResourceLimitError) as caught:
        device.execute(tape)
    parsed = _assert_fields(str(caught.value), expected)
    assert set(parsed) == set(expected)
    assert str(caught.value).startswith("Observable exceeded max_input_contributions: ")

    valid = qml.tape.QuantumScript([], [qml.expval(qml.Z(0))])
    with pytest.raises(ResourceLimitError) as caught:
        device.execute([valid, tape])
    parsed = _assert_fields(str(caught.value), {**expected, "tape_index": 1})
    assert set(parsed) == set(expected)


def test_input_contribution_limit_through_gradient_and_shared_entries():
    with pytest.raises(ResourceLimitError) as caught:
        _core.differentiate_native(
            1,
            [],
            [],
            [[("Z", 1.0), ("Z", 1.0)]],
            [],
            (0.0, None, None, 0),
            "exact",
            100,
            None,
            None,
        )
    _assert_fields(
        str(caught.value),
        {
            "contributions": 2,
            "limit": 0,
            "measurement_index": 0,
            "tape_index": 0,
            "peak_workspace_bytes": "unavailable",
        },
    )

    with pytest.raises(ResourceLimitError) as caught:
        _core.shared_native(
            1,
            [("RY", [0], 0.4)],
            [[("Z", 1.0), ("Z", 1.0)]],
            [0],
            [[0.0]],
            False,
            [[1.0]],
            (0.0, None, None, 0),
            (1_000_000, 1, None, None),
        )
    parsed = _assert_fields(
        str(caught.value),
        {
            "contributions": 2,
            "limit": 0,
            "measurement_index": 0,
            "tape_index": 0,
        },
    )
    assert int(parsed["peak_workspace_bytes"]) > 0


def test_shared_gradient_budget_reports_reverse_trace_context():
    device = qml.device("pauliprop.cpu", wires=1, max_gradient_terms=3)
    suffix = qml.tape.QuantumScript(
        [qml.RY(0.4, 0)],
        [qml.expval(qml.X(0))],
        trainable_params=[0],
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.shared_vjp(suffix, [[0.0]], [[1.0]])
    parsed = _assert_fields(
        str(caught.value),
        {
            "count": 2,
            "limit": 3,
            "cached": 2,
            "step_index": 0,
            "gate_index": 0,
            "reverse_index": 0,
            "gates": 1,
            "stage": "reverse_trace",
            "measurement_index": 0,
            "tape_index": 0,
        },
    )
    assert int(parsed["peak_workspace_bytes"]) > 0


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_device_gradient_reports_gate_positions_with_sorted_or_hash_storage(storage):
    device = qml.device(
        "pauliprop.cpu",
        wires=1,
        storage=storage,
        max_gradient_terms=3,
    )
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0)],
        [qml.expval(qml.X(0))],
        trainable_params=[0],
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.compute_derivatives(tape)
    _assert_fields(
        str(caught.value),
        {
            "count": 2,
            "limit": 3,
            "cached": 2,
            "step_index": 0,
            "gate_index": 0,
            "reverse_index": 0,
            "gates": 1,
            "stage": "reverse_trace",
            "measurement_index": 0,
            "tape_index": 0,
            "peak_workspace_bytes": "unavailable",
        },
    )


def test_jvp_budget_reports_jvp_stage():
    device = qml.device("pauliprop.cpu", wires=1, max_gradient_terms=0)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0)],
        [qml.expval(qml.X(0))],
        trainable_params=[0],
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.execute_and_compute_jvp(tape, qml.numpy.array(1.0))
    _assert_fields(
        str(caught.value),
        {
            "count": 1,
            "limit": 0,
            "cached": 0,
            "step_index": 0,
            "gate_index": 0,
            "reverse_index": 0,
            "gates": 1,
            "stage": "jvp",
            "measurement_index": 0,
            "tape_index": 0,
            "peak_workspace_bytes": "unavailable",
        },
    )


def test_rewind_forward_budget_reports_rewind_forward_stage():
    device = qml.device(
        "pauliprop.cpu",
        wires=1,
        max_gradient_terms=1,
        gradient_semantics="approximate_rewind",
        gradient_engine="rewind",
    )
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0)],
        [qml.expval(qml.X(0))],
        trainable_params=[0],
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.compute_derivatives(tape)
    _assert_fields(
        str(caught.value),
        {
            "count": 2,
            "limit": 1,
            "cached": 0,
            "step_index": 0,
            "gate_index": 0,
            "reverse_index": 0,
            "gates": 1,
            "stage": "rewind_forward",
            "measurement_index": 0,
            "tape_index": 0,
            "peak_workspace_bytes": "unavailable",
        },
    )


def test_checkpoint_replay_budget_reports_checkpoint_replay_stage():
    device = qml.device(
        "pauliprop.cpu",
        wires=1,
        max_gradient_terms=16,
        checkpoint_interval=4,
    )
    tape = qml.tape.QuantumScript(
        [qml.RY(0.2, 0) for _ in range(8)],
        [qml.expval(qml.X(0))],
        trainable_params=[],
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.compute_derivatives(tape)
    _assert_fields(
        str(caught.value),
        {
            "count": 4,
            "limit": 16,
            "cached": 14,
            "step_index": 7,
            "gate_index": 0,
            "reverse_index": 7,
            "gates": 8,
            "stage": "checkpoint_replay",
            "measurement_index": 0,
            "tape_index": 0,
            "peak_workspace_bytes": "unavailable",
        },
    )


def test_resource_message_omits_user_wire_labels_and_coefficients():
    wire = "private_wire_label"
    coefficient = 12345.6789
    device = qml.device("pauliprop.cpu", wires=[wire], max_terms=1)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.3, wire)],
        [qml.expval(qml.s_prod(coefficient, qml.X(wire)))],
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.execute(tape)
    message = str(caught.value)
    assert wire not in message
    assert str(coefficient) not in message
    assert str(0.3) not in message
    parsed = _fields(message)
    assert set(parsed) == {
        "candidates",
        "limit",
        "gate_index",
        "reverse_index",
        "gates",
        "current_terms",
        "peak_terms",
        "generated_terms",
        "measurement_index",
        "tape_index",
        "peak_workspace_bytes",
    }


def test_device_failure_is_typed_retryable_and_not_recorded_by_tracker():
    device = qml.device("pauliprop.cpu", wires=1, max_terms=1)
    tape = qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.expval(qml.X(0))], trainable_params=[0])
    with qml.Tracker(device) as tracker:
        with pytest.raises(ResourceLimitError) as caught:
            device.execute(tape)
        assert "candidates=2" in str(caught.value)
        assert not tracker.history
        device.max_terms = None
        value = device.execute(tape)
        assert value == pytest.approx(np.sin(0.3))
    assert tracker.history["executions"] == [1]
    assert len(tracker.history["peak_workspace_bytes"]) == 1


@pytest.mark.parametrize("threads", [1, 4])
def test_batch_failure_reports_the_failing_tape_index(threads):
    device = qml.device("pauliprop.cpu", wires=1, max_terms=1, threads=threads)
    tapes = (
        qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.Z(0))]),
        qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.expval(qml.X(0))]),
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.execute(tapes)
    parsed = _assert_fields(str(caught.value), {"measurement_index": 0, "tape_index": 1})
    assert parsed["peak_workspace_bytes"] == "unavailable"


def test_workspace_failure_retries_on_the_same_device():
    device = qml.device("pauliprop.cpu", wires=1, max_workspace_bytes=0)
    tape = qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.expval(qml.Z(0))])
    with pytest.raises(ResourceLimitError, match="max_workspace_bytes"):
        device.execute(tape)
    device.max_workspace_bytes = None
    assert device.execute(tape) == pytest.approx(np.cos(0.3))


def test_shared_native_failure_reports_measurement_and_peak_workspace():
    device = qml.device("pauliprop.cpu", wires=1, max_terms=1)
    suffix = qml.tape.QuantumScript(
        [qml.RY(0.3, 0)],
        [qml.expval(qml.Y(0)), qml.expval(qml.X(0))],
        trainable_params=[],
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.shared_forward(suffix, [[0.1]])
    parsed = _assert_fields(
        str(caught.value),
        {
            "candidates": 2,
            "limit": 1,
            "measurement_index": 1,
            "tape_index": 0,
        },
    )
    assert int(parsed["peak_workspace_bytes"]) > 0


def test_shared_failure_before_measurement_uses_explicit_unavailable_sentinel():
    device = qml.device("pauliprop.cpu", wires=1, max_workspace_bytes=0)
    suffix = qml.tape.QuantumScript(
        [qml.RY(0.3, 0)],
        [qml.expval(qml.Y(0))],
        trainable_params=[],
    )
    with pytest.raises(ResourceLimitError) as caught:
        device.shared_forward(suffix, [[0.1]])
    parsed = _assert_fields(
        str(caught.value),
        {
            "live": 0,
            "limit": 0,
            "measurement_index": "unavailable",
            "tape_index": 0,
            "peak_workspace_bytes": 0,
        },
    )
    assert int(parsed["requested"]) > 0
