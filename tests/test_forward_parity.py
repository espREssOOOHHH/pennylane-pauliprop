"""M3 public-device parity against pinned Julia and independent dense matrices."""

import itertools
import json
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

FIXTURE = Path(__file__).parent / "fixtures/julia/pauliprop_v0.9.2.json"
CASES = {case["case_id"]: case for case in json.loads(FIXTURE.read_text())["propagation"]}
PAULIS = {"I": qml.I, "X": qml.X, "Y": qml.Y, "Z": qml.Z}
CLIFFORDS = {**PAULIS, "H": qml.H, "CNOT": qml.CNOT, "CZ": qml.CZ, "SWAP": qml.SWAP}


def pauli_word(word, wires):
    return qml.prod(*(PAULIS[letter](wire) for letter, wire in zip(word, wires, strict=True)))


def make_fixture_tape(case, wires):
    operations = []
    if case["one_bits"]:
        bits = [int(i in case["one_bits"]) for i in range(len(wires))]
        operations.append(qml.BasisState(bits, wires=wires))
    for gate in case["circuit"]:
        targets = [wires[index] for index in gate["wires"]]
        if gate["name"] == "PauliRot":
            operations.append(qml.PauliRot(gate["parameter"], gate["generator"], wires=targets))
        else:
            operations.append(CLIFFORDS[gate["name"]](wires=targets))
    terms = case["initial_terms"]
    observable = qml.dot(
        [term["coeff"] for term in terms], [pauli_word(term["word"], wires) for term in terms]
    )
    return qml.tape.QuantumScript(operations, [qml.expval(observable)])


@pytest.mark.parametrize(
    "case",
    [case for key, case in CASES.items() if key.startswith(("mixed-", "all-active-chain-"))],
    ids=lambda case: case["case_id"],
)
def test_public_workflow_matches_julia(case):
    wires = [f"w{i * 3}" for i in range(case["num_wires"])]
    tape = make_fixture_tape(case, wires)
    device = qml.device(
        "pauliprop.cpu",
        wires=wires,
        min_abs_coeff=case["min_abs_coeff"],
        max_weight=case["max_weight"],
    )
    (actual,) = qml.execute((tape,), device, diff_method=None)
    assert actual == pytest.approx(case["expectation"], abs=1e-10, rel=1e-9)
    if case["min_abs_coeff"] == 0 and case["max_weight"] is None:
        (reference,) = qml.execute(
            (tape,), qml.device("default.qubit", wires=wires), diff_method=None
        )
        assert actual == pytest.approx(reference, abs=1e-10, rel=1e-9)


def test_sparse_high_wire_and_nonsorted_state_mapping():
    case = CASES["wide-rotation-510-1"]
    wires = list(range(512))
    device = qml.device("pauliprop.cpu", wires=wires, max_weight=1)
    tape = make_fixture_tape(case, wires)
    _, ones, gates, _ = device._serialize(tape)
    assert ones == [511]
    assert gates == [("PauliRot:XX", [510, 511], 0.4)]
    assert device.execute(tape) == pytest.approx(case["expectation"], abs=1e-10)

    labels = ["right", 7, "left"]
    permuted = qml.tape.QuantumScript(
        [qml.BasisState([1, 0], wires=["left", 7]), qml.CNOT(wires=["left", "right"])],
        [
            qml.expval(qml.Z("right")),
            qml.expval(qml.Z("left") @ qml.Z("right")),
            qml.expval(qml.X(7)),
        ],
    )
    for wire_order, expected_indices in [(labels, ([2], [2, 0])), (None, ([0], [0, 2]))]:
        device = qml.device("pauliprop.cpu", wires=wire_order)
        _, ones, gates, _ = device._serialize(permuted)
        assert (ones, gates[0][1]) == expected_indices
        assert device.execute(permuted) == pytest.approx((-1, 1, 0))


def test_public_batch_keeps_lossy_measurements_separate_and_tracks_discards():
    z = qml.Z(0)
    small = 0.006 * z
    duplicate = small + small + 0.03 * qml.X(0) - 0.03 * qml.X(0)
    tapes = (
        qml.tape.QuantumScript([z], [qml.expval(small), qml.expval(small)]),
        qml.tape.QuantumScript([qml.Identity(0), z], [qml.expval(duplicate)]),
    )
    device = qml.device("pauliprop.cpu", wires=1, min_abs_coeff=0.01, max_weight=1)
    plain = qml.execute(tapes, device, diff_method=None)
    with qml.Tracker(device) as tracker:
        tracked = qml.execute(tapes, device, diff_method=None)
    assert tracked == plain
    single = CASES["independent-single"]["expectation"]
    assert tracked[0] == pytest.approx((single, single))
    assert tracked[1] == pytest.approx(CASES["merged-measurement"]["expectation"])
    for stats in tracker.history["pauli_stats"][0]:
        assert stats == pytest.approx(
            dict(
                discarded_l1=0.006,
                discarded_l2_squared=0.006**2,
                discarded_terms=1,
                peak_terms=1,
                generated_terms=1,
                merged_terms=0,
            )
        )


@pytest.mark.parametrize("threshold", [0, 0.4])
def test_broadcast_matches_explicit_scalar_tapes(threshold):
    values = np.array([0.1, 0.4, -0.7])
    device = qml.device("pauliprop.cpu", wires=1, min_abs_coeff=threshold)

    def circuit(angle):
        qml.RY(angle, 0)
        return qml.expval(qml.Z(0)), qml.expval(qml.X(0))

    qnode = qml.QNode(circuit, device, diff_method=None)
    broadcast = np.array(qnode(values))
    expected = np.array([np.cos(values), np.sin(values)])
    expected[np.abs(expected) < threshold] = 0
    assert broadcast.shape == (2, 3)
    assert broadcast == pytest.approx(expected, abs=1e-10)
    assert broadcast == pytest.approx(np.array([qnode(x) for x in values]).T, abs=1e-10)


def dense_truncated(schedule, observable, wires, threshold):
    matrix = qml.matrix(observable, wire_order=wires)
    basis = [
        qml.matrix(pauli_word(word, wires), wire_order=wires)
        for word in itertools.product("IXYZ", repeat=len(wires))
    ]
    discarded = 0
    for op in reversed(schedule):
        if op.name == "GlobalPhase":
            continue
        unitary = qml.matrix(op, wire_order=wires)
        propagated = unitary.conj().T @ matrix @ unitary
        matrix = np.zeros_like(propagated, dtype=complex)
        for pauli in basis:
            coeff = np.vdot(pauli, propagated).real / len(pauli)
            if abs(coeff) >= threshold:
                matrix += coeff * pauli
            elif abs(coeff) > 1e-12:
                discarded += 1
    return matrix[0, 0].real, discarded


def pinned_schedule(op):
    """Use PennyLane's gate definitions independently of the device serializer."""
    if op.name == "Adjoint(T)":
        wire = op.wires
        return [qml.GlobalPhase(np.pi / 8), qml.RZ(-np.pi / 4, wires=wire)]
    if op.name in {"RZ", "RY", "CNOT", "Hadamard", "GlobalPhase"}:
        return [op]
    return [gate for part in op.decomposition() for gate in pinned_schedule(part)]


@pytest.mark.parametrize(
    "operation",
    [
        qml.Rot(0.23, -0.41, 0.37, 0),
        qml.PhaseShift(0.37, 0),
        qml.T(0),
        qml.SX(0),
        qml.U1(0.23, 0),
        qml.U2(0.23, -0.41, 0),
        qml.U3(0.23, -0.41, 0.37, 0),
        qml.CRX(0.37, [1, 0]),
        qml.CRY(0.37, [1, 0]),
        qml.CRZ(0.37, [1, 0]),
        qml.Toffoli([2, 0, 1]),
        qml.CSWAP([2, 0, 1]),
    ],
    ids=lambda op: op.name,
)
@pytest.mark.parametrize("adjoint", [False, True])
def test_compound_schedule_against_dense_oracle(operation, adjoint):
    wires = sorted(operation.wires)
    schedule = pinned_schedule(operation)
    if adjoint:
        operation = qml.adjoint(operation)
        schedule = [
            qml.GlobalPhase(-gate.parameters[0])
            if gate.name == "GlobalPhase"
            else qml.adjoint(gate, lazy=False)
            for gate in reversed(schedule)
        ]
    initial = [qml.RY(0.43 + 0.14 * i, wire) for i, wire in enumerate(wires)]
    for gate in schedule:
        if gate.name == "GlobalPhase":
            continue
        assert set(gate.wires) <= set(wires)
    assert qml.matrix(qml.tape.QuantumScript(schedule), wire_order=wires) == pytest.approx(
        qml.matrix(operation, wire_order=wires), abs=1e-12
    )
    observable = 0.05 * qml.Z(wires[0]) + 0.65 * qml.X(wires[0]) - 0.47 * qml.Y(wires[-1])
    tape = qml.tape.QuantumScript([*initial, operation], [qml.expval(observable)])
    exact = qml.device("pauliprop.cpu", wires=wires)
    default = qml.device("default.qubit", wires=wires)
    assert exact.execute(tape) == pytest.approx(default.execute(tape), abs=1e-10)
    threshold = 0.09
    lossy = qml.device("pauliprop.cpu", wires=wires, min_abs_coeff=threshold)
    _, _, actual, _ = lossy._serialize(tape)
    expected = [
        (
            gate.name,
            [wires.index(wire) for wire in gate.wires],
            float(gate.parameters[0]) if gate.name in {"RY", "RZ"} else 0.0,
        )
        for gate in [*initial, *schedule]
    ]
    assert [(name, targets) for name, targets, _ in actual] == [
        (name, targets) for name, targets, _ in expected
    ]
    assert [angle for _, _, angle in actual] == pytest.approx([angle for _, _, angle in expected])
    value, discarded = dense_truncated([*initial, *schedule], observable, wires, threshold)
    assert discarded > 0
    assert lossy.execute(tape) == pytest.approx(value, abs=1e-10)


def test_native_pauli_rotation_rejects_repeated_generator_wires():
    from pennylane_pauliprop import _core

    with pytest.raises(ValueError, match="distinct wires"):
        _core.execute_native(
            2, [], [("PauliRot:XY", [0, 0], 0.4)], [[("ZI", 1.0)]], 0.0, None, None, None
        )


def test_sx_lowering_matches_julia_sds_and_exposes_native_difference():
    case = CASES["sx-lowering-shortcut"]
    device = qml.device("pauliprop.cpu", wires=1, min_abs_coeff=0.1)

    @qml.qnode(device, diff_method=None)
    def circuit():
        qml.SX(0)
        return qml.expval(0.05 * qml.Y(0))

    assert circuit() == pytest.approx(case["expectation"], abs=1e-10)
    assert case["native_expectation"] == pytest.approx(-0.05, abs=1e-10)


def test_lossy_finite_difference_against_independent_perturbed_schedule():
    device = qml.device(
        "pauliprop.cpu", wires=2, min_abs_coeff=0.1, allow_approximate_finite_diff=True
    )
    observable = 0.6 * qml.Z(0) + 0.2 * qml.X(1)

    def oracle(theta):
        schedule = [
            qml.RY(theta, 0),
            qml.RY(0.2 * theta, 1),
            qml.CNOT([0, 1]),
            qml.RY(-0.2 * theta, 1),
            qml.CNOT([0, 1]),
        ]
        value, discarded = dense_truncated(schedule, observable, [0, 1], 0.1)
        assert discarded > 0
        return value

    for step in (1e-3, 1e-5, 1e-7):

        @qml.qnode(device, diff_method="finite-diff", gradient_kwargs={"h": step})
        def circuit(theta):
            qml.RY(theta, 0)
            qml.CRY(0.4 * theta, [0, 1])
            return qml.expval(observable)

        theta = qml.numpy.array(0.7, requires_grad=True)
        central = (oracle(0.7 + step) - oracle(0.7 - step)) / (2 * step)
        assert qml.grad(circuit)(theta) == pytest.approx(central, abs=step + 1e-8)


@pytest.mark.parametrize("mode", ["exact", "coeff", "weight", "both"])
def test_same_mixed_circuit_keeps_two_julia_observables_independent(mode):
    first, second = (CASES[f"mixed-4-17-{i}-{mode}"] for i in (1, 2))
    wires = ["a", 7, "b", 9]
    left, right = (make_fixture_tape(case, wires) for case in (first, second))
    # The two reference cases must differ only in their measurement.
    assert first["circuit"] == second["circuit"]
    assert first["one_bits"] == second["one_bits"]
    tape = qml.tape.QuantumScript(left.operations, left.measurements + right.measurements)
    device = qml.device(
        "pauliprop.cpu",
        wires=wires,
        min_abs_coeff=first["min_abs_coeff"],
        max_weight=first["max_weight"],
    )
    (result,) = qml.execute((tape,), device, diff_method=None)
    assert result == pytest.approx((first["expectation"], second["expectation"]), abs=1e-10)
