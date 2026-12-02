"""Validate the checked-in Julia propagation fixture and generate C++ test data."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/fixtures/julia/pauliprop_v0.9.2.json"
TARGET = ROOT / "cpp/tests/generated/julia_propagation.inc"
ROTATIONS = {"RX": "X", "RY": "Y", "RZ": "Z"}


def require_keys(value, keys, label):
    if not isinstance(value, dict) or not keys <= value.keys():
        raise ValueError(f"{label}: missing required fields")


def finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label}: expected finite number")
    return value


def validate_terms(terms, wires, label, unique=False):
    if not isinstance(terms, list):
        raise ValueError(f"{label}: expected term list")
    words = []
    for item in terms:
        require_keys(item, {"word", "coeff"}, label)
        word = item["word"]
        if not isinstance(word, str) or len(word) != wires or set(word) - set("IXYZ"):
            raise ValueError(f"{label}: invalid Pauli word")
        finite_number(item["coeff"], label)
        words.append(word)
    if unique and len(set(words)) != len(words):
        raise ValueError(f"{label}: duplicate canonical word")
    return words


def validate_case(case):
    require_keys(
        case,
        {
            "num_wires",
            "circuit",
            "initial_terms",
            "min_abs_coeff",
            "steps",
            "final_terms",
            "expectation_zero",
        },
        "case",
    )
    wires = case["num_wires"]
    if isinstance(wires, bool) or not isinstance(wires, int) or not 1 <= wires <= 512:
        raise ValueError("case: invalid wire count")
    if not isinstance(case["circuit"], list) or not isinstance(case["steps"], list):
        raise ValueError("case: circuit and steps must be lists")
    validate_terms(case["initial_terms"], wires, "initial_terms")
    threshold = finite_number(case["min_abs_coeff"], "min_abs_coeff")
    if threshold < 0:
        raise ValueError("case: negative threshold")
    for gate in case["circuit"]:
        require_keys(gate, {"name", "wires", "parameter"}, "gate")
        targets = gate["wires"]
        if not isinstance(targets, list) or any(
            isinstance(wire, bool) or not isinstance(wire, int) or not 0 <= wire < wires
            for wire in targets
        ):
            raise ValueError("gate: invalid wires")
        if gate["name"] in ROTATIONS:
            if len(targets) != 1:
                raise ValueError("gate: rotation needs one wire")
            finite_number(gate["parameter"], "gate parameter")
        elif gate["name"] == "CNOT":
            if len(targets) != 2 or targets[0] == targets[1] or gate["parameter"] is not None:
                raise ValueError("gate: invalid CNOT")
        else:
            raise ValueError("gate: unsupported kind")
    expected_indices = list(reversed(range(len(case["circuit"]))))
    if len(case["steps"]) != len(expected_indices):
        raise ValueError("case: step count does not match circuit")
    for step, expected_index in zip(case["steps"], expected_indices, strict=True):
        require_keys(
            step,
            {"circuit_gate_index", "merged_terms", "kept_mask", "terms", "expectation_zero"},
            "step",
        )
        if step["circuit_gate_index"] != expected_index:
            raise ValueError("step: gate indices must be in reverse circuit order")
        merged = validate_terms(step["merged_terms"], wires, "merged_terms", unique=True)
        retained = validate_terms(step["terms"], wires, "terms", unique=True)
        mask = step["kept_mask"]
        if (
            not isinstance(mask, list)
            or len(mask) != len(merged)
            or any(not isinstance(value, bool) for value in mask)
        ):
            raise ValueError("step: invalid kept mask")
        if retained != [word for word, keep in zip(merged, mask, strict=True) if keep]:
            raise ValueError("step: retained support does not match mask")
        kept = [item for item, keep in zip(step["merged_terms"], mask, strict=True) if keep]
        if kept != step["terms"]:
            raise ValueError("step: retained coefficients do not match merged terms")
        finite_number(step["expectation_zero"], "step expectation")
    validate_terms(case["final_terms"], wires, "final_terms", unique=True)
    if case["steps"]:
        if case["steps"][-1]["terms"] != case["final_terms"]:
            raise ValueError("case: final terms differ from final step")
        if case["steps"][-1]["expectation_zero"] != case["expectation_zero"]:
            raise ValueError("case: final expectation differs from final step")
    finite_number(case["expectation_zero"], "final expectation")


def term_list(terms):
    return "{" + ", ".join(f'term("{item["word"]}", {item["coeff"]!r})' for item in terms) + "}"


def render_gate(gate, wires):
    targets = gate["wires"]
    if gate["name"] == "CNOT":
        return f"CliffordOperation{{CliffordGate::CNOT, {{{targets[0]}, {targets[1]}}}}}"
    generator = ["I"] * wires
    generator[targets[0]] = ROTATIONS[gate["name"]]
    pauli_word = "".join(generator)
    return f'PauliRotationOperation{{Word::from_string("{pauli_word}"), {gate["parameter"]!r}}}'


def generate(data):
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("unsupported Julia fixture schema version")
    cases = data.get("propagation")
    if not isinstance(cases, list) or not cases:
        raise ValueError("fixture requires propagation cases")
    lines = [
        "// Generated from tests/fixtures/julia/pauliprop_v0.9.2.json.",
        "// Run scripts/generate_julia_fixture.py --check to verify drift.",
        "const std::vector<JuliaCase> julia_cases{",
    ]
    for case in cases:
        validate_case(case)
        wires = case["num_wires"]
        gates = ", ".join(render_gate(gate, wires) for gate in case["circuit"])
        lines.extend(
            [
                "    {",
                f"        Circuit{{{wires}, BasisState::zero({wires}), {{{gates}}}}},",
                f"        {term_list(case['initial_terms'])},",
                f"        {case['min_abs_coeff']!r},",
                "        {",
            ]
        )
        for step in case["steps"]:
            mask = (
                "{" + ", ".join("true" if value else "false" for value in step["kept_mask"]) + "}"
            )
            lines.append(
                f"            {{{step['circuit_gate_index']}, {term_list(step['merged_terms'])}, "
                f"{mask}, {term_list(step['terms'])}, {step['expectation_zero']!r}}},"
            )
        lines.extend(
            [
                "        },",
                f"        {term_list(case['final_terms'])},",
                f"        {case['expectation_zero']!r},",
                "    },",
            ]
        )
    lines.append("};")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = generate(json.loads(SOURCE.read_text()))
    if args.check:
        if not TARGET.exists() or TARGET.read_text() != content:
            raise SystemExit(
                "Julia C++ fixture drift: regenerate scripts/generate_julia_fixture.py"
            )
    else:
        TARGET.write_text(content)
