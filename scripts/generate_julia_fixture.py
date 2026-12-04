"""Validate the checked-in Julia propagation fixture and generate C++ test data."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/fixtures/julia/pauliprop_v0.9.2.json"
TARGET = ROOT / "cpp/tests/generated/julia_propagation.inc"
CLIFFORD_ARITY = dict.fromkeys(("X", "Y", "Z", "H", "S"), 1) | dict.fromkeys(
    ("CNOT", "CZ", "SWAP"), 2
)
NOOPS = {"Identity", "GlobalPhase"}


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


def validate_wires(targets, wires):
    if (
        not isinstance(targets, list)
        or any(type(wire) is not int or not 0 <= wire < wires for wire in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("invalid or repeated wire indices")


def validate_circuit(circuit, wires, *, source=False):
    if not isinstance(circuit, list):
        raise ValueError("expected gate list")
    for gate in circuit:
        require_keys(gate, {"name", "wires", "parameter", "generator"}, "gate")
        targets = gate["wires"]
        validate_wires(targets, wires)
        name = gate["name"]
        generator = gate["generator"]
        if name == "PauliRot":
            if (
                not targets
                or not isinstance(generator, str)
                or len(generator) != len(targets)
                or set(generator) - set("IXYZ")
            ):
                raise ValueError("gate: invalid rotation generator")
            finite_number(gate["parameter"], "gate parameter")
        else:
            arity = 1 if source and name == "SX" else CLIFFORD_ARITY.get(name)
            if name in NOOPS:
                arity = len(targets) if name == "GlobalPhase" else 0
            if len(targets) != arity or gate["parameter"] is not None or generator is not None:
                raise ValueError("gate: invalid static gate")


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
            "expectation",
            "case_id",
            "oracle_semantics",
            "native_backend",
            "native_final_terms",
            "native_circuit",
            "native_expectation",
            "one_bits",
            "max_weight",
            "canonical_initial_terms",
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
    validate_wires(case["one_bits"], wires)
    weight = case["max_weight"]
    if weight is not None and (type(weight) is not int or not 0 <= weight <= wires):
        raise ValueError("invalid max_weight")
    if case["oracle_semantics"] != "J-SDS" or case["native_backend"] != "PauliSum":
        raise ValueError("unexpected oracle conventions")
    if not isinstance(case["case_id"], str) or not case["case_id"]:
        raise ValueError("invalid case_id")
    validate_terms(case["canonical_initial_terms"], wires, "canonical initial", unique=True)
    validate_terms(case["native_final_terms"], wires, "native final", unique=True)
    finite_number(case["native_expectation"], "native expectation")

    validate_circuit(case["circuit"], wires)
    validate_circuit(case["native_circuit"], wires, source=True)
    expected_indices = list(reversed(range(len(case["circuit"]))))
    if len(case["steps"]) != len(expected_indices):
        raise ValueError("case: step count does not match circuit")
    for step, expected_index in zip(case["steps"], expected_indices, strict=True):
        require_keys(
            step,
            {
                "circuit_gate_index",
                "merged_terms",
                "kept_mask",
                "terms",
                "expectation",
                "lowered_native_terms",
                "lowered_native_expectation",
            },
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
        gate = case["circuit"][expected_index]
        expected_mask = [
            gate["name"] in NOOPS
            or (
                abs(item["coeff"]) >= threshold
                and (weight is None or sum(letter != "I" for letter in item["word"]) <= weight)
            )
            for item in step["merged_terms"]
        ]
        if mask != expected_mask:
            raise ValueError("step: mask does not match SDS predicate")
        finite_number(step["expectation"], "step expectation")
        validate_terms(step["lowered_native_terms"], wires, "native step", unique=True)
        finite_number(step["lowered_native_expectation"], "native step expectation")
    validate_terms(case["final_terms"], wires, "final_terms", unique=True)
    if case["steps"]:
        if case["steps"][-1]["terms"] != case["final_terms"]:
            raise ValueError("case: final terms differ from final step")
        if case["steps"][-1]["expectation"] != case["expectation"]:
            raise ValueError("case: final expectation differs from final step")
        if case["native_circuit"] == case["circuit"] and (
            case["steps"][-1]["lowered_native_terms"] != case["native_final_terms"]
            or case["steps"][-1]["lowered_native_expectation"] != case["native_expectation"]
        ):
            raise ValueError("case: native final result differs from final step")
    finite_number(case["expectation"], "final expectation")


def term_list(terms):
    return "{" + ", ".join(f'term("{item["word"]}", {item["coeff"]!r})' for item in terms) + "}"


def render_gate(gate, wires):
    targets = gate["wires"]
    name = gate["name"]
    if name in NOOPS:
        return f"{name}Operation{{}}"
    if name in CLIFFORD_ARITY:
        return f"CliffordOperation{{CliffordGate::{name}, {cpp_list(targets)}}}"
    generator = ["I"] * wires
    for wire, letter in zip(targets, gate["generator"], strict=True):
        generator[wire] = letter
    pauli_word = "".join(generator)
    return f'PauliRotationOperation{{Word::from_string("{pauli_word}"), {gate["parameter"]!r}}}'


def cpp_list(values):
    return "{" + ", ".join(map(str, values)) + "}"


def render_algebra(data):
    rows = ["const std::vector<JuliaProduct> julia_products{"]
    phases = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    for record in data["algebra"] + data["multi_limb_algebra"]:
        lhs, rhs, product = (record[key] for key in ("lhs", "rhs", "product"))
        wires = len(lhs)
        validate_terms(
            [{"word": word, "coeff": 1} for word in (lhs, rhs, product)], wires, "algebra"
        )
        phase = record.get("phase_exponent")
        if phase is None:
            phase = phases.index((record["phase_real"], record["phase_imag"]))
        if type(phase) is not int or not 0 <= phase <= 3 or type(record["commutes"]) is not bool:
            raise ValueError("invalid algebra phase or commutation")
        weight = record["weight"]
        if type(weight) is not int or not 0 <= weight <= wires:
            raise ValueError("invalid algebra weight")
        commutes = str(record["commutes"]).lower()
        rows.append(
            f'    {{"{lhs}", "{rhs}", "{product}", static_cast<pauliprop::Phase>({phase}), '
            f"{commutes}, {weight}}},"
        )
    return rows + ["};"]


def generate(data):
    if not isinstance(data, dict) or data.get("schema_version") != 2:
        raise ValueError("unsupported Julia fixture schema version")
    cases = data.get("propagation")
    if not isinstance(cases, list) or not cases:
        raise ValueError("fixture requires propagation cases")
    lines = [
        "// Generated from tests/fixtures/julia/pauliprop_v0.9.2.json.",
        "// Run scripts/generate_julia_fixture.py --check to verify drift.",
        "std::vector<JuliaCase> julia_cases;",
        f"julia_cases.reserve({len(cases)});",
    ]
    case_ids = set()
    for case in cases:
        validate_case(case)
        if case["case_id"] in case_ids:
            raise ValueError("duplicate case_id")
        case_ids.add(case["case_id"])
        wires = case["num_wires"]
        gates = ", ".join(render_gate(gate, wires) for gate in case["circuit"])
        ones = case["one_bits"]
        basis = f"BasisState::zero({wires})"
        if ones:
            basis = (
                f"BasisState::from_one_wires({wires}, "
                f"std::array<std::uint32_t, {len(ones)}>{cpp_list(ones)})"
            )
        weight = case["max_weight"]
        weight_cpp = "std::nullopt" if weight is None else str(weight)
        lines.extend(
            [
                "julia_cases.push_back([] {",
                "    return JuliaCase{",
                f"        {json.dumps(case['case_id'])},",
                f"        Circuit{{{wires}, {basis}, {{{gates}}}}},",
                f"        {term_list(case['initial_terms'])},",
                f"        {term_list(case['canonical_initial_terms'])},",
                f"        {case['min_abs_coeff']!r},",
                f"        {weight_cpp},",
                "        {",
            ]
        )
        for step in case["steps"]:
            mask = (
                "{" + ", ".join("true" if value else "false" for value in step["kept_mask"]) + "}"
            )
            lines.append(
                f"            {{{step['circuit_gate_index']}, {term_list(step['merged_terms'])}, "
                f"{mask}, {term_list(step['terms'])}, {step['expectation']!r}}},"
            )
        lines.extend(
            [
                "        },",
                f"        {term_list(case['final_terms'])},",
                f"        {case['expectation']!r},",
                f"        {term_list(case['native_final_terms'])},",
                f"        {case['native_expectation']!r},",
                f"        {str(case['final_terms'] == case['native_final_terms']).lower()},",
                "    };",
                "}());",
            ]
        )
    merge = data["merge_truncate"]
    merge_case = next((case for case in cases if case["case_id"] == "merge-raw-input"), None)
    if merge_case is None or (
        merge_case["initial_terms"] != merge["contributions"]
        or merge_case["canonical_initial_terms"] != merge["merged_terms"]
        or merge_case["min_abs_coeff"] != merge["min_abs_coeff"]
        or merge_case["steps"][0]["kept_mask"] != merge["kept_mask"]
        or merge_case["final_terms"] != merge["terms"]
        or merge_case["expectation"] != merge["expectation_zero"]
    ):
        raise ValueError("standalone merge fixture differs from consumed propagation case")
    return "\n".join(lines) + "\n"


def generate_algebra(data):
    return "// Generated from the pinned Julia fixture.\n" + "\n".join(render_algebra(data)) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads(SOURCE.read_text())
    outputs = {
        TARGET: generate(data),
        TARGET.with_name("julia_algebra.inc"): generate_algebra(data),
    }
    for target, content in outputs.items():
        if args.check:
            if not target.exists() or target.read_text() != content:
                raise SystemExit(f"Julia fixture drift: regenerate {target.name}")
        else:
            target.write_text(content)
