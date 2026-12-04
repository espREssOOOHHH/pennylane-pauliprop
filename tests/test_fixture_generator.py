"""The checked-in Julia test fixture must remain a complete, valid oracle."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "generate_julia_fixture", ROOT / "scripts/generate_julia_fixture.py"
)
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)
FIXTURE = json.loads(GENERATOR.SOURCE.read_text())


def test_metadata_changes_generated_data():
    altered = copy.deepcopy(FIXTURE)
    altered["propagation"][0]["circuit"][0]["parameter"] = 0.999
    altered["propagation"][0]["initial_terms"][0]["coeff"] = 100.0
    assert GENERATOR.generate(altered) != GENERATOR.generate(FIXTURE)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda case: case["steps"][0].update(circuit_gate_index=99),
        lambda case: case["steps"][0]["kept_mask"].pop(),
        lambda case: case["steps"][0]["terms"].pop(),
        lambda case: case["initial_terms"][0].update(word="bad"),
        lambda case: case.update(one_bits=[0, 0]),
        lambda case: case.update(max_weight=-1),
        lambda case: case["circuit"][-1].update(wires=[0, 0]),
        lambda case: case["circuit"][0].update(generator="Q"),
        lambda case: case.update(native_circuit=[{"name": "CNOT"}]),
    ],
)
def test_malformed_steps_are_rejected(mutation):
    altered = copy.deepcopy(FIXTURE)
    mutation(altered["propagation"][0])
    with pytest.raises(ValueError):
        GENERATOR.generate(altered)


def test_unsupported_schema_is_rejected():
    altered = copy.deepcopy(FIXTURE)
    altered["schema_version"] = 999
    with pytest.raises(ValueError, match="schema"):
        GENERATOR.generate(altered)


def test_standalone_merge_record_cannot_drift_from_consumed_case():
    altered = {**FIXTURE, "merge_truncate": {**FIXTURE["merge_truncate"], "min_abs_coeff": 0.5}}
    with pytest.raises(ValueError, match="standalone merge fixture"):
        GENERATOR.generate(altered)
