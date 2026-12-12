import runpy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def validate():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "m11" / "measure.py"
    return runpy.run_path(str(path))["reference_error"]


@pytest.mark.parametrize(
    "actual, expected",
    [
        ([np.nan], [1.0]),
        ([1.0], [np.nan]),
        ([np.inf], [1.0]),
        ([1.0], [-np.inf]),
        ([1.0], [1.0, 1.0]),
        ([0.9], [1.0]),
    ],
)
def test_reference_error_rejects_invalid_results(validate, actual, expected):
    with pytest.raises(RuntimeError):
        validate(np.array(actual), np.array(expected))


def test_reference_error_accepts_matching_results(validate):
    assert validate(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.0
