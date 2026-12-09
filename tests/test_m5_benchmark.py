"""Regression tests for the M5 runtime benchmark evidence."""

import csv
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "measure_runtime.py"


@pytest.mark.parametrize(
    ("mode", "semantics", "relative_error", "cosine"),
    [
        ("jacobian", "local_truncated", 0.215586, 0.976484),
        ("vjp", "approximate_rewind", 0.161592, 0.986964),
    ],
)
def test_runtime_reports_approximation_quality_independently_of_thread_parity(
    tmp_path, mode, semantics, relative_error, cosine
):
    benchmark = runpy.run_path(str(BENCHMARK))
    rows = [
        benchmark["measure_case"](8, "mixed", mode, semantics, "hash", threads, 1, 0)
        for threads in (1, 4)
    ]
    for row in rows:
        assert row["relative_l2_error_vs_serial_same_semantics"] == pytest.approx(0, abs=1e-14)
        assert row["direction_cosine_vs_serial_same_semantics"] == pytest.approx(1)
        assert row["relative_l2_error_vs_exact"] == pytest.approx(relative_error, abs=1e-6)
        assert row["direction_cosine_vs_exact"] == pytest.approx(cosine, abs=1e-6)
        assert row["max_absolute_error_vs_exact"] > 0
        assert row["case_process_peak_rss_bytes"] > 0
        assert row["peak_workspace_bytes"] > 0

    output = tmp_path / "runtime"
    benchmark["write_results"](output, {"cases": rows})
    assert json.loads(output.with_suffix(".json").read_text())["cases"] == rows
    with output.with_suffix(".csv").open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    assert len(entries) == len(rows)
    for row, entry in zip(rows, entries, strict=True):
        assert float(entry["relative_l2_error_vs_exact"]) == row["relative_l2_error_vs_exact"]
        assert float(entry["direction_cosine_vs_exact"]) == row["direction_cosine_vs_exact"]
        assert float(entry["direction_cosine_vs_serial_same_semantics"]) == pytest.approx(1)


@pytest.mark.parametrize(
    ("actual", "reference", "zero_vector", "relative_error"),
    [(0.0, 0.0, "both", None), (1.0, 0.0, "reference", None), (0.0, 1.0, "actual", 1.0)],
)
def test_runtime_marks_zero_vectors(actual, reference, zero_vector, relative_error):
    accuracy = runpy.run_path(str(BENCHMARK))["accuracy"]
    result = accuracy(np.array([actual]), np.array([reference]), "exact")
    assert result["zero_vector_vs_exact"] == zero_vector
    assert result["relative_l2_error_vs_exact"] == relative_error
    assert result["direction_cosine_vs_exact"] is None
