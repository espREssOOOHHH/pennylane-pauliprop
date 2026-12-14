import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/m12"
module = runpy.run_path(str(ROOT / "report.py"))
report = module["report"]
validate = module["validate"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("plugin", "bad"),
        ("loss", float("nan")),
        ("input_sha256", "x"),
        ("propagations", [48]),
        ("status", "timeout"),
        ("errors", 1.0),
        ("errors", float("inf")),
        ("step", 0),
        ("step", -1),
    ],
)
def test_t72_reject(tmp_path, field, value):
    rows = list(map(json.loads, (ROOT / "profile-macos.jsonl").read_text().splitlines()))
    row = rows[1]
    if field == "errors":
        row[field]["dx"][0] = value
    elif field == "step":
        row[field].update(raw=[value] * 7, median=value, mad=0)
    else:
        row[field] = value
    with pytest.raises(ValueError):
        validate(row, False)
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        report(path)


def test_t72_scaled_error():

    for row in map(json.loads, (ROOT / "profile-macos.jsonl").read_text().splitlines()):
        validate(row, False)
        if row["mode"] == "joint":
            row["checks"]["dx"]["scaled"] = 1.01
            with pytest.raises(ValueError):
                validate(row, False)


def test_t72_historical_results_not_accepted():
    for name in ("macos", "wsl"):
        assert not report(ROOT / f"{name}.jsonl")
