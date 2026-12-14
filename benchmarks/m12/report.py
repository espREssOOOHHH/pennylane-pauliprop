"""Validate paired evidence independently of the performance verdict."""

import hashlib
import json
import math
import re
import statistics
import sys
from itertools import product
from pathlib import Path

ARCHIVES = {
    "edf711b14a2270a67db11c9129e5d3506636eeffd14a0a7a9d620653ceb3962b",
    "7c2224f01289059542602c9d5603f905991f47711aafb7de2751137294451851",
}
TARGETS = {"input": 5, "backward": 2, "step": 1.5}
METRICS = {"loss", "values", "grad", "dw", "dx", "updated"}


def require(condition, field):
    if not condition:
        raise ValueError(f"Invalid M12 evidence: {field}")


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate(case, archive):
    joint = case["mode"] == "joint"
    version = "0.0.4" if joint else "0.0.6"
    require(case["plugin"] == version and finite(case["loss"]), "plugin/loss")
    require(case["propagations"] == [48] * (2 if joint else 3), "propagations")
    require(
        case["replay"] == [0, 2304 if case["interval"] else 0] + ([] if joint else [0]), "replay"
    )
    require(
        len(case["pmr"]) == len(case["replay"])
        and all(type(x) is int and x > 0 for x in [*case["pmr"], case["rss"]]),
        "memory",
    )
    require(len(case["warmup"]) == 2 and all(finite(x) and x > 0 for x in case["warmup"]), "warmup")
    for name in (*TARGETS, "forward", "weight"):
        stats = case[name]
        raw = stats["raw"]
        require(len(raw) == 7 and all(finite(x) and x > 0 for x in raw), name)
        median = statistics.median(raw)
        require(
            median == stats["median"]
            and statistics.median(abs(x - median) for x in raw) == stats["mad"],
            name,
        )
    require(set(case["errors"]) == (METRICS if joint else set()), "errors")
    for metric, (absolute, relative) in case["errors"].items():
        require(
            finite(absolute)
            and absolute >= 0
            and (relative is None or finite(relative) and relative >= 0),
            metric,
        )
    if archive:
        return
    require(case.get("status") == "ok" and case.get("schema") == 2, "status/schema")
    require(
        case["native_version"] == version and (case["atol"], case["rtol"]) == (1e-10, 1e-9),
        "version/tolerances",
    )
    for name in ("input", "batch", "model", "slots", "upstream", "train", "script", "native"):
        require(re.fullmatch("[a-f0-9]{64}", case[name + "_sha256"]), name)
    require(case["checks"].keys() == case["errors"].keys(), "checks")
    for name, check in case["checks"].items():
        reference = check["max_reference"]
        absolute, relative = case["errors"][name]
        require(finite(reference) and reference >= 0 and absolute <= 1e-10 + 1e-9 * reference, name)
        require((relative is None) == (reference == 0), name)
        scaled = check["scaled"]
        require(
            check["passed"] is True
            and finite(scaled)
            and 0 <= scaled <= 1
            and all(type(n) is int and n > 0 for n in check["shape"]),
            name,
        )


def report(path):
    data = path.read_bytes()
    archive = hashlib.sha256(data).hexdigest() in ARCHIVES
    rows = {}
    identities = {}
    for line in data.splitlines():
        case = json.loads(line)
        require(case.get("status", "ok") == "ok", "status")
        key = tuple(case[k] for k in ("batch", "threads", "interval", "mode"))
        require(key not in rows, "duplicate")
        validate(case, archive)
        if not archive:
            digest = case["native_sha256"]
            require(identities.setdefault(case["mode"], digest) == digest, "mixed binaries")
        rows[key] = case
    keys = list(product((1, 8, 32), (1, 4), (None, 16)))
    require(set(rows) == {(*k, m) for k in keys for m in ("shift", "joint")}, "matrix")
    print(path.name, "historical summary only" if archive else "schema 2")
    counts = dict.fromkeys(TARGETS, 0)
    print("B threads checkpoint input backward step peak_PMR_old/new")
    for key in keys:
        old, new = (rows[(*key, m)] for m in ("shift", "joint"))
        for field in ("hardware", "python", "torch", "qml", "input_sha256"):
            require(old[field] == new[field], field)
        if not archive:
            for field in ("model", "train", "slots", "upstream", "batch", "script"):
                require(old[field + "_sha256"] == new[field + "_sha256"], field)
            require(old["native_sha256"] != new["native_sha256"], "same binary")
        require(abs(new["loss"] - old["loss"]) <= 1e-10 + 1e-9 * abs(old["loss"]), "loss")
        ratios = []
        for name, target in TARGETS.items():
            ratio = old[name]["median"] / new[name]["median"]
            counts[name] += ratio >= target
            ratios.append(f"{ratio:.3f}")
        print(*key, *ratios, max(old["pmr"]), max(new["pmr"]))
    passed = all(n == len(keys) for n in counts.values())
    print("T72 targets met out of 12", counts, "PASS" if passed and not archive else "NOT ACCEPTED")
    return passed and not archive


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        report(Path(filename))
