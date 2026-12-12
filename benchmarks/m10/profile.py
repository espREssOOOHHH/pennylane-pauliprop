"""Measure the unmodified Cached Reverse and attribute its retained trace allocations."""

import argparse
import csv
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parent


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one profiling insertion point: {old}")
    return text.replace(old, new)


def instrument(include, source_include):
    workspace = Path("pauliprop/storage/workspace.hpp")
    gradient = Path("pauliprop/differentiation/gradient.hpp")
    for relative in (workspace, gradient):
        (include / relative).parent.mkdir(parents=True, exist_ok=True)
    (include / workspace).write_text(
        replace_once(
            (source_include / workspace).read_text(),
            "    [[nodiscard]] std::size_t peak_bytes()",
            """    [[nodiscard]] std::size_t live_bytes() const noexcept {
        return live_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t peak_bytes()""",
        )
    )
    text = (
        (source_include / gradient)
        .read_text()
        .replace("#include <cmath>", "#include <cmath>\n#include <chrono>")
    )
    text = replace_once(
        text,
        "template <typename Word> struct TraceStep",
        """inline thread_local struct {
    std::size_t state_bytes;
    std::size_t vector_bytes;
    std::size_t support_peak;
    std::size_t entries;
    long long forward_ns;
} trace_profile;

template <typename Word> struct TraceStep""",
    )
    text = replace_once(
        text,
        "    std::pmr::vector<TraceStep<Word>> trace{memory};",
        """    auto& measured_memory = static_cast<WorkspaceResource&>(*memory);
    trace_profile = {};
    trace_profile.support_peak = support.size();
    const auto forward_start = std::chrono::steady_clock::now();
    std::pmr::vector<TraceStep<Word>> trace{memory};""",
    )
    text = replace_once(
        text,
        "        support.swap(retained);\n        primal.snapshot_into(terms);\n    }",
        """        support.swap(retained);
        trace_profile.support_peak = std::max(trace_profile.support_peak, support.size());
        primal.snapshot_into(terms);
    }
    trace_profile.entries = cached;
    trace_profile.vector_bytes = trace.capacity() * sizeof(TraceStep<Word>);
    trace_profile.forward_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - forward_start).count();""",
    )
    text = replace_once(
        text,
        "        trace.pop_back();",
        """        const auto before_pop = measured_memory.live_bytes();
        trace.pop_back();
        trace_profile.state_bytes += before_pop - measured_memory.live_bytes();""",
    )
    (include / gradient).write_text(text)


def run(compiler, workspace, source_include):
    print(platform.platform(), file=sys.stderr)
    print(
        subprocess.check_output([compiler, "--version"], text=True).splitlines()[0], file=sys.stderr
    )
    instrument(workspace, source_include)
    source = BENCHMARK / "cached_reverse.cpp"
    configs = (("baseline", []), ("trace", ["-I", str(workspace), "-DPAULIPROP_PROFILE_TRACE"]))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "mode,semantics,wires,rotations,status,sample,elapsed_ns,pmr_peak_bytes,rss_peak_bytes,"
        "primal_peak,discarded,expectation,first_gradient,trace_state_bytes,trace_vector_bytes,"
        "support_peak,trace_entries,forward_ns".split(",")
    )
    for mode, flags in configs:
        binary = workspace / mode
        subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-O3",
                "-DNDEBUG",
                "-pthread",
                *flags,
                "-I",
                str(source_include),
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
        )
        for semantics in ("exact", "local"):
            for wires in (4, 8, 10):
                for rotations in (32, 128, 256):
                    case = (mode, semantics, wires, rotations)
                    try:
                        result = subprocess.run(
                            [binary, str(wires), str(rotations), semantics],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        writer.writerow([*case, "timeout"])
                    else:
                        if result.returncode == 2:
                            writer.writerow([*case, result.stderr.strip()])
                        else:
                            result.check_returncode()
                            for row in csv.reader(result.stdout.splitlines()):
                                writer.writerow([*case, "ok", *row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "clang++"))
    parser.add_argument(
        "--include", type=Path, required=True, help="M10a baseline header directory"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pauliprop-m10-") as directory:
        run(args.cxx, Path(directory), args.include.resolve())
