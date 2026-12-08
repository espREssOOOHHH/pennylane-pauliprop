"""The candidate pack checks archives against the checkout and platform matrix."""

import hashlib
import subprocess
import sys
import tarfile
import tomllib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check-release-candidate.py"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
DIST = f"pennylane_pauliprop-{PROJECT['version']}"
LICENSES = ("LICENSE", "NOTICE", "licenses/nanobind.txt", "licenses/robin-map.txt")
UPSTREAM = "reference/julia/UPSTREAM_LICENSE"
LINUX = "cp312-cp312-manylinux_2_28_x86_64"
MAC = "cp313-cp313-macosx_15_0_arm64"


def metadata(*, license_expression=PROJECT["license"], requires_python=PROJECT["requires-python"]):
    return (
        f"Name: {PROJECT['name']}\nVersion: {PROJECT['version']}\n"
        f"License-Expression: {license_expression}\nRequires-Python: {requires_python}\n"
        + "".join(f"License-File: {name}\n" for name in LICENSES)
    ).encode()


def write_source(directory, *, upstream=True, source_metadata=None):
    files = {name: (ROOT / name).read_bytes() for name in LICENSES}
    if upstream:
        files[UPSTREAM] = (ROOT / UPSTREAM).read_bytes()
    files["PKG-INFO"] = source_metadata or metadata()
    with tarfile.open(directory / f"{DIST}.tar.gz", "w:gz") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo(f"{DIST}/{name}")
            entry.size = len(data)
            archive.addfile(entry, BytesIO(data))


def write_wheel(directory, tag, *, internal=None, pure="false", altered=False, wheel_metadata=None):
    with ZipFile(directory / f"{DIST}-{tag}.whl", "w") as wheel:
        info = f"{DIST}.dist-info"
        wheel.writestr(f"{info}/METADATA", wheel_metadata or metadata())
        tags = "".join(f"Tag: {value}\n" for value in (internal or (tag,)))
        wheel.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: {pure}\n{tags}")
        for name in LICENSES:
            data = b"unmatched" if altered else (ROOT / name).read_bytes()
            wheel.writestr(f"{info}/licenses/{name}", data)


@pytest.fixture
def candidate(tmp_path):
    write_source(tmp_path)
    for abi in ("cp312", "cp313", "cp314"):
        for platform in ("manylinux_2_28_x86_64", "macosx_15_0_arm64"):
            write_wheel(tmp_path, f"{abi}-{abi}-{platform}")
    return tmp_path


def check_candidate(directory):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(directory), "--revision", "a" * 40],
        capture_output=True,
        text=True,
        check=False,
    )


def test_candidate_manifest_detects_modified_revision(candidate):
    result = check_candidate(candidate)
    assert result.returncode == 0, result.stderr
    hashes = candidate / "SHA256SUMS"
    entries = dict(line.split("  ")[::-1] for line in hashes.read_text().splitlines())
    assert entries.keys() == {p.name for p in candidate.iterdir()} - {"SHA256SUMS"}
    for name, digest in entries.items():
        assert hashlib.sha256((candidate / name).read_bytes()).hexdigest() == digest
    info = candidate / "BUILD-INFO.txt"
    content = info.read_text()
    assert "a" * 40 in content
    assert entries[f"{DIST}.tar.gz"] in content
    info.write_text(content.replace("a" * 40, "f" * 40))
    assert hashlib.sha256(info.read_bytes()).hexdigest() != entries["BUILD-INFO.txt"]


@pytest.mark.parametrize(
    ("filename", "internal"),
    [
        (LINUX + ".manylinux_2_27_x86_64", (LINUX,)),
        ("cp312-cp312.abi3-manylinux_2_28_x86_64", (LINUX,)),
        (LINUX, ("cp313-cp313-win_amd64",)),
        (LINUX + ".manylinux_2_27_x86_64", (LINUX, "cp312-cp312-manylinux_2_27_x86_64")),
        (LINUX, ("invalid",)),
        ("cp312-cp312-win_amd64", ("cp312-cp312-win_amd64",)),
    ],
)
def test_candidate_rejects_inconsistent_wheel_tags(candidate, filename, internal):
    (candidate / f"{DIST}-{LINUX}.whl").unlink()
    write_wheel(candidate, filename, internal=internal)
    result = check_candidate(candidate)
    assert result.returncode != 0
    assert "Invalid release candidate" in result.stderr


@pytest.mark.parametrize(
    ("mutate", "problem"),
    [
        (lambda p: (p / f"{DIST}-{LINUX}.whl").unlink(), "missing candidate"),
        (lambda p: write_wheel(p, MAC, altered=True), "license"),
        (lambda p: write_wheel(p, MAC, pure="true"), "Root-Is-Purelib"),
        (lambda p: write_source(p, upstream=False), "UPSTREAM_LICENSE"),
        (
            lambda p: write_source(p, source_metadata=metadata(license_expression="MIT")),
            "License-Expression",
        ),
        (
            lambda p: write_source(p, source_metadata=metadata(requires_python=">=3.11")),
            "Requires-Python",
        ),
        (
            lambda p: write_wheel(p, MAC, wheel_metadata=metadata(requires_python=">=3.11")),
            "Requires-Python",
        ),
        (lambda p: (p / "UNVERIFIED.txt").write_text("extra"), "unexpected"),
        (lambda p: (p / ".extra").mkdir(), "unexpected"),
        (lambda p: write_wheel(p, LINUX + ".manylinux_2_27_x86_64"), "unexpected"),
    ],
)
def test_candidate_rejects_incomplete_or_unexpected_content(candidate, mutate, problem):
    mutate(candidate)
    result = check_candidate(candidate)
    assert result.returncode != 0
    assert problem in result.stderr
    assert not (candidate / "SHA256SUMS").exists()
