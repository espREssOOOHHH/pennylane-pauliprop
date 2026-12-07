"""Release bundle must contain each supported wheel and its source archive."""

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
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
DIST = f"pennylane_pauliprop-{VERSION}"
LICENSES = ("LICENSE", "NOTICE", "licenses/nanobind.txt", "licenses/robin-map.txt")
METADATA = (
    f"Name: pennylane-pauliprop\nVersion: {VERSION}\n"
    + "".join(f"License-File: {name}\n" for name in LICENSES)
).encode()


@pytest.fixture
def candidate(tmp_path):
    files = {name: name.encode() for name in LICENSES}
    with tarfile.open(tmp_path / f"{DIST}.tar.gz", "w:gz") as archive:
        for name, data in (files | {"PKG-INFO": METADATA}).items():
            entry = tarfile.TarInfo(f"{DIST}/{name}")
            entry.size = len(data)
            archive.addfile(entry, BytesIO(data))
    for abi in ("cp312", "cp313", "cp314"):
        for platform in ("manylinux_2_28_x86_64", "macosx_15_0_arm64"):
            with ZipFile(tmp_path / f"{DIST}-{abi}-{abi}-{platform}.whl", "w") as wheel:
                wheel.writestr(f"{DIST}.dist-info/METADATA", METADATA)
                for name, data in files.items():
                    wheel.writestr(f"{DIST}.dist-info/licenses/{name}", data)
    return tmp_path


@pytest.mark.parametrize(
    "damage", [None, "missing", "incorrect_license", "extra_platform", "duplicate"]
)
def test_candidate_matrix_and_license_integrity(candidate, damage):
    wheel = candidate / f"{DIST}-cp312-cp312-macosx_15_0_arm64.whl"
    if damage == "missing":
        wheel.unlink()
    elif damage == "incorrect_license":
        with ZipFile(wheel, "w") as archive:
            archive.writestr(f"{DIST}.dist-info/METADATA", METADATA)
            for name in LICENSES:
                archive.writestr(f"{DIST}.dist-info/licenses/{name}", b"unmatched")
    elif damage == "extra_platform":
        (candidate / f"{DIST}-cp313-cp313-win_amd64.whl").write_bytes(wheel.read_bytes())
    elif damage == "duplicate":
        prefix = f"{DIST}-cp313-cp313"
        original = candidate / f"{prefix}-manylinux_2_28_x86_64.whl"
        duplicate = candidate / f"{prefix}-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
        duplicate.write_bytes(original.read_bytes())
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(candidate), "--revision", "a" * 40],
        capture_output=True,
        text=True,
        check=False,
    )
    hashes = candidate / "SHA256SUMS"
    if damage is None:
        assert result.returncode == 0, result.stderr
        entries = dict(line.split("  ")[::-1] for line in hashes.read_text().splitlines())
        assert len(entries) == 7
        for name, digest in entries.items():
            assert hashlib.sha256((candidate / name).read_bytes()).hexdigest() == digest
        assert "a" * 40 in (candidate / "BUILD-INFO.txt").read_text()
    else:
        assert result.returncode != 0
        assert not hashes.exists()
        assert "Invalid release candidate" in result.stderr
