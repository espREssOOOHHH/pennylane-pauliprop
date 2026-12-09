"""Validate the supported M6 distribution set before archiving it."""

import argparse
import hashlib
import re
import tarfile
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from packaging.specifiers import SpecifierSet
from packaging.tags import Tag
from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

ABIS = ("cp312", "cp313", "cp314")
PLATFORMS = ("manylinux_2_28_x86_64", "macosx_15_0_arm64")
EXPECTED_TAGS = {Tag(abi, abi, platform) for abi in ABIS for platform in PLATFORMS}
UPSTREAM_LICENSE = "reference/julia/UPSTREAM_LICENSE"
MANIFEST = "SHA256SUMS"
BUILD_INFO = "BUILD-INFO.txt"
PROJECT_FILE = Path(__file__).resolve().parents[1] / "pyproject.toml"


def read_source_file(archive, name):
    stream = archive.extractfile(name)
    if stream is None:
        raise ValueError(f"expected a source file at {name}")
    with stream:
        return stream.read()


def source_licenses(source, project, version, project_table):
    if parse_sdist_filename(source.name) != (project, version):
        raise ValueError(f"unexpected source distribution {source.name}")
    root = source.name.removesuffix(".tar.gz")
    with tarfile.open(source, "r:gz") as archive:
        metadata = BytesParser().parsebytes(read_source_file(archive, f"{root}/PKG-INFO"))
        check_metadata(metadata, project, version, project_table)
        licenses = {
            path.relative_to(PROJECT_FILE.parent).as_posix(): path.read_bytes()
            for pattern in project_table["license-files"]
            for path in PROJECT_FILE.parent.glob(pattern)
        }
        check_license_paths(metadata, licenses)
        for path, content in licenses.items():
            if not content.strip() or read_source_file(archive, f"{root}/{path}") != content:
                raise ValueError(f"source license {path} differs from the checkout")
        upstream = read_source_file(archive, f"{root}/{UPSTREAM_LICENSE}")
        if (
            not upstream.strip()
            or upstream != (PROJECT_FILE.parent / UPSTREAM_LICENSE).read_bytes()
        ):
            raise ValueError(f"source license {UPSTREAM_LICENSE} differs from the checkout")
    return licenses


def check_license_paths(metadata, licenses):
    paths = metadata.get_all("License-File", [])
    if sorted(paths) != sorted(licenses):
        raise ValueError("distribution license metadata differs from the checkout")


def check_metadata(metadata, project, version, project_table):
    if (
        canonicalize_name(metadata.get("Name", "")),
        Version(metadata.get("Version", "")),
    ) != (project, version):
        raise ValueError("distribution metadata does not match the checkout")
    if metadata.get_all("License-Expression") != [project_table["license"]]:
        raise ValueError("License-Expression differs from the checkout")
    requirements = metadata.get_all("Requires-Python", [])
    if len(requirements) != 1 or SpecifierSet(requirements[0]) != SpecifierSet(
        project_table["requires-python"]
    ):
        raise ValueError("Requires-Python differs from the checkout")


def verify_wheel(wheel, project, version, project_table, licenses):
    name, wheel_version, build, tags = parse_wheel_filename(wheel.name)
    if (name, wheel_version) != (project, version) or build:
        raise ValueError(f"unexpected wheel name or version in {wheel.name}")
    if len(tags) != 1 or not tags.issubset(EXPECTED_TAGS):
        raise ValueError(f"unexpected candidate platform or ABI in {wheel.name}")
    (tag,) = tags
    info = f"{name.replace('-', '_')}-{version}.dist-info"
    with ZipFile(wheel) as archive:
        wheel_info = BytesParser().parsebytes(archive.read(f"{info}/WHEEL"))
        if wheel_info.get_all("Wheel-Version") != ["1.0"]:
            raise ValueError(f"unexpected Wheel-Version in {wheel.name}")
        if wheel_info.get_all("Root-Is-Purelib") != ["false"]:
            raise ValueError(f"Root-Is-Purelib must be false in {wheel.name}")
        if wheel_info.get_all("Tag") != [str(tag)]:
            raise ValueError(f"WHEEL tags differ from the filename in {wheel.name}")
        metadata = BytesParser().parsebytes(archive.read(f"{info}/METADATA"))
        check_metadata(metadata, project, version, project_table)
        check_license_paths(metadata, licenses)
        for path, data in licenses.items():
            if archive.read(f"{info}/licenses/{path}") != data:
                raise ValueError(f"license {path} differs in {wheel.name}")
    return tag


def candidate_files(directory):
    entries = sorted(directory.iterdir())
    sources = [path for path in entries if path.name.endswith(".tar.gz")]
    wheels = [path for path in entries if path.suffix == ".whl"]
    allowed = {*sources, *wheels, directory / BUILD_INFO, directory / MANIFEST}
    for path in entries:
        if path not in allowed or not path.is_file() or path.is_symlink():
            raise ValueError(f"unexpected candidate entry {path.name}")
    if len(sources) != 1:
        raise ValueError("expected one source distribution")
    return sources[0], wheels


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_candidate(directory, revision):
    project_table = tomllib.loads(PROJECT_FILE.read_text(encoding="utf-8"))["project"]
    project = canonicalize_name(project_table["name"])
    version = Version(project_table["version"])
    source, wheels = candidate_files(directory)
    licenses = source_licenses(source, project, version, project_table)
    found = set()
    for wheel in wheels:
        tag = verify_wheel(wheel, project, version, project_table, licenses)
        if tag in found:
            raise ValueError(f"duplicate candidate tag in {wheel.name}")
        found.add(tag)
    if missing := EXPECTED_TAGS - found:
        raise ValueError(f"missing candidate tags: {sorted(missing)}")

    checksums = {artifact: sha256(artifact) for artifact in [source, *wheels]}
    info = directory / BUILD_INFO
    info.write_text(
        f"{project} {version}\nGit revision: {revision}\nSource SHA-256: {checksums[source]}\n",
        encoding="utf-8",
    )
    checksums[info] = sha256(info)
    (directory / MANIFEST).write_text(
        "".join(f"{checksums[path]}  {path.name}\n" for path in sorted(checksums)),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", args.revision):
        parser.error("--revision must be a full Git commit hash")
    try:
        check_candidate(args.directory, args.revision)
    except (ValueError, OSError, KeyError, tarfile.TarError, BadZipFile) as error:
        parser.exit(1, f"Invalid release candidate: {error}\n")


if __name__ == "__main__":
    main()
