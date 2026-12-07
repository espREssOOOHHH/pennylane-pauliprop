"""Validate the supported M6 distribution set before archiving it."""

import argparse
import hashlib
import re
import tarfile
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

ABIS = ("cp312", "cp313", "cp314")
PLATFORMS = ("manylinux_2_28_x86_64", "macosx_15_0_arm64")
EXPECTED_TAGS = {(abi, abi, platform) for abi in ABIS for platform in PLATFORMS}
PROJECT_FILE = Path(__file__).resolve().parents[1] / "pyproject.toml"


def read_source_file(archive, name):
    stream = archive.extractfile(name)
    if stream is None:
        raise ValueError(f"expected a source file at {name}")
    with stream:
        return stream.read()


def source_licenses(source, project, version):
    if parse_sdist_filename(source.name) != (project, version):
        raise ValueError(f"unexpected source distribution {source.name}")
    root = source.name.removesuffix(".tar.gz")
    with tarfile.open(source, "r:gz") as archive:
        metadata = BytesParser().parsebytes(read_source_file(archive, f"{root}/PKG-INFO"))
        check_metadata(metadata, project, version)
        paths = metadata.get_all("License-File", [])
        if not {"LICENSE", "NOTICE"}.issubset(paths):
            raise ValueError("source metadata must list LICENSE and NOTICE")
        return {path: read_source_file(archive, f"{root}/{path}") for path in paths}


def check_metadata(metadata, project, version):
    if (canonicalize_name(metadata["Name"]), Version(metadata["Version"])) != (project, version):
        raise ValueError("distribution metadata does not match the checkout")


def verify_wheel(wheel, project, version, licenses):
    name, wheel_version, build, tags = parse_wheel_filename(wheel.name)
    if (name, wheel_version) != (project, version) or build:
        raise ValueError(f"unexpected wheel name or version in {wheel.name}")
    wheel_tags = {(tag.interpreter, tag.abi, tag.platform) for tag in tags} & EXPECTED_TAGS
    if len(wheel_tags) != 1:
        raise ValueError(f"unexpected candidate platform or ABI in {wheel.name}")
    info = f"{name.replace('-', '_')}-{version}.dist-info"
    with ZipFile(wheel) as archive:
        metadata = BytesParser().parsebytes(archive.read(f"{info}/METADATA"))
        check_metadata(metadata, project, version)
        if set(metadata.get_all("License-File", [])) != licenses.keys():
            raise ValueError(f"license metadata differs in {wheel.name}")
        for path, data in licenses.items():
            if archive.read(f"{info}/licenses/{path}") != data:
                raise ValueError(f"license {path} differs in {wheel.name}")
    return wheel_tags.pop()


def check_candidate(directory, revision):
    project_table = tomllib.loads(PROJECT_FILE.read_text(encoding="utf-8"))["project"]
    project = canonicalize_name(project_table["name"])
    version = Version(project_table["version"])
    sources = list(directory.glob("*.tar.gz"))
    if len(sources) != 1:
        raise ValueError("expected one source distribution")
    (source,) = sources
    licenses = source_licenses(source, project, version)
    wheels = sorted(directory.glob("*.whl"))
    found = set()
    for wheel in wheels:
        tag = verify_wheel(wheel, project, version, licenses)
        if tag in found:
            raise ValueError(f"duplicate candidate tag in {wheel.name}")
        found.add(tag)
    if missing := EXPECTED_TAGS - found:
        raise ValueError(f"missing candidate tags: {sorted(missing)}")

    (directory / "BUILD-INFO.txt").write_text(
        f"{project} {version}\nGit revision: {revision}\n", encoding="utf-8"
    )
    with (directory / "SHA256SUMS").open("w", encoding="utf-8") as stream:
        for artifact in sorted([source, *wheels]):
            with artifact.open("rb") as binary:
                digest = hashlib.file_digest(binary, "sha256").hexdigest()
            stream.write(f"{digest}  {artifact.name}\n")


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
