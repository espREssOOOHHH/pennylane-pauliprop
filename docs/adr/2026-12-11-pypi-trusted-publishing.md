# ADR: PyPI Trusted Publishing

- Status: accepted for implementation; release remains pending.
- Date: 2026-12-11

## Context

The repository already builds a source distribution and six supported wheels, validates the candidate, and stores its checksums and build metadata. The user configured GitHub `testpypi` and `pypi` environments and registered matching Pending Trusted Publishers. The formal PyPI project has not been created by an upload.

GitHub Release v0.0.2 already exists at `main@a54fbd8`; its tag predates the Trusted Publishing workflow. The tag is immutable for this release process and must not be moved or rewritten. The new flow therefore applies to a later stable tag whose workflow is present at that tagged commit.

## Decision

Use the existing wheel candidate workflow and add a tag-driven publication chain:

1. Pushing a new tag from a release commit in `main` starts release quality
   checks and candidate validation. The source job verifies the stable
   `vMAJOR.MINOR.PATCH` tag against `pyproject.toml` and Git ancestry before
   any distribution is built. Branch pushes, PRs and manual runs can prepare
   candidates. Index publication runs on the tag push only.
2. The workflow publishes only the checksummed `.whl` and `.tar.gz` files from the verified candidate to TestPyPI using OIDC.
   The assemble job uploads an attempt-specific artifact and returns its
   immutable ID and the manifest digest. A separate job downloads by ID and
   checks the manifest and files. Wheel regression and the publishers use the
   same artifact ID.
3. After the TestPyPI upload, a GitHub `pypi` Environment approval gates publication of those same files to PyPI using OIDC.
4. The GitHub Release is created only after the PyPI job succeeds, using the same candidate and its build/checksum metadata.

Both environments use the `v*` tag restriction. The Trusted Publisher registrations identify `wheels.yml` and the matching environment name. The publisher action is pinned to the full commit SHA for upstream release v1.14.3. No long-lived PyPI token is stored in repository secrets.

After the workflow and the next stable package version are both present on
`main`, create and push the matching annotated tag from that release commit.
Use a release maintainer's Git credentials for the tag push so GitHub schedules
the tag workflow.

```sh
git switch main
git pull --ff-only origin main
version=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
tag="v$version"
git tag -a "$tag" -m "Release $tag"
git push origin "refs/tags/$tag"
```

Before approving `pypi`, a reviewer must confirm the TestPyPI files and exercise an isolated install of the tagged version, for example:

```sh
uv venv .venv-testpypi
uv pip install --python .venv-testpypi/bin/python pennylane==0.45.1
package_version="${PACKAGE_VERSION:?set PACKAGE_VERSION to the tag version}"
uv pip install --python .venv-testpypi/bin/python \
  --index-url https://test.pypi.org/simple/ \
  --no-deps --only-binary=:all: "pennylane-pauliprop==$package_version"
```

## Consequences

- The first formal PyPI release needs a new stable version tag; v0.0.2 will not be republished or rewritten.
- TestPyPI and PyPI each receive exactly six supported wheels and one source distribution; `BUILD-INFO.txt` and `SHA256SUMS` remain GitHub Release assets only.
- The publishing workflow and this decision are not release approval. A tag must be created separately, and the formal job still requires environment review.
- Acceptance criteria P01–P06 are recorded in the SDS. Index installation, final PyPI publication, post-publication digest comparison, and README installation instructions remain pending until a release is authorized and uploaded.
