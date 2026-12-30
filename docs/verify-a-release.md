# Check a release before you install it

Every release of the `oragon` package is built by this repository's release
workflow, uploaded to PyPI by that workflow alone, and approved by a person
at Oragon Labs. Four records let you check that for yourself.

| Record | Where | What it proves |
|---|---|---|
| PyPI attestation (PEP 740) | The file's page on PyPI, "Verified details" | The file was uploaded by this repository's release workflow, through PyPI's trusted publishing |
| GitHub build attestation | `gh attestation verify` | The wheel was built by this repository's workflow, from the commit the release names |
| Sigstore signature | `oragon-<version>-py3-none-any.whl.sigstore.json`, attached to the GitHub release | The wheel was signed by this repository's release workflow, and the signing is in Sigstore's public log |
| Software bill of materials (CycloneDX) | Inside the wheel, and attached to the GitHub release | Every package an install of this version brings in, at the versions that resolved; in a platform wheel, also the engine it carries |

A release has a plain wheel (`py3-none-any`) and a wheel per supported platform
(`py3-none-macosx_11_0_arm64`, `py3-none-manylinux_2_28_x86_64`,
`py3-none-manylinux_2_28_aarch64`) that also carries the free engine. Each has
its own attestation, signature and bill of materials; the checks below work
the same way for any of them. The commands use the plain wheel, which
`--platform any` asks for; without it, pip downloads the one for your computer.

## Check the build

```sh
pip download oragon==0.1.19 --no-deps --platform any --only-binary=:all: -d check/
gh attestation verify check/oragon-0.1.19-py3-none-any.whl --repo OragonLabs/oragon-sdk
```

## Check the signature

Releases from 0.1.10 on carry a Sigstore signature beside the wheel.

```sh
gh release download v0.1.19 --repo OragonLabs/oragon-sdk --pattern '*.sigstore.json' --dir check/
pip install sigstore
python -m sigstore verify github check/oragon-0.1.19-py3-none-any.whl \
  --bundle check/oragon-0.1.19-py3-none-any.whl.sigstore.json \
  --repository OragonLabs/oragon-sdk --trigger release
```

## Read the bill of materials

```sh
unzip -p check/oragon-0.1.19-py3-none-any.whl 'oragon-0.1.19.dist-info/sboms/oragon.cdx.json'
```

The same file is attached to the release on GitHub as `oragon-0.1.19.cdx.json`.
Tools that read CycloneDX (Dependency-Track, Grype, Trivy) take it as it is.

## The file on PyPI is the file the tag builds

Every day, and after each release, the
[verify-published](../.github/workflows/verify-published.yml) workflow
downloads the newest wheel from PyPI, builds the wheel again from the
release's tag, and compares them: every file in the package byte for byte,
plus the name, version, dependencies and entry points. Any difference fails
the run and names the file. To do the same yourself:

```sh
pip download oragon==0.1.19 --no-deps --platform any --only-binary=:all: -d check/
git clone --depth 1 --branch v0.1.19 https://github.com/OragonLabs/oragon-sdk tagged
python -m build --wheel --outdir rebuilt tagged
python tagged/.github/scripts/verify_published.py compare check/*.whl rebuilt/*.whl
```

## What the package does when installed

Importing `oragon` opens no network connection, starts no process or
thread, and installs no startup hook (`.pth` file); the test suite holds
all three. What it sends, and when, is listed in [your-data.md](your-data.md).

Releases from 0.1.10 carry the bill of materials and the build attestation;
earlier releases carry the PyPI attestation only.
