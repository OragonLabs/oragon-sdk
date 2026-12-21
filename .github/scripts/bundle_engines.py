"""Platform wheels that carry the free engine, built from the plain wheel.

    python .github/scripts/bundle_engines.py dist/oragon-0.1.11-py3-none-any.whl dist sbom

For each supported platform this asks Oragon's server for the published free
engine of this version, checks its SHA-256, and writes a wheel for that
platform holding the plain wheel's files plus the engine in `oragon/_bin/`.
So `pip install oragon` on those platforms runs with no download at first
use. The plain wheel stays for every other platform, and fetches the engine
on first use as before. The NVIDIA module is not carried: the engine names it
in `cuda.json` and the package fetches it on first use on an NVIDIA machine.

The plain wheel's bill of materials (made by sbom.py) is copied into each
platform wheel with the engine added as a component, and written beside it.
"""

import base64
import csv
import hashlib
import io
import json
import re
import stat
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

SERVER = "https://sdk-licensing.oragonlabs.com"
# The platform tag each engine needs: the oldest system it runs on.
TAGS = {
    "macos-arm64": "macosx_11_0_arm64",
    "linux-x86_64": "manylinux_2_28_x86_64",
    "linux-arm64": "manylinux_2_28_aarch64",
}
LICENCE = "Apache-2.0 AND LicenseRef-Oragon-Engine"
MOST_BYTES = 1 << 30


def fetch(platform: str, version: str) -> bytes:
    """`_fetch_once`, tried again for about ten minutes when the server or the
    download does not answer. Still failing, the release stops here, before
    anything is published, and can simply be run again."""
    for attempt in range(6):
        try:
            return _fetch_once(platform, version)
        except (OSError, ValueError, KeyError) as exc:
            if attempt == 5:
                raise SystemExit(f"oragon-engine-free-{platform} {version} could not be fetched: {exc}") from exc
            print(f"fetching the {platform} engine failed ({exc}); trying again", file=sys.stderr)
            time.sleep(30 * (attempt + 1))


def _fetch_once(platform: str, version: str) -> bytes:
    """The published free engine package for `platform`, checked against its SHA-256."""
    name = f"oragon-engine-free-{platform}"
    request = urllib.request.Request(
        f"{SERVER}/v1/engines/download",
        data=json.dumps({"name": name, "version": version}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:
        answer = json.loads(response.read())
    with urllib.request.urlopen(answer["url"], timeout=600) as response:
        body = response.read(MOST_BYTES + 1)
    if len(body) > MOST_BYTES:
        raise SystemExit(f"{name} {version} is larger than expected")
    if hashlib.sha256(body).hexdigest() != answer["sha256"]:
        raise SystemExit(f"{name} {version} does not match the checksum the server gave")
    return body


def engine_files(package: bytes, platform: str, version: str) -> dict:
    """`{path under oragon/_bin: (bytes, mode)}` from an engine package's `engine/`."""
    prefix = f"oragon-engine-free-{platform}-{version}/engine/"
    files = {}
    with tarfile.open(fileobj=io.BytesIO(package), mode="r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        for name, member in members.items():
            if not name.startswith(prefix) or member.isdir():
                continue
            relative = name[len(prefix):]
            if not relative or relative.startswith("/") or ".." in Path(relative).parts:
                raise SystemExit(f"{name}: a path outside the engine folder")
            source = member
            for _ in range(8):  # a link is carried as the file it names
                if not source.issym():
                    break
                source = members[str(Path(source.name).parent / source.linkname)]
            data = archive.extractfile(source).read()
            files[relative] = (data, source.mode or 0o644)
    if "serve" not in files:
        raise SystemExit(f"the {platform} engine package has no engine")
    return files


def _digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _with_engine(bom: bytes, version: str, platform: str) -> bytes:
    """The bill of materials with the carried engine listed as a component."""
    document = json.loads(bom)
    document.setdefault("components", []).append({
        "type": "application", "bom-ref": f"oragon-engine-free-{platform}@{version}",
        "name": f"oragon-engine-free-{platform}", "version": version,
        "licenses": [{"license": {"name": "Oragon Engine Licence"}}],
    })
    return (json.dumps(document, indent=2) + "\n").encode()


def platform_wheel(plain: Path, out: Path, platform: str, files: dict, sbom: Path) -> Path:
    """The plain wheel's files, the engine in oragon/_bin/, and a platform tag."""
    tag = f"py3-none-{TAGS[platform]}"
    target = out / plain.name.replace("py3-none-any", tag)
    entries = []
    with zipfile.ZipFile(plain) as source:
        info = next(n for n in source.namelist() if re.fullmatch(r"oragon-[^/]+\.dist-info/WHEEL", n))
        dist = info.rsplit("/", 1)[0]
        for name in source.namelist():
            if name == f"{dist}/RECORD":
                continue
            data = source.read(name)
            if name == info:
                data = re.sub(rb"(?m)^Root-Is-Purelib: .*$", b"Root-Is-Purelib: false", data)
                data = re.sub(rb"(?m)^Tag: .*$", f"Tag: {tag}".encode(), data)
            elif name == f"{dist}/METADATA":
                data = re.sub(rb"(?m)^License-Expression: .*$", f"License-Expression: {LICENCE}".encode(), data)
            elif name == f"{dist}/sboms/oragon.cdx.json":
                version = dist.split("-", 1)[1].removesuffix(".dist-info")
                data = _with_engine(data, version, platform)
                sbom.mkdir(parents=True, exist_ok=True)
                (sbom / target.name.replace(".whl", ".cdx.json")).write_bytes(data)
            entries.append((name, data, 0o644))
    entries += [(f"oragon/_bin/{relative}", data, mode) for relative, (data, mode) in sorted(files.items())]
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    for name, data, _ in entries:
        writer.writerow([name, _digest(data), len(data)])
    writer.writerow([f"{dist}/RECORD", "", ""])
    entries.append((f"{dist}/RECORD", record.getvalue().encode(), 0o644))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as wheel:
        for name, data, mode in entries:
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = (stat.S_IFREG | (mode & 0o777)) << 16
            wheel.writestr(entry, data)
    return target


def main(argv: list) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    plain, out, sbom = Path(argv[0]), Path(argv[1]), Path(argv[2])
    version = re.match(r"oragon-([^-]+)-py3-none-any\.whl$", plain.name).group(1)
    for platform in TAGS:
        files = engine_files(fetch(platform, version), platform, version)
        built = platform_wheel(plain, out, platform, files, sbom)
        print(f"{built.name}: {len(files)} engine files, {built.stat().st_size // (1 << 20)} MB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
