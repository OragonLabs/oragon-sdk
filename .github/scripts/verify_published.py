"""Check that the wheel on PyPI is the wheel this repository's tag builds.

    python .github/scripts/verify_published.py resolve [--version 0.1.9] [--wait 600]
    python .github/scripts/verify_published.py compare published.whl rebuilt.whl

- `resolve`: the newest `oragon` on PyPI (or the version given, waiting up to
  `--wait` seconds for it to appear), downloaded to `published/` and checked
  against the SHA-256 PyPI lists. Prints `version=X.Y.Z` (for
  `$GITHUB_OUTPUT`).
- `compare`: every file outside the wheel's `.dist-info` folder (the `oragon/`
  package, and anything else, such as a `.pth` startup hook, that should not
  be there) must be in both wheels with the same bytes. From the metadata,
  the name, version, dependencies and entry points must match. The rest of
  `.dist-info` is left out: the release adds a software bill of materials
  there (and rewrites RECORD for it), and the packaging tool's own version
  line may differ.

Exits 1 with every differing path named, so a tampered or mistaken upload
fails loudly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT = "oragon"
PYPI = f"https://pypi.org/pypi/{PROJECT}"
#: METADATA lines that decide what an install brings and runs.
_METADATA_KEYS = ("Name", "Version", "Requires-Python", "Requires-Dist", "Provides-Extra")


def _get_json(url: str):
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "verify-published"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _release(version: str | None, wait: float):
    deadline = time.monotonic() + wait
    while True:
        try:
            if version:
                return _get_json(f"{PYPI}/{version}/json")
            return _get_json(f"{PYPI}/json")
        except urllib.error.HTTPError as exc:
            if exc.code != 404 or time.monotonic() >= deadline:
                raise
        time.sleep(20)


def resolve(version: str | None, wait: float, out: Path) -> int:
    release = _release(version, wait)
    version = release["info"]["version"]
    # The plain wheel is the one rebuilt from source and compared; the
    # platform wheels are that wheel plus the published engine.
    wheels = [f for f in release["urls"]
              if f["packagetype"] == "bdist_wheel" and f["filename"].endswith("-py3-none-any.whl")]
    if len(wheels) != 1:
        print(f"::error::{PROJECT} {version} has {len(wheels)} plain wheels on PyPI; expected one")
        return 1
    wheel = wheels[0]
    out.mkdir(parents=True, exist_ok=True)
    target = out / wheel["filename"]
    request = urllib.request.Request(wheel["url"], headers={"User-Agent": "verify-published"})
    with urllib.request.urlopen(request, timeout=300) as response:
        target.write_bytes(response.read())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != wheel["digests"]["sha256"]:
        print(f"::error::{target.name} does not match the SHA-256 PyPI lists for it")
        return 1
    print(f"version={version}")
    return 0


def _metadata(archive: zipfile.ZipFile) -> dict:
    name = next(n for n in archive.namelist() if re.fullmatch(r"[^/]+\.dist-info/METADATA", n))
    headers = archive.read(name).decode("utf-8").split("\n\n", 1)[0]
    found: dict = {}
    for line in headers.splitlines():
        key, _, value = line.partition(":")
        if key in _METADATA_KEYS:
            found.setdefault(key, []).append(value.strip())
    return {key: sorted(values) for key, values in found.items()}


def _entry_points(archive: zipfile.ZipFile) -> str:
    names = [n for n in archive.namelist() if re.fullmatch(r"[^/]+\.dist-info/entry_points\.txt", n)]
    return archive.read(names[0]).decode("utf-8").strip() if names else ""


def _files(archive: zipfile.ZipFile) -> dict:
    return {
        name: hashlib.sha256(archive.read(name)).hexdigest()
        for name in archive.namelist()
        if not name.endswith("/") and not re.match(r"[^/]+\.dist-info/", name)
    }


def compare(published: Path, rebuilt: Path) -> int:
    with zipfile.ZipFile(published) as pub, zipfile.ZipFile(rebuilt) as own:
        mine, theirs = _files(own), _files(pub)
        problems = [f"{name}: on PyPI, not built from the tag" for name in sorted(theirs.keys() - mine.keys())]
        problems += [f"{name}: built from the tag, missing on PyPI" for name in sorted(mine.keys() - theirs.keys())]
        problems += [f"{name}: different bytes" for name in sorted(mine.keys() & theirs.keys()) if mine[name] != theirs[name]]
        for key in _METADATA_KEYS:
            if _metadata(pub).get(key) != _metadata(own).get(key):
                problems.append(f"METADATA {key}: {_metadata(pub).get(key)} on PyPI, {_metadata(own).get(key)} from the tag")
        if _entry_points(pub) != _entry_points(own):
            problems.append("entry_points.txt: differs")
    if problems:
        for problem in problems:
            print(f"::error::{problem}")
        print(f"{published.name} on PyPI is not what its tag builds ({len(problems)} differences)")
        return 1
    print(f"{published.name} on PyPI matches its tag: {len(mine)} files, metadata and entry points")
    return 0


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("resolve")
    find.add_argument("--version", default=None)
    find.add_argument("--wait", type=float, default=0.0, help="seconds to wait for the version to appear")
    find.add_argument("--out", type=Path, default=Path("published"))
    check = commands.add_parser("compare")
    check.add_argument("published", type=Path)
    check.add_argument("rebuilt", type=Path)
    args = parser.parse_args(argv)
    if args.command == "resolve":
        return resolve(args.version or None, args.wait, args.out)
    return compare(args.published, args.rebuilt)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
