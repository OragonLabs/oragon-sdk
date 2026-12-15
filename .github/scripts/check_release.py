"""Checks a release must pass before it reaches PyPI.

    python .github/scripts/check_release.py wheel dist/oragon-0.1.8-py3-none-any.whl
    python .github/scripts/check_release.py tag v0.1.8
    python .github/scripts/check_release.py engines 0.1.8

- `wheel`: one plain wheel (py3-none-any) of this version, holding the Python
  package and its metadata only: no engine, no compiled file.
- `tag`: the release tag names this version.
- `engines`: Oragon's server already offers this version's engine for every
  platform the package supports. The package fetches the engine of its own
  version on first use, so a release whose engines are not published yet
  would fail on every machine.
"""

import json
import re
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = re.search(r'__version__: str = "([^"]+)"',
                    (ROOT / "src" / "oragon" / "_version.py").read_text()).group(1)
SERVER = "https://sdk-licensing.oragonlabs.com"
PLATFORMS = ("macos-arm64", "linux-x86_64", "linux-arm64")
# Python files, the type marker, runtime profiles (data the package reads)
# and the wheel's metadata, which carries the SBOM.
ALLOWED = re.compile(r"oragon/(.+\.py|py\.typed|runtimes/profiles/[^/]+\.json)|oragon-[^/]+\.dist-info/.+")


def wheel(path: str) -> list:
    name = Path(path).name
    problems = []
    if name != f"oragon-{VERSION}-py3-none-any.whl":
        problems.append(f"{name} is not oragon-{VERSION}-py3-none-any.whl")
    with zipfile.ZipFile(path) as archive:
        problems += [f"{name} carries {member}, which is not part of the Python package"
                     for member in archive.namelist() if not ALLOWED.fullmatch(member)]
    return problems


def tag(name: str) -> list:
    return [] if name == f"v{VERSION}" else [f"the tag {name} does not name this version, v{VERSION}"]


def engines(version: str) -> list:
    problems = []
    for platform in PLATFORMS:
        package = f"oragon-engine-free-{platform}"
        request = urllib.request.Request(
            f"{SERVER}/v1/engines/download",
            data=json.dumps({"name": package, "version": version}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                answer = json.loads(response.read())
        except (OSError, ValueError) as exc:
            problems.append(f"{package} {version} is not offered: {exc}")
            continue
        if not (isinstance(answer, dict) and re.fullmatch(r"[0-9a-fA-F]{64}", str(answer.get("sha256")))
                and str(answer.get("url", "")).startswith("https://")):
            problems.append(f"{package} {version}: the server's answer has no checksum or link")
    return problems


def main(argv: list) -> int:
    checks = {"wheel": wheel, "tag": tag, "engines": engines}
    if len(argv) != 2 or argv[0] not in checks:
        print(__doc__, file=sys.stderr)
        return 2
    problems = checks[argv[0]](argv[1])
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{argv[0]}: {'refused' if problems else 'ok'}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
