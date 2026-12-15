"""Put a software bill of materials in the built wheel, and beside it.

    python .github/scripts/sbom.py dist/oragon-0.1.9-py3-none-any.whl sbom/

Installs the wheel into a fresh virtual environment, lists everything that
install contains as a CycloneDX document (the package and every dependency,
at the versions that resolved), adds that document to the wheel at
`<name>.dist-info/sboms/oragon.cdx.json` (PEP 770), and writes a copy to the
output folder for the GitHub release. The wheel's RECORD is rewritten with
the new file's hash, so `pip` still verifies the wheel as a whole.
"""

from __future__ import annotations

import base64
import hashlib
import pathlib
import subprocess
import sys
import tempfile
import venv
import zipfile


def _bom(wheel: pathlib.Path) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        env = pathlib.Path(tmp) / "env"
        venv.create(env, with_pip=True)
        python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        subprocess.run([str(python), "-m", "pip", "install", "-q", str(wheel)], check=True)
        out = pathlib.Path(tmp) / "bom.json"
        subprocess.run(
            [sys.executable, "-m", "cyclonedx_py", "environment", "--of", "JSON", "-o", str(out), str(python)],
            check=True,
        )
        return _without_tooling(out.read_bytes())


#: What the throwaway environment brings with it, not what `oragon` needs.
_TOOLING = {"pip", "setuptools", "wheel"}


def _without_tooling(raw: bytes) -> bytes:
    import json

    bom = json.loads(raw)
    dropped = {c.get("bom-ref") for c in bom.get("components", []) if c.get("name") in _TOOLING}
    bom["components"] = [c for c in bom.get("components", []) if c.get("bom-ref") not in dropped]
    deps = []
    for entry in bom.get("dependencies", []):
        if entry.get("ref") in dropped:
            continue
        entry["dependsOn"] = [d for d in entry.get("dependsOn", []) if d not in dropped]
        deps.append(entry)
    bom["dependencies"] = deps
    return (json.dumps(bom, indent=2) + "\n").encode()


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def embed(wheel: pathlib.Path, bom: bytes) -> None:
    with zipfile.ZipFile(wheel) as zf:
        items = [(info, zf.read(info.filename)) for info in zf.infolist()]
    record = next(info.filename for info, _ in items if info.filename.endswith(".dist-info/RECORD"))
    dist_info = record.rsplit("/", 1)[0]
    target = f"{dist_info}/sboms/oragon.cdx.json"
    if any(info.filename == target for info, _ in items):
        raise SystemExit(f"{wheel} already carries {target}")
    rebuilt = wheel.with_suffix(".tmp")
    with zipfile.ZipFile(rebuilt, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for info, data in items:
            if info.filename == record:
                lines = data.decode().splitlines()
                own = [line for line in lines if line.startswith(record + ",")]
                rest = [line for line in lines if not line.startswith(record + ",")]
                data = ("\n".join([*rest, _record_line(target, bom), *own]) + "\n").encode()
                out.writestr(target, bom)
            out.writestr(info, data)
    rebuilt.replace(wheel)


def main(argv: list) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    wheel, folder = pathlib.Path(argv[0]), pathlib.Path(argv[1])
    bom = _bom(wheel)
    embed(wheel, bom)
    folder.mkdir(parents=True, exist_ok=True)
    stem = wheel.name.split("-py")[0]
    (folder / f"{stem}.cdx.json").write_bytes(bom)
    print(f"{wheel.name}: SBOM embedded and written to {folder / (stem + '.cdx.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
