"""Build a folder that runs an Oragon workshop with no mobile data.

    python scripts/workshop/make_offline_bundle.py --out workshop-bundle
    python scripts/workshop/make_offline_bundle.py --out workshop-bundle --with-model

Run it once, on a machine with internet. The folder it writes holds:

- `wheels/`: the `oragon` package and every package it needs, for the
  laptops people bring (Linux, macOS and Windows; Python 3.9 to 3.13), so
  attendees install with `pip install --no-index --find-links wheels oragon`;
- `examples/`: the workshop exercises and the invoice example app;
- `model/`: which small open model the host machine serves, where to get it
  once, and with `--with-model` the file itself, checked against its SHA-256;
- `README.md`: how to run the room on one Wi-Fi router or LAN;
- `SHA256SUMS`: a hash of every file, so a copy passed around on USB can be
  checked with `sha256sum -c SHA256SUMS`.

Attendees never download anything: one host machine serves the model on the
local network, and every laptop installs from the folder.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

log = logging.getLogger("workshop")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

#: Wheel tags per kind of laptop. `pip download --platform` takes exact tags,
#: so each Linux entry names the older and the newer manylinux tag.
PLATFORMS = {
    "linux-x86_64": ["manylinux2014_x86_64", "manylinux_2_28_x86_64"],
    "linux-arm64": ["manylinux2014_aarch64", "manylinux_2_28_aarch64"],
    "macos-arm64": ["macosx_11_0_arm64"],
    "macos-x86_64": ["macosx_10_12_x86_64"],
    "windows-x86_64": ["win_amd64"],
}
PYTHONS = ["3.9", "3.10", "3.11", "3.12", "3.13"]
#: `pip download` reads `sys_platform` markers from this machine, not the
#: target, so packages only Windows needs are named here.
PLATFORM_EXTRAS = {"windows-x86_64": ["colorama"]}

#: The small open model the host serves (Apache 2.0, about 1.1 GB), pinned
#: to one revision and hash. Override with --model-url and --model-sha256.
MODEL_OLLAMA = "qwen2.5:1.5b"
MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/"
    "91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
MODEL_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_wheels(requirement: str, out: Path, platforms: list, pythons: list) -> None:
    """Every wheel `requirement` needs, for each platform and Python version."""
    out.mkdir(parents=True, exist_ok=True)
    for name in platforms:
        for python in pythons:
            command = [
                sys.executable, "-m", "pip", "download", requirement, *PLATFORM_EXTRAS.get(name, []),
                "--only-binary=:all:", "--implementation", "cp",
                "--python-version", python, "--dest", str(out), "--quiet",
            ]
            for tag in PLATFORMS[name]:
                command += ["--platform", tag]
            log.info("wheels for %s, Python %s", name, python)
            subprocess.run(command, check=True)


def copy_examples(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for exercise in sorted((HERE / "exercises").glob("*.py")):
        shutil.copy2(exercise, out / exercise.name)
    shutil.copytree(
        ROOT / "examples" / "12-any-server-invoice", out / "invoice-app",
        ignore=shutil.ignore_patterns("__pycache__", ".venv", "uv.lock"),
        dirs_exist_ok=True,
    )


def fetch_model(out: Path, url: str, sha256: str) -> Path:
    """The model file, downloaded once and checked; kept if already there."""
    out.mkdir(parents=True, exist_ok=True)
    target = out / url.rsplit("/", 1)[-1]
    if target.exists() and _sha256(target) == sha256:
        log.info("model already here: %s", target.name)
        return target
    partial = target.with_suffix(target.suffix + ".part")
    log.info("downloading %s (about 1.1 GB)", target.name)
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 20)
    found = _sha256(partial)
    if found != sha256:
        partial.unlink()
        raise SystemExit(f"{target.name}: SHA-256 {found} is not the expected {sha256}; nothing kept")
    partial.rename(target)
    return target


def write_model_note(out: Path, url: str, sha256: str, included: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    name = url.rsplit("/", 1)[-1]
    where = f"It is in this folder: `{name}`." if included else (
        "It is not in this folder (build the bundle with `--with-model` to include it). "
        "Download it once, on any connection:"
    )
    (out / "MODEL.md").write_text(f"""# The model the host serves

Qwen2.5 1.5B Instruct, 4-bit (Q4_K_M), about 1.1 GB. Apache 2.0.
It answers in English, follows instructions and writes JSON well enough
for every exercise. Weak laptops are never asked to run it: only the host.

{where}

    {url}
    SHA-256 {sha256}

## Serve it with Ollama (easiest)

Once, while online:  `ollama pull {MODEL_OLLAMA}`
Or from the file:     `printf 'FROM ./{name}\\n' > Modelfile && ollama create {MODEL_OLLAMA} -f Modelfile`

## Or with the llama.cpp server

    llama-server -m {name} --jinja --host 0.0.0.0 --port 8080 --api-key <a word you write on the board> -np 4
""", encoding="utf-8")


def write_checksums(bundle: Path) -> None:
    lines = [
        f"{_sha256(path)}  {path.relative_to(bundle).as_posix()}"
        for path in sorted(bundle.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the folder to write")
    parser.add_argument("--oragon", default="oragon>=0.1.9",
                        help="what to install: a requirement, or the path to a wheel you built")
    parser.add_argument("--platform", action="append", choices=sorted(PLATFORMS), dest="platforms",
                        help="laptops to carry wheels for (default: all); repeat for several")
    parser.add_argument("--python", action="append", choices=PYTHONS, dest="pythons",
                        help="Python versions to carry wheels for (default: 3.9 to 3.13)")
    parser.add_argument("--with-model", action="store_true", help="put the model file in the bundle")
    parser.add_argument("--model-url", default=MODEL_URL)
    parser.add_argument("--model-sha256", default=MODEL_SHA256)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    bundle = args.out.resolve()
    bundle.mkdir(parents=True, exist_ok=True)
    platforms, pythons = args.platforms or sorted(PLATFORMS), args.pythons or PYTHONS
    for requirement in (args.oragon, "pytest>=8"):  # pytest runs the invoice app's offline tests
        download_wheels(requirement, bundle / "wheels", platforms, pythons)
    copy_examples(bundle / "examples")
    if args.with_model:
        fetch_model(bundle / "model", args.model_url, args.model_sha256)
    write_model_note(bundle / "model", args.model_url, args.model_sha256, args.with_model)
    shutil.copy2(HERE / "BUNDLE-README.md", bundle / "README.md")
    write_checksums(bundle)
    size = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file())
    log.info("bundle ready: %s (%.0f MB)", bundle, size / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
