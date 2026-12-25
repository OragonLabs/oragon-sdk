"""Model downloads: manifest in, verified GGUF on disk out.

Shipped models fetch themselves on first use: name one in `generate()` and,
if it is not on disk yet, it is downloaded right there: checks first, then
bytes. `ORAGON_AUTO_DOWNLOAD=0` turns that off for deployments where the
SDK must never open a network connection; the explicit
`python -m oragon download <model>` command then remains the one way in.
Either path runs the same code, and everything a download can get wrong is
handled the boring way:

- disk is pre-checked before the first byte, with a message that names sizes;
- bytes stream to a `.part` file and are renamed into place only when
  complete, so a crash mid-download can never leave a truncated file where a
  model should be;
- a dropped connection keeps the partial file: the transfer retries itself
  with backoff, and each retry (or a later call) resumes from the bytes
  already on disk instead of starting over;
- the SHA-256 is computed while streaming. When the manifest pins a hash, a
  mismatch deletes the file and refuses: model files are parsed by native
  code, and a wrong file is not a warning. When no hash is pinned yet, the
  computed one is recorded beside the model and printed, so it can be pinned.
"""

import base64
import contextlib
import contextvars
import hashlib
import json
import logging
import os
import urllib.parse
import urllib.request
import re
import random
import shutil
import subprocess
import sys
import threading
import time
import typing
from pathlib import Path

from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from .._messages import warn
from ..schema.speech import SpeechUpdate
from .engine import _model_dirs, model_cache_dir

log = _root_logger.getChild("download")

# Kept below the file so the numbers read next to their use. Sizes are the
# published artifact sizes rounded up: they gate the disk pre-check, not the
# transfer, so a safe overestimate is the right kind of wrong.
_GB = 1024**3


class ModelSource(typing.NamedTuple):
    """Where a shipped model name comes from, and what the file must be."""

    filename: str
    url: str
    size_bytes: int
    sha256: typing.Optional[str]
    license: str


def _for_log(url: str) -> str:
    """`url` without its query: a signed link carries its signature, expiry
    and the issuing account there, and a log line is no place for a working
    credential. Host and path still say where a download came from."""
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _pinned(repo: str, revision: str, filename: str) -> str:
    """A download URL that can only ever serve one set of bytes: it names an
    immutable commit rather than a branch, so an upstream re-upload is a
    change adopted on purpose, never one that arrives on its own."""
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


class CatalogueEntry(typing.NamedTuple):
    """An open model in Oragon's catalogue: its file, pinned where its
    publisher keeps it, and what the catalogue says about it."""

    source: ModelSource
    #: The original-format repository the GPU backend serves for this name.
    gpu_repo: typing.Optional[str]
    #: The publisher's recommended sampling settings: shown, never applied.
    sampling: typing.Dict[str, float]


class OragonModel(typing.NamedTuple):
    """One of Oragon's own models (speech, tidy, chat), as the catalogue
    lists it. Every field is what Oragon publishes, shown as given."""

    #: What the model is for (`speech`, `tidy`, `chat`), when it says.
    kind: typing.Optional[str]
    #: Oragon's label for where the model stands (`beta`, `deprecated`).
    status: typing.Optional[str]
    #: Whether it is free; otherwise a paid plan's licence fetches it.
    free: bool
    #: The newest release's size, version and notes.
    size_bytes: int
    version: typing.Optional[str]
    notes: typing.Optional[str]
    #: Whether it is the model used for its kind when a call names none.
    default: bool = False
    #: Older names of the same model: a copy installed under one is used.
    aliases: typing.Tuple[str, ...] = ()


class Catalogue(typing.NamedTuple):
    """The model download service's catalogue: Oragon's own models, and the
    open models it pins where their publishers keep them."""

    oragon: typing.Dict[str, OragonModel]
    open: typing.Dict[str, CatalogueEntry]


#: How long the catalogue may take to answer, and how long an unreachable one
#: reads as empty before it is asked again.
_CATALOGUE_TIMEOUT_S = 15
_CATALOGUE_RETRY_S = 60
_EMPTY_CATALOGUE = Catalogue({}, {})
_catalogue: typing.Optional[Catalogue] = None
_catalogue_failed_at = float("-inf")
_PLAIN_FILE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
#: A label the catalogue shows (a kind, a status, a version): short and plain.
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+-]{0,63}")
_ALIASES_MOST = 8
_NOTES_MOST = 2000


def catalogue_unreachable() -> bool:
    """Whether the last attempt to read the catalogue in this process failed
    (offline, or the service unreachable) and none has been read since."""
    return _catalogue is None and _catalogue_failed_at != float("-inf")


def catalogue() -> typing.Dict[str, CatalogueEntry]:
    """Oragon's catalogue of open models, by name (`full_catalogue().open`)."""
    return full_catalogue().open


def oragon_models() -> typing.Dict[str, OragonModel]:
    """Oragon's own models, speech and chat alike, by name
    (`full_catalogue().oragon`)."""
    return full_catalogue().oragon


def full_catalogue() -> Catalogue:
    """The model download service's catalogue (`GET /v1/models/catalogue`),
    read once per process. The SDK keeps no list of models of its own: the
    service decides which of Oragon's models exist and how each is labelled,
    so a model Oragon adds, relabels or withdraws reaches every SDK version,
    and it pins each open model's file to a revision with its SHA-256, which
    a download checks.

    While the service cannot be reached: Oragon's models as this machine last
    read them (`_saved_listing`), so a model installed under an older name is
    still found, and no open models. A model already downloaded still
    resolves by its name, and any model can still be named by repository or
    path.
    """
    global _catalogue, _catalogue_failed_at
    if _catalogue is not None:
        return _catalogue
    if not (auto_download_enabled() or _ASKED.get()):
        # The air-gap switch: nothing automatic reaches the network, so the
        # list is read as an offline machine reads it. Not cached, so a
        # command the user runs (`asked_by_user`) still reads the service.
        return _last_read()
    if time.monotonic() - _catalogue_failed_at < _CATALOGUE_RETRY_S:
        return _last_read()
    from .._licensing import _require_transport_security, models_server

    server = models_server()
    try:
        # Each link and its SHA-256 arrive in one answer, so the answer itself
        # must come over a channel nobody on the way can rewrite.
        _require_transport_security(server)
        with urllib.request.urlopen(server.rstrip("/") + "/v1/models/catalogue",
                                    timeout=_CATALOGUE_TIMEOUT_S) as response:
            answer = json.loads(response.read())
    except (OSError, ValueError, ApiError) as exc:
        log.debug("the model catalogue could not be read: %s", exc)
        _catalogue_failed_at = time.monotonic()
        return _last_read()
    if not isinstance(answer, dict):
        answer = {}
    _catalogue = Catalogue(oragon=_named(answer.get("oragon"), _oragon_model),
                           open=_signed_open(answer))
    _keep_listing(answer.get("oragon"))
    return _catalogue


#: What Oragon's signed pins say they are.
_CATALOGUE_KIND = "oragon_catalogue"
_REVISION = re.compile(r"[A-Za-z0-9._-]{1,128}")


def _signed_pins(raw: typing.Any) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """The open models' pins Oragon signed (`catalogue.signed.json`, which the
    service passes on unchanged), or None for anything not signed by Oragon's
    key (`oragon._messages.PUBLIC_KEY`, the key that signs the messages; each
    signed payload names its kind, and only this kind is taken here)."""
    from .._ed25519 import verify
    from .._messages import PUBLIC_KEY

    if not isinstance(raw, dict):
        return None
    try:
        payload = base64.b64decode(raw["payload"], validate=True)
        signature = base64.b64decode(raw["signature"], validate=True)
    except (KeyError, TypeError, ValueError):
        return None
    if not verify(PUBLIC_KEY, payload, signature):
        return None
    try:
        body = json.loads(payload)
    except ValueError:
        return None
    if not (isinstance(body, dict) and body.get("kind") == _CATALOGUE_KIND and isinstance(body.get("open"), dict)):
        return None
    return body["open"]


def _signed_source(pin: typing.Any, served: ModelSource) -> typing.Optional[ModelSource]:
    """`served` with its file, link, size and SHA-256 taken from Oragon's pin,
    the link built here from the pinned revision; None when the pin is not
    one file this SDK can check."""
    if not isinstance(pin, dict):
        return None
    repo, revision, files = pin.get("repo"), pin.get("revision"), pin.get("files")
    if not (isinstance(repo, str) and is_repo_ref(repo) and ":" not in repo
            and isinstance(revision, str) and _REVISION.fullmatch(revision)
            and isinstance(files, list) and len(files) == 1 and isinstance(files[0], dict)):
        return None
    file_name, size, sha = (files[0].get(k) for k in ("name", "bytes", "sha256"))
    save_as = pin.get("save_as") or file_name
    if not (isinstance(file_name, str) and _PLAIN_FILE.fullmatch(file_name)
            and isinstance(save_as, str) and _PLAIN_FILE.fullmatch(save_as) and save_as.endswith(".gguf")
            and isinstance(size, int) and not isinstance(size, bool) and size >= 0
            and isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha)):
        return None
    return served._replace(filename=save_as, url=_pinned(repo, revision, file_name),
                           size_bytes=size, sha256=sha.lower())


def _signed_open(answer: typing.Dict[str, typing.Any]) -> typing.Dict[str, CatalogueEntry]:
    """The catalogue's open models, each only as Oragon signed it: where its
    file is and what it must hash to come from the signed pins, never from the
    unsigned listing, so whoever can change the catalogue or the service in
    between still cannot send this SDK other bytes. None at all when the pins
    are missing or not Oragon's."""
    pins = _signed_pins(answer.get("signed"))
    if pins is None:
        log.warning("the model catalogue is not signed by Oragon, so no open model is downloaded from it; "
                    "models already on this machine, and models named by repository or path, still work")
        return {}
    signed: typing.Dict[str, CatalogueEntry] = {}
    for name, entry in _named(answer.get("models"), _catalogue_entry).items():
        source = _signed_source(pins.get(name), entry.source)
        if source is None:
            log.debug("the model catalogue lists %s, which Oragon did not sign; left out", name)
            continue
        signed[name] = entry._replace(source=source)
    return signed


def _saved_listing() -> Path:
    """Where this machine keeps Oragon's models as it last read them."""
    return model_cache_dir() / ".oragon-models.json"


def _keep_listing(raw: typing.Any) -> None:
    if not isinstance(raw, dict):
        return
    saved = _saved_listing()
    try:
        saved.parent.mkdir(parents=True, exist_ok=True)
        staged = saved.with_suffix(".partial")
        staged.write_text(json.dumps(raw), encoding="utf-8")
        staged.replace(saved)
    except OSError as exc:
        log.debug("could not keep the model listing: %s", exc)


def _last_read() -> Catalogue:
    """Oragon's models as last read on this machine; empty when never read."""
    try:
        raw = json.loads(_saved_listing().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _EMPTY_CATALOGUE
    return Catalogue(oragon=_named(raw, _oragon_model), open={})



def describe_catalogue(listed: Catalogue) -> typing.List[str]:
    """The catalogue as `oragon models` shows it: Oragon's own models first,
    each with the labels Oragon gave it, then the open models."""
    if not (listed.oragon or listed.open):
        return ["The model catalogue could not be reached. Models already downloaded still work."]
    lines: typing.List[str] = []

    def section(title: str, rows: typing.Iterable[typing.Tuple[str, typing.Sequence[typing.Any]]]) -> None:
        lines.append(title)
        lines.extend(f"  {name:<20} " + "  ".join(str(x) for x in said if x) for name, said in rows)

    if listed.oragon:
        section("Oragon models", (
            (name, (m.kind, m.default and "default", m.status, "free" if m.free else "paid plan",
                    m.version and f"version {m.version}", m.size_bytes and _human(m.size_bytes),
                    m.aliases and f"was {', '.join(m.aliases)}"))
            for name, m in sorted(listed.oragon.items())))
    if listed.open:
        section("Open models", (
            (name, (_human(e.source.size_bytes), e.source.license))
            for name, e in sorted(listed.open.items())))
    lines.append("Fetch one with:  python -m oragon download <name>")
    return lines


_T = typing.TypeVar("_T")


def _named(raw: typing.Any, parse: typing.Callable[[typing.Any], typing.Optional[_T]]) -> typing.Dict[str, _T]:
    """A catalogue section's well-formed entries, by plain name."""
    if not isinstance(raw, dict):
        return {}
    parsed = ((name, parse(entry)) for name, entry in raw.items()
              if isinstance(name, str) and _PLAIN_FILE.fullmatch(name))
    return {name: entry for name, entry in parsed if entry is not None}


def _label(value: typing.Any) -> typing.Optional[str]:
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else None


def _oragon_model(raw: typing.Any) -> typing.Optional[OragonModel]:
    """One of Oragon's models as listed, checked as the untrusted input it
    is; None when it is not a listing (no `free` flag). A malformed label is
    left out rather than shown."""
    if not (isinstance(raw, dict) and isinstance(raw.get("free"), bool)):
        return None
    size, notes = raw.get("bytes"), raw.get("notes")
    return OragonModel(
        kind=_label(raw.get("kind")), status=_label(raw.get("status")), free=raw["free"],
        size_bytes=size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else 0,
        version=_label(raw.get("version")),
        notes=notes.strip() if isinstance(notes, str) and notes.strip() and len(notes) <= _NOTES_MOST else None,
        default=raw.get("default") is True,
        aliases=_aliases(raw.get("aliases")),
    )


def _aliases(raw: typing.Any) -> typing.Tuple[str, ...]:
    """A listing's older names: plain names only, a bounded number."""
    if not isinstance(raw, list):
        return ()
    return tuple(a for a in raw if isinstance(a, str) and _PLAIN_FILE.fullmatch(a))[:_ALIASES_MOST]


def _catalogue_entry(raw: typing.Any) -> typing.Optional[CatalogueEntry]:
    """One catalogue entry, checked as the untrusted input it is: a single
    model file, an https link, a SHA-256, plain names; None otherwise."""
    if not isinstance(raw, dict):
        return None
    files = raw.get("files")
    if not (isinstance(files, list) and len(files) == 1 and isinstance(files[0], dict)):
        return None
    name, url, size, sha = (files[0].get(k) for k in ("name", "url", "bytes", "sha256"))
    save_as = raw.get("save_as") or name
    if not (isinstance(save_as, str) and _PLAIN_FILE.fullmatch(save_as) and save_as.endswith(".gguf")
            and isinstance(url, str) and url.startswith("https://")
            and isinstance(size, int) and not isinstance(size, bool) and size >= 0
            and isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha)):
        return None
    license_, gpu_repo, sampling = raw.get("license"), raw.get("gpu_repo"), raw.get("sampling")
    return CatalogueEntry(
        source=ModelSource(filename=save_as, url=url, size_bytes=size, sha256=sha.lower(),
                           license=license_ if isinstance(license_, str) else ""),
        gpu_repo=gpu_repo if isinstance(gpu_repo, str) and is_repo_ref(gpu_repo) else None,
        sampling={k: float(v) for k, v in (sampling.items() if isinstance(sampling, dict) else ())
                  if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)},
    )

# The quantization a bare repo reference resolves to: the catalog's usual
# choice for chat models. (The catalog's smallest tool-calling and embedding
# models ship q8_0, where the files are small either way.)
DEFAULT_QUANT = "q4_k_m"

#: Size presets in Oragon's words, and the quantization level each means. A
#: reference may name either: `org/repo:balanced` or `org/repo:q5_k_m`.
QUANT_PRESETS = {"compact": "q4_k_m", "balanced": "q5_k_m", "accurate": "q8_0"}

# An upstream repository reference: "org/repo", optionally ":quant".
#
# Deliberately strict. A filesystem path also contains a slash, and a path is
# used as-is by the resolver, so this must match *only* the repo shape: one
# slash, no leading "/" or ".", no directory walking. Anything else falls
# through to path resolution, where it belonged.
_REPO_REF = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+(?::[\w.-]+)?$")

_HF_ENDPOINT = "https://huggingface.co"


def is_repo_ref(name: str) -> bool:
    """Whether `name` is an upstream `org/repo[:quant]` reference.

    A name that also exists as a path on disk is a path, never a reference:
    the caller pointing at a real file must always win over a coincidence of
    spelling.
    """
    if not isinstance(name, str) or not _REPO_REF.match(name):
        return False
    return not Path(name).exists()


def _is_model_host(url: str) -> bool:
    """Whether `url` is on Hugging Face itself, over HTTPS: the only place
    its token is sent."""
    hub = urllib.parse.urlparse(_HF_ENDPOINT)
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme == "https" and parsed.netloc.lower() == hub.netloc.lower()


def _auth_headers() -> typing.Dict[str, str]:
    """Read-token headers for the model host, when one is configured.

    ORAGON_HF_TOKEN wins over HF_TOKEN so an SDK-specific token can coexist
    with a personal one. Every request this module makes goes through here, so
    private and gated repositories work the same way whether the caller is
    fetching a listing, a header, or bytes.
    """
    token = os.environ.get("ORAGON_HF_TOKEN") or os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _repo_index_path() -> Path:
    """Where `org/repo:quant` -> local filename is remembered."""
    return model_cache_dir() / "upstream-models.json"


def _recall_repo(ref: str) -> typing.Optional[str]:
    """The local filename a reference resolved to last time, if any.

    Read offline, on every resolution: naming a repo must not mean a network
    round-trip for a model already on this machine.
    """
    try:
        import json

        index = json.loads(_repo_index_path().read_text())
    except (OSError, ValueError):
        return None
    # Valid JSON of the wrong shape is the bug this guards: a file holding
    # `null` or `[]` parses cleanly and then raises on `.get`. An index we
    # cannot read means "nothing remembered", not a crash.
    if not isinstance(index, dict):
        return None
    remembered = index.get(ref)
    return remembered if isinstance(remembered, str) else None


def _remember_repo(ref: str, filename: str) -> None:
    """Record what a reference resolved to, so the next call needs no network."""
    import json

    path = _repo_index_path()
    try:
        index = json.loads(path.read_text())
        if not isinstance(index, dict):
            index = {}
    except (OSError, ValueError):
        index = {}
    index[ref] = filename
    scratch = path.with_suffix(".json.tmp")
    try:
        scratch.write_text(json.dumps(index, indent=2, sort_keys=True))
        scratch.replace(path)
    except OSError as exc:
        # The index is a convenience, not correctness: without it the next
        # resolution simply asks upstream again.
        log.debug("could not record %s in the upstream index: %s", ref, exc)


def _pick_quant(repo: str, filenames: typing.Sequence[str], quant: str) -> str:
    """The one file in `repo` that answers to `quant`, or a refusal naming all.

    Never picks quietly between candidates. A quantization is the difference
    between a model that answers well and one that has been damaged, and a
    silent choice shows up later as "the model got worse", which sends the
    reader to the prompt, not to file resolution.
    """
    wanted = quant.lower()
    stems = {name: Path(name).stem.lower() for name in filenames}

    # A split artifact is several files pretending to be one. Downloading the
    # first shard would produce a file that looks right and loads wrong.
    shards = sorted(n for n, stem in stems.items() if re.search(r"-\d{5}-of-\d{5}$", stem))

    exact = sorted(n for n, stem in stems.items() if stem.endswith("-" + wanted) or stem == wanted)
    loose = sorted(n for n, stem in stems.items() if wanted in stem)
    matches = exact or loose
    matches = [n for n in matches if n not in shards]

    if len(matches) == 1:
        return matches[0]

    available = sorted({stem.rsplit("-", 1)[-1] for stem in stems.values()} - {""})
    if not matches:
        extra = ""
        if any(wanted in Path(n).stem.lower() for n in shards):
            extra = (
                f"\n{repo} publishes {wanted} as a split file "
                f"({len(shards)} parts). Split models are not supported yet; "
                "join them upstream, or name a quantization published whole."
            )
        raise ApiError(
            body=(
                f"{repo} publishes no {quant!r} file.\n"
                f"Available: {', '.join(available) or 'none'}.\n"
                f"Name one as {repo}:<quantization>."
                + extra
            )
        )
    raise ApiError(
        body=(
            f"{quant!r} matches more than one file in {repo}:\n  "
            + "\n  ".join(matches)
            + "\nName the one you meant more fully, e.g. "
            f"{repo}:{Path(matches[0]).stem.rsplit('-', 1)[-1]}."
        )
    )


def _engine_converts(model_type: str) -> typing.Optional[bool]:
    """Whether the engine on this machine converts `model_type` checkpoints
    (`serve --converts`); None when there is no engine here to ask, or it is
    too old to say. Only words advice, never decides what runs."""
    from .._licensing import run_engine
    from .engine import _found_binary

    engine = _found_binary()
    if engine is None:
        return None
    try:
        answer = json.loads(run_engine(["--converts", model_type], binary=engine))
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
        return None
    return answer.get("converts") is True if isinstance(answer, dict) else None


# What the engine's converter reads out of a checkpoint folder. The weights
# come from the listing (one file, or shards named by the index); these are the
# small files that describe them. `tokenizer_config.json` carries the chat
# template, which is the whole reason converting the original beats fetching a
# third party's build.
_CHECKPOINT_METADATA = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    # Newer repositories publish the chat template as its own file instead of
    # a key inside tokenizer_config.json, and a checkpoint fetched without it
    # converts into a model that loads and then cannot be spoken to.
    "chat_template.jinja",
)


def checkpoint_files(repo: str, headers: typing.Dict[str, str]) -> typing.List[ModelSource]:
    """Every file the converter needs from `repo`, each pinned and hashed.

    Weights plus the small files that describe them. Sharded checkpoints are
    included whole: the index names every shard, and a checkpoint missing one
    converts into a model that loads and is wrong, so a partial set is refused
    rather than converted.
    """
    import httpx

    listing = httpx.get(
        f"{_HF_ENDPOINT}/api/models/{repo}", headers=headers, timeout=30.0,
        follow_redirects=True,
    )
    if listing.status_code != 200:
        raise ApiError(body=f"model index for {repo} answered {listing.status_code}")
    try:
        body = listing.json()
    except ValueError as exc:
        raise ApiError(body=f"the model index for {repo} was not readable") from exc
    siblings = body.get("siblings") if isinstance(body, dict) else None
    # Each name becomes a path under the destination, so only plain file
    # names are taken, as in the catalogue: never a folder or "..".
    names = {
        entry["rfilename"]
        for entry in (siblings or [])
        if isinstance(entry, dict) and isinstance(entry.get("rfilename"), str)
        and _PLAIN_FILE.fullmatch(entry["rfilename"])
    }

    weights = sorted(n for n in names if n.endswith(".safetensors"))
    if not weights:
        raise ApiError(
            body=(
                f"{repo} publishes no .safetensors weights, so there is no "
                "checkpoint here to convert."
            )
        )
    index = "model.safetensors.index.json"
    wanted = list(weights)
    if index in names:
        wanted.append(index)

    wanted.extend(name for name in _CHECKPOINT_METADATA if name in names)
    if "config.json" not in wanted:
        raise ApiError(
            body=f"{repo} has no config.json, so the converter cannot read it."
        )

    revision = listing.json().get("sha") or "main"
    # Small files get a small fallback so a missing content-length cannot
    # reserve gigabytes of disk for a few kilobytes of JSON.
    return [
        _pinned_source(
            repo, revision, name, headers,
            fallback_size=(4 * _GB if name.endswith(".safetensors") else 8 * 1024 * 1024),
        )
        for name in wanted
    ]


def download_checkpoint(
    repo: str,
    destination: Path,
    *,
    progress: typing.Optional[
        typing.Callable[[int, typing.Optional[int], bool], None]
    ] = None,
) -> Path:
    """Fetch `repo`'s checkpoint into `destination`; return the folder.

    Deliberately the *original* rather than someone's prebuilt model file. The
    conversion then carries that checkpoint's own tokenizer and chat template,
    instead of whatever a third party baked into a build. A prebuilt file can
    carry a tool-call template that differs from the publisher's own
    checkpoint.

    The cost is worth stating to whoever is waiting: full-precision weights
    are several times the size of the optimized file they become.
    """
    headers = _auth_headers()
    sources = checkpoint_files(repo, headers)
    total = sum(s.size_bytes for s in sources)
    destination.mkdir(parents=True, exist_ok=True)
    _check_disk(destination, total)

    log.info(
        "fetching the %s checkpoint: %d files, %s. Converting the original "
        "keeps its own tokenizer and chat template.",
        repo, len(sources), _human(total),
    )
    for source in sources:
        target = destination / source.filename
        if target.exists():
            log.info("%s already present", source.filename)
            continue
        # The small descriptor files are not stored as large objects upstream,
        # so no hash is published for them and none can be. Warning that they
        # are "unpinned" would report our own inability to pin, once per file,
        # as though the operator had a decision to make. The weights, which
        # upstream does hash, keep the warning.
        _fetch_to(
            f"{repo}/{source.filename}", source, target, progress,
            warn_unpinned=source.filename.endswith(".safetensors"),
        )
    return destination


def _no_gguf_advice(repo: str, headers: typing.Dict[str, str]) -> str:
    """What to tell someone whose repository holds no servable model file.

    "This engine cannot run it" is the wrong answer for most of these: a
    plain checkpoint of a supported family converts, and the converted file is
    sometimes *better* than a prebuilt one, since a published GGUF can carry a
    tool-call template its author's own checkpoint does not.

    So look at what the repository actually is and answer accordingly. One
    extra request, on a path that is already failing.
    """
    import httpx

    generic = (
        f"{repo} publishes no model file this engine reads.\n"
        "Look for a GGUF build of the same model; they are usually published "
        "under a repository name ending in -GGUF."
    )
    try:
        config = httpx.get(
            f"{_HF_ENDPOINT}/{repo}/resolve/main/config.json",
            headers=headers,
            timeout=20.0,
            follow_redirects=True,
        )
        if config.status_code != 200:
            return generic
        body = config.json()
        if not isinstance(body, dict):
            return generic
        model_type = str(body.get("model_type") or "").lower()
    except (httpx.HTTPError, ValueError):
        return generic

    if not model_type:
        return generic
    converts = _engine_converts(model_type)
    if converts is None:
        return (
            f"{repo} is a {model_type} checkpoint, not in the format this engine reads.\n"
            f"  python -m oragon import {repo}\n"
            "converts it when the engine knows its family, and says so when it does not. "
            "A GGUF build of this model, usually published under a repository name ending "
            "in -GGUF, also works."
        )
    if converts:
        return (
            f"{repo} publishes weights, but not in the format this engine "
            f"reads.\n"
            f"It is a {model_type} checkpoint, which this engine converts:\n"
            f"  python -m oragon import {repo}\n"
            "fetches the checkpoint, converts it and optimizes it in one step. "
            "That is usually better than fetching someone's prebuilt file: the "
            "conversion carries the checkpoint's own tokenizer and chat "
            "template rather than whatever a third party baked in. It "
            "downloads full-precision weights, so expect several times the "
            "size of the file it produces."
        )
    return (
        f"{repo} is a {model_type} model, which this engine neither reads nor converts. "
        "A GGUF build of this model, if one exists, would work; they are usually "
        "published under a repository name ending in -GGUF."
    )


def resolve_repo_ref(ref: str) -> ModelSource:
    """Turn `org/repo[:quant]` into a pinned, verifiable ModelSource.

    Two requests, and they buy the same guarantees the curated catalog has.
    The repo listing says which files exist; a HEAD on the chosen one returns
    `x-repo-commit`, `x-linked-size` and `x-linked-etag`: the commit to pin
    against, the exact size for the disk pre-check, and the upstream SHA-256.
    So a reference is hash-checked from the first byte rather than trusted on
    first use, and the URL it produces names an immutable commit, exactly as
    the shipped entries do.
    """
    import httpx

    repo, _, quant = ref.partition(":")
    quant = QUANT_PRESETS.get((quant or "").lower(), quant) or DEFAULT_QUANT
    headers = _auth_headers()

    try:
        listing = httpx.get(
            f"{_HF_ENDPOINT}/api/models/{repo}", headers=headers, timeout=30.0,
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        raise ApiError(body=f"could not reach the model index for {repo}: {exc}") from exc
    if listing.status_code in (401, 403, 404):
        # These are one message on purpose. A repository that does not exist
        # and one you may not see answer the same way: upstream refuses to
        # confirm which, so guessing here would send half of all typos
        # hunting for an access problem they do not have.
        raise ApiError(
            body=(
                f"cannot read the model repository {repo!r}.\n"
                "Most often a typo; check the spelling, including the "
                "organisation, since the same model is usually published by "
                "several.\n"
                "If the repository is private or gated, set ORAGON_HF_TOKEN "
                "(or HF_TOKEN) to a read token with access to it."
            )
        )
    if listing.status_code != 200:
        raise ApiError(body=f"model index for {repo} answered {listing.status_code}")

    try:
        body = listing.json()
    except ValueError as exc:
        raise ApiError(body=f"the model index for {repo} was not readable") from exc
    if not isinstance(body, dict):
        raise ApiError(body=f"the model index for {repo} was not readable")
    ggufs = [
        entry["rfilename"]
        for entry in (body.get("siblings") or [])
        if isinstance(entry, dict)
        and str(entry.get("rfilename", "")).lower().endswith(".gguf")
    ]
    if not ggufs:
        raise ApiError(body=_no_gguf_advice(repo, headers))

    filename = _pick_quant(repo, ggufs, quant)
    return _pinned_source(repo, body.get("sha") or "main", filename, headers)


def _pinned_source(
    repo: str,
    revision: str,
    filename: str,
    headers: typing.Dict[str, str],
    *,
    fallback_size: int = 4 * _GB,
) -> ModelSource:
    """One upstream file, held to the commit and hash the hub reports now.

    A HEAD answers three questions at once: `x-repo-commit` fixes the
    revision for the rest of this download, `x-linked-size` sizes the disk
    pre-check, and `x-linked-etag` is the upstream SHA-256 of an LFS file.

    What that buys, and what it does not: the commit and the hash come from
    the same hub, at the moment of asking, so the download is checked against
    what the hub said a second earlier. That catches a truncated or corrupted
    transfer and a file changed between the HEAD and the GET. It is not an
    independent pin like a shipped catalog entry, whose hash is fixed in the
    SDK: a repository whose owner (or an attacker with their access) changes
    the file is followed to the new bytes. A file without a 64-hex etag (not
    stored in LFS) has no hash at all and is trust-on-first-use.

    Used for both a single model file and every file of a checkpoint, so the
    check does not depend on which of the two a caller asked for.
    """
    import httpx

    url = _pinned(repo, revision, filename)
    try:
        head = httpx.head(url, headers=headers, timeout=30.0, follow_redirects=False)
    except httpx.HTTPError as exc:
        raise ApiError(body=f"could not read {filename} from {repo}: {exc}") from exc

    size = head.headers.get("x-linked-size") or head.headers.get("content-length")
    etag = (head.headers.get("x-linked-etag") or "").strip('"')
    revision = head.headers.get("x-repo-commit") or revision

    return ModelSource(
        filename=Path(filename).name,
        url=_pinned(repo, revision, filename),
        size_bytes=int(size) if size and size.isdigit() else int(fallback_size),
        # Only a 64-hex etag is a SHA-256. Anything else (a non-LFS file, a
        # weak validator) leaves the pin unset, and the existing
        # trust-on-first-use path records what arrived.
        sha256=etag if re.fullmatch(r"[0-9a-f]{64}", etag) else None,
        # Upstream terms are the repository's, and this SDK has not read them
        # for a repo it does not ship. Say so rather than implying a review.
        license="upstream; see the model card",
    )


# Free space demanded beyond the file itself: the OS, other apps, and the
# `.part` + rename window all need room, and filling a disk to the last byte
# is its own outage.
_HEADROOM_BYTES = 500 * 1024**2


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"


def _check_disk(directory: Path, needed: int) -> None:
    free = shutil.disk_usage(directory).free
    if free < needed + _HEADROOM_BYTES:
        raise ApiError(
            body=(
                f"not enough disk for this model: it needs about "
                f"{_human(needed)} (plus {_human(_HEADROOM_BYTES)} headroom) "
                f"and {directory} has {_human(free)} free. "
                "Free some space, or set ORAGON_MODEL_DIR to a bigger disk."
            )
        )


# Transfers retry themselves: model files are gigabytes and consumer
# connections drop. Each retry resumes from the bytes already on disk, with
# exponential backoff and jitter so parallel clients do not retry in lockstep.
_MAX_ATTEMPTS = 4
_BACKOFF_CAP_S = 8.0


class _Retryable(Exception):
    # A failure another attempt could fix: the connection died mid-transfer,
    # or the far side answered 5xx. Carries the HTTP status when there was one.
    def __init__(self, status: typing.Optional[int] = None) -> None:
        super().__init__(status)
        self.status = status


def _transfer(
    model: str,
    source: ModelSource,
    partial: Path,
    base_headers: typing.Dict[str, str],
    report: typing.Callable[[int, typing.Optional[int], bool], None],
    known_total: typing.Optional[int],
) -> typing.Tuple[str, int, typing.Optional[int]]:
    """One transfer attempt; returns the file's hex digest, bytes on disk,
    and the total size when the server names one."""
    # Resume protocol: hash whatever the `.part` already holds, then ask for
    # the remainder with a Range header. A 206 appends; a 200 means the
    # server ignored the range, so the reply is the whole file and the part
    # is dropped. Failures another attempt could fix raise _Retryable, and
    # deliberately leave the `.part` in place for that attempt to resume.
    import httpx  # deferred: the offline paths of this package never pay for it

    digest = hashlib.sha256()
    resume_from = 0
    if partial.exists():
        size = partial.stat().st_size
        if known_total is not None and size > known_total:
            # More bytes than the file has: whatever this is, it is not a
            # prefix of the file. Start over clean.
            partial.unlink(missing_ok=True)
        else:
            with open(partial, "rb") as existing:
                for chunk in iter(lambda: existing.read(1024 * 1024), b""):
                    digest.update(chunk)
                    resume_from += len(chunk)

    headers = dict(base_headers)
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"
        log.info("resuming download of %s at %d bytes", model, resume_from)

    try:
        with httpx.stream(
            "GET", source.url, headers=headers, follow_redirects=True, timeout=60.0
        ) as response:
            if response.status_code == 416:
                # Our offset is past the end of the file, so the `.part`
                # cannot be a prefix of it. Discard and start over.
                partial.unlink(missing_ok=True)
                raise _Retryable(response.status_code)
            if response.status_code >= 500:
                raise _Retryable(response.status_code)
            if response.status_code not in (200, 206):
                hint = (
                    "\nThis repository is private: set ORAGON_HF_TOKEN (or "
                    "HF_TOKEN) to a read token."
                    if response.status_code in (401, 403)
                    and "Authorization" not in base_headers
                    else ""
                )
                raise ApiError(
                    body=(
                        f"download of {model} failed: HTTP {response.status_code} "
                        f"from {_for_log(source.url)}{hint}"
                    )
                )

            if response.status_code == 200 and resume_from:
                # No range support on the other side: take it from the top.
                digest = hashlib.sha256()
                resume_from = 0

            if response.status_code == 206:
                # The full size rides in Content-Range ("bytes a-b/total").
                marker = response.headers.get("content-range", "").rpartition("/")[2]
                total = int(marker) if marker.isdigit() else known_total
            else:
                raw_total = response.headers.get("content-length")
                total = int(raw_total) if raw_total and raw_total.isdigit() else None

            received = resume_from
            with open(partial, "ab" if resume_from else "wb") as sink:
                for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                    if source.size_bytes and received + len(chunk) > source.size_bytes:
                        # More than the file was said to be: never let a
                        # server fill the disk. Nothing past the size is kept.
                        sink.close()
                        partial.unlink(missing_ok=True)
                        raise ApiError(
                            body=f"download of {model} sent more than its {source.size_bytes} "
                            "bytes; refused. Try again, or contact support if this persists"
                        )
                    sink.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    report(received, total, False)
    except httpx.TransportError as error:
        # Connection trouble (includes timeouts). The `.part` keeps every
        # byte that made it to disk, so the next attempt resumes from there.
        raise _Retryable() from error
    report(received, total, True)
    return digest.hexdigest(), received, total


def _default_progress(received: int, total: typing.Optional[int], done: bool) -> None:
    """One overwritten stderr line on a TTY; silence elsewhere (logs cover it)."""
    if not sys.stderr.isatty():
        return
    if done:
        sys.stderr.write("\n")
        sys.stderr.flush()
        return
    if total:
        percent = 100.0 * received / total
        line = f"\r  {_human(received)} / {_human(total)}  ({percent:4.1f}%)"
    else:
        line = f"\r  {_human(received)}"
    sys.stderr.write(line)
    sys.stderr.flush()


class _WholeModelProgress:
    """The default progress display for a model fetched as several files: one
    line for the whole model, so a download reads as one download rather than
    counting out its parts. A caller's own `progress` still gets each file."""

    def __init__(self, total: int):
        self._total = total
        self._finished = 0

    def already_have(self, size: int) -> None:
        self._finished += size

    def __call__(self, received: int, _file_total: typing.Optional[int], done: bool) -> None:
        if done:
            self._finished += received
        else:
            _default_progress(self._finished + received, self._total, False)

    def finish(self) -> None:
        _default_progress(self._total, self._total, True)


def download(
    model: str,
    *,
    force: bool = False,
    progress: typing.Optional[
        typing.Callable[[int, typing.Optional[int], bool], None]
    ] = None,
) -> Path:
    """Fetch a model from Oragon's catalogue, or a repository by reference,
    into the cache; return its path.

    Idempotent: a model already present is returned as-is unless `force`.
    `progress(received_bytes, total_bytes_or_None, done)` is called as bytes
    arrive; the default draws a single overwritten line on a TTY.
    """
    entry = catalogue().get(model)
    source = entry.source if entry is not None else None
    if source is None and is_repo_ref(model):
        # An upstream repository, named directly: the catalogue is a set of
        # pinned conveniences (a chosen quantization, a verified hash), not a
        # fence, and any GGUF-publishing repo runs here on the same terms.
        source = resolve_repo_ref(model)
    if source is None:
        listed = ", ".join(sorted(catalogue())) or "the catalogue could not be reached"
        raise ApiError(
            body=(
                f"{model!r} is not a model this SDK can download.\n"
                f"Oragon's catalogue: {listed}.\n"
                "Any other published model can be named as "
                "'org/repo' (or 'org/repo:quantization'), e.g. "
                f"'Qwen/Qwen2.5-0.5B-Instruct-GGUF:{DEFAULT_QUANT}'.\n"
                f"A file you already have goes in {model_cache_dir()}."
            )
        )

    directory = model_cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / source.filename
    if destination.exists() and not force:
        log.info("model %s already present at %s", model, destination)
        return destination

    return _fetch_to(model, source, destination, progress)


def _fetch_to(
    label: str,
    source: ModelSource,
    destination: Path,
    progress: typing.Optional[
        typing.Callable[[int, typing.Optional[int], bool], None]
    ] = None,
    *,
    warn_unpinned: bool = True,
    send_token: bool = True,
    part_of_model: bool = False,
) -> Path:
    """Fetch one `source` to `destination`: retry, verify, rename atomically.

    `part_of_model`: one file of a model fetched as a whole (a speech model),
    whose own lines are debug detail: the user follows the model, not a count
    of its parts.

    Everything between "we know what to get and where to put it" and "a
    complete, verified file is on disk". Shared by the single-model path and
    the checkpoint path, which differ only in what they resolve and where the
    bytes land, not in how bytes are moved, which is the part with the
    resume protocol, the backoff and the hash gate in it.
    """
    directory = destination.parent
    directory.mkdir(parents=True, exist_ok=True)
    _check_disk(directory, source.size_bytes)

    # A pre-signed link carries its own authority, and a second credential on
    # it makes the storage host refuse the request outright. The Hugging Face
    # token goes only to Hugging Face, whatever host a link names.
    headers = _auth_headers() if send_token and _is_model_host(source.url) else {}
    model = label

    report = progress or _default_progress
    partial = destination.with_suffix(destination.suffix + ".part")
    started = time.monotonic()

    file_level = logging.DEBUG if part_of_model else logging.INFO
    log.log(
        file_level,
        "fetching %s (%s expected) from %s", model, _human(source.size_bytes), _for_log(source.url),
    )

    # On any failure (including Ctrl-C) the `.part` stays on disk: it is
    # only ever appended-to or replaced whole, so it is always a resumable
    # prefix. It is discarded only when proven wrong (hash mismatch, or
    # larger than the file it claims to be part of).
    computed = ""
    received = 0
    total: typing.Optional[int] = None
    last_status: typing.Optional[int] = None
    for attempt in range(_MAX_ATTEMPTS):
        if attempt:
            # 1s, 2s, 4s ... capped, plus jitter.
            delay = min(2.0 ** (attempt - 1), _BACKOFF_CAP_S) + random.uniform(0.0, 0.5)
            log.info(
                "download of %s interrupted; retrying in %.1fs (attempt %d of %d)",
                model, delay, attempt + 1, _MAX_ATTEMPTS,
            )
            time.sleep(delay)
        try:
            computed, received, total = _transfer(
                model, source, partial, headers, report, total
            )
            break
        except _Retryable as failure:
            last_status = failure.status
    else:
        detail = (
            f"the server answered HTTP {last_status}"
            if last_status
            else "the connection kept dropping"
        )
        raise ApiError(
            body=(
                f"download of {model} failed after {_MAX_ATTEMPTS} attempts: "
                f"{detail}. What arrived so far was kept, so trying again "
                "will resume the download. If this keeps happening, check "
                "this machine's connection to the download host."
            )
        )
    if source.sha256 is not None and computed != source.sha256:
        partial.unlink(missing_ok=True)
        raise ApiError(
            body=(
                f"downloaded {model} does not match its pinned SHA-256.\n"
                f"  expected {source.sha256}\n  got      {computed}\n"
                "The file was discarded. This is a corrupted transfer or a "
                "changed upstream file; neither is safe to load."
            )
        )

    # Atomic: the destination either does not exist or is the complete file.
    partial.replace(destination)

    if is_repo_ref(model) and directory == model_cache_dir():
        # So the next call resolves this reference without a network round
        # trip: naming a repo must not mean asking upstream about a model
        # already sitting on this disk. Only for files landing in the cache:
        # a checkpoint file is not what a reference resolves to.
        _remember_repo(model, destination.name)

    if source.sha256 is None and warn_unpinned:
        # Trust-on-first-use, made visible: record what was fetched so a
        # later `doctor --hash` can detect the file changing underneath, and
        # print it so it can be pinned in the manifest.
        (destination.parent / (destination.name + ".sha256")).write_text(computed + "\n")
        # WARNING, not INFO: an unpinned hash is a trust decision the operator
        # should notice, not routine progress.
        warn(log, "model_hash_unpinned", "sha256 %s (unpinned, recorded beside the model)", computed)

    elapsed = time.monotonic() - started
    log.log(
        file_level,
        "downloaded %s: %s in %.0fs, sha256=%s, saved to %s",
        model,
        _human(received),
        elapsed,
        computed,
        destination,
    )
    return destination


#: The most files a model may have: a bound on what one answer can ask for.
_MAX_MODEL_FILES = 64
#: A file name a model may use: plain, never a path, never hidden.
_PLAIN_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
#: The sealed model's manifest; every other file of a sealed model is sealed.
_SEALED_MANIFEST = "sealed-manifest.json"
_SEALED_SUFFIX = ".agm"
#: How often an installed model is compared with the current release.
_CHECK_EVERY_S = 24 * 60 * 60


def _checked_stamp(model: str) -> Path:
    """When `model` was last compared with the current release: beside its
    folder, so the folder holds exactly the files published."""
    return model_cache_dir() / f".{model}.checked"


def _is_model_name(model: str) -> bool:
    """Whether `model` names one of Oragon's sealed models rather than a path:
    a plain name. Offline, and decides nothing: the download service says
    which names exist (`oragon_models`)."""
    return bool(_PLAIN_NAME.fullmatch(model))


def _listed(model: str) -> typing.Optional[typing.Tuple[str, OragonModel]]:
    """The catalogue's entry for `model`, by its name or an older one, with
    its current name."""
    for name, listed in oragon_models().items():
        if name == model or model in listed.aliases:
            return name, listed
    return None


#: How a model of each catalogue kind is named in what the SDK logs.
_KIND_WORDS = {"tts": "voice model", "turn": "end-of-turn model", "tidy": "tidy model"}


def _what(model: str) -> str:
    """`model`'s kind in words, for what the SDK logs ("voice model"); a
    speech model, or one the catalogue does not list, is a "speech model"."""
    found = _listed(model)
    kind = found[1].kind if found else None
    if not kind or kind == "speech":
        return "speech model"
    return _KIND_WORDS.get(kind, f"{kind} model")


def _names_of(model: str) -> typing.Tuple[str, ...]:
    """Every name `model` has had, current first: itself alone when the
    catalogue does not list it."""
    found = _listed(model)
    return (found[0], *found[1].aliases) if found else (model,)


def _installed_as(model: str) -> str:
    """The name `model` is installed under in the cache: its own, else an
    older or newer name of it with a copy there, else its own. The catalogue
    is asked only when no copy has the name given."""
    if (model_cache_dir() / model).is_dir() or not _is_model_name(model):
        return model
    return next((name for name in _names_of(model) if (model_cache_dir() / name).is_dir()), model)


def installed_name(model: str) -> str:
    """`model` under the name the engine finds it by, its folder's name: a
    copy installed under an older name is named so. `model` itself when no
    copy is installed (the first use fetches it under that name)."""
    found = speech_model_dir(model) if _is_model_name(model) else None
    return found.name if found is not None else model


def _is_free(model: str) -> bool:
    """Whether `model` is fetched as a free model, as the catalogue lists it;
    a paid one comes against this machine's licence. A name the catalogue
    does not list (or one unreachable) is asked for as free, and the service
    decides."""
    found = _listed(model)
    return found is None or found[1].free


def _sealed_files(directory: Path) -> typing.Optional[typing.List[str]]:
    """The files a sealed copy in `directory` must hold, from its own manifest;
    None when it has no readable manifest."""
    try:
        manifest = json.loads((directory / _SEALED_MANIFEST).read_text())
    except (OSError, ValueError):
        return None
    entries = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        return None
    names = [e.get("sealed") for e in entries if isinstance(e, dict)]
    if not names or not all(isinstance(n, str) and _PLAIN_NAME.fullmatch(n) for n in names):
        return None
    return names


def _is_complete(directory: Path) -> bool:
    """Whether `directory` holds a whole sealed model: every file its manifest
    names. Read offline, from the copy itself."""
    names = _sealed_files(directory)
    return names is not None and all((directory / n).is_file() for n in names)


def speech_model_dir(model: str) -> typing.Optional[Path]:
    """The installed speech model directory for `model`, if there is one: for
    a sealed model, only a complete copy, under its name or, failing that,
    another name the catalogue gives it."""
    found = _installed_dir(model)
    if found is None and _is_model_name(model):
        found = next(filter(None, (_installed_dir(name) for name in _names_of(model) if name != model)), None)
    return found


def installed_under_older_name(model: str) -> typing.Optional[Path]:
    """`model`'s installed folder when it is kept under an older name Oragon's
    catalogue gave it, as this machine last read the catalogue (never the
    network, so an engine starts as fast offline); None when it is installed
    under its own name, or not at all."""
    if not _is_model_name(model) or _installed_dir(model) is not None:
        return None
    listed = _last_read().oragon.get(model)
    older = listed.aliases if listed is not None else ()
    return next(filter(None, (_installed_dir(name) for name in older if name != model)), None)


def _installed_dir(name: str) -> typing.Optional[Path]:
    sealed = _is_model_name(name)
    if sealed:
        _restore_cut_off_update(name)
    for directory in _model_dirs():
        candidate = directory / name
        if candidate.is_dir() and any(candidate.iterdir()):
            if not sealed or _is_complete(candidate):
                return candidate
    return None


def _is_current(directory: Path, files: typing.Sequence[ModelSource]) -> bool:
    """Whether `directory` holds the release `files` describe: each file at
    its size, and the sealed manifest (about a kilobyte, unique to each seal)
    at its hash. A model published again under its name, retrained to the
    same sizes included, never passes for the copy before it, and no model's
    weights are read to tell."""
    for file in files:
        path = directory / file.filename
        try:
            if path.stat().st_size != file.size_bytes:
                return False
            if file.filename == _SEALED_MANIFEST and (
                hashlib.sha256(path.read_bytes()).hexdigest() != file.sha256
            ):
                return False
        except OSError:
            return False
    return True


# Models compared with the current release in this process (refresh_speech_model).
_REFRESHED: typing.Set[str] = set()


def refresh_speech_model(model: str) -> typing.Optional[threading.Thread]:
    """Once per process, and at most once a day, at the first speech call:
    say when an installed copy of `model` is not the current release. It is
    never replaced here: a newer release is fetched only when someone asks
    for it (`python -m oragon download <model> --force`), so the installed
    copy is always the one used. The service is asked on a background thread
    (returned, for whoever wants to wait), never in front of the call: a slow
    or absent network slows no transcription. Offline, or with the service
    unreachable, nothing is said. A model named with ORAGON_SPEECH_MODEL is
    the operator's, never looked at."""
    if model in _REFRESHED or not auto_download_enabled():
        return None
    _REFRESHED.add(model)
    if not _is_model_name(model) or os.environ.get("ORAGON_SPEECH_MODEL"):
        return None
    model = _installed_as(model)
    installed = model_cache_dir() / model
    if not installed.is_dir():
        return None
    stamp = _checked_stamp(model)
    try:
        if time.time() - stamp.stat().st_mtime < _CHECK_EVERY_S:
            return None
    except OSError:
        pass
    checking = threading.Thread(target=_compare_with_release, args=(model, installed, stamp),
                                name="oragon-speech-update", daemon=True)
    checking.start()
    return checking


def _compare_with_release(model: str, installed: Path, stamp: Path) -> None:
    try:
        files = _speech_files(model)
    except ApiError as unreachable:
        log.info("could not check for a newer %s (%s); using the one installed", model, unreachable)
        return
    try:
        stamp.touch()
    except OSError:
        pass
    if not _is_current(installed, files):
        warn(log, "speech_update_available",
            "a newer release of the %s %s is available; "
            "fetch it with `python -m oragon download %s --force`",
            _what(model), model, model,
        )
    _say_new_default(model)


def _taken_up(kind: str) -> Path:
    """Where this machine notes the default model of `kind` it took up."""
    return model_cache_dir() / f".default-{kind}"


def _read_taken_up(kind: str) -> typing.Optional[str]:
    try:
        name = _taken_up(kind).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return name if _is_model_name(name) else None


def listed_default(kind: str) -> typing.Optional[str]:
    """The catalogue's default model of `kind`; None when it names none, or
    cannot be reached."""
    return next((name for name, m in sorted(oragon_models().items()) if m.default and m.kind == kind), None)


def default_model(kind: str, fallback: str) -> str:
    """The model of `kind` a call uses when it names none.

    The one this machine took up, while it is installed: a model in use is
    never swapped for another on its own, and this needs no network. With
    none installed, the catalogue's default for `kind`, which Oragon changes
    without an SDK release; `fallback` when there is neither (offline, or
    automatic downloads off, which then name the download command)."""
    taken = _read_taken_up(kind) or fallback
    if speech_model_dir(taken) is not None or not auto_download_enabled():
        return taken
    return listed_default(kind) or taken


def _take_up_if_default(model: str) -> None:
    """Note `model` as this machine's default of its kind when the catalogue
    lists it as that: fetching the catalogue's default is how a machine
    takes it up, the first time or when the user switches to a new one."""
    found = _listed(model)
    listed = found[1] if found else None
    if listed is not None and listed.default and listed.kind:
        try:
            _taken_up(listed.kind).write_text(model, encoding="utf-8")
        except OSError as exc:
            log.debug("could not note %s as the default %s model: %s", model, listed.kind, exc)


def _say_new_default(model: str) -> None:
    """Say when the catalogue's default for `model`'s kind is another model:
    offered, never fetched. The same model under a newer name is not another."""
    found = _listed(model)
    kind = found[1].kind if found else None
    newer = listed_default(kind) if kind else None
    if newer is not None and newer not in _names_of(model):
        log.info(
            "Oragon's default %s model is now %s; `python -m oragon download %s` switches to it",
            kind, newer, newer,
        )


def _speech_files(model: str) -> typing.List[ModelSource]:
    """Each file of the current release, as the download service names it:
    sealed files only, plain names only, a bounded number."""
    from .. import _licensing

    return _checked_files(model, _licensing.model_download_links(model, free=_is_free(model)))


def _checked_files(model: str, links: typing.List[typing.Dict[str, typing.Any]]) -> typing.List[ModelSource]:
    """The download service's links for `model`, once they are a sealed model."""
    names = [entry["name"] for entry in links]
    if (
        len(links) > _MAX_MODEL_FILES
        or _SEALED_MANIFEST not in names
        or len(set(names)) != len(names)
        or not all(
            _PLAIN_NAME.fullmatch(name)
            and (name == _SEALED_MANIFEST or name.endswith(_SEALED_SUFFIX))
            for name in names
        )
    ):
        raise ApiError(
            body=f"the download service offered files for {model} that are not a sealed "
            "model; refused. Contact support if this persists"
        )
    return [
        ModelSource(entry["name"], entry["url"], entry["bytes"], entry["sha256"], "proprietary")
        for entry in links
    ]


def download_speech(
    model: str,
    *,
    force: bool = False,
    progress: typing.Optional[
        typing.Callable[[int, typing.Optional[int], bool], None]
    ] = None,
    files: typing.Optional[typing.Sequence[ModelSource]] = None,
) -> Path:
    """Fetch a speech model into the cache; return its directory.

    Each file is fetched, resumed and hash-checked like any model file, into a
    staging directory beside the cache; the directory is renamed into place
    only once every file is complete, so an interrupted download is never
    mistaken for an installed model.
    """
    if not _is_model_name(model):
        listed = ", ".join(sorted(oragon_models())) or "the catalogue could not be reached"
        raise ApiError(body=f"{model!r} is not a model name. Oragon's models: {listed}.")
    present = speech_model_dir(model)
    if present is not None and not force:
        log.info("%s %s already present at %s", _what(model), model, present)
    else:
        files = list(files) if files is not None else _speech_files(model)
        # Fetched again in place: a copy kept under an older name is updated
        # there, never left beside a second one.
        folder = _installed_as(model)
        _stage(folder, files, progress)
        present = swap_in_speech(folder)
        log.info("%s %s saved to %s", _what(model), model, present)
    _take_up_if_default(model)
    return present


def _staging(model: str) -> Path:
    """Where a release of `model` is fetched before it is put in place; kept
    when a fetch stops, so the next one resumes."""
    return model_cache_dir() / f".{model}.partial"


def _previous(model: str) -> Path:
    """The copy of `model` an update replaced, kept to go back to."""
    return model_cache_dir() / f".{model}.previous"


def _stage(
    model: str,
    files: typing.Sequence[ModelSource],
    progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]],
) -> None:
    """Fetch `files` into the staging directory, each resumed and checked;
    anything else there (an earlier release's file) is removed."""
    directory = model_cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    total = sum(f.size_bytes for f in files)
    _check_disk(directory, total)
    staging = _staging(model)
    staging.mkdir(exist_ok=True)
    wanted = {f.filename for f in files}
    for stale in staging.iterdir():
        if stale.name in wanted:
            continue
        if stale.is_dir():
            shutil.rmtree(stale)
        else:
            stale.unlink()
    log.info("fetching the %s %s (%s)", _what(model), model, _human(total))
    whole = progress or _WholeModelProgress(total)
    for file in files:
        target = staging / file.filename
        if target.exists() and target.stat().st_size == file.size_bytes:
            if isinstance(whole, _WholeModelProgress):
                whole.already_have(file.size_bytes)
            continue
        # A licence server's link is pre-signed and must not carry a second
        # credential.
        _fetch_to(f"{model}/{file.filename}", file, target, whole, send_token=False, part_of_model=True)
    if isinstance(whole, _WholeModelProgress):
        whole.finish()


def swap_in_speech(model: str) -> Path:
    """Put the staged release of `model` in place, the copy it replaces kept
    as the previous one (and the one before that removed)."""
    destination, previous = model_cache_dir() / model, _previous(model)
    if previous.exists():
        shutil.rmtree(previous)
    if destination.exists():
        destination.replace(previous)
    _staging(model).replace(destination)
    try:
        _checked_stamp(model).touch()
    except OSError:
        pass
    return destination


def swap_back_speech(model: str) -> None:
    """Undo `swap_in_speech`: the previous copy of `model` back in place, the
    release that replaced it removed."""
    destination, previous = model_cache_dir() / model, _previous(model)
    if not (previous.is_dir() and _is_complete(previous)):
        raise ApiError(body=f"no previous copy of {model} to go back to")
    if destination.exists():
        shutil.rmtree(destination)
    previous.replace(destination)


def _restore_cut_off_update(model: str) -> None:
    """An update stopped between its two renames leaves `model` missing and
    the copy before it kept: put that copy back."""
    destination, previous = model_cache_dir() / model, _previous(model)
    if previous.is_dir() and not destination.exists() and _is_complete(previous):
        try:
            previous.replace(destination)
        except OSError:
            pass


def newer_speech_release(model: str) -> typing.Optional[SpeechUpdate]:
    """The current release of `model` when it is not the copy in the cache;
    None when that copy is current, or there is none (the first use fetches
    it). Asks the download service; fetches nothing. A speech model named
    with ORAGON_SPEECH_MODEL is the operator's, never offered an update."""
    from .. import _licensing

    if not _is_model_name(model) or os.environ.get("ORAGON_SPEECH_MODEL"):
        return None
    model = _installed_as(model)
    installed = model_cache_dir() / model
    if not (installed.is_dir() and _is_complete(installed)):
        return None
    links, about = _licensing.model_release(model, free=_is_free(model))
    files = _checked_files(model, links)
    try:
        _checked_stamp(model).touch()
    except OSError:
        pass
    if _is_current(installed, files):
        return None
    return SpeechUpdate(model, sum(f.size_bytes for f in files), about["version"], about["notes"])


def stage_speech(
    model: str,
    progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]] = None,
) -> None:
    """Fetch the current release of `model` beside the copy in use, which
    keeps working meanwhile, ready for `swap_in_speech`."""
    if not _is_model_name(model):
        raise ApiError(body=f"{model!r} is not a model name")
    model = _installed_as(model)
    _stage(model, _speech_files(model), progress)


def maybe_download_speech(model: str) -> typing.Optional[Path]:
    """Fetch a speech model on first use, where fetching is allowed.

    None means "not ours to fetch": an unknown name, or automatic downloads
    switched off. A model already installed is returned without a download.
    """
    if not _is_model_name(model):
        return None
    present = speech_model_dir(model)
    if present is not None:
        return present
    if not auto_download_enabled():
        return None
    log.info(
        "%s %r is not on this machine yet; fetching it now "
        "(set ORAGON_AUTO_DOWNLOAD=0 to forbid this)",
        _what(model), model,
    )
    try:
        return download_speech(model)
    except ApiError:
        if _listed(model) is not None:
            raise
        # A name the catalogue does not list, which the service does not
        # publish either: no such model, so the engine's own refusal stands.
        log.info("the download service publishes no model %r", model)
        return None


def auto_download_enabled() -> bool:
    """Whether the SDK may reach Oragon's services and model publishers on
    its own: fetch a missing model on first use, read the model list, check
    for a newer speech model, read Oragon's messages.

    On unless deliberately switched off: `ORAGON_AUTO_DOWNLOAD=0` (or
    "false"/"no"/"off") is the air-gap switch. With it off, only a command the
    user runs (`oragon download`, `oragon import`, `oragon models`; see
    `asked_by_user`) goes to the network, and the check-ins free use and a
    licence run on, which are not downloads.
    """
    from ..config import config

    raw = (getattr(config, "auto_download", None) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


#: True while a command the user ran is reaching the network on purpose.
_ASKED: contextvars.ContextVar[bool] = contextvars.ContextVar("oragon_asked_by_user", default=False)


@contextlib.contextmanager
def asked_by_user() -> typing.Iterator[None]:
    """Mark the network use inside as asked for by the user, so the air-gap
    switch (`ORAGON_AUTO_DOWNLOAD=0`) does not stop it: `oragon download`,
    `oragon models`. Everything the SDK would do on its own stays stopped."""
    token = _ASKED.set(True)
    try:
        yield
    finally:
        _ASKED.reset(token)


def maybe_download(model: str) -> typing.Optional[Path]:
    """Fetch `model` if it is in the catalogue or a repository, absent, and
    fetching is allowed.

    None means "not ours to fetch" (an unknown name, or auto-download
    switched off), and the caller falls back to its not-found error. A model
    already present in *any* search directory is returned from there, and
    before the catalogue is asked: first use must never re-download something
    an installer already placed.
    """
    if not auto_download_enabled():
        return None

    from .engine import _find_model  # deferred only for symmetry with engine's side

    present = _find_model(model)
    if present is not None:
        return Path(present)
    if not is_repo_ref(model) and model not in catalogue():
        return None
    log.info(
        "model %r is not on this machine yet; fetching it now "
        "(set ORAGON_AUTO_DOWNLOAD=0 to forbid this)",
        model,
    )
    return download(model)


def recommended_sampling(model: typing.Optional[str]) -> typing.Dict[str, float]:
    """What this model's publisher recommends sampling it at, or nothing if
    they say nothing.

    Read out, never applied: the engine answers at temperature 0 unless a
    caller asks otherwise, which keeps answers repeatable, `reproducible`
    meaningful and the answer cache useful. From the catalogue for its
    models; else from the checkpoint's own `generation_config.json` where one
    is on disk, for a model a customer converted or imported.
    """
    if not model:
        return {}
    named = str(model)
    entry = catalogue().get(named)
    if entry is not None and entry.sampling:
        return dict(entry.sampling)
    return _sampling_from_checkpoint(named)


def _sampling_from_checkpoint(model: str) -> typing.Dict[str, float]:
    """Sampling settings from a converted checkpoint's own metadata.

    Found by looking rather than by guessing a name: a conversion keeps the
    upstream directory it came from (`qwen2.5-0.5b-instruct-hf`), while the
    model is the file it produced (`converted-qwen2.5-0.5b.gguf`), and the two
    do not line up by any rule worth hard-coding. So the source directories are
    matched on the part of the name the customer typed.

    Defensive about types as well as syntax: this file came from somewhere
    else, and valid JSON of the wrong shape is the failure that actually
    happens. Anything unreadable means "nothing recommended": never a crash,
    and never a repaired figure.
    """
    import json

    stem = Path(model).stem
    for prefix in ("converted-", "published-", "imported-"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    if not stem:
        return {}
    sources = model_cache_dir().parent / "sources"
    try:
        candidates = sorted(d for d in sources.iterdir() if d.is_dir())
    except OSError:
        return {}

    for directory in candidates:
        if not directory.name.startswith(stem):
            continue
        try:
            parsed = json.loads((directory / "generation_config.json").read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(parsed, dict):
            continue
        theirs_to_ours = {
            "temperature": "temperature",
            "top_p": "top_p",
            "top_k": "top_k",
            "repetition_penalty": "repeat_penalty",
        }
        found: typing.Dict[str, float] = {}
        for theirs, ours in theirs_to_ours.items():
            value = parsed.get(theirs)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                found[ours] = float(value)
        if found:
            return found
    return {}


def gpu_server_repo(model: typing.Optional[str]) -> typing.Optional[str]:
    """The name a model server should be asked for.

    A catalogue alias becomes the repository its weights come from; anything
    else (a repository reference, a path on the server, a name that server
    was started with) is returned unchanged.
    """
    if not model:
        return model
    entry = catalogue().get(str(model))
    return entry.gpu_repo if entry is not None and entry.gpu_repo else str(model)


__all__ = [
    "DEFAULT_QUANT",
    "asked_by_user",
    "CatalogueEntry",
    "ModelSource",
    "auto_download_enabled",
    "catalogue",
    "checkpoint_files",
    "download",
    "download_checkpoint",
    "gpu_server_repo",
    "is_repo_ref",
    "maybe_download",
    "resolve_repo_ref",
]
