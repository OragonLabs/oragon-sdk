"""What this machine can do, and what follows for model choice.

The measurement itself lives in the engine (it is the thing that has to act
on it); this module asks for it and does the arithmetic that turns numbers
into advice. Everything here is a *ceiling* or a *recommendation*, never a
promise about what a particular model will do on a particular prompt.

The one law worth knowing: generating a token reads every weight, so decode
speed cannot exceed `memory bandwidth ÷ bytes read per token`. That is why a
smaller quantization is faster as well as smaller, and why a model that does
not fit in memory is not slow but unusable.

Two refinements to that law:

*The weights are not all that is read.* Every token also reads the whole
key/value cache, which grows with the conversation. A model quoted at one
speed on an empty context is genuinely slower forty thousand tokens in, and
a ceiling that ignores the cache cannot express that. `cache_bytes` is the
missing term in the denominator, and the same term is what makes a model
that "fits" at 4k contexts fail to fit at 64k.

*Nobody reaches the ceiling.* Achieved bandwidth over peak bandwidth is the
standard efficiency measure for this workload, and real systems land between
roughly 0.6 and 0.8 of peak, because of kernel launches, cache reads that
miss the model's own stride, and memory controllers that do not sustain their
rated figure. The wrong response is a hardcoded fudge factor, because the number
is a property of *this* machine and *this* engine. The right response is to
measure it once from a real generation and remember it, which is what
`utilisation_from_sample` is for.
"""

import json
import subprocess
import typing

from .._logging import logger as _root_logger
from .gguf import Geometry

log = _root_logger.getChild("hardware")

_GB = 1024**3

#: Bytes per weight for each level the engine can produce, measured from the
#: shipped catalog (the level's block format plus its scales, averaged over a
#: real model's tensor mix). Used to size a model before it exists.
BYTES_PER_WEIGHT = {
    # 4,124,161,632 bytes for a model of 8.19B parameters.
    "q3_k_m": 0.50,
    "q4_k_m": 0.58,
    "q5_k_m": 0.68,
    "q8_0": 1.06,
    "f16": 2.0,
}

#: The quality ordering, best-preserved first.
_BY_QUALITY = ["q8_0", "q5_k_m", "q4_k_m"]

#: What "auto" stores a model at, whatever its size.
#:
#: It is tempting to store small models at a higher-quality level, on the
#: reasoning that quantization damage is disproportionate below ~1.5B
#: parameters (the same relative error landing on far fewer weights). The
#: effect is real; it just does not show up in what these models get right.
#: Measured on an accuracy suite, one model scored at several levels:
#:
#:     qwen2.5-0.5b   q4_k_m 20/27   q5_k_m 20/27   q8_0 19/27
#:     qwen2.5-1.5b   q4_k_m 21/27                  q8_0 19/27
#:
#: No level beat q4_k_m on either model, and the 1.5B took 2.4x as long at
#: q8_0 for 69% more bytes. Their failures are capability, not rounding: a
#: model answering SPAM where BUG was wanted does not need more precision to
#: get it right. So auto spends nothing extra, at any size, which is also
#: what the shipped catalog does.
#:
#: An explicit `--quant q8_0` still stores at q8_0. This governs only the
#: choice made on the caller's behalf.
DEFAULT_LEVEL = "q4_k_m"

#: Bytes per cache element, at the width the engine uses unless told
#: otherwise. An engine started with a quantized cache holds them in less
#: than this, so the figures here are the conservative case: a model sized
#: against them has more room than predicted, never less. The serving
#: configuration is not visible from here, which is why this is a constant
#: rather than a reading.
CACHE_BYTES_PER_ELEMENT = 2

#: The context to size a machine against when the caller has not said. Long
#: enough to be a real conversation, short enough that a model which passes
#: at this length is genuinely usable.
DEFAULT_CONTEXT = 4096

#: Leave this much for the OS, the caller's process, and the engine's own
#: working buffers. The cache is computed separately (see `cache_bytes`).
_RUNTIME_OVERHEAD = 1.0 * _GB

#: What fraction of peak bandwidth decode actually achieves, before this
#: machine has been measured. The published range for this workload is
#: roughly 0.6-0.8; the low end of it is the honest default, because a
#: prediction that disappoints is worse than one that surprises.
DEFAULT_UTILISATION = 0.65

#: A sample outside this band is not a measurement of efficiency, it is a
#: sign that something else was wrong: a machine under load at the bottom,
#: a bandwidth figure describing the wrong processor at the top.
_UTILISATION_BOUNDS = (0.2, 1.0)


def probe(binary: typing.Union[str, "typing.Any"], timeout: float = 30.0) -> typing.Optional[dict]:
    """Ask the engine to measure this machine. None when it cannot.

    Cheap after the first call: the engine caches the measurement and this
    only pays process startup.
    """
    try:
        result = subprocess.run(
            [str(binary), "--probe-hardware", "--probe-json"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as problem:
        log.debug("hardware probe failed: %s", problem)
        return None
    if result.returncode != 0:
        log.debug("hardware probe exited %d", result.returncode)
        return None
    try:
        return json.loads(result.stdout)
    except ValueError:
        log.debug("hardware probe produced no readable answer")
        return None


def cache_bytes(
    geometry: typing.Optional[Geometry],
    context: int,
    bytes_per_element: int = CACHE_BYTES_PER_ELEMENT,
) -> int:
    """Bytes the key/value cache occupies at `context` tokens.

    Zero for a model whose shape could not be read: the arithmetic then
    counts the weights alone, which is optimistic but never wrong in a new
    way.
    """
    if geometry is None or context <= 0:
        return 0
    return geometry.cache_bytes_per_token(bytes_per_element) * context


def bytes_read_per_token(model_bytes: int, cache_bytes_now: int = 0) -> int:
    """Everything decode has to read to produce one more token."""
    return max(0, model_bytes) + max(0, cache_bytes_now)


def decode_ceiling_tok_s(
    bandwidth_gbs: float,
    model_bytes: int,
    cache_bytes_now: int = 0,
) -> typing.Optional[float]:
    """Fastest possible generation, tokens/second, at this cache occupancy.

    Bandwidth over bytes-per-token, because every token reads every weight
    and the whole cache. Real output lands below this (sampling and the
    runtime both cost something, and no machine sustains its rated
    bandwidth), but not above it. For what to actually expect, see `expected_tok_s`.
    """
    per_token = bytes_read_per_token(model_bytes, cache_bytes_now)
    if not bandwidth_gbs or per_token <= 0:
        return None
    return (bandwidth_gbs * 1e9) / per_token


def expected_tok_s(
    bandwidth_gbs: float,
    model_bytes: int,
    cache_bytes_now: int = 0,
    utilisation: float = DEFAULT_UTILISATION,
) -> typing.Optional[float]:
    """What generation should actually run at, tokens/second.

    The ceiling scaled by the fraction of peak bandwidth this machine and
    engine achieve together. Pass a measured `utilisation` where one exists;
    the default is the low end of the published range for the workload,
    which is a guess and is labelled as one wherever it is reported.
    """
    ceiling = decode_ceiling_tok_s(bandwidth_gbs, model_bytes, cache_bytes_now)
    if ceiling is None:
        return None
    return ceiling * _clamp_utilisation(utilisation)


def achieved_bandwidth_gbs(
    tok_s: float,
    model_bytes: int,
    cache_bytes_now: int = 0,
) -> typing.Optional[float]:
    """Bandwidth a real generation actually moved, GB/s.

    The law read backwards. A generation that produced `tok_s` tokens per
    second while reading `bytes_read_per_token` for each of them moved
    exactly this much, which is a *measurement* of the memory system as the
    engine actually uses it, not a synthetic one.
    """
    per_token = bytes_read_per_token(model_bytes, cache_bytes_now)
    if tok_s <= 0 or per_token <= 0:
        return None
    return (tok_s * per_token) / 1e9


def utilisation_from_sample(
    tok_s: float,
    model_bytes: int,
    bandwidth_gbs: float,
    cache_bytes_now: int = 0,
) -> typing.Optional[float]:
    """The fraction of peak this machine achieved on a real generation.

    None when the two numbers do not describe the same memory system (see
    the note in `_doctor._capacity`). A result above 1.0 is not an efficiency
    of over 100%; it means the peak figure is too low, which happens exactly
    when the engine decodes somewhere the probe did not measure.
    """
    achieved = achieved_bandwidth_gbs(tok_s, model_bytes, cache_bytes_now)
    if achieved is None or not bandwidth_gbs:
        return None
    return achieved / bandwidth_gbs


class DecodeBasis(typing.NamedTuple):
    """Which bandwidth figure to predict decode from, and how far to trust it."""

    bandwidth_gbs: float
    utilisation: float
    #: Plain-language provenance for both, for anything that reports them.
    bandwidth_note: str
    utilisation_note: str


def resolve_decode_basis(measured: typing.Optional[dict]) -> DecodeBasis:
    """Read a probe's answer into the two numbers prediction needs.

    Three cases, in order of how much they are worth believing.

    A rate *sampled from real generation* is the best of them: it already
    reflects the memory system as the engine actually reads through it, on
    whichever processor that turned out to be. It needs no efficiency factor
    on top: one is already baked in, and applying another would charge the
    same loss twice.

    The engine keeps the *best* rate it has seen rather than the newest, so
    what comes back describes the machine when nothing else was competing
    for it. That is a capability, and it is the right thing to quote, but
    it does mean a machine busy with something else generates below its own
    quoted figure, which is true of every number in this module and worth
    saying once.

    Failing that, the probe's own figure. It times CPU threads over CPU
    memory, so where the engine decodes on a GPU it describes the wrong
    processor: on unified-memory machines the GPU sustains materially more
    than CPU cores can pull, which makes the resulting "ceiling" beatable in
    practice. Say so rather than quietly quoting it.

    Failing that, nothing, and callers report no speed rather than a
    fabricated one.
    """
    measured = measured or {}
    sampled = measured.get("achieved_bandwidth_gbs") or 0.0
    if sampled:
        return DecodeBasis(
            bandwidth_gbs=float(sampled),
            utilisation=1.0,
            bandwidth_note="sampled from generation on this device",
            utilisation_note="already in the sampled rate",
        )

    peak = measured.get("bandwidth_gbs") or 0.0
    utilisation = measured.get("utilisation")
    if plausible_utilisation(utilisation):
        share, note = float(utilisation), "sampled from generation"
    else:
        share, note = DEFAULT_UTILISATION, "assumed, not yet sampled here"

    if measured.get("gpu"):
        where = "measured on the CPU, which is not where this device decodes"
    else:
        where = "measured on this machine"
    return DecodeBasis(
        bandwidth_gbs=float(peak),
        utilisation=share,
        bandwidth_note=where,
        utilisation_note=note,
    )


def _clamp_utilisation(value: float) -> float:
    low, high = _UTILISATION_BOUNDS
    return min(max(value, low), high)


def plausible_utilisation(value: typing.Optional[float]) -> bool:
    """Whether a sampled utilisation is worth believing."""
    if value is None:
        return False
    low, high = _UTILISATION_BOUNDS
    return low <= value <= high


def model_bytes(params: float, level: str) -> float:
    """How large a model of `params` parameters would be at `level`."""
    return params * BYTES_PER_WEIGHT.get(level, BYTES_PER_WEIGHT["q4_k_m"])


def memory_needed(
    model_size: float,
    geometry: typing.Optional[Geometry] = None,
    context: int = DEFAULT_CONTEXT,
) -> float:
    """Total memory to run a model of `model_size` at `context` tokens.

    Weights, plus the cache that context implies, plus room for the OS and
    the process. All three, because a machine that has room for the first
    two and not the third swaps, and swapping reads the disk once per token.
    """
    return model_size + cache_bytes(geometry, context) + _RUNTIME_OVERHEAD


def usable_context(
    available_bytes: typing.Optional[int],
    model_size: float,
    geometry: typing.Optional[Geometry],
) -> typing.Optional[int]:
    """The longest context this machine has room for, in tokens.

    A model that fits is not the same as a model that fits *with somewhere
    to put the conversation*. A 4 GB model on an 8 GB machine loads happily
    and then runs out of room a few thousand tokens in, which reads to the
    caller as a crash rather than as the capacity limit it is.

    None when the model's shape is unknown or nothing can be said. Zero
    means the weights themselves do not leave usable room.
    """
    if geometry is None or available_bytes is None:
        return None
    per_token = geometry.cache_bytes_per_token()
    if per_token <= 0:
        return None
    spare = available_bytes - model_size - _RUNTIME_OVERHEAD
    if spare <= 0:
        return 0
    room = int(spare // per_token)
    if geometry.train_context:
        # Never quote more than the model was trained for: memory stops
        # being the binding constraint there, and the model does.
        return min(room, geometry.train_context)
    return room


def recommend_level(
    params: float,
    available_bytes: typing.Optional[int],
    *,
    target_tok_s: float = 15.0,
    bandwidth_gbs: typing.Optional[float] = None,
    geometry: typing.Optional[Geometry] = None,
    context: int = DEFAULT_CONTEXT,
    utilisation: float = DEFAULT_UTILISATION,
) -> typing.Tuple[str, str]:
    """The level to store a model at on this machine, and why.

    Two constraints, applied in order. It has to *fit* (weights, the cache
    `context` implies, and room for everything else on the machine), because
    a model that swaps is not slow, it is unusable. Then it should be fast
    enough to be worth running: `target_tok_s` is roughly reading speed, and
    a level that cannot reach it on this machine is a level whose extra
    precision the user will never enjoy.

    The speed test is against expected throughput, not the ceiling. Testing
    a target anyone would recognise as "fast enough to read" against a
    number nobody achieves recommends levels that then disappoint.

    Every size starts from `DEFAULT_LEVEL`; see the note there for the
    measurements behind that.
    """
    candidates = _BY_QUALITY[_BY_QUALITY.index(DEFAULT_LEVEL):]
    cache = cache_bytes(geometry, context)

    for level in candidates:
        size = model_bytes(params, level)
        if available_bytes is not None:
            if memory_needed(size, geometry, context) > available_bytes:
                continue
        if bandwidth_gbs:
            speed = expected_tok_s(bandwidth_gbs, int(size), cache, utilisation)
            if speed is not None and speed < target_tok_s and level != candidates[-1]:
                continue
            room = "fits with room to work"
            if cache:
                room += f" at {context:,}-token contexts"
            return level, (
                f"{room}, and this machine should generate around "
                f"~{speed:.0f} tokens/second with it"
            )
        return level, "fits with room to work on this machine"

    # Nothing fits comfortably: the smallest is the only honest suggestion,
    # and the caller is told it will be tight rather than sold a number.
    smallest = candidates[-1]
    return smallest, (
        "the smallest available level: this model is large for this machine, "
        "so expect it to be tight"
    )


def levels_above(level: str) -> typing.List[str]:
    """The levels that keep more precision than `level`, nearest first."""
    if level not in _BY_QUALITY:
        return []
    return _BY_QUALITY[: _BY_QUALITY.index(level)][::-1]


__all__ = [
    "BYTES_PER_WEIGHT",
    "DecodeBasis",
    "CACHE_BYTES_PER_ELEMENT",
    "DEFAULT_CONTEXT",
    "DEFAULT_LEVEL",
    "DEFAULT_UTILISATION",
    "achieved_bandwidth_gbs",
    "bytes_read_per_token",
    "cache_bytes",
    "decode_ceiling_tok_s",
    "expected_tok_s",
    "levels_above",
    "memory_needed",
    "model_bytes",
    "plausible_utilisation",
    "probe",
    "recommend_level",
    "resolve_decode_basis",
    "usable_context",
    "utilisation_from_sample",
]
