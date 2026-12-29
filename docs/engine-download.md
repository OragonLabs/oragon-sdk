# The engine download

On macOS (Apple silicon), Linux x86-64 and Linux arm64, `pip install oragon`
installs a wheel that already carries the free engine (`oragon/_bin/`), so
nothing is downloaded for it. Everywhere else the plain wheel holds Python
files only, and the engine is fetched separately, the first time it is used;
a machine on a paid plan fetches the paid engine the same way. This page is
for reviewers who approve the package and the engine as two separate things.

## In short

| Question | Answer |
|---|---|
| What is it? | `oragon-serve`, a native program for this operating system and processor, of the same version as the `oragon` package |
| When is it downloaded? | Never, for the free engine on macOS (Apple silicon) and Linux: it is inside the package. Otherwise the first time code on this machine starts Oragon's engine (for example `Oragon(engine="embedded")`, `oragon serve`, `oragon try`), and only if none is installed |
| Is it updated later? | Yes, from 0.1.18: a newer engine that works with your SDK is downloaded in the background and runs from your program's next start. A running engine is never changed. See [Engine updates](#engine-updates) |
| When is it never downloaded? | With `Oragon(base_url=...)`, on importing `oragon`, on `pip install`, and with `ORAGON_AUTO_DOWNLOAD=0` |
| From where? | The SDK asks Oragon's server (`https://sdk-licensing.oragonlabs.com`) for this version's engine; the answer names an HTTPS download link, the file's SHA-256 and its size |
| What is sent? | The package name (for example `oragon-engine-free-linux-x86_64`) and the version. Nothing about you, your code or your data. Only the paid engine's request carries the account key (and, for a key tied to one device, that device's ID) |
| How is it checked? | HTTPS only; the file must match the SHA-256 the server gave; the unpacked engine must report the expected version; it is installed whole or not at all |
| Where does it go? | `~/.local/share/oragon/engines/<version>-<tier>/` (or under `$XDG_DATA_HOME`), shared by every Oragon SDK on the machine |
| Under what terms? | The Oragon licence, not Apache 2.0: free to use, closed source. See [LICENSING.md](../LICENSING.md) |

## Its terms are separate

The `oragon` package and this repository are Apache 2.0. The engine is not:
it comes under the Oragon licence, in a LICENSE file beside the engine.
Using the package with your own server (`base_url=`) never uses the engine,
so then only Apache 2.0 applies. [LICENSING.md](../LICENSING.md)
summarises the engine's terms.

## Once installed, what the engine contacts

Covered in [your-data.md](your-data.md): the free tier's weekly check-in
(usage counts, never content), the models you ask for, and a daily check
for Oragon's messages and for a newer engine. Prompts, answers and audio never leave the machine.

## Engine updates

From 0.1.18, engine fixes reach macOS and Linux without a new `oragon` release.
At most once a day the SDK reads a list signed by Oragon, downloads a newer
engine that works with your SDK version, and runs it from your program's next
start. The first time it runs, it answers one short test question; if it fails
where the engine before it is right, the one before it is used.

| To | Do this |
|---|---|
| Only be told, and install it yourself | `ORAGON_ENGINE_UPDATES=tell`, then `python -m oragon update` |
| Turn updates off | `ORAGON_ENGINE_UPDATES=0` |
| Keep exactly one engine | `ORAGON_ENGINE_VERSION=0.1.18` |
| Update a container image | `RUN python -m oragon update` in the image; containers check nothing on their own |

An engine you installed yourself (`ORAGON_SERVE_BIN`, `/opt/oragon`, a package
manager) is never replaced.

## Fetch it ahead of time

For an image build, or a machine about to go offline:

```sh
python -m oragon download engine     # this version's engine; prints its path
python -m oragon download cuda       # NVIDIA support, on NVIDIA machines
```

## Give it by hand (offline drop-in)

On a machine with no internet, the SDK looks for an engine before it ever
tries to download one, in this order:

| Order | Where |
|---|---|
| 1 | `$ORAGON_SERVE_BIN`: the path to an engine you copied in |
| 2 | `oragon-serve` on `PATH` |
| 3 | An install under `/opt/oragon`, `/usr/local` or `/usr` |
| 4 | The fetched copy in the data folder above |

Copy the engine's folder (every file in it) from a connected machine with
the same operating system, processor and `oragon` version, then set
`ORAGON_SERVE_BIN` and `ORAGON_AUTO_DOWNLOAD=0`. The full steps are in
[air-gapped.md](air-gapped.md). An engine is only used after it identifies
itself as Oragon's engine.

## Firewalls

Allow `sdk-licensing.oragonlabs.com` and the download link it names, or
fetch the engine on another machine and copy it in. With
`ORAGON_AUTO_DOWNLOAD=0` nothing is attempted, and a missing engine is an
error that lists every place looked.
