# Licensing, in plain words

Two licences cover Oragon. Which one applies depends on what you are using.

## This repository and the `oragon` package: Apache 2.0

Everything here (the Python package in `src/oragon`, docs, examples,
benchmark scripts, deploy files) is under the [Apache License 2.0](LICENSE).
On macOS (Apple silicon) and Linux the package you install from PyPI also
carries the free engine, in `oragon/_bin`, which is under the Oragon licence
below.
Read it, change it, ship it in your own software, commercial or not. Keep the
licence notice if you copy whole files.

## Using the package without the engine: Apache 2.0 only

Point the package at a server you already run (`Oragon(base_url=...)`:
Ollama, vLLM, LM Studio, a cloud API) and the engine is not used. Then only
the Apache License 2.0 applies: no Oragon licence terms, no free-tier limits,
no check-in, and nothing is sent to Oragon. Your server's own licence covers
your server.

## The engine: the Oragon licence

On macOS (Apple silicon) and Linux the `oragon` package comes with the free
engine inside it; elsewhere, and for a paid plan's engine, it downloads the
engine the first time it is needed. The engine is **free to use, but not open source**: its source is not published,
and it comes under the Oragon licence, in a LICENSE file beside the engine.

In short, the free tier lets you:

- try Oragon and build with it, always free;
- use it in production, commercial use included, while your organisation's
  revenue, money raised and (for public bodies and non-profits) budget are
  each up to US$1M a year, with no limit on users, machines or servers;
- run up to 16 chat lanes (requests generating at once) per machine, and up
  to 4 for speech and for text to speech; more needs a paid plan.

It does not let you copy, modify or redistribute the engine itself, reverse
engineer it, or get around its limits. Above the production limit, a paid
plan starts with Starter.

The licence that comes with the engine is the one that counts. This page is
a summary, not the licence.

## Open-source software inside

The engine is built on [llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT). Its licence notice ships beside the engine, in
`THIRD-PARTY-NOTICES-engine.txt`. On NVIDIA GPU servers, `oragon[gpu]`
installs [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0), which
comes with its own licence. See [docs/built-on.md](docs/built-on.md).

## Questions from legal teams

**Is Oragon open source?** The Python package and this repository are
(Apache 2.0). The engine is free to use and closed source.

**Can our auditors review the engine's source?** Yes, under a
confidentiality agreement, as part of a paid contract.

**Do you have a standard commercial agreement?** Yes. Ask at
[hello@oragonlabs.com](mailto:hello@oragonlabs.com).

**Does anything we send leave our machines?** Prompts, answers and audio
never do. See [docs/your-data.md](docs/your-data.md) for the full list of what
the package sends.
