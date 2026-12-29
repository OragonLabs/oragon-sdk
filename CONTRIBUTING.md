# Contributing

Thank you for helping. This repository holds the `oragon` Python package
(`src/oragon`) and the JavaScript SDK (`js/`), which are open source and
open to changes, plus Oragon's docs, examples, benchmark scripts and deploy
files. The engine is closed source and developed separately, so engine bugs
and feature requests are best filed as [issues](../../issues) here, and we take them from there.

Contributions are voluntary and unpaid.

## Good first contributions

- A new example: one runnable file in its own folder under `examples/`, using
  only `pip install oragon` and the standard library where possible.
- A fix or clarification in the docs.
- Benchmark results from your own hardware, produced by a script in
  `benchmarks/`, with the machine description the script records.
- A "fix X" guide in `docs/fixes/` for a problem you hit with a model server.
- A report from a model server we have not mapped yet (see below).

## Add or fix a runtime

Every server that speaks the OpenAI API differs in small ways, and they
change from release to release. The SDK keeps those differences as data,
so most fixes are one small file. [docs/runtimes.md](docs/runtimes.md) has
the details; in short:

| You want to | Do this |
|---|---|
| Report how your server behaves | `oragon doctor --base-url URL --report report.json --deep`, then open a "Runtime report" issue and attach the file. Nothing is sent anywhere by the command; the file holds no prompts or keys |
| Fix what the SDK believes about a runtime | Edit its profile in `src/oragon/runtimes/profiles/<id>.json` (features, reasoning fields, hints) |
| Try a profile without changing the package | Put the `.json` file in a folder and set `ORAGON_RUNTIME_PROFILES` to it |
| Ship profiles from your own package | Declare them in the `oragon.runtimes` entry-point group |
| Add a runtime the SDK does not know | A new profile: ports, fingerprint, features, plus a line in the table in [docs/any-server.md](docs/any-server.md) |

### From a report to a test

A report becomes a recorded test, so the behaviour stays covered after the
contributor's server is gone. Contract tests replay recorded exchanges from
`tests/fixtures/runtimes/<runtime>/<version>/` against a stand-in server, on
every pull request, with no model and no cost:

1. Make the folder for the runtime and the version the report names.
2. Copy the report's native routes and replies into the fixture's `server`
   part, and its runtime and version.
3. Write the `call` that meets the quirk, each request the SDK should send
   (`expect`) with the reply from the report, and the `result` a caller
   should get.
4. Run `python -m pytest -q tests/test_runtime_fixtures.py`. A fixture that
   fails is a bug with its own test: fix the profile (or the SDK) until it
   passes.

If you added or changed a profile, also run `npm ci && npm run sync-profiles`
in `js/` and commit the files it changes, so the JavaScript SDK gets it too.

Write neutral text in fixtures: no prompts or answers from real users.

### Add an adapter

A framework adapter is a module in `src/oragon/integrations/` that builds on
`oragon.integrations._common` (`client_for`, `settings`, `text_of`,
`usage_of`) so requests get the same typed errors and checks as
`Oragon(base_url=...)`. It needs an extra in `pyproject.toml`, a row in
[docs/integrations.md](docs/integrations.md), and a test against
`tests/fake_openai_server.py`. A separately installable package (like those
in `packages/`) only re-exports it. Open an issue first to agree the
shape, then a pull request.

Ready-to-pick tasks for unmapped servers are in
[docs/contributing/first-issues.md](docs/contributing/first-issues.md).

## Before you open a pull request

1. Run the example or script you changed, on a clean install of `oragon`.
2. Keep text short and plain. No em dashes.

## Conduct

Please follow the [code of conduct](CODE_OF_CONDUCT.md).
