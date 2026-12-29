# Security

If you find a security issue in Oragon, the `oragon` package, or anything in
this repository, please report it privately rather than opening a public
issue:

- through GitHub's [private reporting form](https://github.com/OragonLabs/oragon-sdk/security/advisories/new), or
- by email to [hello@oragonlabs.com](mailto:hello@oragonlabs.com).

Please include:

- what you found and how to reproduce it;
- the version (`python -m oragon doctor` prints it);
- your platform.

We reply within three working days and keep you informed until it is fixed.
We aim to ship a fix for critical issues within 30 days.
Please give us a reasonable time to ship a fix before telling anyone else.

## What we publish

For every confirmed vulnerability in a released version, once a fixed version
is out, we:

- publish a [GitHub security advisory](https://github.com/OragonLabs/oragon-sdk/security/advisories)
  with the affected versions, the impact, the fixed version and any workaround;
- request a CVE ID for it;
- mark the fix as a security fix in the [changelog](CHANGELOG.md);
- credit you, if you want to be named.

This covers the SDK and the engine.

## In scope

- the `oragon` Python package and the JavaScript SDK in this repository;
- the engine;
- how releases, engine downloads and engine updates are signed and checked,
  including our signing keys. [Check a release before you install it](docs/verify-a-release.md)
  shows what each release carries.
