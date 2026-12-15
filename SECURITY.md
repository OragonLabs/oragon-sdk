# Security

## Report a security problem

Please report it privately, never in a public issue:

- **GitHub:** open a private report from this repository's
  [Security tab](https://github.com/OragonLabs/oragon-sdk/security/advisories/new).
- **Email:** [hello@oragonlabs.com](mailto:hello@oragonlabs.com), with "Security" in the subject.

This covers the `oragon` Python package, the Oragon engine it downloads,
Oragon's models and Oragon's online services.

Please include:

- what you found and how to reproduce it;
- the version (`python -m oragon doctor` prints it);
- your platform.

## What happens next

| Step | When |
|---|---|
| We confirm we received your report | Within 3 working days |
| We tell you whether we confirm the problem and how serious it is | Within 10 working days |
| We ship a fix | As fast as the problem needs; serious ones first |
| We publish a security advisory, with a CVE where one applies | When the fix is out |

We keep you informed until it is fixed, and we credit you in the advisory
unless you ask us not to. Please give us up to 90 days to ship a fix before
telling anyone else. If we learn the problem is being used in attacks, we act
at once and may publish sooner.

## Fixes and updates

- Security fixes are free, for every user, on every plan.
- Fixes ship in a new release of the package and the engine. Install the
  latest version to get them: `pip install -U oragon`.
- Fixed problems are listed in this repository's
  [security advisories](https://github.com/OragonLabs/oragon-sdk/security/advisories)
  and [release notes](https://github.com/OragonLabs/oragon-sdk/releases).

## Checking what you install

Every release of the `oragon` package is built and uploaded to PyPI by this
repository's release workflow, using PyPI's trusted publishing, and each
release needs a person at Oragon Labs to approve it. The engine the package
downloads is checked against its published SHA-256 before it is used.

## Reporting to authorities

Oragon Labs reports actively exploited vulnerabilities and severe incidents
to the authorities where the law requires it, including under the EU Cyber
Resilience Act, and tells affected users what to do.
