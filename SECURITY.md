# Security policy

The helper runs on your own machine, holds a token for your UnitPort account,
and starts training processes on request from the cloud. We treat any way
around its boundaries as a security issue, for example:

- the cloud (or anyone else) getting the helper to run a command, program or
  path it was not explicitly configured for;
- a bundle, asset or result reaching files outside the registered resource
  roots, or another account's data;
- the helper token, an SSH credential or other secret being written to logs,
  printed, or stored in a weaker place than documented.

## Reporting a vulnerability

Please do **not** open a public issue. Use GitHub's private reporting instead:
**Security → Report a vulnerability** on this repository. Include the helper
version (`unitport --version`), your operating system, and the steps to
reproduce.

We will acknowledge the report, keep you informed while we work on a fix, and
credit you in the release notes if you wish.

## Supported versions

Only the latest release on PyPI receives fixes. Update with
`pip install -U unitport`.
