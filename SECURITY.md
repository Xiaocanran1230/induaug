# Security policy

## Supported versions

Security fixes are applied to the latest version on the `main` branch while the project is in alpha.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting feature for the repository. Do not open a public issue for an unpatched vulnerability or include real factory data, credentials, access tokens, internal URLs, or customer identifiers in a report.

Include the affected commit, impact, reproduction steps with synthetic data, and any proposed mitigation. Maintainers will acknowledge a valid report as soon as practical and coordinate disclosure after a fix is available.

## Data safety

InduAug processes user-supplied industrial images. Integrators are responsible for access control, retention, encryption, dataset licensing, and removal of sensitive metadata. The reference implementation does not upload data or perform network calls.
