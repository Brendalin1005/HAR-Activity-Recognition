# Versioning and release policy

Two distinct identifiers are used, intentionally:

| Identifier | Purpose | Example |
|---|---|---|
| Experiment ID | Immutable reference to a research run or method | V22 mixed rotation CNN, seed 2 |
| Software version | Compatibility and maturity of the app and repository | v0.1.0 |

Never rename old experiment IDs or checkpoint filenames: reports, manifests and results depend on them. Record a new experiment ID and seed for a changed training procedure. A software version does not imply any improvement in model accuracy.

- `v0.1.0`: first versioned research preview.
- `v0.x.y`: pre-1.0 development; minor increments for planned features or contract changes and patch increments for compatible fixes. Update VERSION and CHANGELOG before release.
- `v1.0.0-rc.1`: optional release candidate after the team freezes a deployment configuration; this is a *planned* milestone, not a current release.
- `v1.0.0`: first team-approved stable release, after release gates pass.

Use descriptive commit messages, e.g. `test: verify all checkpoint hashes`, `docs: record phone evaluation protocol` or `feat: add independent session scoring`. Keep development on a feature branch, open a pull request and review test results before merging into main. Do not rewrite historical commits or claim a historical timestamp that cannot be verified.

## Release checklist

- [ ] All software tests pass, with skipped checks documented.
- [ ] Asset integrity check passes; manifest points to the exact evaluated checkpoints.
- [ ] Reproduction commands, environment and split provenance are recorded.
- [ ] Independent evaluation on held-out participants or sessions; report every seed, activity recall and uncertainty.
- [ ] Performance measured with a stated hardware, input size and procedure; no unsupported latency claims.
- [ ] Consent and privacy handling reviewed; raw recordings, tokens and credentials excluded from Git.
- [ ] Access controls, failure handling and data retention reviewed for the intended deployment.
- [ ] Team agrees on release scope and limitations.

A Git tag marks the versioned source snapshot; it does not certify these future deployment gates.
