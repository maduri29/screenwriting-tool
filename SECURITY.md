# Security Policy

## Reporting a vulnerability

Please do not open a public issue for security-sensitive problems.

Contact the maintainer privately and include:

- A description of the issue
- Reproduction steps
- Impact assessment
- Suggested fix, if you have one

## Built-in protections

ScriptBox runs locally by default (`127.0.0.1`) and includes hardening for hosted deployments:

- **Mandatory hosting gate:** when deployed on Railway or with `SCRIPTBOX_REQUIRE_AUTH=1`, `server.py` refuses to start unless `SCRIPTBOX_AUTH_PASSWORD` (12+ characters) is configured. Every route except `/healthz` requires constant-time HTTP Basic auth.
- **Credential isolation:** API keys are read from environment variables at call time and never written to generation receipts, execution dumps, or audit ledgers.
- **Path & SSRF guards:** project IDs are regex-validated; asset and guide routes block path traversal; cast image downloads allow only public HTTP(S) hosts with size limits.
- **Upload & biometric limits:** PDF uploads (35 MB) and voice samples (25 MB, duration-validated, metadata-stripped, consent-recorded) are strictly bounded.

## Scope

Security reports are especially useful for:

- Path traversal or unsafe file writes under `drafts/` or `/api/prepro/asset`
- Auth-gate bypasses or CORS misconfigurations
- SSRF in image search or look-reference downloads
- PDF or audio upload handling (DoS via large or malformed files)
- Credential leakage in receipts, dumps, logs, or responses
- Dependency vulnerabilities with practical exploit paths

## Out of scope

- Issues requiring physical access to an unlocked local machine
- Social engineering
- Unauthenticated access when running intentionally locally without `SCRIPTBOX_AUTH_PASSWORD`

## Safe usage

- Keep `HOST=127.0.0.1` for local use; always set `SCRIPTBOX_AUTH_PASSWORD` before exposing the app on a network.
- Never commit `.env`, private scripts, likeness photos, or voice samples to version control.
- Leave `SCRIPTBOX_EXECUTION_DUMPS` disabled on shared or hosted machines.
