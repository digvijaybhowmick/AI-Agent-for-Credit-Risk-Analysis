# Security policy

## Supported versions

The latest commit on `main` is the supported development version. This project
is not yet a production lending service.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability or accidental data
exposure. Use GitHub's private vulnerability reporting feature:

1. Open the repository's **Security** tab.
2. Select **Advisories** and **Report a vulnerability**.
3. Include affected files or versions, reproduction steps, impact, and any
   suggested mitigation.

Please allow a reasonable period for acknowledgement and remediation before
public disclosure.

## Data and model safety

- Use synthetic or properly authorized, de-identified datasets only.
- Never commit uploaded data, credentials, access tokens, model artifacts
  containing sensitive information, or production logs.
- Treat serialized `pickle`/`joblib` models as untrusted code. Load only
  artifacts produced by a trusted run.
- Independently validate fairness, legal compliance, data lineage, and model
  governance before using outputs in any credit decision.
