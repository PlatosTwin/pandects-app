# Security Policy

## Reporting a vulnerability

Please do not file public GitHub issues for security-sensitive reports.

Send a report to:

- `nmbogdan@alumni.stanford.edu`

Include:

- a clear description of the issue
- affected paths or components
- reproduction steps or proof of concept
- impact assessment if known
- any suggested remediation

## Response expectations

This is a maintainer-run project, not a staffed security program. Reports are handled on a best-effort basis, but legitimate security issues will be reviewed and addressed as quickly as practical.

## Scope notes

Useful reports include vulnerabilities in:

- the Flask API and auth flows
- deployment or configuration mistakes in tracked files
- credential handling or accidental secret exposure in the repository
- docs or examples that encourage unsafe practices

Out of scope:

- private infrastructure the reporter cannot actually verify
- generic hardening advice without a concrete issue
- reports that rely on guessed production configuration rather than tracked repo behavior

## Verify post-quantum key exchange

Run `python3 scripts/check_public_tls.py` with OpenSSL 3.5 or later on
your path. It verifies the hostname and certificate and reports whether
each public endpoint negotiated hybrid key exchange with this client.
It does not measure other clients or connections behind a proxy.

The site, API, and docs run on Fly. [Fly negotiates
`X25519MLKEM768` by default](https://fly.io/changelog/post-quantum-cryptography-in-fly-proxy-and-6pn/)
with compatible clients and allows classical fallback. This hybrid key exchange
protects traffic in transit. Certificate signatures and OAuth token signatures
are separate.

For each hostname proxied by Cloudflare, check both connections in
[Cloudflare's TLS analytics and logs](https://developers.cloudflare.com/use-cases/solutions/protect-traffic-post-quantum-encryption/).
Check that TLS 1.3 is on for visitors and Automatic key exchange is on for
origins. In an HTTP request log for a cache miss that reached Fly, look for
`X25519MLKEM768` in both `ClientTLSKeyExchangeGroup` and
`OriginTLSKeyExchangeGroup`. A cache hit cannot confirm the origin connection.
Keep fallback available until every origin and external service called by
Workers supports hybrid key exchange.
