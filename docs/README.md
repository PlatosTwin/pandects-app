# Docs

## Purpose

`docs/` is the standalone Docusaurus site for Pandects guides, MCP docs, and API reference material.

## What outside contributors can do here

- docs content
- navigation and information architecture
- API reference presentation
- docs build fixes

This is fully contributor-friendly.

## Required tools

- Node.js 24.x
- Yarn 1.22 (the lockfile is `yarn.lock`; `corepack enable` provides it)

## Local commands

Install dependencies:

```bash
cd docs
corepack enable
yarn install --frozen-lockfile
```

Run the local docs server:

```bash
caffeinate -i yarn dev:clean
```

Build the docs site:

```bash
caffeinate -i yarn build
```

Regenerate API docs when the backend OpenAPI changes:

```bash
caffeinate -i yarn clean-api
caffeinate -i yarn gen-api
```

## Environment variables

No dedicated docs `.env.example` is provided because the docs app does not currently require a tracked local env contract for standard contributor workflows.

## Maintainer-only dependencies and quirks

- deployment uses Fly and is maintainer-only
- API reference generation expects the tracked OpenAPI source that lives with the repo; deploy access is not required

## Dependency security resolutions

`package.json` uses yarn `resolutions` for security patches that the parent package does not yet allow. Most cover Docusaurus dev-server or build tools. The resolutions below were added in December 2026. For the first three, the parent package has no release that allows the fix:

- `websocket-driver` `^0.8.3`: `sockjs` 0.3.24 (latest) still asks for `^0.7.4`. Fixes GHSA-v36f-rjg3-3v46 (critical), GHSA-9g4r-f5gq-qjrr, GHSA-c4gv-fww2-jp3r, GHSA-v674-7268-hvqh, GHSA-7487-9gcw-9w8w, GHSA-j7r2-xppq-m353, GHSA-pgmr-8h6h-x8vv and GHSA-mxfr-rg9v-vp3c.
- `css-what` `^8.1.0`: `css-select` 4 and 5, `svgo` 3 and `cheerio-select` 2 still ask for `^6`, and 6.x has no fix. Fixes GHSA-4x64-245j-54h4, GHSA-9j36-46c5-8qff and GHSA-2xp8-p559-r942.
- `postman-code-generators/shelljs` `^0.10.0`: `postman-code-generators` 2.1.1 (latest) asks for `shelljs` `^0.8.5`, which pulls in `glob` 7. `shelljs` 0.10 uses `fast-glob`, which removes `glob` 7 and fixes GHSA-c6wh-w8c3-cv3g.
- `cross-spawn` `^7.1.1` (was `7.1.0`, the first fix for GHSA-ghv9-86vm-4v8m): fixes GHSA-w3gc-668g-rf8f.
- `ws` `^8.23.0` (was `^8.21.0`): fixes GHSA-37g9-w4hg-h9qr.

Remove a resolution when the parent package allows the fixed version, then run `yarn install` and `yarn build`.

## Related docs

- root [README.md](../README.md)
- root [CONTRIBUTING.md](../CONTRIBUTING.md)
- [backend/README.md](../backend/README.md)
