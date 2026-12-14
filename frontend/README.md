# Frontend

## Purpose

`frontend/` contains the Vite + React single-page app, the prerender step that writes static HTML for public pages, an Express server bundle, and types shared with the backend. `frontend/ARCHITECTURE.md` describes the layers.

## What outside contributors can do here

- normal UI and UX work
- tests and type checks
- accessibility improvements
- docs and copy improvements in the app

This is one of the most contributor-friendly parts of the repository.

## Required tools

- Node.js 24.x
- npm 10+

## Local setup

```bash
cd frontend
npm install
cp .env.example .env.local
```

## Local commands

Start dev server:

```bash
npm run dev
```

Run tests:

```bash
npm test
```

Run type checks and lint:

```bash
npm run typecheck
npm run lint
```

Run a production build:

```bash
npm run build
```

## Build and deploy

`npm run build` runs, in order:

1. `build:client`: `vite build` into `dist/spa`, the sitemap (`scripts/generate-sitemap.mjs`), the prerendered pages (`vite.config.prerender.ts` and `scripts/render-prerendered.mjs`, written to `dist/spa/prerender/`), then three checks: SEO output, CSP hashes (`scripts/compute-csp-script-hashes.mjs --check` fails when `shared/csp-script-hashes.generated.json` is out of date, then `scripts/validate-csp.mjs`), and the asset size budget (`scripts/check-asset-budgets.mjs`).
2. `build:server`: the Express server bundle (`server/`, `vite.config.server.ts`) into `dist/server`.
3. `validate:server`: imports that bundle and checks that it builds an Express app.

Production does not run the Express server. `Dockerfile` builds the app and copies `dist/spa` into an nginx image, configured by `nginx.conf`. The security headers have three copies: `nginx.conf`, `netlify.toml` and `server/security-headers.ts`. `scripts/validate-csp.mjs` fails the build when the CSP in `nginx.conf` or `netlify.toml` misses a hash from `shared/csp-script-hashes.generated.json` or allows `'unsafe-inline'` scripts.

A push to `main` that touches `frontend/`, `branding/` or `LICENSE.md` runs `.github/workflows/deploy-frontend.yml`: the Frontend Quality checks (`check:api`, tests, typecheck, lint, and `build:client` with the `[build.args]` from `fly.toml`), then a Fly deploy with `fly.toml`. The Docker build copies `branding/` and `LICENSE.md` from the repo root, and the root `.dockerignore` decides what the build sees. `VITE_*` build values come from `[build.args]` in `fly.toml`.

## API types

`shared/api.gen.ts` is generated from the backend's UI OpenAPI spec (`backend/openapi/ui-openapi.json`); never edit it by hand. API response types in `shared/*.ts` (`Agreement`, `SearchResponse`, `TransactionSearchResult`, the insights types, ...) are aliases of its `components["schemas"]` entries, so a backend response change reaches the client as a type error instead of a runtime surprise.

To change a response:

1. Change the marshmallow schema in `backend/schemas/` (public routes: the `@blp.response` schema; internal UI routes: `backend/schemas/ui_api.py`, `ui_auth.py`, `ui_favorites.py`).
2. From the repository root: `backend/venv/bin/python -m backend.scripts.export_openapi`.
3. Here: `npm run gen:api`, then `npm run typecheck`.

CI runs `npm run check:api` (and the backend's `export_openapi --check`) and fails when a generated file is stale.

## Environment variables

See:

- `frontend/.env.example`
- root `ENVIRONMENT.md`

Normal local work usually needs only:

- `VITE_API_BASE_URL=http://localhost:5113`
- optionally `VITE_AUTH_SESSION_TRANSPORT=bearer`

Zitadel-related `VITE_*` values are maintainer-oriented or only needed when actively working on those auth flows.

## Maintainer-only dependencies and quirks

- Real Zitadel sign-in flows require private client configuration.
- The frontend may link to the docs site and API, but local development does not require deployment access.

## Dependency security overrides

`package.json` uses npm `overrides` only for targeted security patches where an upstream dependency has not yet relaxed its own transitive range. These overrides should not become permanent by default.

Current overrides:

| Override | Pulled in by | Reason |
|---|---|---|
| `qs` `^6.15.1` | `express` 5 and `body-parser` | Patched parser version. |
| `cross-spawn` `^7.1.1` | `eslint` and other build tools | Fixes GHSA-w3gc-668g-rf8f (Windows command injection). `7.1.0` was the first fix for GHSA-ghv9-86vm-4v8m. |
| `recharts` > `react-is` `^19.3.1` | `recharts` | Older `react-is` does not recognize React 19 elements. |
| `eslint-plugin-jsx-a11y` > `eslint` `$eslint` | `eslint-plugin-jsx-a11y` | Its latest release declares `eslint` peers only up to 9. The override lets it use the project's ESLint 10. |
| `@tailwindcss/typography` > `postcss-selector-parser` `^6.1.5` | `@tailwindcss/typography` | Its latest release pins `6.0.10` exactly. |

When reviewing npm vulnerabilities or refreshing dependencies:

1. Run `npm audit`.
2. Run `npm ls qs diff shell-quote cross-spawn react-is postcss-selector-parser`.
3. Check whether each package in the table now resolves a patched or compatible version without its override.
4. Remove any override that is no longer needed, then run `npm install`, `npm audit`, `npm test`, `npm run typecheck`, and `npm run build`.

## Related docs

- root [README.md](../README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
- [docs/README.md](../docs/README.md)
