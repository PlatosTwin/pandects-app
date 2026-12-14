# Frontend

## Purpose

`frontend/` contains the Vite + React application, the build-time prerender code, and shared frontend types. Production serves the built `dist/spa` folder from nginx (`Dockerfile`, `nginx.conf`); there is no Node server at runtime.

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
caffeinate -i npm run dev
```

Run tests:

```bash
caffeinate -i npm test
```

Run type checks:

```bash
caffeinate -i npm run typecheck
```

Run a production build:

```bash
caffeinate -i npm run build
```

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

Normal outside-contributor usage usually needs only:

- `VITE_API_BASE_URL=http://localhost:5113`
- optionally `VITE_AUTH_SESSION_TRANSPORT=bearer`

Zitadel-related `VITE_*` values are maintainer-oriented or only needed when actively working on those auth flows.

## Maintainer-only dependencies and quirks

- Real Zitadel sign-in flows require private client configuration.
- Production deployment is on Fly and is not part of normal contributor onboarding.
- The frontend may link to the docs site and API, but local development does not require deployment access.

## Dependency security overrides

`package.json` uses npm `overrides` only for targeted security patches where an upstream dependency has not yet relaxed its own transitive range. These overrides should not become permanent by default.

Current overrides:

- `cross-spawn` `^7.1.1`: fixes GHSA-w3gc-668g-rf8f (Windows command injection) for build and lint tools that still accept 7.0.x. PR 330 pinned `7.1.0`, the first fix for GHSA-ghv9-86vm-4v8m.

When reviewing npm vulnerabilities or refreshing dependencies:

1. Run `npm audit`.
2. Run `npm ls cross-spawn`.
3. Check whether the packages that need it now resolve a patched version without the override.
4. Remove any override that is no longer needed, then run `npm install`, `npm audit`, `npm test`, `npm run typecheck`, and `npm run build`.

## Related docs

- root [README.md](../README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
- [docs/README.md](../docs/README.md)
