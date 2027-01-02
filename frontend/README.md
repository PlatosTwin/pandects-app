# Frontend

## Purpose

`frontend/` contains the Vite + React single-page app, the prerender step that writes static HTML for public pages, and types shared with the backend. Production serves the built `dist/spa` folder from nginx (`Dockerfile`, `nginx.conf`); there is no Node server at runtime. `frontend/ARCHITECTURE.md` describes the layers.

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

`npm run build` runs `build:client`, which runs, in order: `vite build` into `dist/spa`, the sitemap (`scripts/generate-sitemap.mjs`), the prerendered pages (`vite.config.prerender.ts` and `scripts/render-prerendered.mjs`, written to `dist/spa/prerender/`), the code nginx runs (`vite.config.nginx.ts`, written to `dist/nginx/`), then three checks: SEO output, CSP hashes (`scripts/compute-csp-script-hashes.mjs --check` fails when `shared/csp-script-hashes.generated.json` is out of date, then `scripts/validate-csp.mjs`), and the asset size budget (`scripts/check-asset-budgets.mjs`).

There is no Node server at runtime. The nginx JavaScript module runs `nginx/pages.ts` (see below). `Dockerfile` builds the app and copies `dist/spa` into an nginx image, configured by `nginx.conf`. `nginx.conf` is the only source of the CSP and HSTS headers. Its six other security headers must equal `shared/security-headers.ts`, which the dev server also sends; `shared/security-headers.spec.ts` fails when they differ. `scripts/validate-csp.mjs` fails the build when the CSP in `nginx.conf` misses a hash from `shared/csp-script-hashes.generated.json` or allows `'unsafe-inline'` scripts.

The Docker build runs from the repo root, copies `branding/` and `LICENSE.md`, and uses the root `.dockerignore`. `VITE_*` build values come from `[build.args]` in `fly.toml`. What a merge deploys and which CI checks run are in the root `ARCHITECTURE.md`.

### Public pages and search

Set titles, descriptions, robots policies and sitemap membership in `shared/route-manifest.mjs`. The prerenderer and client use `shared/seo-helpers.mjs` for canonical URLs and structured data. `scripts/dataset-markup.mjs` adds the dataset facts to the served Bulk Data page only. The runtime shell (`dist/spa/index.html`) is noindex, and the prerender step gives it a site-wide link preview with no address. Check the rendered HTML before relying on content that loads from the API.

nginx builds the page of each agreement (`/agreements/<uuid>`), the list of each filing year (`/agreements/year/<year>`) and their sitemaps (`/sitemap-agreements.xml`) when a request arrives. `nginx/pages.ts` fills `dist/spa/prerender/agreement.html` or `agreement-year.html` with the data, and sets the title, the robots rule and the status. The data has `indexable: false` for an agreement with too little content, and that page asks search engines to leave it out.

The data is in the image, so a crawl does not wake the API. The `Agreement Pages` workflow writes it once for each release in `scripts/published-dumps.json`, from the release's public dump and with the API's own code (`backend/scripts/export_agreement_pages.py`). The frontend deploy takes it from the workflow's last good run, and starts the workflow when that run is for another release or older code. The workflow deploys again at the end, so a data release needs no extra step. A merge that changes only the backend does not start it: after a backend-only change to what these pages show, run `Agreement Pages` by hand. Until then the last release's pages stay. nginx asks the API only for an agreement that is not in the image. When the API gives no answer, or cannot name its data release because the database is loading, nginx sends the plain app with status 503, which tells a crawler to come back later.

The API's `robots.txt` asks Googlebot and Bingbot not to make the requests of an agreement page, because these crawlers run scripts. The reader then keeps the served page.

`client/lib/agreement-page.ts` makes the HTML for both nginx and the browser. The reader shows the served page until the agreement has loaded, and keeps its deal details and related agreements below the text, so visitors and crawlers get the same content. nginx runs the code in QuickJS, which has no `Intl` and no DOM. `npm run check:nginx` tests all this in the nginx image with Docker, after `npm run build`.

`scripts/published-release.ts` checks the dataset changelog against [verified downloads](scripts/published-dumps.json) at build time. The [bulk release workflow](../bulk/README.md) refreshes this file. Commit it alongside the changelog. The public landing and Bulk Data pages render this snapshot before the live API responds. Keep the download format and coverage in the dataset metadata consistent with Bulk Data. The short [machine-readable overview](public/llms.txt) points to the detailed reference generated by the docs build.

The Agreement Index, Trends and Leaderboards routes ship the default tables from
`client/data/`, and the Taxonomy route the names of the clause types. Only the
prerender reads `client/data/taxonomy.json`, so it is not part of any script. The monthly production restore runs `npm run capture:insights`
automatically. It checks the public changelog and all six API responses against
the local download snapshot and reconciles the totals before writing. It also
refreshes the figures for the home page's example agreement. Commit the five JSON files with the verified downloads and changelog. See [failure recovery](../bulk/README.md#failure-recovery)
if only the figures need a retry. Run `npm run build` with
`VITE_API_BASE_URL=https://api.pandects.org` to check the resulting HTML.
Builds need no API access. The browser refreshes the figures from the API.

The [60-agreement CSV](public/sample/pandects-agreements-2026-12-26.csv) is a dated
example. Its generator (`node scripts/sample-agreements.mjs`) only runs against
the December 26, 2026 release. Keep that URL stable across monthly updates.

The home page shows six sections of one agreement, Cisco's purchase of Splunk.
`client/data/example-agreement.json` holds the opening section, the topics and
the words that support them. `client/data/example-agreement-text.json` holds all
six sections and the SEC filing's own HTML, and loads when a visitor uses the
viewer. The filing does not change, so these files need no monthly update.
`client/data/example-agreement-counts.json` holds the topic counts and the rows of
the results table. `npm run capture:insights` refreshes it, and the page hides
counts from an older release. The API serves this agreement in full to everyone
(`OPEN_AGREEMENT_UUIDS` in `backend/services/redaction.py`).

`client/data/example-agreement-sources.json` holds the sources behind the facts of
the example deal: the `field`, `url`, `published_at`, and `quote` of the entries for
those facts in `sources` from
`GET /v1/agreements/{agreement_uuid}?include_sources=true`. Update it when a data
release changes the example deal's facts or their sources.

## API types

`shared/api.gen.ts` is generated from the backend's UI OpenAPI spec (`backend/openapi/ui-openapi.json`); never edit it by hand. API response types in `shared/*.ts` (`Agreement`, `SearchResponse`, `TransactionSearchResult`, the insights types, ...) are aliases of its `components["schemas"]` entries, so a backend response change reaches the client as a type error instead of a runtime surprise.

To change a response:

1. Change the marshmallow schema in `backend/schemas/` (public routes: the `@blp.response` schema; internal UI routes: `backend/schemas/ui_api.py`, `ui_auth.py`, `ui_favorites.py`).
2. Regenerate the specs and `shared/api.gen.ts` (root `ARCHITECTURE.md`, "Generated files"), then run `npm run typecheck`.

## Environment variables

See:

- `frontend/.env.example`
- root `ENVIRONMENT.md`

Normal local work usually needs only:

- `VITE_API_BASE_URL=http://localhost:5113`
- optionally `VITE_AUTH_SESSION_TRANSPORT=bearer`

## Maintainer-only dependencies and quirks

- Real Zitadel sign-in needs the backend's private Zitadel settings (see `ENVIRONMENT.md`).
- The frontend may link to the docs site and API, but local development does not require deployment access.

## Dependency security overrides

`package.json` uses npm `overrides` only for targeted security patches where an upstream dependency has not yet relaxed its own transitive range. These overrides should not become permanent by default.

Current overrides:

| Override | Pulled in by | Reason |
|---|---|---|
| `cross-spawn` `^7.1.1` | `eslint` and other build tools | Fixes GHSA-w3gc-668g-rf8f (Windows command injection). `7.1.0` was the first fix for GHSA-ghv9-86vm-4v8m. |
| `recharts` > `react-is` `^19.3.1` | `recharts` | Older `react-is` does not recognize React 19 elements. |
| `eslint-plugin-jsx-a11y` > `eslint` `$eslint` | `eslint-plugin-jsx-a11y` | Its latest release declares `eslint` peers only up to 9. The override lets it use the project's ESLint 10. |
| `@tailwindcss/typography` > `postcss-selector-parser` `^6.1.5` | `@tailwindcss/typography` | Its latest release pins `6.0.10` exactly. |

When reviewing npm vulnerabilities or refreshing dependencies:

1. Run `npm audit`.
2. Run `npm ls cross-spawn react-is postcss-selector-parser`.
3. Check whether each package in the table now resolves a patched or compatible version without its override.
4. Remove any override that is no longer needed, then run `npm install`, `npm audit`, `npm test`, `npm run typecheck`, and `npm run build`.

## Related docs

- [Frontend architecture](ARCHITECTURE.md)
- [Daylight style guide](STYLEGUIDE.md)

- root [README.md](../README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
- [docs/README.md](../docs/README.md)
