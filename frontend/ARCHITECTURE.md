# Frontend Architecture

The frontend is a Vite + React single-page app. It calls the backend's `/v1` API. Public pages are also prerendered to static HTML at build time. nginx serves the built files in production (see "Build and deploy" in `frontend/README.md`).

## Layers

```
client/main.tsx, App.tsx   entry, providers, router
client/pages/              one component per route
client/components/         shared UI (ui/ holds primitives)
client/hooks/              React Query hooks
client/contexts/           auth and favorites state
client/lib/                API client, routes, helpers
shared/                    types, route manifest, SEO
server/                    Express bundle (not deployed)
prerender/entry.tsx        prerender entry
scripts/                   build, codegen, checks
```

| Folder | Owns |
|---|---|
| `client/pages/` | Route components, loaded lazily from `client/lib/routes.tsx`. Subfolders hold parts of one page: `search/`, `taxonomy/` and `trends/`. |
| `client/components/` | Shared UI. `components/ui/` holds the primitives. Feature folders: `agreement-index/`, `auth/`, `favorites/`, `landing/`, `reader/`, `taxonomy/`, `eval-metrics/`. |
| `client/hooks/` | Data hooks over React Query, plus `use-toast` and `use-mobile` |
| `client/contexts/` | `AuthContext`, `FavoritesContext` |
| `client/lib/` | API client (`lib/api/`), auth fetch, query client and keys, the `ROUTES` table, analytics, parsing and formatting helpers |
| `shared/` | Types for the backend contract, `route-manifest.mjs`, `seo-helpers.mjs`, generated files |
| `server/` | Express server with SEO tags and security headers (`npm start` after a build) |

Imports mostly point down the list: pages use components, components use hooks and contexts, those use `lib/`, and everything may use `shared/`. `shared/` and `server/` import nothing from `client/`. Known exceptions today: `client/lib/routes.tsx` imports every page (it is the route table), the search result components in `client/components/` import parts from `client/pages/search/`, and a few `lib/` modules import hooks or components. Do not add new upward imports.

Path aliases (`tsconfig.json`): `@/*` is `client/*` and `@shared/*` is `shared/*`.

## Largest modules

| Module | Owns |
|---|---|
| `client/pages/SourcesMethods.tsx` | The sources and methods page |
| `client/lib/transaction-chart-layout.ts` | Layout of transaction structure charts |
| `client/components/AgreementReader.tsx` | The agreement reader |
| `client/pages/Account.tsx` | Account, API keys and usage |
| `client/components/XMLRenderer.tsx` | Rendering agreement XML |
| `client/pages/Search.tsx` | The search page |
| `client/pages/TransactionStructure.tsx` | The transaction structure chart page |

## Data fetching

- All server reads go through React Query. The client is in `client/lib/query-client.ts`. Query keys come from `client/lib/query-keys.ts`.
- A `useQuery` call on a route that can be prerendered gates `enabled` on `!IS_SERVER_RENDER` (from `client/lib/query-client.ts`). The prerender throws away server-side fetches.
- For a one-time read (for example when a modal opens), use `useQueryClient().fetchQuery(...)`.
- Mutations use `useMutation`, or write through the cache with `queryClient.setQueryData(...)`. `client/contexts/FavoritesContext.tsx` is the reference.

## How to add a page

1. Put the component in `client/pages/`.
2. Add a route to `ROUTES` in `client/lib/routes.tsx`. Set `protected: true` for a page that needs a signed-in user: `App.tsx` wraps it in `<ProtectedRoute>`. Do not add your own redirect guard in the page.
3. A static path also needs a `defineRoute({...})` entry in `shared/route-manifest.mjs`. `client/lib/routes.spec.ts` fails when the two lists differ.
4. A dynamic path (for example `/agreements/:uuid/...`) needs a regex branch in `getRouteDefinition` in `shared/seo-helpers.mjs`. Without it the page gets the "Not Found | Pandects" title. No test checks dynamic paths, so check the tab title in a local run.
5. Keep API paths under the backend's `/v1` routes. Add a `server/` endpoint only for logic that must stay on a server.

## Contracts

- `shared/api.gen.ts` is generated from `backend/openapi/ui-openapi.json` (`npm run gen:api`). Never edit it by hand. Response types in `shared/*.ts` alias its schemas. `npm run check:api` fails in CI when it is stale.
- `shared/csp-script-hashes.generated.json` is rewritten by `npm run compute:csp`. `npm run build` only checks it and fails when it is out of date. The CSP in `nginx.conf` and `netlify.toml` must carry its hashes.
- The entry JavaScript and CSS have size budgets in `scripts/check-asset-budgets.mjs`. The build fails when one is over.
- Brand, typography and font loading follow `STYLEGUIDE.md`. Do not change them as part of other work.
- Google Analytics setup in `index.html`, pageview timing, event names and event parameters are the measurement contract. Do not change them as part of other work.

## Tests

Tests use Vitest (`npm test`). A test file sits next to the code as `*.spec.ts` or `*.spec.tsx`.
