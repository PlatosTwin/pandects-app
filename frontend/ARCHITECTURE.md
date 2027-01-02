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
prerender/entry.tsx        prerender entry
scripts/                   build, codegen, checks
```

| Folder | Owns |
|---|---|
| `client/pages/` | Route components, loaded lazily from `client/lib/routes.tsx`. Subfolders hold parts of one page: `account/`, `search/`, `sources-methods/`, `taxonomy/` and `trends/`. |
| `client/components/` | Shared UI. `components/ui/` holds the primitives. Feature folders: `agreement-index/`, `auth/`, `favorites/`, `landing/`, `reader/`, `taxonomy/`, `eval-metrics/`. |
| `client/hooks/` | Data hooks over React Query, plus UI hooks such as `use-toast`, `use-mobile`, `use-media-query` and `use-hydrated` |
| `client/contexts/` | `AuthContext`, `FavoritesContext` |
| `client/lib/` | API client (`lib/api/`), auth fetch, query client and keys, the `ROUTES` table, analytics, parsing and formatting helpers |
| `shared/` | Types for the backend contract, `route-manifest.mjs`, `seo-helpers.mjs`, the dev security headers, generated files |

Imports mostly point down the list: pages use components, components use hooks and contexts, those use `lib/`, and everything may use `shared/`. `shared/` imports nothing from `client/`. Known exceptions today: `client/lib/routes.tsx` imports every page (it is the route table), the search result components in `client/components/` import parts from `client/pages/search/`, and a few `lib/` modules import hooks or components. Do not add new upward imports.

Path aliases (`tsconfig.json`): `@/*` is `client/*` and `@shared/*` is `shared/*`.

## Data fetching

- All server reads go through React Query. The client is in `client/lib/query-client.ts`. Query keys come from `client/lib/query-keys.ts`.
- A `useQuery` call on a route that can be prerendered gates `enabled` on `!IS_SERVER_RENDER` (from `client/lib/query-client.ts`). The prerender throws away server-side fetches.
- For a one-time read (for example when a modal opens), use `useQueryClient().fetchQuery(...)`.
- A mutation calls an API helper in `client/lib/`, then updates the cache with `queryClient.setQueryData(...)`. `client/contexts/FavoritesContext.tsx` is the reference.

## How to add a page

1. Put the component in `client/pages/`.
2. Add a route to `ROUTES` in `client/lib/routes.tsx`. Set `protected: true` for a page that needs a signed-in user: `App.tsx` wraps it in `<ProtectedRoute>`. Do not add your own redirect guard in the page.
3. A static path also needs a `defineRoute({...})` entry in `shared/route-manifest.mjs`. `client/lib/routes.spec.ts` fails when the two lists differ.
4. Add dynamic paths to `DYNAMIC_ROUTES` in the same manifest. Match the router's parameter names and supply a pattern. Update the nginx route and robots maps in `nginx.conf`. The route and nginx tests check path and policy parity.
5. Keep API paths under the backend's `/v1` routes. The frontend has no server of its own: logic that must stay on a server goes in the backend.

## Keyboard focus

A browser drops focus to the document when the control that holds it goes away or turns `inert` or `disabled`. Do not leave it there.

- `Dialog`, `AlertDialog` and `Sheet` in `components/ui/` return focus to what opened them, with or without a trigger. If the opener can be gone, call `restoreFocus` in `onCloseAutoFocus` with a control nearby.
- A control that removes itself takes `ref={returnFocusTo(...)}`, `ref={returnFocusToNeighbor}` or `ref={returnFocusToSection}` from `client/lib/restore-focus.ts`.
- A button that starts a save is a `FocusableButton`.
- A part of a page that turns `inert` while it loads uses `client/hooks/use-focus-through-loading.ts`.
- `client/lib/clear-focus.ts` scrolls the page when Tab reaches a control behind a sticky bar. It reads the real bars, so a new bar needs no setup. Do not add `scroll-padding`: it would add to every `scroll-margin` and jump.

## Contracts

- `shared/api.gen.ts` is generated from `backend/openapi/ui-openapi.json`. Never edit it by hand. Response types in `shared/*.ts` alias its schemas. The root `ARCHITECTURE.md` ("Generated files") gives the command.
- `shared/csp-script-hashes.generated.json` is generated (see "Generated files" in the root `ARCHITECTURE.md`). The CSP in `nginx.conf` must carry its hashes.
- The entry JavaScript and CSS have size budgets in `scripts/check-asset-budgets.mjs`. The build fails when one is over.
- Brand, typography and font loading follow `STYLEGUIDE.md`. Do not change them as part of other work.
- Google Analytics setup in `index.html`, pageview timing, event names and event parameters are the measurement contract. Do not change them as part of other work.

## Tests

Tests use Vitest (`npm test`). A test file sits next to the code as `*.spec.ts` or `*.spec.tsx`.
