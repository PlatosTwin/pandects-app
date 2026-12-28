import { describe, expect, it, vi } from "vitest";
import {
  DYNAMIC_ROUTES,
  PRERENDER_ROUTES,
  ROUTE_DEFINITION_BY_PATH,
} from "../../shared/route-manifest.mjs";
import { PRERENDER_COMPONENTS } from "../../prerender/components";
import { renderPage } from "../../prerender/entry";
import { ROUTES, STATIC_ROUTE_PATHS } from "./routes";

// The software license page imports the repo-root LICENSE.md, which the test
// server may refuse to read from outside frontend/. Only the map keys matter.
vi.mock("@/pages/SoftwareLicense", () => ({
  default: () => null,
}));

/**
 * Cross-check: every runtime route in `client/lib/routes.tsx` must have a
 * matching entry in `shared/route-manifest.mjs`. If they drift, the SEO
 * pipeline falls back to a "Not Found | Pandects" title on a working page
 * (see CLAUDE.md). This test makes that drift fail CI instead of shipping.
 */
describe("routes ↔ manifest cross-check", () => {
  it("every static runtime route has a matching SEO manifest entry", () => {
    const manifest = ROUTE_DEFINITION_BY_PATH as Map<string, unknown>;
    const missing = STATIC_ROUTE_PATHS.filter((path) => !manifest.has(path));
    expect(missing).toEqual([]);
  });

  it("every dynamic runtime route has a matching manifest pattern", () => {
    const runtimeDynamic = ROUTES.filter(
      (route) => !route.catchAll && route.path.includes(":"),
    ).map((route) => route.path);
    expect(runtimeDynamic.sort()).toEqual(
      DYNAMIC_ROUTES.map((route) => route.pathname).sort(),
    );
  });

  it("every prerendered route has exactly one prerender component", () => {
    expect(Object.keys(PRERENDER_COMPONENTS).sort()).toEqual(
      PRERENDER_ROUTES.map((route) => route.pathname).sort(),
    );
  });

  it("keeps split and contents layouts aligned with their loading screens", () => {
    for (const { pathname } of PRERENDER_ROUTES) {
      const shell = ROUTES.find((route) => route.path === pathname)?.shell;
      const html = renderPage(pathname);
      const split = html.includes('class="split-intro');
      expect(split, pathname).toBe(shell === "landing" || shell === "split" || shell === "split-page");
      expect(html.includes("split-standalone"), pathname).toBe(shell === "split-page");
      if (!split && html.includes('aria-label="On this page"')) {
        expect(shell, pathname).toBe("docs-toc");
      }
    }
  });
});
