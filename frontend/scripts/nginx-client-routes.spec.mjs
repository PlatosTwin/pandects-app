import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ROUTES } from "../client/lib/routes.tsx";

// nginx answers a path that is not a real file with status 404 unless a
// location names it as a client route. A router path that nginx does not
// name would drop out of search with a 404, so the two lists must be equal.

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const nginxConf = fs.readFileSync(path.join(frontendRoot, "nginx.conf"), "utf8");

const routerPaths = ROUTES.filter((route) => !route.catchAll).map((route) => route.path);
const staticRouterPaths = routerPaths.filter((routePath) => !routePath.includes(":")).sort();
const dynamicRouterPaths = routerPaths.filter((routePath) => routePath.includes(":"));

const EXACT_LOCATION = /^[ \t]*location = (\/\S*) \{/gm;
const PRERENDER_LOCATION =
  /^[ \t]*location = (\/[^\s{]*) \{[^}]*?try_files \/prerender\/[^\s;]+ \/index\.html;/gm;
const CLIENT_ROUTE_EXACT = /^ {2}location = (\/\S*) \{ rewrite \^ \/index\.html last; \}$/gm;
// Pages that nginx/pages.ts builds from the API.
const BUILT_ROUTE_REGEX = /^ {2}location ~ (\^\/agreements\S+\$) \{ [^}]*js_content pages\.\w+; \}$/gm;
// Locations for something other than a page.
const OTHER_LOCATIONS = ["/_pages/agreement-pages", "/sitemap-agreements.xml"];
const CLIENT_ROUTE_REGEX = /^ {2}location ~ (\^\S+\$) \{ rewrite \^ \/index\.html last; \}$/gm;

function captures(text, pattern) {
  return [...text.matchAll(pattern)].map((match) => match[1]);
}

// The nginx regex a router path with :params must have.
function nginxPatternFor(routerPath) {
  return `^${routerPath.replace(/:[^/]+/g, "[^/]+")}$`;
}

function locationSlashBlock(text) {
  const start = text.indexOf("\n  location / {\n");
  return text.slice(start, text.indexOf("\n  }\n", start));
}

describe("nginx.conf client routes", () => {
  it("names every static router path in exactly one exact location, and nothing else", () => {
    const exact = captures(nginxConf, EXACT_LOCATION);
    expect(new Set(exact).size).toBe(exact.length);
    expect(exact.filter((location) => !OTHER_LOCATIONS.includes(location)).sort()).toEqual(staticRouterPaths);
  });

  it("serves each static path from a prerendered page or from index.html", () => {
    const prerendered = captures(nginxConf, PRERENDER_LOCATION);
    const runtime = captures(nginxConf, CLIENT_ROUTE_EXACT);
    expect(prerendered.filter((routePath) => runtime.includes(routePath))).toEqual([]);
    expect([...prerendered, ...runtime].sort()).toEqual(staticRouterPaths);
  });

  it("names every dynamic router path in a regex location, and nothing else", () => {
    expect(dynamicRouterPaths.length).toBeGreaterThan(0);
    const named = [...captures(nginxConf, CLIENT_ROUTE_REGEX), ...captures(nginxConf, BUILT_ROUTE_REGEX)];
    expect(named.sort()).toEqual(
      dynamicRouterPaths.map(nginxPatternFor).sort(),
    );
  });

  it("checks the dynamic locations before the static-asset location", () => {
    const assetIndex = nginxConf.search(/^[ \t]*location ~\* /m);
    expect(assetIndex).toBeGreaterThan(0);
    for (const match of nginxConf.matchAll(CLIENT_ROUTE_REGEX)) {
      expect(match.index).toBeLessThan(assetIndex);
    }
  });

  it("answers any other path with the app shell and status 404", () => {
    const lines = locationSlashBlock(nginxConf)
      .split("\n")
      .map((line) => line.trim());
    expect(lines).toContain("try_files $uri $uri/ =404;");
    expect(lines).toContain("error_page 404 /index.html;");
  });

  it("builds the regex a router path needs", () => {
    expect(nginxPatternFor("/agreements/:agreementUuid")).toBe("^/agreements/[^/]+$");
    expect(new RegExp(nginxPatternFor("/agreements/:id/x")).test("/agreements/abc/x")).toBe(true);
    expect(new RegExp(nginxPatternFor("/agreements/:id/x")).test("/agreements/a/b/x")).toBe(false);
  });
});
