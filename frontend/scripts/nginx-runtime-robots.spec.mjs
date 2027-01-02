import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ROUTES } from "../client/lib/routes.tsx";
import { PRERENDER_ROUTES, ROUTE_MANIFEST } from "../shared/route-manifest.mjs";
import { getSeoConfigForLocation } from "../shared/seo-helpers.mjs";

// Runtime routes share the noindex shell. nginx sends
// the route's robots value as an X-Robots-Tag header from a map on
// $request_uri. This spec runs that map the way nginx does and compares it
// with what the client sets after JavaScript runs.

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const nginxConf = fs.readFileSync(path.join(frontendRoot, "nginx.conf"), "utf8");
const ORIGIN = "https://pandects.org";
const UUID = "11111111-2222-3333-4444-555555555555";

function parseRequestUriMap(text, variable) {
  const block = text.match(
    new RegExp(`^map \\$request_uri \\$${variable} \\{\\n([\\s\\S]*?)\\n\\}$`, "m"),
  );
  if (!block) return null;
  const entries = [];
  let fallback = null;
  for (const line of block[1].split("\n")) {
    const defaultEntry = line.match(/^ {2}default "([^"]*)";$/);
    if (defaultEntry) {
      fallback = defaultEntry[1];
      continue;
    }
    const entry = line.match(/^ {2}"~([^"]+)" "([^"]*)";$/);
    if (!entry) throw new Error(`Unexpected map line: ${line}`);
    entries.push({ source: entry[1], pattern: new RegExp(entry[1]), value: entry[2] });
  }
  return { entries, fallback };
}

// nginx checks regex entries in file order and takes the first match.
function mapValue(map, requestUri) {
  const hit = map.entries.find((entry) => entry.pattern.test(requestUri));
  return hit ? hit.value : map.fallback;
}

function clientXRobotsTag(requestUri) {
  const [pathname, query = ""] = requestUri.split("?");
  return getSeoConfigForLocation(pathname, query ? `?${query}` : "", ORIGIN).xRobotsTag ?? "";
}

const runtimeManifestPaths = ROUTE_MANIFEST.filter(
  (route) => route.renderStrategy === "runtime",
).map((route) => route.pathname);

// nginx/pages.ts builds the other dynamic pages and sets their robots rule.
const builtPaths = ["/agreements/:agreementUuid", "/agreements/year/:year"];
const dynamicRouterPaths = ROUTES.filter((route) => !route.catchAll && route.path.includes(":"))
  .map((route) => route.path)
  .filter((routerPath) => !builtPaths.includes(routerPath));

function samples(routerPath) {
  return [UUID, "not-a-uuid"].map((value) => routerPath.replace(/:[^/]+/g, value));
}

describe("nginx.conf runtime route robots headers", () => {
  const map = parseRequestUriMap(nginxConf, "runtime_route_x_robots_tag");

  it("has the map, with no header by default", () => {
    expect(map).not.toBeNull();
    expect(map.fallback).toBe("");
  });

  it("matches the manifest robots value for every runtime route", () => {
    expect(runtimeManifestPaths.length).toBeGreaterThan(0);
    for (const pathname of runtimeManifestPaths) {
      for (const uri of [pathname, `${pathname}?next=%2Faccount`]) {
        expect(mapValue(map, uri), uri).toBe(clientXRobotsTag(uri));
        expect(mapValue(map, uri), uri).not.toBe("");
      }
    }
  });

  it("matches the client robots value for every dynamic router path", () => {
    expect(dynamicRouterPaths.length).toBeGreaterThan(0);
    for (const routerPath of dynamicRouterPaths) {
      for (const uri of samples(routerPath)) {
        expect(mapValue(map, uri), uri).toBe(clientXRobotsTag(uri));
        expect(mapValue(map, uri), uri).not.toBe("");
      }
    }
  });

  it("lists each static runtime route once and no other static path", () => {
    const staticSources = map.entries
      .map((entry) => entry.source.match(/^\^(\/[a-z0-9/-]+)\(\?:\\\?\|\$\)$/))
      .filter(Boolean)
      .map((match) => match[1])
      .sort();
    expect(staticSources).toEqual([...runtimeManifestPaths].sort());
  });

  it("keeps text copies out of search results", () => {
    for (const uri of ["/llms.txt", "/llms.txt?v=1", "/openapi.yaml", "/legal/terms.md", "/legal/archive/a.md"]) {
      expect(mapValue(map, uri), uri).toBe("noindex");
    }
  });

  it("leaves the pages built from the API to nginx/pages.ts", () => {
    for (const routerPath of builtPaths) {
      for (const uri of samples(routerPath)) expect(mapValue(map, uri), uri).toBe("");
    }
  });

  it("sends no header for prerendered pages, files and unknown paths", () => {
    const others = [
      ...PRERENDER_ROUTES.map((route) => route.pathname),
      "/index.html",
      "/robots.txt",
      "/sitemap.xml",
      "/llmsxtxt",
      "/assets/js/index.js",
      "/nope",
      `/agreements/${UUID}/other`,
      "/loginx",
      "/compare/taxes",
    ];
    for (const uri of others) {
      expect(mapValue(map, uri), uri).toBe("");
    }
  });

  it("is sent from location / with the headers it already had", () => {
    const start = nginxConf.indexOf("\n  location / {\n");
    const block = nginxConf.slice(start, nginxConf.indexOf("\n  }\n", start));
    const lines = block.split("\n").map((line) => line.trim());
    expect(lines).toContain("add_header X-Robots-Tag $runtime_route_x_robots_tag always;");
    const inherited = [...nginxConf.matchAll(/^ {2}(add_header [^\n]*)$/gm)].map((m) => m[1]);
    for (const line of inherited) expect(lines, line).toContain(line);
  });
});
