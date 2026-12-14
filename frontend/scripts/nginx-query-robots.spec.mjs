import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ROUTE_MANIFEST } from "../shared/route-manifest.mjs";
import { getSeoConfigForLocation } from "../shared/seo-helpers.mjs";

// A route whose manifest entry gives query URLs other robots than the plain
// URL (queryRobots) is served from a static prerendered file, so nginx must
// send the query robots value as an X-Robots-Tag header. The header comes
// from a `map $args` block, which is empty when the URL has no query string.

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const nginxConf = fs.readFileSync(path.join(frontendRoot, "nginx.conf"), "utf8");
const ORIGIN = "https://pandects.org";

const ARGS_MAP = /^map \$args \$(\w+) \{\n {2}"" "";\n {2}default "([^"]*)";\n\}$/gm;

function argsMaps(text) {
  return Object.fromEntries([...text.matchAll(ARGS_MAP)].map((match) => [match[1], match[2]]));
}

function exactLocationBlock(text, pathname) {
  const start = text.indexOf(`\n  location = ${pathname} {\n`);
  if (start < 0) return null;
  const end = text.indexOf("\n  }\n", start);
  return text.slice(start, end);
}

function addHeaderLines(block) {
  return block
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.startsWith("add_header "));
}

// The headers a location without its own add_header lines inherits.
function serverLevelHeaderLines(text) {
  return [...text.matchAll(/^ {2}(add_header [^\n]*)$/gm)].map((match) => match[1]);
}

// Routes whose raw response needs a different X-Robots-Tag with a query string.
function queryRobotsRoutes() {
  return ROUTE_MANIFEST.filter(
    (route) =>
      getSeoConfigForLocation(route.pathname, "?q=x", ORIGIN).xRobotsTag !==
      getSeoConfigForLocation(route.pathname, "", ORIGIN).xRobotsTag,
  );
}

function argsMapVariableUsedBy(block, maps) {
  const used = addHeaderLines(block)
    .map((line) => line.match(/^add_header X-Robots-Tag \$(\w+) always;$/))
    .filter((match) => match && match[1] in maps);
  return used.length === 1 ? used[0][1] : null;
}

describe("nginx.conf query robots headers", () => {
  const maps = argsMaps(nginxConf);

  it("covers every manifest route with a distinct queryRobots value", () => {
    const routes = queryRobotsRoutes();
    expect(routes.map((route) => route.pathname)).toContain("/search");
    for (const route of routes) {
      const block = exactLocationBlock(nginxConf, route.pathname);
      expect(block, route.pathname).not.toBeNull();
      const variable = argsMapVariableUsedBy(block, maps);
      expect(variable, route.pathname).not.toBeNull();
      expect(maps[variable], route.pathname).toBe(
        getSeoConfigForLocation(route.pathname, "?q=x", ORIGIN).xRobotsTag,
      );
      // A plain URL keeps the robots value of its prerendered page.
      expect(getSeoConfigForLocation(route.pathname, "", ORIGIN).xRobotsTag).toBeUndefined();
    }
  });

  it("uses each query map only for those routes", () => {
    const expected = queryRobotsRoutes().map((route) => route.pathname).sort();
    const users = [...nginxConf.matchAll(/^ {2}location = (\/\S*) \{\n([\s\S]*?)\n {2}\}$/gm)]
      .filter((match) => argsMapVariableUsedBy(match[2], maps))
      .map((match) => match[1])
      .sort();
    expect(users).toEqual(expected);
    expect(Object.keys(maps).length).toBe(expected.length);
  });

  it("keeps every inherited header on those routes", () => {
    const inherited = serverLevelHeaderLines(nginxConf);
    expect(inherited.length).toBeGreaterThan(0);
    for (const route of queryRobotsRoutes()) {
      const lines = addHeaderLines(exactLocationBlock(nginxConf, route.pathname));
      const variable = argsMapVariableUsedBy(exactLocationBlock(nginxConf, route.pathname), maps);
      expect(new Set(lines)).toEqual(
        new Set([...inherited, `add_header X-Robots-Tag $${variable} always;`]),
      );
      expect(lines.length).toBe(inherited.length + 1);
    }
  });
});
