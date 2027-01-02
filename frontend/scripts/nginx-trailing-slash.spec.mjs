import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ROUTE_MANIFEST } from "../shared/route-manifest.mjs";

// nginx.conf answers a path that ends in a slash with a 301 to the same path
// without it. Without that, /about/ falls through to `location /` and serves
// the noindex shell instead of the prerendered About page.

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const nginxConf = fs.readFileSync(path.join(frontendRoot, "nginx.conf"), "utf8");

const TRAILING_SLASH_LOCATION = /^[ \t]*location ~ "(\^\(\?<path_without_slash>[^"]*\/\$)" \{\n([\s\S]*?)\n {2}\}\n/m;

function locationBlock(text, header) {
  const start = text.indexOf(`\n  ${header} {\n`);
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

const match = nginxConf.match(TRAILING_SLASH_LOCATION);
const pattern = match ? new RegExp(match[1]) : null;
const body = match ? match[2] : "";

function redirectTarget(uri) {
  const found = pattern.exec(uri);
  return found ? found.groups.path_without_slash : null;
}

describe("nginx.conf trailing-slash redirect", () => {
  it("has the redirect location", () => {
    expect(match).not.toBeNull();
  });

  it("strips the slash from every manifest route except /", () => {
    for (const route of ROUTE_MANIFEST) {
      if (route.pathname === "/") continue;
      expect(redirectTarget(`${route.pathname}/`), route.pathname).toBe(route.pathname);
    }
    expect(
      redirectTarget("/agreements/11111111-2222-3333-4444-555555555555/transaction-structure/"),
    ).toBe("/agreements/11111111-2222-3333-4444-555555555555/transaction-structure");
  });

  it("leaves / and paths without a trailing slash alone", () => {
    expect(redirectTarget("/")).toBeNull();
    expect(redirectTarget("/about")).toBeNull();
  });

  it("never builds a Location that a browser reads as another host", () => {
    expect(redirectTarget("/\\evil.com/")).toBeNull();
    expect(redirectTarget("//evil.com/")).toBeNull();
    expect(redirectTarget("/evil.com\r\nSet-Cookie:x/")).toBeNull();
  });

  it("keeps the query string, a relative Location, and real folders", () => {
    expect(body).toMatch(
      /\n[ \t]*if \(!-d \$request_filename\) \{\n[ \t]*return 301 \$path_without_slash\$is_args\$args;\n[ \t]*\}$/,
    );
    expect(body).toMatch(/^[ \t]*absolute_redirect off;$/m);
  });

  // A redirect is not a page, so it needs no X-Robots-Tag.
  it("sends the same headers as location /, apart from X-Robots-Tag and Retry-After", () => {
    const appShellHeaders = addHeaderLines(locationBlock(nginxConf, "location /")).filter(
      (line) => !/^add_header (X-Robots-Tag|Retry-After) /.test(line),
    );
    expect(appShellHeaders.length).toBeGreaterThan(0);
    expect(addHeaderLines(body)).toEqual(appShellHeaders);
  });

  it("comes before every other regex location, so it wins the match", () => {
    const regexLocations = [...nginxConf.matchAll(/^[ \t]*location ~\*? /gm)];
    expect(regexLocations[0].index).toBe(match.index);
  });
});
