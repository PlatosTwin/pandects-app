import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { PRERENDER_ROUTES } from "../shared/route-manifest.mjs";

// nginx.conf serves each prerendered page through an exact-match location.
// A prerendered route without one falls through to `location /` and gets the
// plain index.html, with the home page's title and canonical link.

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const nginxConf = fs.readFileSync(path.join(frontendRoot, "nginx.conf"), "utf8");

// Matches `location = /path {` at the start of a line up to the block's
// try_files line, so it reads both the one-line blocks and the multi-line
// `location = /` block, and skips commented-out lines.
const PRERENDER_LOCATION =
  /^[ \t]*location = (\/[^\s{]*) \{[^}]*?try_files \/prerender\/([^\s;]+) \/index\.html;/gm;

function nginxPrerenderLocations(text) {
  return Object.fromEntries(
    [...text.matchAll(PRERENDER_LOCATION)].map((match) => [match[1], match[2]]),
  );
}

describe("nginx.conf prerender locations", () => {
  it("serves every prerendered route from its prerendered file, and nothing else", () => {
    const expected = Object.fromEntries(
      PRERENDER_ROUTES.map((route) => [route.pathname, route.prerenderFilename]),
    );
    expect(nginxPrerenderLocations(nginxConf)).toEqual(expected);
  });

  it("reads one-line and multi-line location blocks", () => {
    const text = `location = / {
    add_header Cache-Control "no-cache" always;
    try_files /prerender/index.html /index.html;
  }
  location = /license/data { try_files /prerender/license-data.html /index.html; }
  location / { try_files $uri $uri/ /index.html; }`;
    expect(nginxPrerenderLocations(text)).toEqual({
      "/": "index.html",
      "/license/data": "license-data.html",
    });
  });

  it("does not count a commented-out location", () => {
    const text = `  # location = /feedback { try_files /prerender/feedback.html /index.html; }
  location = /support { try_files /prerender/support.html /index.html; }`;
    expect(nginxPrerenderLocations(text)).toEqual({ "/support": "support.html" });
  });
});
