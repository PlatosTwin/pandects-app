import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

// nginx sends the Cache-Control header of scripts, styles, images and fonts
// from a map on the status code and the path. This spec runs that map the
// way nginx does.

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const nginxConf = fs.readFileSync(path.join(frontendRoot, "nginx.conf"), "utf8");

const ONE_YEAR = "public, max-age=31536000, immutable";

function parseCacheMap(text) {
  const block = text.match(/^map "\$status \$uri" \$asset_cache_control \{\n([\s\S]*?)\n\}$/m);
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
    entries.push({ pattern: new RegExp(entry[1]), value: entry[2] });
  }
  return { entries, fallback };
}

const cacheMap = parseCacheMap(nginxConf);

// nginx checks regex entries in file order and takes the first match.
function cacheControl(status, uri) {
  const hit = cacheMap.entries.find((entry) => entry.pattern.test(`${status} ${uri}`));
  return hit ? hit.value : cacheMap.fallback;
}

function assetLocationBlock() {
  const start = nginxConf.indexOf("\n  location ~* \\.(js|css|");
  return nginxConf.slice(start, nginxConf.indexOf("\n  }\n", start));
}

describe("nginx.conf asset caching", () => {
  it("takes the header from the map and from nothing else", () => {
    const block = assetLocationBlock();
    expect(cacheMap).not.toBeNull();
    expect(block.match(/Cache-Control/g)).toHaveLength(1);
    expect(block).toContain("add_header Cache-Control $asset_cache_control always;");
    // `expires` would add a second Cache-Control header.
    expect(block).not.toMatch(/^\s*expires\s/m);
  });

  it("keeps hashed files and fonts for a year", () => {
    for (const status of [200, 206, 304]) {
      for (const uri of [
        "/assets/js/index-Ab12Cd34.js",
        "/assets/css/index-Ab12Cd34.css",
        "/assets/logo-Ab12Cd34.png",
        "/fonts/inter-latin-wght-normal.woff2",
      ]) {
        expect(cacheControl(status, uri), `${status} ${uri}`).toBe(ONE_YEAR);
      }
    }
  });

  it("never stores an error", () => {
    for (const status of [400, 403, 404, 405, 416, 500, 502, 503]) {
      for (const uri of ["/assets/js/index-Ab12Cd34.js", "/og.jpg", "/fonts/gone.woff2"]) {
        expect(cacheControl(status, uri), `${status} ${uri}`).toBe("no-store");
      }
    }
  });

  it("checks an image with a fixed name again after an hour", () => {
    const images = fs
      .readdirSync(path.join(frontendRoot, "public"))
      .filter((name) => /\.(?:png|jpe?g|gif|svg|ico|webp)$/.test(name));
    expect(images).toContain("og.jpg");
    for (const name of images) {
      expect(cacheControl(200, `/${name}`), name).toBe("public, max-age=3600, must-revalidate");
    }
  });
});
