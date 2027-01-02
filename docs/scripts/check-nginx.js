const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const config = fs.readFileSync(path.join(__dirname, "../nginx.conf"), "utf8").replace(/#.*$/gm, "");
const [server, ...locations] = config.split(/^\s*location\s+/m);

// A location with its own add_header loses the server's entire header set.
for (const location of locations) {
  assert.doesNotMatch(location, /\badd_header\s/, "Keep docs headers at server level");
}

const headers = new Map();
for (const [, name, value] of server.matchAll(/^\s*add_header\s+(\S+)\s+"([^"]+)"\s+always;/gm)) {
  headers.set(name, value);
}
assert.equal(headers.get("Strict-Transport-Security"), "max-age=15552000; includeSubDomains");
assert.equal(headers.get("X-Frame-Options"), "DENY");
assert.equal(headers.get("X-Content-Type-Options"), "nosniff");
assert.equal(headers.get("Referrer-Policy"), "strict-origin-when-cross-origin");
assert.equal(
  headers.get("Permissions-Policy"),
  "camera=(), microphone=(), geolocation=(), payment=(), usb=(), bluetooth=()",
);

assert.ok(headers.has("Content-Security-Policy"), "Missing docs Content-Security-Policy");
const policy = headers.get("Content-Security-Policy").split(/;\s*/);
for (const directive of ["base-uri 'self'", "object-src 'none'", "frame-ancestors 'none'"]) {
  assert.ok(policy.includes(directive), `Missing docs CSP directive: ${directive}`);
}

// The text reference (llms.txt, the Markdown files and the OpenAPI copy) must
// arrive as UTF-8 text. The stock mime.types has no Markdown or YAML entry.
assert.match(config, /^types \{[^}]*\btext\/markdown md;/m, "Missing Markdown type");
assert.match(config, /^types \{[^}]*\bapplication\/yaml yaml;/m, "Missing YAML type");
assert.match(server, /^\s*charset utf-8;/m, "Missing UTF-8 charset");
const charsetTypes = server.match(/^\s*charset_types ([^;]+);/m)?.[1].split(/\s+/) ?? [];
for (const type of ["text/plain", "text/markdown", "application/yaml"]) {
  assert.ok(charsetTypes.includes(type), `No charset for ${type}`);
}

// The text copies of the guides stay out of search results. The guides
// themselves, robots.txt and the sitemap carry no such header.
const robotsMap = config.match(/^map \$uri \$text_copy_x_robots_tag \{([^}]*)\}/m)?.[1] ?? "";
const robotsRules = robotsMap.trim().split("\n").map((line) => {
  // Fail on any form this check cannot read, so that no rule goes unchecked.
  const rule = line.trim().match(/^(default|~\^\S+|\/\S+) (noindex|"");$/);
  assert.ok(rule, `Unexpected robots map line: ${line}`);
  return rule.slice(1);
});
assert.deepEqual(robotsRules.at(-1), ["default", '""']);
assert.match(server, /^\s*add_header X-Robots-Tag \$text_copy_x_robots_tag;/m);
const robotsTag = (uri) =>
  robotsRules.slice(0, -1)
    .find(([key]) => (key.startsWith("~") ? new RegExp(key.slice(1)).test(uri) : key === uri))?.[1] ?? "";
for (const uri of ["/llms.txt", "/llms-full.txt", "/llms/guides/intro.md", "/llms/pandects/listSections.md", "/openapi.yaml"]) {
  assert.equal(robotsTag(uri), "noindex", `Text copy without noindex: ${uri}`);
}
for (const uri of ["/docs/intro.html", "/docs/mcp/using.html", "/robots.txt", "/sitemap.xml", "/img/pandects-logo-256.png"]) {
  assert.equal(robotsTag(uri), "", `Unexpected noindex: ${uri}`);
}

// Only files with a content hash in the name may be cached for a year.
assert.match(
  config,
  /^map \$uri \$asset_expires \{\s*~\^\/assets\/ 1y;\s*default 1h;\s*\}/m,
  "Cache only /assets/ files for a year",
);
for (const [, value] of config.matchAll(/^\s*expires (\S+);/gm)) {
  assert.equal(value, "$asset_expires");
}
// Without `always`, a missing asset carries no Cache-Control header.
assert.match(server, /^\s*add_header Cache-Control \$asset_cache_control;/m);
