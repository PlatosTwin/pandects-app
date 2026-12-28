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
