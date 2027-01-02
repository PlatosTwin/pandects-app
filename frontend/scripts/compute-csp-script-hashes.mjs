// Computes SHA-256 hashes of every inline JavaScript <script> the SPA serves,
// so CSP can drop 'unsafe-inline' from script-src.
//
// Input (no Vite build required): frontend/index.html (theme init and gtag
// bootstrap). The prerendered pages add only JSON-LD blocks, which are data:
// browsers never run them, so CSP does not check them and they need no hash.
//
// Output:
//   frontend/shared/csp-script-hashes.generated.json — checked in so reviewers
//   see hash changes; consumed by validate-csp.mjs and (by hand) by nginx.conf
//   at deploy time.
//
// With --check, writes nothing and exits 1 when the checked-in file is out of
// date (used by `npm run validate:csp`).

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";


const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const check = process.argv.includes("--check");

const repoRoot = path.resolve(__dirname, "..");
const indexHtmlPath = path.join(repoRoot, "index.html");
const outputPath = path.join(repoRoot, "shared", "csp-script-hashes.generated.json");

// CSP hashes everything between <script ...> and </script> byte-for-byte. Inline
// <script> elements are those without a `src=` attribute.
const INLINE_SCRIPT_RE = /<script(?![^>]*\bsrc=)([^>]*)>([\s\S]*?)<\/script>/g;

function sha256Base64(content) {
  return crypto.createHash("sha256").update(content, "utf8").digest("base64");
}

function inlineScriptHashes(html) {
  const hashes = [];
  for (const match of html.matchAll(INLINE_SCRIPT_RE)) {
    const body = match[2];
    hashes.push({
      attrs: match[1].trim(),
      body,
      hash: `sha256-${sha256Base64(body)}`,
    });
  }
  return hashes;
}

function isJsonLd(attrs) {
  return /type=["']application\/ld\+json["']/.test(attrs);
}

const indexHtml = fs.readFileSync(indexHtmlPath, "utf8");

const baseInline = inlineScriptHashes(indexHtml);
const byScript = {};
const hashSet = new Set();

for (const { attrs, body, hash } of baseInline) {
  if (isJsonLd(attrs)) continue;
  // index.html carries two plain inline scripts; label them by content so the
  // manifest stays diffable.
  const key = body.includes("dataLayer") ? "gtag-bootstrap" : "theme-init";
  byScript[key] = hash;
  hashSet.add(hash);
}

const manifest = {
  hashes: Array.from(hashSet).sort(),
  byScript,
};

const serialized = `${JSON.stringify(manifest, null, 2)}\n`;
const previous = fs.existsSync(outputPath) ? fs.readFileSync(outputPath, "utf8") : null;

if (previous === serialized) {
  process.stdout.write(`CSP script hashes unchanged (${manifest.hashes.length} entries).\n`);
} else if (check) {
  process.stderr.write(
    `${path.relative(repoRoot, outputPath)} is out of date. Run \`npm run compute:csp\`, then update nginx.conf.\n`,
  );
  process.exit(1);
} else {
  fs.writeFileSync(outputPath, serialized, "utf8");
  process.stdout.write(`Wrote ${manifest.hashes.length} CSP script hashes to ${path.relative(repoRoot, outputPath)}\n`);
  for (const hash of manifest.hashes) {
    process.stdout.write(`  '${hash}'\n`);
  }
}
