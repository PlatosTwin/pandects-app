// Docusaurus only checks links in its own pages. Check the published text
// against actual build output so a changed API slug cannot silently drift.
const fs = require("node:fs");
const path = require("node:path");
const { docsSiteUrl } = require("../../branding/links.json");

const root = path.join(__dirname, "..", "build");
const docsOrigin = new URL(docsSiteUrl).origin;
const targets = new Set();
for (const file of ["llms.txt", "llms-full.txt"]) {
  const text = fs.readFileSync(path.join(root, file), "utf8");
  for (const [, link] of text.matchAll(/\]\((https?:\/\/[^\s)]+)\)/g)) {
    const url = new URL(link);
    if (url.origin === docsOrigin) targets.add(url.pathname);
  }
}

if (!targets.has("/openapi.yaml")) throw new Error("Missing OpenAPI link in the text reference");
for (const target of targets) {
  const filename = target.startsWith("/docs/") ? `${target}.html` : target;
  if (!fs.statSync(path.join(root, filename), { throwIfNoEntry: false })?.isFile()) {
    throw new Error(`Missing documentation target in the text reference: ${target}`);
  }
}
console.log(`Checked ${targets.size} links from the plain-text documentation.`);
