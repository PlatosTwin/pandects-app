const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

// A link to a different valid endpoint passes Docusaurus's broken link check.
const entry = "/docs/pandects/list-agreements";
const html = fs.readFileSync(path.join(__dirname, "..", "build", `${entry}.html`), "utf8");
// Navbar labels are plain text. Sidebar links put the label in a span.
const links = Array.from(html.matchAll(/<a\b([^>]+)>(?:<span\b[^>]*>)?([^<]+)</g), ([, attrs, label]) => ({
  href: attrs.match(/\bhref="([^"]+)"/)?.[1],
  label: label.trim(),
  sidebar: attrs.includes("menu__link"),
  navbar: attrs.includes("navbar__link"),
}));

assert.equal(links.find(link => link.sidebar && link.label.startsWith("/v1/"))?.href, entry, "First API endpoint");
for (const location of ["navbar", "sidebar"]) {
  const reference = links.find(link => link[location] && link.label === "API Reference");
  assert.equal(reference?.href, entry, `API Reference in the ${location}`);
}
