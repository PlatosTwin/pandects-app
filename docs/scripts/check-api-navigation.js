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
  const reference = links.find(link => link[location] && link.label === "API reference");
  assert.equal(reference?.href, entry, `API reference in the ${location}`);
}

// Tag pages are lists of links. Every other page belongs in the sitemap.
const docsRoot = path.join(__dirname, "..");
const sitemap = fs.readFileSync(path.join(docsRoot, "build/sitemap.xml"), "utf8");
const apiPages = fs.readdirSync(path.join(docsRoot, "docs/pandects"));
const pageName = (file) => `/docs/pandects/${file.split(".")[0]}`;
const tagPages = apiPages.filter((file) => file.endsWith(".tag.mdx")).map(pageName);
const endpointPages = apiPages.filter((file) => file.endsWith(".api.mdx")).map(pageName);
assert.ok(tagPages.length > 0 && endpointPages.length > 0, "Generated API pages");
for (const page of tagPages) {
  const built = fs.readFileSync(path.join(docsRoot, "build", `${page}.html`), "utf8");
  assert.match(built, /<meta[^>]*name="robots"[^>]*content="noindex,follow"/, `${page} is not noindex`);
  assert.ok(!sitemap.includes(`${page}</loc>`), `${page} is in the sitemap`);
}
for (const page of endpointPages) {
  assert.ok(sitemap.includes(`${page}</loc>`), `${page} is missing from the sitemap`);
  const built = fs.readFileSync(path.join(docsRoot, "build", `${page}.html`), "utf8");
  const description = built.match(/<meta[^>]*name="description"[^>]*content="([^"]*)"/)?.[1];
  assert.ok(description && description.length <= 200 && !description.includes("`"),
    `${page} needs a short meta description without Markdown`);
}
