const fs = require("node:fs");
const path = require("node:path");

// agreements_search has its own tag entry with a description, which causes
// docusaurus-plugin-openapi-docs to generate a tag page. That page uses
// useCurrentSidebarCategory(), which fails when the doc is a hidden sidebar
// item rather than a real category link. Fix: repoint the generated sidebar
// link directly at the endpoint doc so the tag.mdx is never referenced, then
// delete the orphan tag page.
const sidebarPath = path.join(__dirname, "..", "docs/pandects/sidebar.ts");
if (fs.existsSync(sidebarPath)) {
  const original = fs.readFileSync(sidebarPath, "utf8");
  const patched = original.replace(
    /id:\s*"pandects\/agreements-search"/g,
    'id: "pandects/search-agreements"',
  );
  if (patched !== original) fs.writeFileSync(sidebarPath, patched);
}

const tagMdxPath = path.join(__dirname, "..", "docs/pandects/agreements-search.tag.mdx");
if (fs.existsSync(tagMdxPath)) fs.unlinkSync(tagMdxPath);

// Each tag page is only a list of links to its endpoints. The endpoint pages
// hold the content, so keep the lists out of search results. Docusaurus also
// leaves a noindex page out of the sitemap.
const apiDir = path.join(__dirname, "..", "docs/pandects");
const noindex = '<head><meta name="robots" content="noindex,follow" /></head>';
for (const file of fs.readdirSync(apiDir).filter((name) => name.endsWith(".tag.mdx"))) {
  const page = path.join(apiDir, file);
  const original = fs.readFileSync(page, "utf8");
  if (original.includes(noindex)) continue;
  fs.writeFileSync(page, original.replace(/^---\n[\s\S]*?\n---\n/, (frontMatter) => `${frontMatter}\n${noindex}\n`));
}
