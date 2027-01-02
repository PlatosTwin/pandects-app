const fs = require("node:fs");
const path = require("node:path");
const { load } = require("js-yaml");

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

// The front matter's description becomes the page's meta description and link
// preview. The generator copies the whole API description there, Markdown and
// all, so keep its first sentences as plain text.
const DESCRIPTION_LENGTH = 160;

function summarize(markdown) {
  const text = markdown.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/\s+/g, " ").trim();
  const [first, ...rest] = text.split(/(?<=\.) (?=[A-Z`])/).map((sentence) => sentence.replaceAll("`", ""));
  let summary = first;
  for (const sentence of rest) {
    if (`${summary} ${sentence}`.length > DESCRIPTION_LENGTH) break;
    summary = `${summary} ${sentence}`;
  }
  if (summary.length <= DESCRIPTION_LENGTH) return summary;
  const cut = summary.slice(0, DESCRIPTION_LENGTH);
  return `${cut.slice(0, cut.lastIndexOf(" ")).replace(/[,;:]$/, "")}…`;
}

for (const file of fs.readdirSync(apiDir).filter((name) => name.endsWith(".api.mdx"))) {
  const page = path.join(apiDir, file);
  const original = fs.readFileSync(page, "utf8");
  // Functions, because "$" in a replacement string has a meaning.
  fs.writeFileSync(page, original.replace(/^description: .*$/m, (line) =>
    `description: ${JSON.stringify(summarize(load(line).description))}`));
}
