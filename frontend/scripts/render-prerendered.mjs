import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildSeoPage, injectSeoDocument } from "../shared/seo-helpers.mjs";
import { PRERENDER_ROUTES } from "../shared/route-manifest.mjs";
import { withDataset } from "./dataset-markup.mjs";
import { PUBLIC_ORIGIN } from "./public-origin.mjs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const prerenderBundlePath = path.resolve(__dirname, "../dist/prerender/prerender.mjs");
const { renderAgreementShell, renderPage } = await import(pathToFileURL(prerenderBundlePath).href);

const spaDir = path.resolve(__dirname, "../dist/spa");
const indexHtmlPath = path.join(spaDir, "index.html");
const indexHtml = fs.readFileSync(indexHtmlPath, "utf-8");
const manifest = JSON.parse(fs.readFileSync(path.join(spaDir, ".vite/manifest.json"), "utf8"));

// Include route styles in the first paint, including styles shared by the
// split introductions. Only the homepage also preloads its JavaScript.
const styledPages = {
  "/": "Landing",
  "/agreements": "AgreementYear",
  "/bulk-data": "BulkData",
  "/feedback": "Feedback",
  "/support": "Support",
};
function pageTemplate(pathname) {
  const page = styledPages[pathname];
  if (!page) return indexHtml;

  const chunks = new Set();
  const styles = new Set();
  function visit(key) {
    if (key === "index.html" || chunks.has(key)) return;
    chunks.add(key);
    const chunk = manifest[key];
    for (const dependency of chunk.imports ?? []) visit(dependency);
    for (const file of chunk.css ?? []) styles.add(file);
  }
  visit(page.includes("/") ? page : `client/pages/${page}.tsx`);
  // The example agreement is prerendered but its script loads later, so only
  // its styles belong in the first paint.
  if (pathname === "/") {
    for (const file of manifest["client/components/landing/ExampleAgreement.tsx"].css) styles.add(file);
  }
  const hints = Array.from(styles, (file) => `<link rel="stylesheet" crossorigin href="/${file}">`);
  if (pathname === "/") {
    for (const key of chunks) {
      hints.push(`<link rel="modulepreload" crossorigin href="/${manifest[key].file}">`);
    }
  }
  return indexHtml.replace("</head>", `${hints.join("\n")}\n</head>`);
}

const outDir = path.join(spaDir, "prerender");
fs.mkdirSync(outDir, { recursive: true });

for (const route of PRERENDER_ROUTES) {
  const rendered = renderPage(route.pathname);
  const template = pageTemplate(route.pathname);
  let seo = buildSeoPage(route.pathname, "", PUBLIC_ORIGIN);
  // The page links to the example file, so the two cannot name different ones.
  if (route.pathname === "/bulk-data") {
    const example = rendered.match(/href="(\/sample\/[^"]+\.csv)"/)?.[1];
    if (!example) throw new Error("No /sample/*.csv link on /bulk-data.");
    seo = withDataset(seo, example);
  }
  const html = injectSeoDocument(injectRootHtml(template, rendered), seo);
  fs.writeFileSync(path.join(outDir, route.prerenderFilename), html, "utf-8");
}

// nginx fills the slot and the head (nginx/pages.ts).
for (const [file, pathname] of [["agreement", "/agreements/x"], ["agreement-year", "/agreements/year/x"]]) {
  fs.writeFileSync(
    path.join(outDir, `${file}.html`),
    injectRootHtml(pageTemplate("/agreements"), renderAgreementShell(pathname)),
    "utf-8",
  );
}

// SSR renders may schedule timers (e.g. React Query GC, retry backoff) that
// keep the Node event loop alive even though the file output is complete.
// Exit explicitly so the build pipeline doesn't stall.
process.exit(0);

function injectRootHtml(html, rendered) {
  const needle = '<div id="root"></div>';
  const replacement = `<div id="root">${rendered}</div>`;
  if (!html.includes(needle)) {
    throw new Error(`Expected ${needle} in dist/spa/index.html`);
  }
  return html.replace(needle, replacement);
}
