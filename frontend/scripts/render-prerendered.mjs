import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildSeoPage, injectSeoDocument, injectShellSeo } from "../shared/seo-helpers.mjs";
import { PRERENDER_ROUTES } from "../shared/route-manifest.mjs";
import { withDataset } from "./dataset-markup.mjs";
import { PUBLIC_ORIGIN } from "./public-origin.mjs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const prerenderBundlePath = path.resolve(__dirname, "../dist/prerender/prerender.mjs");
const { renderAgreementShell, renderPage } = await import(pathToFileURL(prerenderBundlePath).href);

const spaDir = path.resolve(__dirname, "../dist/spa");
const indexHtmlPath = path.join(spaDir, "index.html");
const indexHtml = injectShellSeo(fs.readFileSync(indexHtmlPath, "utf-8"), PUBLIC_ORIGIN);
fs.writeFileSync(indexHtmlPath, indexHtml, "utf-8");
const manifest = JSON.parse(fs.readFileSync(path.join(spaDir, ".vite/manifest.json"), "utf8"));

// Include route styles in the first paint, including styles shared by the
// split introductions.
const styledPages = {
  "/": "Landing",
  "/agreements": "AgreementYear",
  "/bulk-data": "BulkData",
  "/feedback": "Feedback",
  "/support": "Support",
};
// These pages also start to load their JavaScript with the HTML, so that it
// and the data request behind it are ready sooner.
const preloadedPages = {
  "/": "Landing",
  "/search": "Search",
};

/** The files of a page's chunk and of what it imports, without the entry's. */
function pageFiles(page) {
  const chunks = new Set();
  const styles = new Set();
  function visit(key) {
    if (key === "index.html" || chunks.has(key)) return;
    chunks.add(key);
    const chunk = manifest[key];
    for (const dependency of chunk.imports ?? []) visit(dependency);
    for (const file of chunk.css ?? []) styles.add(file);
  }
  visit(`client/pages/${page}.tsx`);
  return { styles, scripts: Array.from(chunks, (key) => manifest[key].file) };
}

function pageTemplate(pathname, preloaded = preloadedPages[pathname]) {
  const styles = new Set(styledPages[pathname] && pageFiles(styledPages[pathname]).styles);
  // The example agreement is prerendered but its script loads later, so only
  // its styles belong in the first paint.
  if (pathname === "/") {
    for (const file of manifest["client/components/landing/ExampleAgreement.tsx"].css) styles.add(file);
  }
  const hints = Array.from(styles, (file) => `<link rel="stylesheet" crossorigin href="/${file}">`);
  for (const file of preloaded ? pageFiles(preloaded).scripts : []) {
    hints.push(`<link rel="modulepreload" crossorigin href="/${file}">`);
  }
  if (!hints.length) return indexHtml;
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
// Both shells take the year pages' styles. Only the agreement one preloads the reader.
for (const [file, pathname, preloaded] of [
  ["agreement", "/agreements/x", "Agreement"],
  ["agreement-year", "/agreements/year/x"],
]) {
  fs.writeFileSync(
    path.join(outDir, `${file}.html`),
    injectRootHtml(pageTemplate("/agreements", preloaded), renderAgreementShell(pathname)),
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
