import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildSeoPage, injectSeoDocument } from "../shared/seo-helpers.mjs";
import { PRERENDER_ROUTES } from "../shared/route-manifest.mjs";
import { PUBLIC_ORIGIN } from "./public-origin.mjs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const prerenderBundlePath = path.resolve(__dirname, "../dist/prerender/prerender.mjs");
const { renderPage } = await import(pathToFileURL(prerenderBundlePath).href);

const spaDir = path.resolve(__dirname, "../dist/spa");
const indexHtmlPath = path.join(spaDir, "index.html");
const indexHtml = fs.readFileSync(indexHtmlPath, "utf-8");
const manifest = JSON.parse(fs.readFileSync(path.join(spaDir, ".vite/manifest.json"), "utf8"));

// Start fetching the home route with the entry script, without making other
// pages download it. Only walk static imports, never the other lazy routes.
const homeChunks = new Set();
function preloadHome(key) {
  if (key === "index.html" || homeChunks.has(key)) return;
  homeChunks.add(key);
  for (const dependency of manifest[key].imports ?? []) preloadHome(dependency);
}
preloadHome("client/pages/Landing.tsx");
const hints = Array.from(homeChunks, (key) =>
  `<link rel="modulepreload" crossorigin href="/${manifest[key].file}">`,
).join("\n");
const homeHtml = indexHtml.replace("</head>", `${hints}\n</head>`);

const outDir = path.join(spaDir, "prerender");
fs.mkdirSync(outDir, { recursive: true });

for (const route of PRERENDER_ROUTES) {
  const rendered = renderPage(route.pathname);
  const template = route.pathname === "/" ? homeHtml : indexHtml;
  const html = injectSeoDocument(injectRootHtml(template, rendered), buildSeoPage(route.pathname, "", PUBLIC_ORIGIN));
  fs.writeFileSync(path.join(outDir, route.prerenderFilename), html, "utf-8");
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
