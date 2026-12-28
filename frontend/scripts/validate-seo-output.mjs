import fs from "node:fs";
import path from "node:path";
import { PRERENDER_ROUTES, SITEMAP_ROUTES } from "../shared/route-manifest.mjs";
import { PUBLIC_ORIGIN } from "./public-origin.mjs";

const spaDir = path.resolve("dist/spa");
const prerenderDir = path.join(spaDir, "prerender");
const shellHtml = fs.readFileSync(path.join(spaDir, "index.html"), "utf-8");
const failures = [];

assert(shellHtml.includes("<!-- SEO:BEGIN -->") && shellHtml.includes("<!-- SEO:END -->"),
  "dist/spa/index.html is missing SEO block markers.");
assert(shellHtml.includes('name="robots" content="noindex,follow"') && !shellHtml.includes('rel="canonical"'),
  "The runtime shell should be noindex without a shared canonical URL.");
const sitemap = fs.readFileSync(path.join(spaDir, "sitemap.xml"), "utf-8");
const locations = [...sitemap.matchAll(/<loc>(.*?)<\/loc>/g)].map((match) => match[1]);
assert(locations.length === SITEMAP_ROUTES.length, "Unexpected number of URLs in the sitemap.");
for (const route of SITEMAP_ROUTES) {
  assert(route.indexable && locations.includes(PUBLIC_ORIGIN + route.pathname),
    `Invalid or missing sitemap URL for ${route.pathname}.`);
}

for (const route of PRERENDER_ROUTES) {
  const filePath = path.join(prerenderDir, route.prerenderFilename);
  if (!fs.existsSync(filePath)) {
    failures.push(`Missing prerendered file for ${route.pathname}: ${route.prerenderFilename}`);
    continue;
  }

  const html = fs.readFileSync(filePath, "utf-8");
  assert(html.includes(`rel="canonical" href="${PUBLIC_ORIGIN}${route.pathname}"`),
    `Wrong canonical URL for ${route.pathname}.`);
  assert(html.includes(`name="robots" content="${route.robots}"`), `Wrong robots policy for ${route.pathname}.`);
  const json = html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)?.[1];
  if (json) {
    const ids = JSON.parse(json)["@graph"].map((node) => node["@id"]);
    assert(ids.every(Boolean) && new Set(ids).size === ids.length, `Invalid JSON-LD IDs for ${route.pathname}.`);
  }
  assert(!html.includes('<div id="root"></div>'), `${route.pathname} prerendered output has an empty root.`);
  assert(!html.includes('data-msg="'), `${route.pathname} prerendered output contains a React server-render error marker.`);
  assert(!html.includes("<!--$!-->"), `${route.pathname} prerendered output contains a React error suspense marker.`);
  assert(countMatches(html, /<link rel="canonical" /g) === 1, `${route.pathname} should have exactly one canonical tag.`);
  assert(countMatches(html, /<meta name="description" /g) === 1, `${route.pathname} should have exactly one meta description.`);
  assert(
    countMatches(html, /<script type="application\/ld\+json">/g) === 1,
    `${route.pathname} should have exactly one JSON-LD script.`,
  );
  assert(html.includes(`<title>${escapeRegExpText(route.title)}</title>`) || html.includes(`<title>${route.title}</title>`),
    `${route.pathname} prerendered output is missing the route title.`);
}

if (failures.length > 0) {
  console.error("SEO validation failed:");
  for (const failure of failures) {
    console.error(`- ${failure}`);
  }
  process.exit(1);
}

console.log(`Validated SEO output for ${PRERENDER_ROUTES.length} prerendered routes.`);

function assert(condition, message) {
  if (!condition) {
    failures.push(message);
  }
}

function countMatches(value, pattern) {
  return [...value.matchAll(pattern)].length;
}

function escapeRegExpText(value) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}
