import fs from "node:fs";
import path from "node:path";
import { SITEMAP_ROUTES } from "../shared/route-manifest.mjs";
import { PUBLIC_ORIGIN } from "./public-origin.mjs";
import dumps from "./published-dumps.json" with { type: "json" };

// Pages built from the dataset change with each release. The others get no
// date, because a build date would claim a change that did not happen.
const releaseDate = dumps[0].timestamp.slice(7, 17);

const urls = SITEMAP_ROUTES
  .map((route) => {
    const loc = route.pathname === "/" ? `${PUBLIC_ORIGIN}/` : `${PUBLIC_ORIGIN}${route.pathname}`;
    return [
      "  <url>",
      `    <loc>${escapeXml(loc)}</loc>`,
      ...(route.releaseData ? [`    <lastmod>${releaseDate}</lastmod>`] : []),
      `    <changefreq>${route.changefreq}</changefreq>`,
      `    <priority>${route.priority}</priority>`,
      "  </url>",
    ].join("\n");
  })
  .join("\n");

const xml = [
  '<?xml version="1.0" encoding="UTF-8"?>',
  '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
  urls,
  "</urlset>",
  "",
].join("\n");

const outPath = path.resolve("dist/spa/sitemap.xml");
fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, xml, "utf-8");

function escapeXml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}
