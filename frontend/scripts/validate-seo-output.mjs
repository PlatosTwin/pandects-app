import fs from "node:fs";
import path from "node:path";
import { loadEnv } from "vite";
import { parse } from "yaml";
import index from "../client/data/agreement-index.json" with { type: "json" };
import trends from "../client/data/ownership.json" with { type: "json" };
import leaders from "../client/data/leaderboards.json" with { type: "json" };
import taxonomy from "../client/data/taxonomy.json" with { type: "json" };
import { PRERENDER_ROUTES, SITEMAP_ROUTES } from "../shared/route-manifest.mjs";
import { OG_IMAGE_PATH } from "../shared/seo-helpers.mjs";
import { PUBLIC_ORIGIN } from "./public-origin.mjs";

const spaDir = path.resolve("dist/spa");
const prerenderDir = path.join(spaDir, "prerender");
const shellHtml = fs.readFileSync(path.join(spaDir, "index.html"), "utf-8");
const manifest = JSON.parse(fs.readFileSync(path.join(spaDir, ".vite/manifest.json"), "utf8"));
const surfaces = fs.readFileSync(new URL("../../branding/surfaces.css", import.meta.url), "utf8").trim();
const failures = [];
const env = loadEnv("production", process.cwd(), "VITE_");
const apiBase = env.VITE_API_BASE_URL?.trim().replace(/\/+$/, "") || "https://api.pandects.org";
const dumps = JSON.parse(fs.readFileSync(new URL("./published-dumps.json", import.meta.url), "utf8"));
const { releases } = parse(fs.readFileSync(new URL("../../bulk/changelog/changelog.yml", import.meta.url), "utf8"));
const figures = new Map([
  ["/agreement-index", index], ["/trends-analyses", trends], ["/leaderboards", leaders],
]);

assert(shellHtml.includes("<!-- SEO:BEGIN -->") && shellHtml.includes("<!-- SEO:END -->"),
  "dist/spa/index.html is missing SEO block markers.");
assert(shellHtml.includes('name="robots" content="noindex,follow"') && !shellHtml.includes('rel="canonical"'),
  "The runtime shell should be noindex without a shared canonical URL.");
assert(countMatches(shellHtml, /<meta name="description" /g) === 1 && shellHtml.includes('property="og:title"')
  && shellHtml.includes(`property="og:image" content="${PUBLIC_ORIGIN}${OG_IMAGE_PATH}"`)
  && shellHtml.includes('name="twitter:card"') && !shellHtml.includes('property="og:url"'),
  "The runtime shell needs a site-wide link preview that names no address.");
assert(shellHtml.includes(surfaces), "The runtime shell is missing first-paint surface styles.");
// API calls send cookies, and a connection opened without them is not reused.
assert(countMatches(shellHtml, /<link rel="preconnect" href="https:\/\/api\.pandects\.org"/g) === 1
  && shellHtml.includes('<link rel="preconnect" href="https://api.pandects.org" crossorigin="use-credentials">'),
  "The API preconnect must use credentials.");
// The initial Latin face must be available in one blocking stylesheet, with
// no follow-up font request or dependency on successful client hydration.
const brand = shellHtml.match(/<link rel="stylesheet"[^>]*href="(\/assets\/css\/brand-[\w-]+\.css)"/)?.[1];
const brandCss = brand ? fs.readFileSync(path.join(spaDir, brand), "utf8") : "";
const latin = fs.readFileSync("client/fonts/geist-latin.woff2").toString("base64");
const logo = fs.readFileSync("assets/logo-128.webp").toString("base64");
assert(brandCss.includes(`data:image/webp;base64,${logo}`) && logo.length < 6_000,
  "Missing or oversized first-paint navigation logo.");
assert(brandCss.includes(`data:font/woff2;base64,${latin}`) && Buffer.byteLength(brandCss) - logo.length < 42_000,
  "Missing or oversized first-paint Geist stylesheet.");
const sitemap = fs.readFileSync(path.join(spaDir, "sitemap.xml"), "utf-8");
const locations = [...sitemap.matchAll(/<loc>(.*?)<\/loc>/g)].map((match) => match[1]);
assert(locations.length === SITEMAP_ROUTES.length, "Unexpected number of URLs in the sitemap.");
for (const route of SITEMAP_ROUTES) {
  assert(route.indexable && locations.includes(PUBLIC_ORIGIN + route.pathname),
    `Invalid or missing sitemap URL for ${route.pathname}.`);
}

// Listed here apart from the manifest, so that a wrong flag there fails.
const releasePages = ["/", "/about", "/agreement-index", "/bulk-data", "/leaderboards", "/trends-analyses"];
const [, releaseDate] = dumps[0].timestamp.match(/^public_(\d{4}-\d{2}-\d{2})_/);
for (const entry of sitemap.match(/<url>[\s\S]*?<\/url>/g) ?? []) {
  const loc = entry.match(/<loc>(.*?)<\/loc>/)[1];
  const lastmod = entry.match(/<lastmod>(.*?)<\/lastmod>/)?.[1];
  const dated = releasePages.some((pathname) => PUBLIC_ORIGIN + pathname === loc);
  assert(lastmod === (dated ? releaseDate : undefined), `Wrong sitemap date for ${loc}.`);
}
const titles = PRERENDER_ROUTES.filter((route) => route.indexable).map((route) => route.title);
assert(new Set(titles).size === titles.length, "Two indexable pages share a title.");

for (const route of PRERENDER_ROUTES) {
  const filePath = path.join(prerenderDir, route.prerenderFilename);
  if (!fs.existsSync(filePath)) {
    failures.push(`Missing prerendered file for ${route.pathname}: ${route.prerenderFilename}`);
    continue;
  }

  const html = fs.readFileSync(filePath, "utf-8");
  assert(html.includes(surfaces), `Missing first-paint surface styles on ${route.pathname}.`);
  const header = html.match(/<header\b[\s\S]*?<\/header>/)?.[0] ?? "";
  assert(header.includes("nav-logo") && !header.includes("animate-pulse") && ["Data", "Explore", "Docs", "About", "Search", "Sign in"]
    .every(label => header.includes(`>${label}<`)), `Incomplete initial navigation on ${route.pathname}.`);
  if (apiBase === "https://api.pandects.org") {
    const main = html.match(/<main\b[^>]*>([\s\S]*?)<\/main>/)?.[1] ?? "";
    const snapshot = figures.get(route.pathname);
    if (snapshot) {
      assert(snapshot.sha256 === dumps[0].sha256,
        `Stale data for ${route.pathname}. Run npm run capture:insights against the new release.`);
      const tables = main.match(/<table\b[\s\S]*?<\/table>/g) ?? [];
      const rows = table => countMatches(table, /<tr\b/g);
      const count = n => n.toLocaleString("en-US");
      assert(!main.includes('aria-busy="true"'), `Unresolved data on ${route.pathname}.`);
      if (route.pathname === "/agreement-index") {
        const { agreement_index_summary } = releases[0].stats.row_counts;
        const totals = main.match(/<dl\b[\s\S]*?<\/dl>/)?.[0] ?? "";
        assert(totals.includes(count(agreement_index_summary)) && totals.includes(count(index.summary.sections)),
          "Missing Agreement Index totals.");
        const years = new Set(index.dealTypes.years.map(row => row.year));
        assert(tables.filter(table => rows(table) >= years.size + 1).length >= 2,
          "Missing annual Agreement Index tables.");
      }
      if (route.pathname === "/trends-analyses") {
        const mix = trends.ownership.mix_by_year;
        assert(tables.some(table => rows(table) === mix.length + 1 && mix.every(row =>
          table.includes(`>${row.year}</th>`) && table.includes(`>${count(row.public_deal_count)}</td>`)
            && table.includes(`>${count(row.private_deal_count)}</td>`))), "Missing annual target counts.");
      }
      if (route.pathname === "/leaderboards") {
        for (const [i, side] of [leaders.buy_side, leaders.sell_side].entries()) {
          const table = tables[i] ?? "";
          assert(rows(table) === side.top_by_count.length + 1 && side.top_by_count.every(row =>
            table.includes(escapeHtmlText(row.counsel)) && table.includes(`>${count(row.deal_count)}</td>`)),
            "Missing all-time counsel rankings.");
        }
      }
    }
    if (route.pathname === "/") {
      // The slider counts filings through a year. The Agreement Index above
      // checks the full published count, which can include undated filings.
      const dated = index.dealTypes.years.reduce((sum, row) => sum + row.count, 0);
      const total = dated.toLocaleString("en-US");
      const yearCount = new Set(index.dealTypes.years.map(row => row.year)).size;
      assert(main.includes(`class="landing-count">${total}<`)
        && !main.includes('aria-busy="true"') && !main.includes("landing-placeholder"),
        "The homepage must render the dated agreement count and chart before JavaScript loads.");
      assert(countMatches(main, /data-selected="/g) === yearCount
        && countMatches(main, /type="range"/g) === 2,
        "Missing filing years or coverage controls on the homepage.");
      assert(main.includes('id="example"') && main.includes("Expenses and Termination Fees")
        && !main.includes("example-loading"), "Missing prerendered example agreement on the homepage.");
      for (const release of releases.slice(0, 3)) {
        const manifest = `https://bulk.pandects.org/${release.dump_key}.manifest.json`;
        assert(main.includes(`href="${manifest}"`), `Missing ${release.version} manifest on the homepage.`);
      }
    }
    if (route.pathname === "/taxonomy") {
      assert(taxonomy.sha256 === dumps[0].sha256,
        "Stale data for /taxonomy. Run npm run capture:insights against the new release.");
      assert(["Conditions to Closing", "No Material Adverse Effect Condition"].every(label => main.includes(`>${label}<`)),
        "Missing clause types on Taxonomy.");
    }
    if (route.pathname === "/about") {
      const { processed_agreements, sections, pages } = index.summary;
      assert(!main.includes("animate-pulse") && [processed_agreements, sections, pages]
        .every(value => main.includes(value.toLocaleString("en-US"))), "Missing initial About figures.");
    }
    if (route.pathname === "/bulk-data") {
      const sample = main.match(/href="(\/sample\/[a-z0-9-]+\.csv)"/)?.[1];
      assert(sample && fs.existsSync(path.join(spaDir, sample)), "Missing Bulk Data sample download.");
      for (const dump of dumps) {
        const sql = `https://bulk.pandects.org/dumps/${dump.timestamp}.sql.gz`;
        assert(main.includes(`href="${sql}.manifest.json"`), `Missing ${dump.timestamp} manifest on Bulk Data.`);
        assert(main.includes(`href="${sql}"`) && main.includes(dump.sha256),
          `Missing SQL or checksum for ${dump.timestamp} on Bulk Data.`);
      }
      assert(main.includes(`curl -fLO https://bulk.pandects.org/dumps/${dumps[0].timestamp}.sql.gz`)
        && main.includes("shasum -a 256 -c -") && main.includes("sha256sum -c -"),
        "Missing platform download and verification commands on Bulk Data.");
    }
  }
  assert(html.includes(`rel="canonical" href="${PUBLIC_ORIGIN}${route.pathname}"`),
    `Wrong canonical URL for ${route.pathname}.`);
  assert(html.includes(`name="robots" content="${route.robots}"`), `Wrong robots policy for ${route.pathname}.`);
  const json = html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)?.[1];
  if (json) {
    const ids = JSON.parse(json)["@graph"].map((node) => node["@id"]);
    const dataset = JSON.parse(json)["@graph"].find((node) => node["@type"] === "Dataset");
    assert(Boolean(dataset) === (route.pathname === "/bulk-data"), `Wrong dataset markup on ${route.pathname}.`);
    if (dataset) {
      const example = html.match(/href="(\/sample\/[a-z0-9-]+\.csv)"/)?.[1];
      assert(dataset.version === releases[0].version && dataset.dateModified === releaseDate
        && dataset.temporalCoverage === "2000/.." && dataset.isAccessibleForFree
        && dataset.license === `${PUBLIC_ORIGIN}/license/data`
        && JSON.parse(json)["@graph"].some((node) => node.mainEntity?.["@id"] === dataset["@id"])
        && dataset.description.includes(index.summary.processed_agreements.toLocaleString("en-US")),
        "Wrong dataset release facts on Bulk Data.");
      const files = dataset.distribution.map((file) => file.contentUrl);
      assert(files.join() === [`https://bulk.pandects.org/dumps/${dumps[0].timestamp}.sql.gz`, PUBLIC_ORIGIN + example].join(),
        "Wrong dataset files on Bulk Data.");
    }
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
  assert(html.includes(`<title>${escapeHtmlText(route.title)}</title>`) || html.includes(`<title>${route.title}</title>`),
    `${route.pathname} prerendered output is missing the route title.`);
}

for (const file of ["agreement.html", "agreement-year.html"]) {
  const agreementShell = fs.readFileSync(path.join(prerenderDir, file), "utf-8");
  assert(countMatches(agreementShell, /<div id="served-page"><\/div>/g) === 1, "nginx cannot fill the agreement page shell.");
  assert(agreementShell.includes("<!-- SEO:BEGIN -->") && agreementShell.includes('content="noindex,follow"') && !agreementShell.includes('rel="canonical"'),
    "The empty agreement page shell must stay out of search results.");
  const shellStyles = [...agreementShell.matchAll(/<link rel="stylesheet"[^>]*href="(\/assets\/[^"]+)"/g)]
    .map((match) => fs.readFileSync(path.join(spaDir, match[1]), "utf8"));
  assert(shellStyles.some((css) => css.includes(".agreement-page")), "The agreement page shell is missing its styles.");
}

// Search and the agreement shell preload their page. The year shell must not preload the reader.
const preloads = (file) => [...fs.readFileSync(path.join(prerenderDir, file), "utf-8")
  .matchAll(/<link rel="modulepreload"[^>]*href="\/([^"]+)"/g)].map((match) => match[1]);
const searchFile = PRERENDER_ROUTES.find((route) => route.pathname === "/search").prerenderFilename;
for (const [file, page] of [["agreement.html", "Agreement"], [searchFile, "Search"]]) {
  assert(preloads(file).includes(manifest[`client/pages/${page}.tsx`].file), `${file} does not preload the ${page} page.`);
  assert(preloads(file).every((script) => fs.existsSync(path.join(spaDir, script))), `${file} preloads a missing file.`);
}
assert(!preloads("agreement-year.html").includes(manifest["client/pages/Agreement.tsx"].file),
  "The year page shell must not preload the reader.");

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

function escapeHtmlText(value) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#x27;");
}
