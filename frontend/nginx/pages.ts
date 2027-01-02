/**
 * The agreement pages and sitemaps, which nginx builds at request time. The
 * data is in the image, written once for each release
 * (backend/scripts/export_agreement_pages.py), so a crawler does not wake the
 * API. nginx asks the API only for what is not there, such as a new deal. `vite.config.nginx.ts` bundles this file, and `nginx.conf` names the
 * exported functions.
 *
 * It runs in the QuickJS engine of the nginx JavaScript module: no DOM, no
 * `Intl`, no Node.
 */
import fs from "fs";
import {
  agreementDescription,
  agreementHtml,
  agreementTitle,
  escapeHtml,
  shortParty,
  yearDescription,
  yearHtml,
  yearTitle,
  type AgreementPageData,
  type AgreementYearData,
} from "@/lib/agreement-page";
import { INDEX_FOLLOW, NOINDEX_FOLLOW } from "@shared/route-manifest.mjs";
import { buildJsonLd, injectSeoDocument, OG_IMAGE_PATH } from "@shared/seo-helpers.mjs";
import dumps from "../scripts/published-dumps.json" with { type: "json" };

export interface NginxRequest {
  uri: string;
  variables: { document_root: string };
  headersOut: Record<string, string>;
  subrequest(uri: string, options?: { args: string }): Promise<{
    status: number;
    responseText?: string;
    headersOut: Record<string, string | undefined>;
  }>;
  error(message: string): void;
  return(status: number, body?: string): void;
}

const ORIGIN = "https://pandects.org";
const COLLECTED = "/srv/agreement-pages";
const SLOT = '<div id="served-page"></div>';
const UUID = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/;
const RELEASE_DAYS = dumps.map(({ timestamp }) => timestamp.slice(7, 17)).sort();

class Unavailable extends Error {}

/** Readers see a change from the first release after it. */
export function publishedDay(modified: string): string {
  return RELEASE_DAYS.find((day) => day >= modified) ?? modified;
}

interface Document {
  path: string;
  title: string;
  description: string;
  name: string;
  indexable: boolean;
  pageType: string;
  parent: { name: string; path: string };
  /** Facts about the page's subject, for its structured data. */
  extra?: Record<string, unknown>;
  body: string;
}

export function fillShell(shell: string, page: Document): string {
  const canonical = `${ORIGIN}${page.path}`;
  const jsonLd = buildJsonLd({
    origin: ORIGIN,
    canonical,
    pageType: page.pageType,
    pageName: page.name,
    pageDescription: page.description,
  });
  for (const node of jsonLd["@graph"]) {
    if (node["@id"] === `${canonical}#webpage`) Object.assign(node, page.extra);
    if (node["@type"] !== "BreadcrumbList") continue;
    const [home, self] = node.itemListElement as Array<Record<string, unknown>>;
    node.itemListElement = [
      home,
      { "@type": "ListItem", position: 2, name: page.parent.name, item: `${ORIGIN}${page.parent.path}` },
      { ...self, position: 3 },
    ];
  }
  const robots = page.indexable ? INDEX_FOLLOW : NOINDEX_FOLLOW;
  if (!shell.includes(SLOT)) throw new Error("The page shell has no slot");
  // Functions, because a "$" in a replacement string has a meaning.
  return injectSeoDocument(
    shell.replace(SLOT, () => `<div id="served-page">${page.body}</div>`),
    {
      title: page.title,
      description: page.description,
      canonical,
      robots,
      ogImage: ORIGIN + OG_IMAGE_PATH,
      jsonLd: JSON.stringify(jsonLd),
    },
  );
}

export function agreementDocument(page: AgreementPageData): Document {
  const path = `/agreements/${page.agreement_uuid}`;
  const title = agreementTitle(page);
  const name = title.replace(" | Pandects", "");
  const year = page.filing_date?.slice(0, 4);
  return {
    path,
    title,
    name,
    description: agreementDescription(page),
    indexable: page.indexable,
    pageType: "WebPage",
    parent: year
      ? { name: `Agreements filed in ${year}`, path: `/agreements/year/${year}` }
      : { name: "Agreement index", path: "/agreement-index" },
    extra: {
      ...(page.modified_date && { dateModified: publishedDay(page.modified_date) }),
      mainEntity: {
        "@type": "DigitalDocument",
        "@id": `${ORIGIN}${path}#agreement`,
        name,
        ...(page.filing_date && { datePublished: page.filing_date }),
        isBasedOn: page.url,
        about: [page.target, page.acquirer]
          .filter((party): party is string => Boolean(party))
          .map((party) => ({ "@type": "Organization", name: shortParty(party) })),
      },
    },
    body: agreementHtml(page),
  };
}

export function yearDocument(data: AgreementYearData): Document {
  const title = yearTitle(data.year);
  return {
    path: `/agreements/year/${data.year}`,
    title,
    name: title.replace(" | Pandects", ""),
    description: yearDescription(data),
    indexable: true,
    pageType: "CollectionPage",
    parent: { name: "Agreement index", path: "/agreement-index" },
    body: yearHtml(data),
  };
}

function lastDay(results: AgreementYearData["results"]): string | null {
  return results.reduce<string | null>(
    (last, { modified_date: day }) => (day && (!last || day > last) ? day : last),
    null,
  );
}

function entry(tag: "url" | "sitemap", path: string, modified: string | null): string {
  const lastmod = modified ? `<lastmod>${publishedDay(modified)}</lastmod>` : "";
  return `<${tag}><loc>${escapeHtml(ORIGIN + path)}</loc>${lastmod}</${tag}>\n`;
}

function sitemapFile(root: "urlset" | "sitemapindex", entries: string[]): string {
  return `<?xml version="1.0" encoding="UTF-8"?>\n<${root} xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${entries.join("")}</${root}>\n`;
}

/** The list page of a year and its indexable agreements. */
export function yearSitemap({ year, results }: AgreementYearData): string {
  return sitemapFile("urlset", [
    entry("url", `/agreements/year/${year}`, lastDay(results)),
    ...results
      .filter(({ indexable }) => indexable)
      .map((deal) => entry("url", `/agreements/${deal.agreement_uuid}`, deal.modified_date)),
  ]);
}

export function sitemapIndex(years: AgreementYearData["years"]): string {
  return sitemapFile("sitemapindex", years.map(({ year }) => entry("sitemap", `/sitemap-agreements-${year}.xml`, null)));
}

function collected(name: string): string | null {
  try {
    return fs.readFileSync(`${COLLECTED}/${name}.json`, "utf8");
  } catch {
    return null;
  }
}

/** The data of a page, or null if there is no such page. */
async function load<T>(r: NginxRequest, name: string, path: string, args = ""): Promise<T | null> {
  const file = collected(name);
  if (file) return JSON.parse(file) as T;
  const reply = await r.subrequest(`/_pages/${path}`, { args });
  // The API sends no release while its database loads. Until then, a deal
  // can be missing or look too thin to show.
  if (!reply.headersOut["X-Pandects-Dump-Hash"]) throw new Unavailable();
  if (reply.status === 404) return null;
  if (reply.status !== 200 || !reply.responseText) throw new Unavailable();
  return JSON.parse(reply.responseText) as T;
}

function loadYear(r: NginxRequest): Promise<AgreementYearData | null> {
  const year = r.uri.match(/^\/(?:agreements\/year\/(?=\d{4}$)|sitemap-agreements-)([12]\d{3})(?:\.xml)?$/)?.[1];
  return year ? load<AgreementYearData>(r, `year-${year}`, "agreement-pages", `year=${year}`) : Promise.resolve(null);
}

function read(r: NginxRequest, file: string): string {
  return fs.readFileSync(`${r.variables.document_root}/${file}`, "utf8");
}

/**
 * Sends a page. Without its data, the visitor gets the plain app, which loads
 * the agreement itself. The 503 tells a crawler to come back and to keep what it has.
 */
async function answer(r: NginxRequest, shell: string, build: () => Promise<Document | null>): Promise<void> {
  r.headersOut["Content-Type"] = "text/html";
  r.headersOut["Cache-Control"] = "no-cache";
  let page: Document | null;
  let body = "";
  try {
    page = await build();
    if (page) body = fillShell(read(r, `prerender/${shell}.html`), page);
  } catch (error) {
    if (!(error instanceof Unavailable)) r.error(String(error));
    r.headersOut["Retry-After"] = "120";
    r.return(503, read(r, "index.html"));
    return;
  }
  if (!page?.indexable) r.headersOut["X-Robots-Tag"] = "noindex, follow";
  r.return(page ? 200 : 404, body || read(r, "index.html"));
}

async function answerSitemap(r: NginxRequest, build: () => Promise<string | null>): Promise<void> {
  try {
    const body = await build();
    if (body) r.headersOut["Content-Type"] = "text/xml";
    r.return(body ? 200 : 404, body ?? "");
  } catch (error) {
    if (!(error instanceof Unavailable)) r.error(String(error));
    r.headersOut["Retry-After"] = "120";
    r.return(503);
  }
}

export default {
  agreement: (r: NginxRequest) => answer(r, "agreement", async () => {
    const uuid = r.uri.slice("/agreements/".length).toLowerCase();
    const page = UUID.test(uuid) ? await load<AgreementPageData>(r, uuid, `agreement-pages/${uuid}`) : null;
    return page && agreementDocument(page);
  }),
  year: (r: NginxRequest) => answer(r, "agreement-year", async () => {
    const data = await loadYear(r);
    return data && yearDocument(data);
  }),
  sitemapIndex: (r: NginxRequest) => answerSitemap(r, async () => {
    const data = await load<Pick<AgreementYearData, "years">>(r, "years", "agreement-pages");
    return data && sitemapIndex(data.years);
  }),
  sitemap: (r: NginxRequest) => answerSitemap(r, async () => {
    const data = await loadYear(r);
    return data && yearSitemap(data);
  }),
};
