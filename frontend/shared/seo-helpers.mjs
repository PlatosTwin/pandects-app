import { DYNAMIC_ROUTES, ROUTE_DEFINITION_BY_PATH } from "./route-manifest.mjs";

const DEFAULT_TITLE = "Pandects";
const OG_IMAGE_WIDTH = 1536;
const OG_IMAGE_HEIGHT = 806;
const OG_IMAGE_TYPE = "image/jpeg";
const SEO_BLOCK_REGEX = /<!-- SEO:BEGIN -->[\s\S]*?<!-- SEO:END -->/;
const TITLE_TAG_REGEX = /<title>[\s\S]*?<\/title>/i;

function normalizePathname(pathname) {
  const stripped = pathname.split("?")[0]?.split("#")[0] ?? "/";
  if (stripped.length > 1) return stripped.replace(/\/+$/, "");
  return "/";
}

function normalizeSearch(search) {
  if (!search || search === "?") return "";
  return search.startsWith("?") ? search : `?${search}`;
}

function getRouteDefinition(pathname) {
  const normalizedPath = normalizePathname(pathname);
  const direct = ROUTE_DEFINITION_BY_PATH.get(normalizedPath);
  if (direct) return direct;
  return DYNAMIC_ROUTES.find((route) => route.pattern.test(normalizedPath)) ?? null;
}

function getSeoConfigForLocation(pathname, search = "", origin) {
  const normalizedPath = normalizePathname(pathname);
  const normalizedSearch = normalizeSearch(search);
  const route = getRouteDefinition(normalizedPath);
  const ogImage = `${origin}/og.jpg`;
  const canonical = normalizedPath === "/" ? `${origin}/` : `${origin}${normalizedPath}`;

  if (!route) {
    return {
      title: "Not Found | Pandects",
      description: "The requested page does not exist.",
      canonical,
      robots: "noindex,nofollow",
      ogImage,
      pageType: "WebPage",
      pageName: "Not Found",
      pageDescription: "The requested page does not exist.",
      status: 404,
      xRobotsTag: "noindex, nofollow",
    };
  }

  const effectiveRobots =
    route.queryRobots && normalizedSearch.length > 0 ? route.queryRobots : route.robots;

  return {
    title: route.title,
    description: route.description,
    canonical,
    robots: effectiveRobots,
    ogImage,
    pageType: route.pageType,
    pageName: route.pageName,
    pageDescription: route.pageDescription,
    status: 200,
    xRobotsTag: effectiveRobots.startsWith("noindex")
      ? effectiveRobots.replaceAll(",", ", ")
      : undefined,
  };
}

function buildJsonLd({ origin, canonical, pageType, pageName, pageDescription }) {
  const siteUrl = `${origin}/`;
  const organizationId = `${origin}/#organization`;
  const websiteId = `${origin}/#website`;

  const organization = {
    "@type": "Organization",
    "@id": organizationId,
    name: "Pandects",
    url: siteUrl,
    logo: {
      "@type": "ImageObject",
      url: `${origin}/og.jpg`,
      width: OG_IMAGE_WIDTH,
      height: OG_IMAGE_HEIGHT,
    },
    sameAs: ["https://github.com/PlatosTwin/pandects-app"],
    description:
      "Open-source M&A research, data, API, taxonomy, and clause analysis platform",
  };

  const website = {
    "@type": "WebSite",
    "@id": websiteId,
    name: "Pandects",
    url: siteUrl,
    publisher: { "@id": organizationId },
    potentialAction: {
      "@type": "SearchAction",
      target: {
        "@type": "EntryPoint",
        urlTemplate: `${siteUrl}search?q={search_term_string}`,
      },
      "query-input": "required name=search_term_string",
    },
  };

  const page =
    pageType === "WebSite"
      ? {
          "@type": "WebSite",
          "@id": `${siteUrl}#website-home`,
          name: pageName,
          url: siteUrl,
          description: pageDescription,
          publisher: { "@id": organizationId },
        }
      : {
          "@type": pageType,
          "@id": `${canonical}#webpage`,
          name: pageName,
          url: canonical,
          description: pageDescription,
          isPartOf: { "@id": websiteId },
          about: { "@id": organizationId },
          inLanguage: "en-US",
        };

  const graph = [organization, website, page];

  if (canonical.includes("/bulk-data")) {
    graph.push({
      "@type": "Dataset",
      "@id": `${canonical}#dataset`,
      name: "Pandects M&A Agreement Dataset",
      description:
        "Structured M&A agreement data from SEC EDGAR with tagged clauses, extracted terms, metadata, and taxonomy coverage for research and API workflows.",
      url: canonical,
      keywords: [
        "open-source",
        "data API",
        "M&A",
        "merger agreements",
        "taxonomy",
        "clauses",
        "SEC EDGAR",
        "definitive agreements",
        "acquisition agreements",
        "legal research",
        "contract analysis",
      ],
      license: `${origin}/license`,
      creator: { "@id": organizationId },
      publisher: { "@id": organizationId },
      isPartOf: { "@id": websiteId },
      distribution: {
        "@type": "DataDownload",
        encodingFormat: "CSV",
        contentUrl: canonical,
      },
      temporalCoverage: "2010/..",
      spatialCoverage: {
        "@type": "Country",
        name: "United States",
      },
    });
  }

  if (pageType !== "WebSite") {
    graph.push({
      "@type": "BreadcrumbList",
      "@id": `${canonical}#breadcrumbs`,
      itemListElement: [
        {
          "@type": "ListItem",
          position: 1,
          name: "Home",
          item: siteUrl,
        },
        {
          "@type": "ListItem",
          position: 2,
          name: pageName,
          item: canonical,
        },
      ],
    });
  }

  if (pageType === "Article" || pageType === "TechArticle") {
    const articleIndex = graph.findIndex((item) => item["@id"] === `${canonical}#webpage`);
    if (articleIndex !== -1) {
      graph[articleIndex] = {
        ...graph[articleIndex],
        "@type": pageType,
        headline: pageName,
        author: { "@id": organizationId },
        publisher: { "@id": organizationId },
        mainEntityOfPage: canonical,
      };
    }
  }

  return {
    "@context": "https://schema.org",
    "@graph": graph,
  };
}

function buildSeoPage(pathname, search = "", origin) {
  const seo = getSeoConfigForLocation(pathname, search, origin);

  return {
    ...seo,
    jsonLd: JSON.stringify(
      buildJsonLd({
        origin,
        canonical: seo.canonical,
        pageType: seo.pageType,
        pageName: seo.pageName,
        pageDescription: seo.pageDescription,
      }),
      null,
      0,
    ),
  };
}

function injectSeoDocument(indexHtml, seo) {
  const block = buildSeoHtmlBlock(seo);
  const withBlock = indexHtml.replace(SEO_BLOCK_REGEX, block);
  return withBlock.replace(TITLE_TAG_REGEX, `<title>${escapeHtmlText(seo.title)}</title>`);
}

// Every head tag the SEO block carries, in page order. The prerendered block
// (buildSeoHtmlBlock) and the client-side update (client/lib/seo.ts) both
// read this list, so the two cannot drift apart.
function buildSeoHeadTags(seo) {
  const meta = (keyAttribute, key, value) => ({
    tag: "meta",
    keyAttribute,
    key,
    valueAttribute: "content",
    value,
  });
  return [
    meta("name", "description", seo.description),
    { tag: "link", keyAttribute: "rel", key: "canonical", valueAttribute: "href", value: seo.canonical },
    meta("name", "robots", seo.robots),
    meta("name", "googlebot", seo.robots),
    meta("name", "bingbot", seo.robots),
    meta("property", "og:type", "website"),
    meta("property", "og:locale", "en_US"),
    meta("property", "og:locale:alternate", "en_US"),
    meta("property", "og:site_name", "Pandects"),
    meta("property", "og:title", seo.title),
    meta("property", "og:description", seo.description),
    meta("property", "og:url", seo.canonical),
    meta("property", "og:image", seo.ogImage),
    meta("property", "og:image:width", String(OG_IMAGE_WIDTH)),
    meta("property", "og:image:height", String(OG_IMAGE_HEIGHT)),
    meta("property", "og:image:type", OG_IMAGE_TYPE),
    meta("property", "og:image:alt", "Pandects"),
    meta("name", "twitter:card", "summary_large_image"),
    meta("name", "twitter:title", seo.title),
    meta("name", "twitter:description", seo.description),
    meta("name", "twitter:image", seo.ogImage),
    meta("name", "twitter:image:alt", "Pandects"),
    meta("name", "twitter:site", "@pandects"),
    meta("name", "twitter:creator", "@pandects"),
  ];
}

function buildSeoHtmlBlock(seo) {
  const tags = buildSeoHeadTags(seo).map(
    ({ tag, keyAttribute, key, valueAttribute, value }) =>
      `<${tag} ${keyAttribute}="${key}" ${valueAttribute}="${escapeHtmlAttribute(value)}" />`,
  );
  const jsonLd = escapeJsonForHtmlScript(seo.jsonLd);

  return [
    "<!-- SEO:BEGIN -->",
    ...tags,
    `<script type="application/ld+json">${jsonLd}</script>`,
    "<!-- SEO:END -->",
  ].join("\n  ");
}

function escapeHtmlAttribute(value) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function escapeHtmlText(value) {
  return value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function escapeJsonForHtmlScript(value) {
  return value
    .replace(/&/g, "\\u0026")
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/\u2028/g, "\\u2028")
    .replace(/\u2029/g, "\\u2029");
}

export {
  DEFAULT_TITLE,
  OG_IMAGE_HEIGHT,
  OG_IMAGE_TYPE,
  OG_IMAGE_WIDTH,
  buildJsonLd,
  buildSeoHeadTags,
  buildSeoHtmlBlock,
  buildSeoPage,
  getRouteDefinition,
  getSeoConfigForLocation,
  injectSeoDocument,
  normalizePathname,
};
