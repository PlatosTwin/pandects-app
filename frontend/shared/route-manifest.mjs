const INDEX_FOLLOW = "index,follow,max-image-preview:large";
const NOINDEX = "noindex,nofollow";
const NOINDEX_FOLLOW = "noindex,follow";

// `releaseData` marks a page whose content changes with each data release. The
// sitemap gives it that release's date.
function defineRoute(route) {
  const renderStrategy = route.renderStrategy ?? "runtime";
  const robots = route.robots ?? INDEX_FOLLOW;

  return {
    pageName: route.title.replace(" | Pandects", ""),
    pageDescription: route.description,
    ...route,
    renderStrategy,
    robots,
    indexable: !robots.startsWith("noindex"),
    queryRobots: route.queryRobots ?? robots,
    sitemap: route.sitemap ?? false,
  };
}

const ROUTE_MANIFEST = [
  defineRoute({
    pathname: "/",
    title: "Free and open database of public M&A agreements | Pandects",
    description:
      "A free and open database of M&A agreements filed with the SEC since 2000. Search deal terms and clauses on the site, by MCP, or by REST API, or download the database.",
    pageType: "WebSite",
    pageName: "Pandects",
    sitemap: true,
    releaseData: true,
    renderStrategy: "prerender",
    prerenderFilename: "index.html",
    changefreq: "daily",
    priority: "1.0",
  }),
  defineRoute({
    pathname: "/search",
    title: "Search merger agreements | Pandects",
    description:
      "Search and filter merger agreement clauses across deals, years, and parties in the Pandects database.",
    pageType: "WebPage",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "search.html",
    queryRobots: NOINDEX_FOLLOW,
    changefreq: "weekly",
    priority: "0.9",
  }),
  defineRoute({
    pathname: "/compare/tax",
    title: "Compare tax clauses | Pandects",
    description:
      "Compare tax clauses side-by-side across merger agreements in the Pandects database.",
    pageType: "WebPage",
    pageDescription:
      "Compare selected tax clauses across merger agreements to spot drafting differences.",
    robots: NOINDEX_FOLLOW,
    renderStrategy: "runtime",
  }),
  defineRoute({
    pathname: "/bulk-data",
    title: "Merger agreement dataset: free SQL download | Pandects",
    description:
      "Download a free dataset of M&A agreements filed with the SEC since 2000: full text, sections, deal terms, and counsel, as MariaDB dumps with checksums.",
    pageType: "WebPage",
    pageName: "Merger agreement dataset",
    sitemap: true,
    releaseData: true,
    renderStrategy: "prerender",
    prerenderFilename: "bulk-data.html",
    changefreq: "weekly",
    priority: "0.8",
  }),
  defineRoute({
    pathname: "/agreement-index",
    title: "SEC M&A agreement coverage by filing year | Pandects",
    description:
      "Check how many SEC-filed merger and acquisition agreements Pandects covers by year, which have searchable text, and how many sections are indexed.",
    pageType: "CollectionPage",
    sitemap: true,
    releaseData: true,
    renderStrategy: "prerender",
    prerenderFilename: "agreement-index.html",
    changefreq: "weekly",
    priority: "0.8",
  }),
  defineRoute({
    pathname: "/sources-methods",
    title: "How Pandects builds its M&A database | Pandects",
    description:
      "See how Pandects selects SEC EDGAR exhibits, extracts merger agreement text, and classifies clauses. Check coverage limits before interpreting results.",
    pageType: "TechArticle",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "sources-methods.html",
    changefreq: "monthly",
    priority: "0.8",
  }),
  defineRoute({
    pathname: "/xml-schema",
    title: "Merger agreement XML schema | Pandects",
    description:
      "Read the XML structure of SEC-filed M&A agreements in Pandects, including the elements that identify articles and sections.",
    pageType: "TechArticle",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "xml-schema.html",
    changefreq: "monthly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/taxonomy",
    title: "M&A agreement clause taxonomy | Pandects",
    description:
      "Browse clause families and standard IDs for merger agreements. Check label coverage and use the taxonomy to filter section searches in the API.",
    pageType: "CollectionPage",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "taxonomy.html",
    changefreq: "monthly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/leaderboards",
    title: "M&A law firm rankings by agreement count and value | Pandects",
    description:
      "Compare law firms advising buyers and targets in SEC-filed M&A agreements. Rank counsel by number of agreements or total transaction value by filing year.",
    pageType: "CollectionPage",
    sitemap: true,
    releaseData: true,
    renderStrategy: "prerender",
    prerenderFilename: "leaderboards.html",
    changefreq: "weekly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/trends-analyses",
    title: "M&A trends by buyer, target, and industry | Pandects",
    description:
      "Explore SEC-filed M&A agreements by filing year. Compare public and private targets, buyer types, and the industries of acquirers and targets.",
    pageType: "CollectionPage",
    sitemap: true,
    releaseData: true,
    renderStrategy: "prerender",
    prerenderFilename: "trends-analyses.html",
    changefreq: "weekly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/about",
    title: "About the Pandects M&A database | Pandects",
    description:
      "Learn who builds Pandects, what the free M&A database covers, how to access SEC agreement data, and how to cite it in research.",
    pageType: "AboutPage",
    sitemap: true,
    releaseData: true,
    renderStrategy: "prerender",
    prerenderFilename: "about.html",
    changefreq: "monthly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/feedback",
    title: "Feedback | Pandects",
    description: "Share feedback, report issues, or suggest improvements for the Pandects platform.",
    robots: NOINDEX_FOLLOW,
    pageType: "WebPage",
    renderStrategy: "prerender",
    prerenderFilename: "feedback.html",
    changefreq: "monthly",
    priority: "0.6",
  }),
  defineRoute({
    pathname: "/support",
    title: "Support | Pandects",
    description:
      "Support Pandects to help maintain and expand open access to M&A agreement research data.",
    robots: NOINDEX_FOLLOW,
    pageType: "WebPage",
    renderStrategy: "prerender",
    prerenderFilename: "support.html",
    changefreq: "monthly",
    priority: "0.6",
  }),
  defineRoute({
    pathname: "/login",
    title: "Sign in | Pandects",
    description: "Sign in to your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/signup",
    title: "Create account | Pandects",
    description: "Create a Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/oauth/consent",
    title: "Authorize access | Pandects",
    description: "Review the access an external application is requesting from your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/reset-password",
    title: "Reset password | Pandects",
    description: "Request a password reset for your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/reset-password/confirm",
    title: "Choose a new password | Pandects",
    description: "Choose a new password for your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/verify-email",
    title: "Verify email | Pandects",
    description: "Verify your email address for your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/privacy-policy",
    title: "Privacy policy | Pandects",
    description: "Read Pandects' Privacy Policy.",
    pageType: "WebPage",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "privacy-policy.html",
    changefreq: "yearly",
    priority: "0.5",
  }),
  defineRoute({
    pathname: "/terms",
    title: "Terms of service | Pandects",
    description: "Read the Pandects Terms of Service.",
    pageType: "WebPage",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "terms.html",
    changefreq: "yearly",
    priority: "0.5",
  }),
  defineRoute({
    pathname: "/license",
    title: "License | Pandects",
    description: "Pandects licensing overview for software and data.",
    pageType: "WebPage",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "license.html",
    changefreq: "yearly",
    priority: "0.5",
  }),
  defineRoute({
    pathname: "/license/software",
    title: "GPLv3 software license | Pandects",
    description: "Read the full GNU GPLv3 text that applies to Pandects software.",
    pageType: "WebPage",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "license-software.html",
    changefreq: "yearly",
    priority: "0.4",
  }),
  defineRoute({
    pathname: "/license/data",
    title: "ODbL data license | Pandects",
    description: "Read the full ODbL 1.0 text that applies to Pandects-owned database materials.",
    pageType: "WebPage",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "license-data.html",
    changefreq: "yearly",
    priority: "0.4",
  }),
  defineRoute({
    pathname: "/account",
    title: "Account | Pandects",
    description: "Manage your Pandects account, access, and saved settings.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/account/settings",
    title: "Settings | Pandects",
    description: "Manage your Pandects profile and reading preferences.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/account/excerpts",
    title: "Saved excerpts | Pandects",
    description: "Review passages and notes saved from agreements.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/favorites",
    title: "Favorites | Pandects",
    description: "Sections, deals, and tax clauses you've starred on Pandects.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
  defineRoute({
    pathname: "/auth/zitadel/callback",
    title: "Signing in | Pandects",
    description: "Completing your Pandects sign-in flow.",
    robots: NOINDEX,
    pageType: "WebPage",
  }),
];

// Routes with a path parameter. `getRouteDefinition` tries the exact paths in
// ROUTE_MANIFEST first, then these patterns in order.
const DYNAMIC_ROUTES = [
  defineRoute({
    pathname: "/agreements/:agreementUuid",
    pattern: /^\/agreements\/[^/]+$/,
    title: "Agreement viewer | Pandects",
    description:
      "Read a merger agreement with section navigation, metadata, and in-document search in Pandects.",
    pageType: "WebPage",
    robots: NOINDEX_FOLLOW,
  }),
  defineRoute({
    pathname: "/agreements/year/:year",
    pattern: /^\/agreements\/year\/\d{4}$/,
    title: "Agreements by year | Pandects",
    description: "M&A agreements filed with the SEC in one year.",
    pageType: "CollectionPage",
  }),
  defineRoute({
    pathname: "/agreements/:agreementUuid/transaction-structure",
    // Only a UUID-shaped segment matches; any other path stays a 404.
    pattern:
      /^\/agreements\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\/transaction-structure$/i,
    title: "Transaction structure | Pandects",
    description:
      "The structure chart of a merger agreement: entities, ownership, steps, and consideration.",
    pageType: "WebPage",
    robots: NOINDEX_FOLLOW,
  }),
  defineRoute({
    pathname: "/intel/:kind/:slug",
    pattern: /^\/intel\/[^/]+\/[^/]+$/,
    title: "Company and Law Firm Intel | Pandects",
    description: "Deals and totals for one company or law firm.",
    pageType: "WebPage",
    pageName: "Entity Intel",
    robots: NOINDEX_FOLLOW,
  }),
];

const ROUTE_DEFINITION_BY_PATH = new Map(
  ROUTE_MANIFEST.map((route) => [route.pathname, route]),
);

const SITEMAP_ROUTES = ROUTE_MANIFEST.filter((route) => route.sitemap && route.indexable);
const PRERENDER_ROUTES = ROUTE_MANIFEST.filter((route) => route.renderStrategy === "prerender");

export {
  DYNAMIC_ROUTES,
  INDEX_FOLLOW,
  NOINDEX,
  NOINDEX_FOLLOW,
  PRERENDER_ROUTES,
  ROUTE_DEFINITION_BY_PATH,
  ROUTE_MANIFEST,
  SITEMAP_ROUTES,
};
