const INDEX_FOLLOW = "index,follow,max-image-preview:large";
const NOINDEX = "noindex,nofollow";
const NOINDEX_FOLLOW = "noindex,follow";

function defineRoute(route) {
  const renderStrategy = route.renderStrategy ?? "runtime";
  const robots = route.robots ?? INDEX_FOLLOW;

  return {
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
    title: "Free M&A Database of SEC Merger Agreements | Pandects",
    description:
      "Explore merger and acquisition agreements filed with the SEC since 2000. Connect via MCP, query the REST API, or download the full MariaDB database.",
    pageType: "WebSite",
    pageName: "Pandects",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "index.html",
    changefreq: "daily",
    priority: "1.0",
  }),
  defineRoute({
    pathname: "/search",
    title: "Search Merger Agreements | Pandects",
    description:
      "Search and filter merger agreement clauses across deals, years, and parties in the Pandects database.",
    pageType: "WebPage",
    pageName: "Search Merger Agreements",
    pageDescription:
      "Search and filter merger agreement clauses across deals, years, and parties in the Pandects database.",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "search.html",
    queryRobots: NOINDEX_FOLLOW,
    changefreq: "weekly",
    priority: "0.9",
  }),
  defineRoute({
    pathname: "/compare/tax",
    title: "Compare Tax Clauses | Pandects",
    description:
      "Compare tax clauses side-by-side across merger agreements in the Pandects database.",
    pageType: "WebPage",
    pageName: "Compare Tax Clauses",
    pageDescription:
      "Compare selected tax clauses across merger agreements to spot drafting differences.",
    robots: NOINDEX_FOLLOW,
    renderStrategy: "runtime",
  }),
  defineRoute({
    pathname: "/bulk-data",
    title: "Download the M&A Agreement Dataset (SQL) | Pandects",
    description:
      "Download free MariaDB dumps of SEC merger and acquisition agreements, deal terms, counsel, and sections. Verify a release by checksum and import it locally.",
    pageType: "WebPage",
    pageName: "Download the M&A Agreement Dataset (SQL)",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "bulk-data.html",
    changefreq: "weekly",
    priority: "0.8",
  }),
  defineRoute({
    pathname: "/agreement-index",
    title: "SEC M&A Agreement Coverage by Filing Year | Pandects",
    description:
      "Check how many SEC-filed merger and acquisition agreements Pandects covers by year, which have searchable text, and how many sections are indexed.",
    pageType: "CollectionPage",
    pageName: "SEC M&A Agreement Coverage by Filing Year",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "agreement-index.html",
    changefreq: "weekly",
    priority: "0.8",
  }),
  defineRoute({
    pathname: "/sources-methods",
    title: "How Pandects Builds Its M&A Database | Pandects",
    description:
      "See how Pandects selects SEC EDGAR exhibits, extracts merger agreement text, and classifies clauses. Check coverage limits before interpreting results.",
    pageType: "TechArticle",
    pageName: "How Pandects Builds Its M&A Database",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "sources-methods.html",
    changefreq: "monthly",
    priority: "0.8",
  }),
  defineRoute({
    pathname: "/xml-schema",
    title: "Merger Agreement XML Schema | Pandects",
    description:
      "Read the XML structure of SEC-filed M&A agreements in Pandects, including the elements that identify articles and sections.",
    pageType: "TechArticle",
    pageName: "Merger Agreement XML Schema",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "xml-schema.html",
    changefreq: "monthly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/taxonomy",
    title: "M&A Agreement Clause Taxonomy | Pandects",
    description:
      "Browse clause families and standard IDs for merger agreements. Check label coverage and use the taxonomy to filter section searches in the API.",
    pageType: "CollectionPage",
    pageName: "M&A Agreement Clause Taxonomy",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "taxonomy.html",
    changefreq: "monthly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/leaderboards",
    title: "M&A Law Firm Rankings by Agreement Count and Value | Pandects",
    description:
      "Compare law firms advising buyers and targets in SEC-filed M&A agreements. Rank counsel by number of agreements or total transaction value by filing year.",
    pageType: "CollectionPage",
    pageName: "M&A Law Firm Rankings by Agreement Count and Value",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "leaderboards.html",
    changefreq: "weekly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/trends-analyses",
    title: "M&A Trends by Buyer, Target, and Industry | Pandects",
    description:
      "Explore SEC-filed M&A agreements by filing year. Compare public and private targets, buyer types, and the industries of acquirers and targets.",
    pageType: "CollectionPage",
    pageName: "M&A Trends by Buyer, Target, and Industry",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "trends-analyses.html",
    changefreq: "weekly",
    priority: "0.7",
  }),
  defineRoute({
    pathname: "/about",
    title: "About the Pandects M&A Database | Pandects",
    description:
      "Learn who builds Pandects, what the free M&A database covers, how to access SEC agreement data, and how to cite it in research.",
    pageType: "AboutPage",
    pageName: "About the Pandects M&A Database",
    sitemap: true,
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
    pageName: "Feedback",
    pageDescription:
      "Share feedback, report issues, or suggest improvements for the Pandects platform.",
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
    pageName: "Support",
    pageDescription:
      "Support Pandects to help maintain and expand open access to M&A agreement research data.",
    renderStrategy: "prerender",
    prerenderFilename: "support.html",
    changefreq: "monthly",
    priority: "0.6",
  }),
  defineRoute({
    pathname: "/login",
    title: "Sign In | Pandects",
    description: "Sign in to your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Sign In",
    pageDescription: "Sign in to your Pandects account.",
  }),
  defineRoute({
    pathname: "/signup",
    title: "Create Account | Pandects",
    description: "Create a Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Create Account",
    pageDescription: "Create a Pandects account.",
  }),
  defineRoute({
    pathname: "/oauth/consent",
    title: "Authorize Access | Pandects",
    description: "Review the access an external application is requesting from your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Authorize Access",
    pageDescription: "Review the access an external application is requesting from your Pandects account.",
  }),
  defineRoute({
    pathname: "/reset-password",
    title: "Reset Password | Pandects",
    description: "Request a password reset for your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Reset Password",
    pageDescription: "Request a password reset for your Pandects account.",
  }),
  defineRoute({
    pathname: "/reset-password/confirm",
    title: "Choose a New Password | Pandects",
    description: "Choose a new password for your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Choose a New Password",
    pageDescription: "Choose a new password for your Pandects account.",
  }),
  defineRoute({
    pathname: "/verify-email",
    title: "Verify Email | Pandects",
    description: "Verify your email address for your Pandects account.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Verify Email",
    pageDescription: "Verify your email address for your Pandects account.",
  }),
  defineRoute({
    pathname: "/privacy-policy",
    title: "Privacy Policy | Pandects",
    description: "Read Pandects' Privacy Policy.",
    pageType: "WebPage",
    pageName: "Privacy Policy",
    pageDescription: "Read Pandects' Privacy Policy.",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "privacy-policy.html",
    changefreq: "yearly",
    priority: "0.5",
  }),
  defineRoute({
    pathname: "/terms",
    title: "Terms of Service | Pandects",
    description: "Read the Pandects Terms of Service.",
    pageType: "WebPage",
    pageName: "Terms of Service",
    pageDescription: "Read the Pandects Terms of Service.",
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
    pageName: "License",
    pageDescription: "Pandects licensing overview for software and data.",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "license.html",
    changefreq: "yearly",
    priority: "0.5",
  }),
  defineRoute({
    pathname: "/license/software",
    title: "GPLv3 Software License | Pandects",
    description: "Read the full GNU GPLv3 text that applies to Pandects software.",
    pageType: "WebPage",
    pageName: "GPLv3 Software License",
    pageDescription: "Read the full GNU GPLv3 text that applies to Pandects software.",
    sitemap: true,
    renderStrategy: "prerender",
    prerenderFilename: "license-software.html",
    changefreq: "yearly",
    priority: "0.4",
  }),
  defineRoute({
    pathname: "/license/data",
    title: "ODbL Data License | Pandects",
    description: "Read the full ODbL 1.0 text that applies to Pandects-owned database materials.",
    pageType: "WebPage",
    pageName: "ODbL Data License",
    pageDescription: "Read the full ODbL 1.0 text that applies to Pandects-owned database materials.",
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
    pageName: "Account",
    pageDescription: "Manage your Pandects account, access, and saved settings.",
  }),
  defineRoute({
    pathname: "/account/settings",
    title: "Settings | Pandects",
    description: "Manage your Pandects profile and reading preferences.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Settings",
    pageDescription: "Manage your Pandects profile and reading preferences.",
  }),
  defineRoute({
    pathname: "/account/excerpts",
    title: "Saved excerpts | Pandects",
    description: "Review passages and notes saved from agreements.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Saved excerpts",
    pageDescription: "Review passages and notes saved from agreements.",
  }),
  defineRoute({
    pathname: "/favorites",
    title: "Favorites | Pandects",
    description: "Sections, deals, and tax clauses you've starred on Pandects.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Favorites",
    pageDescription: "Sections, deals, and tax clauses you've starred on Pandects.",
  }),
  defineRoute({
    pathname: "/auth/zitadel/callback",
    title: "Signing In | Pandects",
    description: "Completing your Pandects sign-in flow.",
    robots: NOINDEX,
    pageType: "WebPage",
    pageName: "Signing In",
    pageDescription: "Completing your Pandects sign-in flow.",
  }),
];

// Routes with a path parameter. `getRouteDefinition` tries the exact paths in
// ROUTE_MANIFEST first, then these patterns in order.
const DYNAMIC_ROUTES = [
  defineRoute({
    pathname: "/agreements/:agreementUuid",
    pattern: /^\/agreements\/[^/]+$/,
    title: "Agreement Viewer | Pandects",
    description:
      "Read a merger agreement with section navigation, metadata, and in-document search in Pandects.",
    pageType: "WebPage",
    pageName: "Agreement Viewer",
    pageDescription:
      "Read a merger agreement with section navigation, metadata, and in-document search in Pandects.",
    robots: NOINDEX_FOLLOW,
  }),
  defineRoute({
    pathname: "/agreements/:agreementUuid/transaction-structure",
    // Only a UUID-shaped segment matches; any other path stays a 404.
    pattern:
      /^\/agreements\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\/transaction-structure$/i,
    title: "Transaction Structure | Pandects",
    description:
      "The structure chart of a merger agreement: entities, ownership, steps, and consideration.",
    pageType: "WebPage",
    pageName: "Transaction Structure",
    pageDescription:
      "The structure chart of a merger agreement: entities, ownership, steps, and consideration.",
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
