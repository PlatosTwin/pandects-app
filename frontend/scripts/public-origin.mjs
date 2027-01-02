import links from "../../branding/links.json" with { type: "json" };

// The production origin.
const CANONICAL_ORIGIN = links.mainSiteUrl.replace(/\/+$/, "");

// The origin for the sitemap and prerendered SEO tags; PUBLIC_ORIGIN overrides
// it for local and preview builds.
export const PUBLIC_ORIGIN = (process.env.PUBLIC_ORIGIN || CANONICAL_ORIGIN).replace(/\/+$/, "");
