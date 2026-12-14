import links from "../../branding/links.json" with { type: "json" };

// The site origin used in the sitemap, prerendered SEO tags and the CSP hash
// inputs. The hashes cover JSON-LD that embeds this origin, so all three must
// read the same value.
export const PUBLIC_ORIGIN = (process.env.PUBLIC_ORIGIN || links.mainSiteUrl).replace(/\/+$/, "");
