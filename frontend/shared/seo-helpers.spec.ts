import { describe, expect, it } from "vitest";
import { buildSeoHeadTags, buildSeoPage, injectSeoDocument, injectShellSeo } from "./seo-helpers.mjs";

describe("SEO routing policy", () => {
  const origin = "https://pandects.org";

  it.each(["/", "/search", "/agreements/any-id"])("uses the wide link preview on %s", (path) => {
    const tags = buildSeoHeadTags(buildSeoPage(path, "", origin));
    const meta = Object.fromEntries(tags.map(({ key, value }) => [key, value]));
    expect(meta["og:image"]).toBe(origin + "/og.jpg?v=3");
    expect(meta["twitter:image"]).toBe(meta["og:image"]);
    expect(meta["og:image:width"]).toBe("1536");
    expect(meta["og:image:height"]).toBe("864");
  });

  it("gives the app shell a link preview that names no address", () => {
    const html = injectShellSeo('<!-- SEO:BEGIN --><meta name="robots" content="noindex,follow" /><!-- SEO:END -->', origin);
    expect(html).toContain('<meta property="og:title" content="Pandects" />');
    expect(html).toContain(`<meta property="og:image" content="${origin}/og.jpg?v=3" />`);
    expect(html).toContain('<meta name="twitter:card" content="summary_large_image" />');
    expect(html).toContain('<meta name="robots" content="noindex,follow" />');
    expect(html.match(/name="description"/g)).toHaveLength(1);
    expect(html).not.toMatch(/canonical|og:url/);
  });

  it("identifies one website on the home page", () => {
    const graph = JSON.parse(buildSeoPage("/", "", origin).jsonLd)["@graph"];
    expect(graph.filter((node: Record<string, string>) => node["@type"] === "WebSite")).toHaveLength(1);
  });

  it("gives crawlers no search address with a placeholder in it", () => {
    // Google indexed the literal {search_term_string} address. It no longer
    // shows a site search box, so the markup has no use.
    expect(buildSeoPage("/", "", origin).jsonLd).not.toContain("search_term_string");
  });

  it("keeps the base search page indexable", () => {
    const seo = buildSeoPage("/search", "", origin);
    expect(seo.robots).toBe("index,follow,max-image-preview:large");
    expect(seo.canonical).toBe("https://pandects.org/search");
  });

  it("marks filtered search states as noindex,follow", () => {
    const seo = buildSeoPage("/search", "?q=termination+fee&page=2", origin);
    expect(seo.robots).toBe("noindex,follow");
    expect(seo.canonical).toBe("https://pandects.org/search");
  });

  it("keeps account routes noindexed", () => {
    const seo = buildSeoPage("/account", "", origin);
    expect(seo.robots).toBe("noindex,nofollow");
  });

  it.each(["/login", "/signup", "/reset-password", "/verify-email"])(
    "keeps the auth flow route %s noindexed",
    (pathname) => {
      const seo = buildSeoPage(pathname, "", origin);
      expect(seo.status).toBe(200);
      expect(seo.robots).toBe("noindex,nofollow");
    },
  );

  const uuid = "0f8fad5b-d9cb-469f-a165-70867728950e";

  it.each([`/agreements/${uuid}`, "/agreements/any-id", `/agreements/${uuid}/`])(
    "serves the agreement viewer for %s",
    (pathname) => {
      const seo = buildSeoPage(pathname, "", origin);
      expect(seo.status).toBe(200);
      expect(seo.title).toBe("Agreement viewer | Pandects");
      expect(seo.robots).toBe("noindex,follow");
      expect(seo.xRobotsTag).toBe("noindex, follow");
      expect(seo.canonical).toBe(`https://pandects.org${pathname.replace(/\/$/, "")}`);
    },
  );

  it.each([
    `/agreements/${uuid}/transaction-structure`,
    `/agreements/${uuid.toUpperCase()}/transaction-structure`,
  ])("serves the transaction structure page for %s", (pathname) => {
    const seo = buildSeoPage(pathname, "?step=2", origin);
    expect(seo.status).toBe(200);
    expect(seo.title).toBe("Transaction structure | Pandects");
    expect(seo.robots).toBe("noindex,follow");
    expect(seo.pageName).toBe("Transaction structure");
  });

  it.each([
    "/agreements",
    "/agreements/a/b",
    "/agreements/not-a-uuid/transaction-structure",
  ])("returns a 404 for the near miss %s", (pathname) => {
    expect(buildSeoPage(pathname, "", origin).status).toBe(404);
  });

  it("returns a noindex 404 policy for unknown routes", () => {
    const seo = buildSeoPage("/does-not-exist", "", origin);
    expect(seo.status).toBe(404);
    expect(seo.robots).toBe("noindex,nofollow");
    expect(seo.xRobotsTag).toBe("noindex, nofollow");
  });
});

describe("SEO document injection", () => {
  it("replaces the title and SEO block in the source html", () => {
    const seo = buildSeoPage("/about", "", "https://pandects.org");
    const html = injectSeoDocument(
      "<html><head><title>Old Title</title><!-- SEO:BEGIN --><!-- SEO:END --></head><body><div id=\"root\"></div></body></html>",
      seo,
    );

    expect(html).toContain("<title>About the Pandects M&amp;A database | Pandects</title>");
    expect(html).toContain('rel="canonical" href="https://pandects.org/about"');
    expect(html).toContain(
      'name="description" content="Learn who builds Pandects, what the free M&amp;A database covers, how to access SEC agreement data, and how to cite it in research."',
    );
  });
});
