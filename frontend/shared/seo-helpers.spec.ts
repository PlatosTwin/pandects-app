import { describe, expect, it } from "vitest";
import { buildSeoPage, injectSeoDocument } from "./seo-helpers.mjs";

describe("SEO routing policy", () => {
  const origin = "https://pandects.org";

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
      expect(seo.title).toBe("Agreement Viewer | Pandects");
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
    expect(seo.title).toBe("Transaction Structure | Pandects");
    expect(seo.robots).toBe("noindex,follow");
    expect(seo.pageName).toBe("Transaction Structure");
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

    expect(html).toContain("<title>About | Pandects</title>");
    expect(html).toContain('rel="canonical" href="https://pandects.org/about"');
    expect(html).toContain(
      'name="description" content="Learn how Pandects builds open-source M&amp;A research infrastructure around agreement data, API access, taxonomy design, and clause-level analysis."',
    );
  });
});
