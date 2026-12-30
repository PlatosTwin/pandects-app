// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { buildSeoHtmlBlock, buildSeoPage } from "@shared/seo-helpers.mjs";
import { applySeo, applySeoForLocation, getSeoForPath } from "./seo";

const ORIGIN = "https://pandects.org";

function headFor(block: string): HTMLHeadElement {
  const doc = document.implementation.createHTMLDocument("");
  doc.head.innerHTML = block;
  return doc.head;
}

function snapshot(head: ParentNode) {
  const tags = Array.from(head.querySelectorAll("meta, link")).map((el) =>
    Array.from(el.attributes)
      .map((attr) => `${attr.name}=${attr.value}`)
      .join(" "),
  );
  const jsonLd = head.querySelector('script[type="application/ld+json"]')?.textContent;
  return { tags, jsonLd: jsonLd ? JSON.parse(jsonLd) : null };
}

describe("client SEO update", () => {
  it.each(["/about", "/search", "/agreements/abc", "/does-not-exist"])(
    "matches the prerendered head for %s after a client navigation",
    (pathname) => {
      // Start from the landing page's prerendered head, then navigate.
      document.head.innerHTML = buildSeoHtmlBlock(buildSeoPage("/", "", ORIGIN));
      applySeo(getSeoForPath(pathname, "?q=1", ORIGIN));

      const expected = buildSeoPage(pathname, "?q=1", ORIGIN);
      expect(snapshot(document.head)).toEqual(snapshot(headFor(buildSeoHtmlBlock(expected))));
      expect(document.title).toBe(expected.title);
    },
  );

  it("fills in the runtime shell once and updates it on navigation", () => {
    document.head.innerHTML = '<title>Pandects</title><meta name="robots" content="noindex,follow">';
    applySeo(getSeoForPath("/account", "", ORIGIN));
    expect(document.head.querySelector('meta[name="robots"]')?.getAttribute("content")).toBe("noindex,nofollow");
    applySeo(getSeoForPath("/bulk-data", "", ORIGIN));
    expect(document.head.querySelectorAll('meta[name="robots"]')).toHaveLength(1);
    expect(document.head.querySelectorAll('script[type="application/ld+json"]')).toHaveLength(1);
    expect(document.head.querySelector('link[rel="canonical"]')?.getAttribute("href")).toBe(`${ORIGIN}/bulk-data`);
  });

  it("keeps a served head until the address or its robots rule changes", () => {
    const { origin } = window.location;
    const jsonLd = () => document.head.querySelector('script[type="application/ld+json"]')?.textContent;
    document.head.innerHTML = buildSeoHtmlBlock({
      ...buildSeoPage("/search", "", origin),
      jsonLd: '{"served":true}',
    });
    applySeoForLocation("/search");
    expect(jsonLd()).toBe('{"served":true}');

    applySeoForLocation("/search", "?q=fee");
    expect(document.head.querySelector('meta[name="robots"]')?.getAttribute("content")).toBe("noindex,follow");
    applySeoForLocation("/about");
    expect(jsonLd()).toBe(buildSeoPage("/about", "", origin).jsonLd);
  });

  it("leaves the search policy of a served agreement alone", () => {
    const path = "/agreements/0fda38e0-7c88-50ad-ae06-b69ce29d868e";
    // The served address is the public one, whatever host shows the page.
    document.head.innerHTML = buildSeoHtmlBlock({ ...buildSeoPage(path, "", ORIGIN), robots: "index,follow" });
    document.title = "The deal";
    for (const [address, search] of [[path, ""], [path, "?focusSectionUuid=x"], [path.toUpperCase().replace("/AGREEMENTS", "/agreements"), ""]]) {
      applySeoForLocation(address, search);
      expect(document.head.querySelector('meta[name="robots"]')?.getAttribute("content")).toBe("index,follow");
      expect(document.title).toBe("The deal");
    }
    applySeoForLocation(`${path}/transaction-structure`);
    expect(document.head.querySelector('meta[name="robots"]')?.getAttribute("content")).toBe("noindex,follow");
  });

  it("writes the 22 meta tags and the canonical link", () => {
    const head = headFor(buildSeoHtmlBlock(buildSeoPage("/", "", ORIGIN)));
    expect(head.querySelectorAll("meta")).toHaveLength(22);
    expect(head.querySelectorAll('link[rel="canonical"]')).toHaveLength(1);
  });
});
