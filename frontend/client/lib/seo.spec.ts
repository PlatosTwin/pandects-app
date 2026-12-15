// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { buildSeoHtmlBlock, buildSeoPage } from "@shared/seo-helpers.mjs";
import { applySeo, getSeoForPath } from "./seo";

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

  it("writes the 23 meta tags and the canonical link", () => {
    const head = headFor(buildSeoHtmlBlock(buildSeoPage("/", "", ORIGIN)));
    expect(head.querySelectorAll("meta")).toHaveLength(23);
    expect(head.querySelectorAll('link[rel="canonical"]')).toHaveLength(1);
  });
});
