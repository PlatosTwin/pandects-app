import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { taxonomyPattern } from "@/lib/taxonomy-search";
import { highlightTaxonomyLabel } from "./highlight";

const html = (label: string, query: string) =>
  renderToStaticMarkup(<>{highlightTaxonomyLabel(label, taxonomyPattern(query))}</>);

describe("highlightTaxonomyLabel", () => {
  it("returns the label unchanged with no query or no match", () => {
    expect(highlightTaxonomyLabel("Cap Table", taxonomyPattern(""))).toBe("Cap Table");
    expect(highlightTaxonomyLabel("Cap Table", taxonomyPattern("zzz"))).toBe("Cap Table");
    expect(highlightTaxonomyLabel("—", taxonomyPattern("cap"))).toBe("—");
  });

  it("matches across punctuation and case and keeps the original text", () => {
    expect(html("Annual CAP-EX", "capex")).toBe(
      '<span>Annual </span><span class="search-hit font-medium">CAP-EX</span>',
    );
  });

  it("marks what the search matched, with or without the typed spaces", () => {
    const hits = (label: string, query: string) =>
      Array.from(html(label, query).matchAll(/search-hit font-medium">([^<]*)/g), ([, text]) => text);
    expect(hits("Go-Shop / No-Shop", "no shop")).toEqual(["No-Shop"]);
    expect(hits("(Section) 338(h)(10) Election", "338h10")).toEqual(["338(h)(10"]);
    expect(hits("MAE Carveouts", "carve out")).toEqual(["Carveout"]);
    expect(hits("ma.mae.no_mae", "mae")).toEqual(["mae", "mae"]);
    expect(hits("ma.equity.awards", "mae")).toEqual([]);
  });

  it("highlights every match and keeps the text between and after them", () => {
    expect(html("Cap; cap table", "cap")).toBe(
      '<span class="search-hit font-medium">Cap</span>' +
        "<span>; </span>" +
        '<span class="search-hit font-medium">cap</span>' +
        "<span> table</span>",
    );
  });
});
