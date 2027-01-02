import { describe, expect, it } from "vitest";
import { taxonomySearchHref } from "./taxonomy-nodes";

describe("taxonomySearchHref", () => {
  it("includes clauses inside representations for a tax node, as its count does", () => {
    expect(taxonomySearchHref("tax", "tax.nav.other")).toBe(
      "/search?standard_id=tax.nav.other&mode=tax&include_rep_warranty=true",
    );
  });

  it("filters sections by the node alone", () => {
    expect(taxonomySearchHref("main", "ma.governing_law")).toBe(
      "/search?standard_id=ma.governing_law",
    );
  });
});
