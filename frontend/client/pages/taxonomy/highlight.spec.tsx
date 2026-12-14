import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { highlightTaxonomyLabel } from "./highlight";

const html = (label: string, query: string) =>
  renderToStaticMarkup(<>{highlightTaxonomyLabel(label, query)}</>);

describe("highlightTaxonomyLabel", () => {
  it("returns the label unchanged with no query or no match", () => {
    expect(highlightTaxonomyLabel("Cap Table", "")).toBe("Cap Table");
    expect(highlightTaxonomyLabel("Cap Table", "zzz")).toBe("Cap Table");
    expect(highlightTaxonomyLabel("—", "cap")).toBe("—");
  });

  it("matches across punctuation and case and keeps the original text", () => {
    expect(html("Annual CAP-EX", "capex")).toBe(
      '<span>Annual </span><span class="rounded-sm bg-primary/10 font-semibold text-foreground">CAP-EX</span>',
    );
  });

  it("highlights every match and keeps the text between and after them", () => {
    expect(html("Cap; cap table", "cap")).toBe(
      '<span class="rounded-sm bg-primary/10 font-semibold text-foreground">Cap</span>' +
        "<span>; </span>" +
        '<span class="rounded-sm bg-primary/10 font-semibold text-foreground">cap</span>' +
        "<span> table</span>",
    );
  });
});
