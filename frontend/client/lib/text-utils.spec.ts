import { describe, expect, it } from "vitest";
import { TEXT_TRUNCATION_LENGTH } from "./constants";
import {
  decodeXmlEntities,
  escapeRegExp,
  formatFilterOption,
  pluralize,
  pluralizeLabel,
  splitFindSegments,
  truncateText,
} from "./text-utils";

describe("decodeXmlEntities", () => {
  it("decodes the named entities", () => {
    expect(decodeXmlEntities("A &amp; B &lt;c&gt; &quot;d&quot; &apos;e&apos;")).toBe(
      "A & B <c> \"d\" 'e'",
    );
  });

  it("decodes decimal and hex character references", () => {
    expect(decodeXmlEntities("&#167; &#x2014; &#x41; &#128512;")).toBe("\u00a7 \u2014 A \u{1F600}");
  });

  it("decodes only one level, so escaped entities stay escaped once", () => {
    expect(decodeXmlEntities("&amp;amp; &amp;lt;")).toBe("&amp; &lt;");
  });

  it("leaves unknown or malformed entities as they are", () => {
    expect(decodeXmlEntities("&nbsp; &copy; & &#; &#xZZ; plain")).toBe(
      "&nbsp; &copy; & &#; &#xZZ; plain",
    );
    // Only a lowercase x starts a hex reference.
    expect(decodeXmlEntities("&#X41;")).toBe("&#X41;");
  });
});

describe("truncateText", () => {
  it("keeps short text and flags no tooltip", () => {
    expect(truncateText("short", 10)).toEqual({ truncated: "short", needsTooltip: false });
    expect(truncateText("exactly10!", 10)).toEqual({ truncated: "exactly10!", needsTooltip: false });
  });

  it("cuts long text, adds an ellipsis and flags a tooltip", () => {
    expect(truncateText("abcdefghijk", 10)).toEqual({ truncated: "abcdefghij...", needsTooltip: true });
  });

  it("uses the shared default length", () => {
    const text = "x".repeat(TEXT_TRUNCATION_LENGTH + 1);
    expect(truncateText(text).truncated).toBe(`${"x".repeat(TEXT_TRUNCATION_LENGTH)}...`);
  });
});

describe("pluralizeLabel", () => {
  it("uses the mapped label for known filters", () => {
    expect(pluralizeLabel("Target")).toBe("targets");
    expect(pluralizeLabel("Target counsel")).toBe("firms");
    expect(pluralizeLabel("Acquirer industry")).toBe("industries");
  });

  it("adds an s to other labels", () => {
    expect(pluralizeLabel("Region")).toBe("Regions");
  });
});

describe("formatFilterOption", () => {
  it("replaces underscores and uses sentence case", () => {
    expect(formatFilterOption("all_cash")).toBe("All cash");
    expect(formatFilterOption("STOCK_AND_CASH")).toBe("Stock and cash");
    expect(formatFilterOption("")).toBe("");
  });
});

describe("pluralize", () => {
  it("handles y, s and plain endings", () => {
    expect(pluralize("industry")).toBe("industries");
    expect(pluralize("status")).toBe("statuses");
    expect(pluralize("firm")).toBe("firms");
  });
});

describe("escapeRegExp", () => {
  it("makes every regex special character literal", () => {
    const special = ".*+?^${}()|[]\\";
    expect(new RegExp(escapeRegExp(special)).test(`x${special}y`)).toBe(true);
    expect(escapeRegExp("a.b")).toBe("a\\.b");
    expect(escapeRegExp("plain words")).toBe("plain words");
  });
});

describe("splitFindSegments", () => {
  it("alternates plain and matching segments", () => {
    expect(splitFindSegments("a tax b TAX", /tax/gi)).toEqual([
      { text: "a ", hit: false },
      { text: "tax", hit: true },
      { text: " b ", hit: false },
      { text: "TAX", hit: true },
    ]);
  });

  it("skips zero-length matches", () => {
    expect(splitFindSegments("baab", /a*/g)).toEqual([
      { text: "b", hit: false },
      { text: "aa", hit: true },
      { text: "b", hit: false },
    ]);
    expect(splitFindSegments("abc", /x|/g)).toEqual([{ text: "abc", hit: false }]);
  });

  it("returns one plain segment without a regex, a hit or text", () => {
    expect(splitFindSegments("abc", null)).toEqual([{ text: "abc", hit: false }]);
    expect(splitFindSegments("abc", /z/g)).toEqual([{ text: "abc", hit: false }]);
    expect(splitFindSegments("", /a/g)).toEqual([{ text: "", hit: false }]);
  });

  it("starts from the beginning even if the regex was used before", () => {
    const regex = /a/g;
    regex.lastIndex = 2;
    expect(splitFindSegments("aa", regex)).toEqual([
      { text: "a", hit: true },
      { text: "a", hit: true },
    ]);
  });
});
