import { describe, expect, it } from "vitest";
import { escapeRegExp, splitFindSegments } from "./text-utils";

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
