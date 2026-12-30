import { describe, expect, it } from "vitest";
import { sourceMatches } from "./normalized-matches";

const found = (text: string, pattern: RegExp) =>
  Array.from(sourceMatches(text, pattern), match => [match.index, match[0]]);

describe("sourceMatches", () => {
  it("matches either kind of quote, at its place in the printed text", () => {
    const text = "Buyer’s and Buyer's “Fee” or \"Fee\"";
    expect(found(text, /buyer's/gi)).toEqual([[0, "Buyer’s"], [12, "Buyer's"]]);
    expect(found(text, /buyer’s/gi)).toEqual([[0, "Buyer’s"], [12, "Buyer's"]]);
    expect(found(text, /"fee"/giu)).toEqual([[20, "“Fee”"], [29, "\"Fee\""]]);
  });

  it("keeps offsets after a soft hyphen and a ligature", () => {
    expect(found("con\u00ADsent; oﬃce’s fee", /consent|office's|fee/g)).toEqual([
      [0, "con\u00ADsent"], [10, "oﬃce’s"], [17, "fee"],
    ]);
  });

  it("keeps a quote apart from other characters", () => {
    expect(found("Buyers and Buyer s", /buyer's/gi)).toEqual([]);
  });
});
