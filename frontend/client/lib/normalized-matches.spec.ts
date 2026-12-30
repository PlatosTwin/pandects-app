import { describe, expect, it } from "vitest";
import { foldText, sourceMatches } from "./normalized-matches";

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

  it("ignores accents, at the place of the match in the printed text", () => {
    const text = "Société Générale, Socie\u0301te\u0301 Générale and SOCIETE GENERALE";
    const matches = [[0, "Société Générale"], [18, "Socie\u0301te\u0301 Générale"], [41, "SOCIETE GENERALE"]];
    expect(found(text, new RegExp(foldText("Société Générale"), "gi"))).toEqual(matches);
    expect(found(text, /societe generale/gi)).toEqual(matches);
    expect(found("Socie\u0301te\u0301.", /societe/gi)).toEqual([[0, "Socie\u0301te\u0301"]]);
  });

  it("keeps offsets after one letter that stands for two", () => {
    expect(found("Sacré-Cœur, Œuvre d’été", /coeur|oeuvre|ete/gi)).toEqual([
      [6, "Cœur"], [12, "Œuvre"], [20, "été"],
    ]);
  });

  it("folds the letters that the API folds, and no others", () => {
    expect(foldText("Ångström İstanbul Ελλάς ﬁn Ǿ")).toBe("Angstrom Istanbul Ελλας fin Ø");
    expect(foldText("søren łódź æther đ ß")).toBe("søren łodz æther đ ß");
  });

  it("keeps a quote apart from other characters", () => {
    expect(found("Buyers and Buyer s", /buyer's/gi)).toEqual([]);
  });
});
