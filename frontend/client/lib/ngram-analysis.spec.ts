import { describe, it, expect } from "vitest";
import { extractNgrams, highlightPhrase, tokenize } from "./ngram-analysis";

describe("tokenize", () => {
  it("lowercases and splits on whitespace, drops punctuation", () => {
    expect(tokenize("The Parties' Agreement.")).toEqual(["the", "parties", "agreement"]);
  });
});

describe("extractNgrams", () => {
  it("counts printed ligatures like ordinary letters and highlights the original spelling", () => {
    const printed = "Conﬁdential tax information";
    const [match] = extractNgrams([printed, "Confidential tax information"]);
    expect(match).toEqual({
      phrase: "confidential tax information", clauseCount: 2, totalOccurrences: 2, wordCount: 3,
    });
    expect(highlightPhrase(printed + ".", match.phrase)).toEqual([
      { text: printed, hit: true },
      { text: ".", hit: false },
    ]);
    expect(highlightPhrase("Confidential tax information", printed)[0].hit).toBe(true);
  });

  it("returns phrases that appear in at least minClauseCount clauses", () => {
    const texts = [
      "The parties hereby agree to indemnify the seller for tax liabilities.",
      "The parties hereby agree to indemnify the buyer for tax matters.",
      "Nothing in common here.",
    ];
    const result = extractNgrams(texts, { minN: 3, maxN: 5, minClauseCount: 2, topK: 10 });
    expect(result.length).toBeGreaterThan(0);
    const phrases = result.map((r) => r.phrase);
    expect(phrases.some((p) => p.includes("parties hereby agree"))).toBe(true);
  });

  it("deduplicates shorter substrings with identical clauseCount", () => {
    const texts = [
      "material adverse effect on the company",
      "material adverse effect on the company",
    ];
    const result = extractNgrams(texts, { minN: 3, maxN: 6, minClauseCount: 2, topK: 10 });
    const phrases = result.map((r) => r.phrase);
    expect(phrases).toContain("material adverse effect on the company");
    expect(phrases).not.toContain("material adverse effect");
  });

  it("retains a phrase that only matches part of a word in a longer phrase", () => {
    const phrases = extractNgrams([
      "Prepaid taxes due today", "Prepaid taxes due today", "Paid taxes due", "Paid taxes due",
    ]);
    expect(phrases.map((p) => p.phrase)).toContain("paid taxes due");
  });
});

describe("highlightPhrase", () => {
  it("matches the same tokens as the phrase count, including punctuation and whole words", () => {
    const texts = ["Transfer, stamp and similar taxes.", "TRANSFER / stamp and similar taxes.", "Retransfer stamp and similar taxes."];
    const [common] = extractNgrams(texts, { minN: 5, maxN: 5 });
    expect(common.clauseCount).toBe(2);
    const highlights = texts.map((text) => highlightPhrase(text, common.phrase).filter((part) => part.hit));
    expect(highlights).toEqual([
      [{ text: "Transfer, stamp and similar taxes", hit: true }],
      [{ text: "TRANSFER / stamp and similar taxes", hit: true }],
      [],
    ]);
  });

  it("splits text into matching and non-matching parts", () => {
    const parts = highlightPhrase("This is a tax indemnity clause", "tax indemnity");
    expect(parts).toHaveLength(3);
    expect(parts[1]).toEqual({ text: "tax indemnity", hit: true });
  });

  it("returns whole string unchanged when phrase is empty", () => {
    const parts = highlightPhrase("hello", "");
    expect(parts).toEqual([{ text: "hello", hit: false }]);
  });
});
