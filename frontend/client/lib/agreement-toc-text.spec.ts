import { describe, expect, it } from "vitest";
import {
  normalizeAgreementTableOfContentsText,
  normalizeXmlText,
} from "./agreement-toc-text";

describe("normalizeXmlText", () => {
  it("replaces non-breaking and word-joining spaces with regular spaces", () => {
    const input = "A\u00a0B\u2007C\u202fD\u2060E\ufeffF";
    expect(normalizeXmlText(input)).toBe("A B C D E F");
  });

  it("leaves normal whitespace intact", () => {
    const input = "Line 1\n  Line 2\tLine 3";
    expect(normalizeXmlText(input)).toBe(input);
  });
});

describe("normalizeAgreementTableOfContentsText", () => {
  it("attaches split page-number lines to the preceding TOC entry", () => {
    expect(
      normalizeAgreementTableOfContentsText([
        "TABLE OF CONTENTS",
        "ARTICLE I THE MERGER",
        "6",
        "1.1 The Merger 6",
        "1.2 The Closing 6",
        "1.3 Effective Date and Time",
        "6",
        "1.4 Certificate of Formation and Bylaws of the Surviving Corporation",
        "6",
      ]),
    ).toEqual([
      { kind: "entry", text: "ARTICLE I THE MERGER", pageNumber: "6" },
      { kind: "entry", text: "1.1 The Merger", pageNumber: "6" },
      { kind: "entry", text: "1.2 The Closing", pageNumber: "6" },
      {
        kind: "entry",
        text: "1.3 Effective Date and Time",
        pageNumber: "6",
      },
      {
        kind: "entry",
        text: "1.4 Certificate of Formation and Bylaws of the Surviving Corporation",
        pageNumber: "6",
      },
    ]);
  });

  it("splits OCR-flattened TOC runs into distinct rows", () => {
    expect(
      normalizeAgreementTableOfContentsText([
        "Page ARTICLE I DEFINITIONS AND RULES OF CONSTRUCTION 2 Section 1.1 Defined Terms 2 Section 1.2 Certain References 2 ARTICLE II THE MERGER 3 Section 2.1 The Merger 3",
      ]),
    ).toEqual([
      {
        kind: "entry",
        text: "ARTICLE I DEFINITIONS AND RULES OF CONSTRUCTION",
        pageNumber: "2",
      },
      { kind: "entry", text: "Section 1.1 Defined Terms", pageNumber: "2" },
      {
        kind: "entry",
        text: "Section 1.2 Certain References",
        pageNumber: "2",
      },
      { kind: "entry", text: "ARTICLE II THE MERGER", pageNumber: "3" },
      { kind: "entry", text: "Section 2.1 The Merger", pageNumber: "3" },
    ]);
  });

  it("deduplicates repeated TOC heading rows", () => {
    expect(
      normalizeAgreementTableOfContentsText([
        "TABLE OF SCHEDULES AND EXHIBITS",
        "Schedule A - Definitions ix",
        "TABLE OF SCHEDULES AND EXHIBITS",
        "Exhibit B - Form of Certificate x",
      ]),
    ).toEqual([
      { kind: "heading", text: "TABLE OF SCHEDULES AND EXHIBITS" },
      { kind: "entry", text: "Schedule A - Definitions", pageNumber: "ix" },
      {
        kind: "entry",
        text: "Exhibit B - Form of Certificate",
        pageNumber: "x",
      },
    ]);
  });

  it("attaches standalone roman-numeral page lines to preceding entries", () => {
    expect(
      normalizeAgreementTableOfContentsText([
        "ARTICLE I DEFINITIONS",
        "iv",
        "Section 1.1 Defined Terms",
        "v",
      ]),
    ).toEqual([
      { kind: "entry", text: "ARTICLE I DEFINITIONS", pageNumber: "iv" },
      { kind: "entry", text: "Section 1.1 Defined Terms", pageNumber: "v" },
    ]);
  });
});
