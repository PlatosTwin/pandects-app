import { describe, expect, it } from "vitest";
import { agreementTocRows, normalizeXmlText } from "./agreement-toc-text";
import type { XMLNode } from "./xml-parser";

const textElement = (content: string): XMLNode => ({
  type: "tag", tagName: "text", content: "<text>", children: [{ type: "text", content }],
});

/** The rows of a block with one `<text>` element for each string. */
const tocRows = (texts: string[]) =>
  agreementTocRows(texts.map(textElement)).map(({ source: _source, ...row }) => row);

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

describe("agreementTocRows", () => {
  it("attaches split page-number lines to the preceding TOC entry", () => {
    expect(
      tocRows([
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
      tocRows([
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
      tocRows([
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
      tocRows([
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

  // Lines as filed. An article's own number, or the last word of a title, is not a page.
  it.each([
    ["ARTICLE I", "ARTICLE I", undefined],
    ["Article 3", "Article 3", undefined],
    ["Annex I", "Annex I", undefined],
    ["Exhibit C", "Exhibit C", undefined],
    ["WARRANTIES OF PARENT, MERGER SUB I AND MERGER SUB II", "WARRANTIES OF PARENT, MERGER SUB I AND MERGER SUB II", undefined],
    ["Conversion of MBS Textbook Exchange, LLC", "Conversion of MBS Textbook Exchange, LLC", undefined],
    ["ARTICLE I 5", "ARTICLE I", "5"],
    ["ARTICLE V COVENANTS        4", "ARTICLE V COVENANTS", "4"],
    ["SECTION 10.03 Method of Asserting Claims. l", "SECTION 10.03 Method of Asserting Claims", "l"],
    ["Company Disclosure Letter          IV", "Company Disclosure Letter", "IV"],
    ["Section ........ 56", "Section", "56"],
  ])("reads the page number of %j", (line, text, pageNumber) => {
    expect(tocRows([line])).toEqual([{ kind: "entry", text, pageNumber }]);
  });

  it.each([
    ["ANNEXES Annex A Index of Terms Annex B Form of Escrow Agreement Annex C Paying Agent",
      ["ANNEXES", "Annex A Index of Terms", "Annex B Form of Escrow Agreement", "Annex C Paying Agent"]],
    ["Disclosure Schedule 3.2 Options Disclosure Schedule 3.9 Changes Disclosure Schedule 3.10(a) Contracts",
      ["Disclosure Schedule 3.2 Options", "Disclosure Schedule 3.9 Changes", "Disclosure Schedule 3.10(a) Contracts"]],
    // The labels do not go up, so they can be parts of titles.
    ["Changes to Schedule 3.9 and Schedule 3.2 and Schedule 3.1", ["Changes to Schedule 3.9 and Schedule 3.2 and Schedule 3.1"]],
  ])("splits a list of schedules that runs on one line: %j", (line, rows) => {
    expect(tocRows([line]).map((row) => row.text)).toEqual(rows);
  });

  it("reads a very long label in a moment", () => {
    const start = performance.now();
    for (const end of ["\u00e9", "_", "("]) tocRows([`Annex A Terms Annex ${"0".repeat(5000)}${end}`]);
    expect(performance.now() - start).toBeLessThan(1000);
  });

  it("drops the page footer of the contents in front of an entry", () => {
    expect(tocRows(["- iii - Section 8.12 Governing Law 61", "\u2013 iv \u2013 EXHIBITS"])).toEqual([
      { kind: "entry", text: "Section 8.12 Governing Law", pageNumber: "61" },
      { kind: "entry", text: "EXHIBITS" },
    ]);
  });

  it("gives an article the page number printed on the next line", () => {
    expect(tocRows(["ARTICLE I", "1", "DEFINITIONS", "2"])).toEqual([
      { kind: "entry", text: "ARTICLE I", pageNumber: "1" },
      { kind: "entry", text: "DEFINITIONS", pageNumber: "2" },
    ]);
  });

  // Lines as filed. A title can name a section, a schedule, or an article.
  it.each([
    "5.15. Section 16 Matters\t84",
    "Section 9.14 Company Disclosure Schedule\t83",
    "2.24 Inapplicability of Section 203 of the DGCL\t38",
    "Section 6.9 Disclosure Schedule Updates\t42",
    "12.05 Company Disclosure Schedule References\t63",
    "5.5 Proxy Statement; Schedule 13E-3\t37",
    "2.6 Offer Documents and Schedule 14D-9\t21",
    "9.8 Headings and Table of Contents\t43",
    "14.7 Table of Contents and Headings\t56",
    "Section 8.10 Scope of Article VIII\t49",
    "Section 6.6 Effect of Breach of Section 6.7\t48",
    "SECTION 7.05. Section 754 Election\t54",
    "Section 6.36 Exhibit 6.36\t102",
    "Section 2.07 Illustrative Allocation Schedule\t34",
    "Exhibit E Company Disclosure Schedule E-1\t9",
  ])("keeps %j on one row", (line) => {
    const [text, pageNumber] = line.split("\t");
    expect(tocRows([`${text} ${pageNumber}`])).toEqual([{ kind: "entry", text, pageNumber }]);
    expect(tocRows([`${text} ${".".repeat(40)}${pageNumber}`])).toEqual([{ kind: "entry", text, pageNumber }]);
  });

  /** Rows as "text|page". */
  const lines = (texts: string[]) => tocRows(texts).map((row) => [row.text, row.pageNumber].filter(Boolean).join("|"));

  it.each([
    [
      "numbers without the word Section",
      "ARTICLE III THE MERGER........11 3.1. Capital Stock........11 3.2. Section 16 Matters........12 ARTICLE IV CLOSING........13",
      ["ARTICLE III THE MERGER|11", "3.1. Capital Stock|11", "3.2. Section 16 Matters|12", "ARTICLE IV CLOSING|13"],
    ],
    [
      "numbers with page numbers but no dots",
      "9.1 Tax Matters 34 9.2 Employee Matters 35 9.3 Rule 144 Sales 35",
      ["9.1 Tax Matters|34", "9.2 Employee Matters|35", "9.3 Rule 144 Sales|35"],
    ],
    [
      "sections without page numbers",
      "ARTICLE I THE MERGER Section 1.1 The Merger Section 1.2 Closing under Section 2.3 Section 1.3 Effects",
      ["ARTICLE I THE MERGER", "Section 1.1 The Merger", "Section 1.2 Closing under Section 2.3", "Section 1.3 Effects"],
    ],
    [
      "a list of exhibits",
      "Exhibit A Form of Voting Agreement Exhibit B-1 Amendment to Schedule 2.1(b) Exhibit \u201cC\u201d Disclosure Schedule Schedule 3.1(e) Ownership",
      ["Exhibit A Form of Voting Agreement", "Exhibit B-1 Amendment to Schedule 2.1(b)", "Exhibit \u201cC\u201d Disclosure Schedule", "Schedule 3.1(e) Ownership"],
    ],
    [
      "an index of defined terms",
      "Affiliate Section 9.3 Balance Sheet Date Section 4.7(a) Company Disclosure Schedule Article III",
      ["Affiliate Section 9.3", "Balance Sheet Date Section 4.7(a)", "Company Disclosure Schedule Article III"],
    ],
    [
      "an index with dots",
      "Affiliate........ 7.1(h) Agreement........ Preamble Benefit Plans........ 3.11(c) Closing........ 1.2",
      ["Affiliate........ 7.1(h)", "Agreement........ Preamble", "Benefit Plans........ 3.11(c)", "Closing........ 1.2"],
    ],
  ])("splits %s printed on one line", (_name, line, rows) => {
    expect(lines([line])).toEqual(rows);
  });

  it("follows the numbers from one line to the next", () => {
    expect(lines(["ARTICLE I", "THE MERGER 1.1 The Merger", "2 Section 1.2 Closing 3"])).toEqual([
      "ARTICLE I", "THE MERGER", "1.1 The Merger|2", "Section 1.2 Closing|3",
    ]);
  });

  it("joins a number with the title printed on the next line", () => {
    expect(lines(["5.14", "Section 16 Matters", "50", "SECTION", "5.15 Correspondence", "51", "5.16", "Expenses.......... 52"])).toEqual([
      "5.14 Section 16 Matters|50", "SECTION 5.15 Correspondence|51", "5.16 Expenses|52",
    ]);
  });

  it("keeps the terms of an index apart from the section of the term above", () => {
    expect(lines(["Affiliate", "Section 9.3", "Books", "Section 4.7"])).toEqual([
      "Affiliate", "Section 9.3", "Books", "Section 4.7",
    ]);
  });

  it("splits a list of schedules by section", () => {
    expect(lines(["Section 2.9 Options Section 3.3(a) Consents Section 3.4 Capital"])).toEqual([
      "Section 2.9 Options", "Section 3.3(a) Consents", "Section 3.4 Capital",
    ]);
  });

  it("gives an entry the page number printed after dots on the next line", () => {
    expect(lines(["6.1 Conduct of Business", "............. 40", "6.2 Access", "............."])).toEqual([
      "6.1 Conduct of Business|40", "6.2 Access",
    ]);
  });
});
