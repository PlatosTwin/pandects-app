import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parseXMLContent } from "@/lib/xml-parser";
import {
  buildReaderOverlay,
  collectTextAnchors,
  declLocation,
  excerpt,
  normalizeOutlineLabel,
  tocEntryOutlineId,
  type ReaderIndex,
  type ReaderOutlineNode,
} from "@/lib/reader-index";

// The same fixture etl/tests/test_reader_offset_contract.py pins on the
// enricher side: expected.json is the enricher's text per anchor key and the
// payload it built (design/smart-reader.md, Section 6.3).
const FIXTURE = new URL(
  "../../../etl/tests/fixtures/reader_offset_contract/",
  import.meta.url,
);
const xml = readFileSync(new URL("agreement.xml", FIXTURE), "utf-8");
const expected = JSON.parse(readFileSync(new URL("expected.json", FIXTURE), "utf-8")) as {
  texts: Record<string, string>;
  payload: Pick<ReaderIndex, "outline" | "terms" | "uses" | "xrefs">;
};

function indexFrom(payload: typeof expected.payload): ReaderIndex {
  return {
    schema: 1,
    enricher: "test",
    agreement_uuid: "contract-doc",
    xml_version: 1,
    stats: {},
    ...payload,
  };
}

it("names each part of the filing that can hold a definition", () => {
  const overlay = buildReaderOverlay(
    indexFrom({ outline: [], terms: [], uses: {}, xrefs: [] }),
    collectTextAnchors(parseXMLContent("<document><body></body></document>")),
  );
  const where = (region: string) => declLocation({ in: region } as Parameters<typeof declLocation>[0], overlay);
  expect(where("tableOfContents")).toBe("the table of contents");
  expect(where("Section 1.1")).toBe("Section 1.1");
});

it("labels sections and subsections with the number that the filing prints", () => {
  const sub = (label: string, title: string, children?: ReaderOutlineNode[]): ReaderOutlineNode =>
    ({ id: `s${label}`, kind: "sub", label, title, anchor: { s: "u", t: 0 }, children });
  const section = (label: string, title: string, extra: Partial<ReaderOutlineNode> = {}): ReaderOutlineNode =>
    ({ id: `s${label}`, kind: "section", label, title, anchor: { s: `u${label}` }, ...extra });
  const outline = [
    section("8.1", "SECTION 8.01. Termination.", { children: [
      sub("8.1(b)", "(b) by either party", [sub("8.1(b)(i)", "")]),
      sub("8.1.2", "8.01.2 Notice."),
    ] }),
    section("8.10", "Section 8.10 Expenses", { children: [sub("8.10(a)", "(a) Fees")] }),
    section("9.1", "9.1 Notices", { children: [sub("9.1(a)", "(a) Form")] }),
    section("9.2", "Section 9.02 Waiver", { inferred: true }),
    section("5A.1", "5A.01 Tax Matters"),
    section("VIII.2", "Section VIII.2 Effect"),
  ];
  const overlay = buildReaderOverlay(
    indexFrom({ outline, terms: [], uses: {}, xrefs: [] }),
    collectTextAnchors(parseXMLContent("<document><body></body></document>")),
  );
  const labels = Object.fromEntries([...overlay.outlineById].map(([id, node]) => [id, node.label]));
  expect(labels).toEqual({
    "s8.1": "8.01", "s8.1(b)": "8.01(b)", "s8.1(b)(i)": "8.01(b)(i)", "s8.1.2": "8.01.2",
    "s8.10": "8.10", "s8.10(a)": "8.10(a)", "s9.1": "9.1", "s9.1(a)": "9.1(a)",
    "s9.2": "9.2", "s5A.1": "5A.01", "sVIII.2": "VIII.2",
  });
  // The cached payload keeps its own labels.
  expect(outline[0].label).toBe("8.1");
  expect(overlay.outlineByUuid.get("u8.1")?.children?.[0].label).toBe("8.01(b)");
  expect(declLocation({ in: "Section 8.1" } as Parameters<typeof declLocation>[0], overlay)).toBe("Section 8.01");
  expect(declLocation({ redacted: true, label: "Section 8.1" } as Parameters<typeof declLocation>[0], overlay))
    .toBe("Section 8.01");
});

it("names the printed number of two sections that share it", () => {
  const twins = (first: string, second: string) => buildReaderOverlay(
    indexFrom({
      outline: [first, second].map((title, i) => (
        { id: `t${i}`, kind: "section", label: "1.1", title, anchor: { s: `u${i}` } })),
      terms: [], uses: {}, xrefs: [],
    }),
    collectTextAnchors(parseXMLContent("<document><body></body></document>")),
  );
  const where = (overlay: ReturnType<typeof twins>) =>
    declLocation({ in: "Section 1.1" } as Parameters<typeof declLocation>[0], overlay);
  expect(where(twins("1.01 Definitions", "1.01 Closing"))).toBe("Section 1.01");
  expect(where(twins("1.01 Definitions", "1.1 Closing"))).toBe("Section 1.1");
});

describe("reader index anchor contract", () => {
  const anchors = collectTextAnchors(parseXMLContent(xml));

  it("gives every <text> element the enricher's key and text", () => {
    expect(Object.fromEntries(anchors.textByKey)).toEqual(expected.texts);
  });

  it("keeps every term use and cross-reference of the enricher's payload", () => {
    const overlay = buildReaderOverlay(indexFrom(expected.payload), anchors);
    const uses = Object.values(expected.payload.uses).reduce((n, rows) => n + rows.length, 0);
    const keptUses = [...overlay.useCounts.values()].reduce((n, c) => n + c, 0);
    expect(keptUses).toBe(uses);
    const keptXrefs = [...overlay.rangesByKey.values()]
      .flat()
      .filter((range) => range.kind === "xref").length;
    expect(keptXrefs).toBe(expected.payload.xrefs.length);
  });

  it("slices the same words the enricher matched, after a non-BMP character", () => {
    const overlay = buildReaderOverlay(indexFrom(expected.payload), anchors);
    const text = anchors.textByKey.get("sec-1-1/1")!;
    const ranges = overlay.rangesByKey.get("sec-1-1/1") ?? [];
    const words = ranges.map((range) => text.slice(range.start, range.end));
    expect(words).toContain("Company");
    expect(words).toContain("Section 2.1(b)");
  });

  it("drops ranges that no longer line up with the text", () => {
    const shifted = structuredClone(expected.payload);
    for (const rows of Object.values(shifted.uses)) {
      for (const row of rows) {
        row[0] += 5;
        row[1] += 5;
      }
    }
    for (const xref of shifted.xrefs) xref.span = [xref.span[0] + 1, xref.span[1] + 1];
    const overlay = buildReaderOverlay(indexFrom(shifted), anchors);
    expect(overlay.useCounts.size).toBe(0);
    expect([...overlay.rangesByKey.values()].flat()).toHaveLength(0);
  });
});

it("counts every use of a term when the index hides some of them", () => {
  const payload = structuredClone(expected.payload);
  const anchors = collectTextAnchors(parseXMLContent(xml));
  const full = buildReaderOverlay(indexFrom(payload), anchors).useCounts;
  const key = Object.keys(payload.uses)[0];
  payload.uses = { [key]: payload.uses[key] };
  for (const term of payload.terms) term.use_count = full.get(term.id) ?? 0;
  const overlay = buildReaderOverlay({ ...indexFrom(payload), is_redacted: true }, anchors);
  for (const term of payload.terms) expect(overlay.useCounts.get(term.id) ?? 0).toBe(full.get(term.id) ?? 0);
  expect([...overlay.rangesByKey.keys()].filter((k) => overlay.rangesByKey.get(k)!.some((r) => r.kind === "term")))
    .toEqual([key]);
});

it.each([["Acquired Companies", "Acquired Company’s"], ["Parties", "Party's"], ["NZ", "NZ’s"]])(
  "counts the possessive of one of the %s as a use", (term, used) => {
    const anchors = collectTextAnchors(parseXMLContent(`<document><body><section uuid="s"><text>The ${used} assets</text></section></body></document>`));
    const index = { ...indexFrom(expected.payload), terms: [{ id: 1, term, confidence: "high", decls: [] }],
      uses: { "s/0": [[4, 4 + used.length, 1]] }, xrefs: [] } as ReaderIndex;
    expect(buildReaderOverlay(index, anchors).useCounts.get(1)).toBe(1);
  });

describe("declaration and subsection anchors", () => {
  const anchors = collectTextAnchors(parseXMLContent(xml));

  it("accepts every declaration and subsection of the enricher's payload", () => {
    const overlay = buildReaderOverlay(indexFrom(expected.payload), anchors);
    const decls = expected.payload.terms.flatMap((term) => term.decls).filter((d) => d.anchor?.t != null);
    expect(overlay.alignedDecls.size).toBe(decls.length);
    const subs = [...overlay.outlineById.values()].filter((node) => node.anchor.t != null);
    expect(subs.length).toBeGreaterThan(0);
    expect(subs.every((node) => overlay.alignedOutline.has(node.id))).toBe(true);
  });

  it("rejects a declaration or subsection whose ordinal moved", () => {
    const moved = structuredClone(expected.payload);
    for (const term of moved.terms) {
      for (const decl of term.decls) if (decl.anchor?.t != null) decl.anchor.t += 1;
    }
    const shiftOutline = (nodes: typeof moved.outline) => {
      for (const node of nodes) {
        if (node.anchor.t != null) node.anchor.t += 1;
        shiftOutline(node.children ?? []);
      }
    };
    shiftOutline(moved.outline);
    const overlay = buildReaderOverlay(indexFrom(moved), anchors);
    expect(overlay.alignedDecls.size).toBe(0);
    expect(overlay.alignedOutline.size).toBe(0);
  });
});

describe("excerpt", () => {
  it("starts at the sentence holding the offset and cuts at a word", () => {
    const text = `First sentence. ${"word ".repeat(200)}`;
    const result = excerpt(text, 20, 50);
    expect(result.text.startsWith("word")).toBe(true);
    expect(result.truncated).toBe(true);
    expect(result.text.length).toBeLessThanOrEqual(50);
  });

  it("starts at a word and marks the cut when the sentence starts too far back", () => {
    const text = `${"incorporated ".repeat(40)}the “Effective Time”. After.`;
    for (let from = 400; from < 414; from++) {
      expect(excerpt(text, from).text).toMatch(/^…incorporated (incorporated )+the “Effective Time”\. After\.$/);
    }
    expect(excerpt("x".repeat(900), 400, 50).text).toBe(`…${"x".repeat(50)}`);
    // Nothing is cut when the text itself starts there.
    expect(excerpt(text, 290).text.startsWith("incorporated")).toBe(true);
  });

  it.each([
    ["Before. The holders of Acme Holdings, Inc. (the “Equity Investors”) agree.", "The holders of Acme Holdings, Inc."],
    ["Before. Oak Fund II, L.P. and Elm Bank, N.A. (the “Equity Investors”) agree.", "Oak Fund II, L.P."],
    ["Before. Any U.S. taxpayer (the “Equity Investors”) may pay by 5:00 p.m. today.", "Any U.S. taxpayer"],
    ["Before. The Act, 15 U.S.C. § 78dd-1 et seq. (the “Equity Investors”).", "The Act, 15 U.S.C."],
    ["Before. A plan under Pub. L. 104-99 and Rev. Proc. 2018-12 (the “Equity Investors”).", "A plan under Pub."],
  ])("does not start after an abbreviation: %s", (text, start) => {
    expect(excerpt(text, text.indexOf("Equity Investors")).text.startsWith(start)).toBe(true);
  });

  it("marks a start inside a sentence", () => {
    const list = "The Seller gives (i) the Shares; (ii) the notes (the “Notes”).";
    expect(excerpt(list, list.indexOf("Notes”")).text).toBe("…(ii) the notes (the “Notes”).");
    const far = `Before. ${"word ".repeat(80)}of Acme, Inc. (the “Buyer”).`;
    expect(excerpt(far, far.indexOf("Buyer”")).text).toMatch(/^…word .*of Acme, Inc\. \(the “Buyer”\)\.$/);
  });
});

describe("printed table of contents entries", () => {
  const node = (
    kind: "article" | "section",
    id: string,
    label: string,
    title: string,
    children?: ReaderOutlineNode[],
  ): ReaderOutlineNode => ({ id, kind, label, title, anchor: { s: `uuid-${id}` }, children });
  const overlayOf = (outline: ReaderOutlineNode[]) =>
    buildReaderOverlay(
      indexFrom({ outline, terms: [], uses: {}, xrefs: [] }),
      collectTextAnchors(parseXMLContent("<document><body></body></document>")),
    );
  const overlay = overlayOf([
    node("article", "a1", "I", "ARTICLE I DEFINITIONS"),
    node("article", "a2", "II", "ARTICLE II SALE AND PURCHASE", [
      node("section", "s2.1", "2.1", "2.1 Purchase and Sale of the Company Capital Stock; Purchase Price."),
      node("section", "s2.2", "2.2", "2.2 Closing Payments."),
    ]),
    node("article", "a5", "V", "ARTICLE V Covenants", [
      node("section", "s5.8", "5.8", "Section 5.08. Retention of Books &amp; Records."),
    ]),
  ]);

  it("links articles and sections by their number", () => {
    expect(tocEntryOutlineId(overlay, "ARTICLE II SALE AND PURCHASE")).toBe("a2");
    expect(
      tocEntryOutlineId(overlay, "2.1 Purchase and Sale of the Company Capital Stock; Purchase Price"),
    ).toBe("s2.1");
    expect(tocEntryOutlineId(overlay, "Section 5.08 Retention of Books & Records")).toBe("s5.8");
    expect(tocEntryOutlineId(overlay, "Article 5 Covenants")).toBe("a5");
  });

  it("accepts a shortened printed heading and a bare number", () => {
    expect(tocEntryOutlineId(overlay, "2.1 Purchase and Sale")).toBe("s2.1");
    expect(tocEntryOutlineId(overlay, "2.2")).toBe("s2.2");
    expect(tocEntryOutlineId(overlay, "1. DEFINITIONS")).toBe("a1");
  });

  it("leaves entries the outline does not hold as plain text", () => {
    expect(tocEntryOutlineId(overlay, "2.5 Outstanding Receivables Amount")).toBeNull();
    expect(tocEntryOutlineId(overlay, "Exhibit A Form of Escrow Agreement")).toBeNull();
    // Same number, different words: an exhibit's own Section 2.2.
    expect(tocEntryOutlineId(overlay, "2.2 Governing Law")).toBeNull();
  });

  it("links an index of defined terms to the place it names", () => {
    expect(tocEntryOutlineId(overlay, "Purchase Price Section 2.1(b)(i)")).toBe("s2.1");
    expect(tocEntryOutlineId(overlay, "\u201cBooks\u201d has the meaning specified in Section 5.08.")).toBe("s5.8");
    expect(tocEntryOutlineId(overlay, "Seller Disclosure Schedule Article II")).toBe("a2");
    // The number of the entry itself decides, not a section in its title.
    expect(tocEntryOutlineId(overlay, "2.5 Effect of Breach of Section 2.1")).toBeNull();
    expect(tocEntryOutlineId(overlay, "Exhibit A Escrow Agreement under Section 2.1")).toBeNull();
  });

  it("does not link a number that two sections share", () => {
    const twice = overlayOf([
      node("section", "s1.1", "1.1", "1.1 Definitions."),
      node("section", "s1.1~2", "1.1", "1.1 Interpretation."),
      node("article", "a5", "5", "ARTICLE 5"),
      node("section", "s5", "5", "5 Covenants."),
      node("section", "s5~2", "5", "5 Conditions."),
    ]);
    expect(tocEntryOutlineId(twice, "1.1 Definitions")).toBeNull();
    // Not Article 5 either: the shared section number is the better reading.
    expect(tocEntryOutlineId(twice, "5 Covenants")).toBeNull();
  });

  it("does not cut a longer number down to an article", () => {
    const bare = overlayOf([
      node("article", "a2", "II", "ARTICLE II"),
      node("article", "a10", "X", "ARTICLE X"),
    ]);
    expect(tocEntryOutlineId(bare, "2.1A Purchase Price Adjustment")).toBeNull();
    expect(tocEntryOutlineId(bare, "10.1(a) Conditions")).toBeNull();
    expect(tocEntryOutlineId(bare, "2. Sale and Purchase")).toBe("a2");
  });

  // The enricher labels "ARTICLE ONE" as "ONE" (its SPELLED_ARTICLE) and gives it the id "a1".
  it("links spelled article numbers both ways", () => {
    const spelled = overlayOf([
      node("article", "a1", "ONE", "ARTICLE ONE DEFINITIONS AND INTERPRETATION"),
      node("article", "a7", "Seven", "Article Seven Covenants"),
      node("article", "a17", "SEVENTEEN", "ARTICLE SEVENTEEN MISCELLANEOUS"),
    ]);
    expect(tocEntryOutlineId(spelled, "ARTICLE ONE Definitions")).toBe("a1");
    expect(tocEntryOutlineId(spelled, "Article 1 Definitions and Interpretation")).toBe("a1");
    expect(tocEntryOutlineId(spelled, "ARTICLE I DEFINITIONS")).toBe("a1");
    expect(tocEntryOutlineId(spelled, "Article 7. Covenants")).toBe("a7");
    expect(tocEntryOutlineId(spelled, "ARTICLE SEVENTEEN Miscellaneous")).toBe("a17");
    expect(tocEntryOutlineId(spelled, "ARTICLE 17 MISCELLANEOUS")).toBe("a17");
    // A spelled entry still needs words that agree.
    expect(tocEntryOutlineId(spelled, "ARTICLE ONE Purchase Price")).toBeNull();
    // A spelled entry finds a Roman or numbered article too.
    expect(tocEntryOutlineId(overlay, "ARTICLE TWO SALE AND PURCHASE")).toBe("a2");
    expect(tocEntryOutlineId(overlay, "Article Five Covenants")).toBe("a5");
  });

  it("does not read a compound spelled number as its first word", () => {
    const twenty = overlayOf([
      node("article", "a20", "TWENTY", "ARTICLE TWENTY MISCELLANEOUS"),
      node("article", "a1", "ONE", "ARTICLE ONE DEFINITIONS"),
    ]);
    expect(tocEntryOutlineId(twenty, "ARTICLE TWENTY-ONE MISCELLANEOUS")).toBeNull();
    expect(tocEntryOutlineId(twenty, "Article Twenty One Miscellaneous")).toBeNull();
    expect(tocEntryOutlineId(twenty, "ARTICLE TWENTY\u2011ONE MISCELLANEOUS")).toBeNull();
    expect(tocEntryOutlineId(twenty, "Article One Hundred Definitions")).toBeNull();
    // The single words still link.
    expect(tocEntryOutlineId(twenty, "ARTICLE TWENTY Miscellaneous")).toBe("a20");
    expect(tocEntryOutlineId(twenty, "ARTICLE ONE - DEFINITIONS")).toBe("a1");
  });

  it("reads Roman, spelled and zero-padded labels as one number", () => {
    expect(normalizeOutlineLabel("IV")).toBe("4");
    expect(normalizeOutlineLabel("FOUR")).toBe("4");
    expect(normalizeOutlineLabel("Twenty")).toBe("20");
    expect(normalizeOutlineLabel("5.08")).toBe("5.8");
    expect(normalizeOutlineLabel("ONE.")).toBe("1");
  });
});

