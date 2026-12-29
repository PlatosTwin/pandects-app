import sampleJson from "@/data/sample-agreement.json";
import countsJson from "@/data/sample-agreement-counts.json";
import textUrl from "@/data/sample-agreement-text.json?url";
import { buildAgreementHref } from "@/lib/agreement-links";
import { forPublishedRelease } from "@/lib/published-release";

export interface SampleTopic {
  id: string;
  label: string;
  /** The words of the section that support the topic. Each sits in one paragraph. */
  quotes: string[];
}

export interface SampleSection {
  number: string;
  uuid: string;
  title: string;
  article: string;
  /** Topic selected when the section opens. */
  firstTopic: string;
  topics: SampleTopic[];
}

/** A section element of the agreement's XML: its attributes and child elements, in order. */
export interface SectionXml {
  attributes: [name: string, value: string][];
  children: [tag: string, value: string][];
}

export interface SectionText extends SectionXml {
  /** Paragraphs of the SEC filing as HTML. Null marks a page break. */
  filing: (string | null)[];
}

interface SampleAgreement {
  agreementUuid: string;
  /** Section shown first. Its XML ships with the page so it can be prerendered. */
  opening: string;
  openingText: SectionXml;
  sections: SampleSection[];
  /** Section ids for the cross-references in the sample text. */
  references: Record<string, string>;
  matches: {
    target: string;
    acquirer: string;
    price: number;
    agreementUuid: string;
    section: string;
    sectionUuid: string;
  }[];
}

// JSON imports widen the attribute and child pairs to string[].
export const sample = sampleJson as unknown as SampleAgreement;

export const openingIndex = sample.sections.findIndex((section) => section.number === sample.opening);

/** Hidden while they belong to an older release than the site shows. */
export const sampleCounts: { matches: number; topics: Record<string, number> } | undefined =
  forPublishedRelease(countsJson);

export function sampleHref(sectionUuid: string, agreementUuid = sample.agreementUuid): string {
  return buildAgreementHref({ agreementUuid, sectionUuid, from: "/#sample" });
}

/** The other sections and the SEC paragraphs, loaded when the viewer is first used. */
export async function fetchSampleText(signal?: AbortSignal): Promise<Record<string, SectionText>> {
  const response = await fetch(textUrl, { signal });
  if (!response.ok) throw new Error(`Sample text returned HTTP ${response.status}`);
  return response.json();
}

export type Range = [start: number, end: number];

/** Where each quote first occurs in `text`. */
export function quoteRanges(text: string, quotes: readonly string[]): Range[] {
  return quotes
    .map((quote): Range => [text.indexOf(quote), text.indexOf(quote) + quote.length])
    .filter(([start]) => start >= 0)
    .sort((a, b) => a[0] - b[0]);
}

export interface TextPart {
  text: string;
  marked: boolean;
}

/**
 * Splits `text` at the edges of `ranges`. `offset` is where `text` starts in the
 * string the ranges index, for text that is drawn in several elements.
 */
export function splitAtRanges(text: string, ranges: readonly Range[], offset = 0): TextPart[] {
  const parts: TextPart[] = [];
  let position = 0;
  for (const [start, end] of ranges) {
    const from = Math.max(position, start - offset);
    const to = Math.min(text.length, end - offset);
    if (to <= from) continue;
    if (from > position) parts.push({ text: text.slice(position, from), marked: false });
    parts.push({ text: text.slice(from, to), marked: true });
    position = to;
  }
  if (position < text.length) parts.push({ text: text.slice(position), marked: false });
  return parts;
}

export interface ReferencePart {
  text: string;
  offset: number;
  /** Set when the text is a cross-reference to a section of the sample agreement. */
  sectionUuid?: string;
}

/** Splits a paragraph at cross-references such as "Section 7.1(b)". */
export function splitReferences(text: string): ReferencePart[] {
  const parts: ReferencePart[] = [];
  let position = 0;
  for (const match of text.matchAll(/Section (\d+\.\d+)(?:\([A-Za-z0-9]+\))*/g)) {
    const sectionUuid = sample.references[match[1]];
    if (!sectionUuid) continue;
    if (match.index > position) parts.push({ text: text.slice(position, match.index), offset: position });
    parts.push({ text: match[0], offset: match.index, sectionUuid });
    position = match.index + match[0].length;
  }
  if (position < text.length) parts.push({ text: text.slice(position), offset: position });
  return parts;
}

export interface FilingRun {
  text: string;
  offset: number;
  bold: boolean;
  italic: boolean;
  underline: boolean;
}

export interface FilingParagraph {
  /** All runs joined, which quotes are matched against. */
  text: string;
  runs: FilingRun[];
  centered: boolean;
  marginTop: string;
  marginLeft: string;
  textIndent: string;
}

/**
 * Reads one paragraph of the SEC filing. Only its words, bold, italic and
 * underline, alignment and indents are kept, so nothing from the filing's
 * markup reaches the page. Each run of white space, hard spaces included,
 * becomes one space, so quotes from the clean text match.
 */
export function parseFilingParagraph(html: string): FilingParagraph {
  const paragraph = new DOMParser().parseFromString(html, "text/html").querySelector("p");
  const runs: FilingRun[] = [];
  let text = "";
  const read = (node: Node, style: Pick<FilingRun, "bold" | "italic" | "underline">) => {
    if (node.nodeType === Node.TEXT_NODE) {
      let value = (node.textContent ?? "").replace(/\s+/g, " ");
      if (!text || text.endsWith(" ")) value = value.trimStart();
      if (!value) return;
      runs.push({ text: value, offset: text.length, ...style });
      text += value;
      return;
    }
    const tag = node.nodeName;
    const next = {
      bold: style.bold || tag === "B",
      italic: style.italic || tag === "I",
      underline: style.underline || tag === "U",
    };
    node.childNodes.forEach((child) => read(child, next));
  };
  if (paragraph) read(paragraph, { bold: false, italic: false, underline: false });
  return {
    text,
    runs,
    centered: paragraph?.getAttribute("align") === "center",
    marginTop: paragraph?.style.marginTop ?? "",
    marginLeft: paragraph?.style.marginLeft ?? "",
    textIndent: paragraph?.style.textIndent ?? "",
  };
}
