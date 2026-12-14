import { decodeXmlEntities } from "@/lib/text-utils";
import type { XMLNode } from "@/lib/xml-parser";

export interface NormalizedAgreementTocRow {
  kind: "entry" | "heading";
  text: string;
  pageNumber?: string;
}

const NON_BREAKING_CHARS_RE = /[\u00a0\u2007\u202f\u2060\ufeff]/g;
const TOC_HEADER_LINE_RE = /^(?:TABLE OF CONTENTS|\(continued\)|Page)$/i;
const TOC_HEADING_LINE_RE = /^TABLE OF /i;
const TOC_PAGE_NUMBER_RE = /^(?:\d{1,4}|[ivxlcdm]+)$/i;
const TOC_TRAILING_PAGE_RE = /^(.*\S)\s+(?<page>(?:\d{1,4}|[ivxlcdm]+))$/i;
const TOC_DOT_LEADER_RE = /[.\u00b7\u2022\u2024\u2025\u2026\s]+$/u;
const TOC_ENTRY_START_PATTERN =
  "(?:TABLE OF CONTENTS|TABLE OF SCHEDULES AND EXHIBITS|\\(continued\\)|ARTICLE\\s+[IVXLCDM]+\\b|Section\\s+\\d+(?:\\.\\d+)*\\b|Annex\\s+[A-Z0-9]+\\b|Exhibit\\s+[A-Z0-9]+\\b|Schedule\\s+[A-Z0-9]+\\b|Appendix\\s+[A-Z0-9]+\\b)";
const TOC_ENTRY_BREAK_RE = new RegExp(`\\s+(?=${TOC_ENTRY_START_PATTERN})`, "gi");
export const TOC_SUBENTRY_START_RE =
  /^(?:Section|Annex|Exhibit|Schedule|Appendix|\d+(?:\.\d+)+)\b/i;

export function normalizeXmlText(content: string) {
  return decodeXmlEntities(content.replace(NON_BREAKING_CHARS_RE, " "));
}

export function normalizeAgreementTableOfContentsText(
  textChunks: string[],
): NormalizedAgreementTocRow[] {
  const rows: NormalizedAgreementTocRow[] = [];
  const seenHeadings = new Set<string>();

  for (const chunk of textChunks) {
    const lines = normalizeAgreementTocChunk(chunk);

    for (const line of lines) {
      if (TOC_HEADER_LINE_RE.test(line)) {
        continue;
      }

      if (TOC_PAGE_NUMBER_RE.test(line)) {
        const previousRow = rows.at(-1);
        if (previousRow?.kind === "entry" && !previousRow.pageNumber) {
          previousRow.pageNumber = line;
        }
        continue;
      }

      if (TOC_HEADING_LINE_RE.test(line)) {
        const normalizedHeading = line.toUpperCase();
        if (!seenHeadings.has(normalizedHeading)) {
          seenHeadings.add(normalizedHeading);
          rows.push({ kind: "heading", text: line });
        }
        continue;
      }

      const entry = splitAgreementTocLine(line);
      rows.push({
        kind: "entry",
        text: entry.text,
        pageNumber: entry.pageNumber,
      });
    }
  }

  return rows;
}

function normalizeAgreementTocChunk(content: string): string[] {
  const normalized = normalizeXmlText(content)
    .replace(/[^\S\r\n]+/g, " ")
    .replace(/\s*\n\s*/g, "\n")
    .trim();

  if (!normalized) {
    return [];
  }

  const withEntryBreaks = normalized
    .replace(
      /^Page\s+(?=(?:ARTICLE|Section|Annex|Exhibit|Schedule|Appendix)\b)/i,
      "Page\n",
    )
    .replace(TOC_ENTRY_BREAK_RE, "\n");

  return withEntryBreaks
    .split(/\n+/)
    .map((line) => line.trim())
    .filter(Boolean);
}

export function extractAgreementTocTextChunks(children: XMLNode[] | undefined): string[] {
  if (!children) {
    return [];
  }

  return children.flatMap((child) => {
    if (child.type === "text") {
      return child.content;
    }

    if (child.tagName !== "text" || !child.children) {
      return [];
    }

    return child.children
      .filter((grandchild) => grandchild.type === "text")
      .map((grandchild) => grandchild.content);
  });
}

function splitAgreementTocLine(
  line: string,
): { text: string; pageNumber?: string } {
  const match = line.match(TOC_TRAILING_PAGE_RE);
  if (!match?.groups?.page) {
    return { text: line };
  }

  return {
    text: match[1].replace(TOC_DOT_LEADER_RE, "").trim(),
    pageNumber: match.groups.page,
  };
}
