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
const TOC_TRAILING_PAGE_RE = /^(?<title>.*\S)(?<gap>\s+)(?<page>\d{1,4}|[ivxlcdm]+)$/i;
/** The space between a title and its page number: a wide gap, or a line of dots. */
const TOC_PAGE_GAP_RE = /(?:\t|[.\u00b7\u2022\u2024\u2025\u2026]\s*)$/u;
const TOC_BARE_LABEL_RE = /^(?:Page\s+)?(?:ARTICLE|Section|Annex|Exhibit|Schedule|Appendix)$/i;
// Not "Schedule": "Disclosure Schedule 34" is an entry and its page.
const TOC_NUMBERED_LABEL_RE = /\b(?:ARTICLE|Section)$/i;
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

    for (const columns of lines) {
      const line = columns.replace(/\t/g, " ");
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

      const entry = splitAgreementTocLine(columns);
      rows.push({
        kind: "entry",
        text: entry.text,
        pageNumber: entry.pageNumber,
      });
    }
  }

  return rows;
}

/** The lines of one chunk. A tab marks a gap wide enough to separate columns. */
function normalizeAgreementTocChunk(content: string): string[] {
  const normalized = normalizeXmlText(content)
    .replace(/[^\S\r\n]+/g, (gap) => (gap.length > 2 ? "\t" : " "))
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

/**
 * "ARTICLE I" and "MERGER SUB II" end in a number of their own. Filings print
 * roman page numbers in lower case, so an upper-case one is a page only when it
 * stands in the page column.
 */
function endsInOwnNumber(title: string, gap: string, number: string): boolean {
  const column = TOC_PAGE_GAP_RE.test(title + gap);
  if (/^[IVXLCDM]+$/.test(number)) return !column || TOC_BARE_LABEL_RE.test(title);
  return /^\d+$/.test(number) && !column && TOC_NUMBERED_LABEL_RE.test(title);
}

function splitAgreementTocLine(
  line: string,
): { text: string; pageNumber?: string } {
  const { title, gap, page } = line.match(TOC_TRAILING_PAGE_RE)?.groups ?? {};
  if (!page || endsInOwnNumber(title, gap, page)) {
    return { text: line.replace(/\t/g, " ") };
  }

  return {
    text: title.replace(TOC_DOT_LEADER_RE, "").replace(/\t/g, " ").trim(),
    pageNumber: page,
  };
}
