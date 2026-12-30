// Some filings print a table of contents with one entry on each line. Others
// run many entries together on one line, with or without page numbers. A title
// can also name a section or a schedule ("5.15 Section 16 Matters"), and an
// index of defined terms puts a reference after each term. The words alone do
// not tell where an entry starts, so follow the page numbers and the numbering.

type Kind = "header" | "article" | "section" | "attachment" | "other";

interface Label {
  kind: Kind;
  /** "ARTICLE IV" is [4], "Section 4.10" is [4, 10]. */
  number: number[];
  length: number;
  /** "4.10" without the word "Section". */
  bare?: boolean;
}

const HEADER_RE = /^(?:TABLE OF CONTENTS(?!\s+(?:and|&)\s)|TABLE OF SCHEDULES AND EXHIBITS|\(\s?continued\s?\)|Pages?(?: No(?:s|umbers?)?\b ?\.?)?)(?=\s|$)/i;
const ARTICLE_RE = /^ARTICLE\s+([IVXLCDM]+|\d{1,2})\b/i;
const SECTION_RE = /^(Section\s+)?(\d{1,3}(?:\.\d{1,3})*)(?![\d(])(?:\.(?!\d))?/i;
/** "Exhibit B-2" and "Schedule 3.1(e)", but not "Schedule Updates", "SCHEDULE OF" or the form "Schedule 13D". */
const ATTACHMENT_RE =
  /^(?:Annex|Exhibit|Schedule|Appendix) (?!1[34][DEFG]\b)["\u201c]?(?:\d+(?:\.\d+)*|([A-Z])\1?\d*|[IVX]+)[A-Z\d]*(?:[-.][A-Z\d]+)*(?:\([A-Za-z\d]+\))*(?![A-Za-z\d])["\u201d]?/i;
const ATTACHMENTS_RE = /(?<![^\s])(?:Disclosure )?(Annex|Exhibit|Schedule|Appendix) ((?:\d+|[A-Z]{1,2}\d*|[IVX]+)(?:[-.][A-Z\d]+)*(?:\([A-Za-z\d]+\))*)(?![A-Za-z\d])/gi;
const ATTACHMENT_LIST_RE = /^(?:(?:LIST|TABLE|INDEX) OF )?(?:EXHIBITS|SCHEDULES|ANNEXES|APPENDICES)(?:,? (?:AND|&) (?:EXHIBITS|SCHEDULES|ANNEXES))?:?$/i;
const REFERENCE =
  "(?:(?:Sections?|Article|Annex|Exhibit|Schedule|Appendix)\\s+(?:\\d+(?:\\.\\d+)*[A-Z]?|[IVXLCDM]+|[A-Z])(?:\\s?\\([A-Za-z\\d]+\\))*|Preamble|Recitals?|Introduction)";
const REFERENCE_END_RE = new RegExp(`\\s${REFERENCE}[.;]?$`, "i");
const REFERENCES_RE = new RegExp(`\\s${REFERENCE}(?=[.;]?(?:\\s|$))`, "gi");
/** A page number after a line of dots or a wide gap can only end an entry. */
const LEADER_PAGE_RE = /(?:[.\u00b7\u2022\u2026](?:\s?[.\u00b7\u2022\u2026]){2,}\s*|\t)(?:\d{1,4}|[ivxl]+)$/;
const SECTION_REFERENCES_RE = /(?:^|\s)Section\s+(\d+)\.(\d+)(\([a-z\d]+\))?/gi;
/** The same for a reference in an index of defined terms: "Closing ...... 1.2(a)". */
const LEADER_REFERENCE_RE = new RegExp(`(?:[.\\u2026]\\s?){3,}(?:(?:ss?\\. ?)?\\d+(?:\\.\\d+)+(?:\\([A-Za-z\\d]+\\))*|${REFERENCE})$`, "i");
const LEADER_RE = /[.\u00b7\u2022\u2026](?:\s?[.\u00b7\u2022\u2026]){3,}$/;
const ONLY_PAGE_RE = /^(?:\d{1,4}|[ivxl]+)$/;
const PAGE_RE = /\s(?:\d{1,4}|[ivxl]+)$/;
/** "Rule 144" and "Section 16" end in a number that is not a page. */
const OWN_NUMBER_RE = /\b(?:ARTICLE|Sections?|Rule|Form|Year|Annex|Exhibit|Schedule|Appendix|Act of)\s+\S+$/i;
/** "under Section 3.2": the label belongs to the title. */
const INSIDE_TITLE_RE = /(?:^|\s)(?:of|under|in|to|and|or|with|by|for|from|per|see|the|disclosure|s ?e ?ctions?|articles?|[&,\u2013\u2014-])$/i;

const ROMAN: Record<string, number> = { I: 1, V: 5, X: 10, L: 50, C: 100, D: 500, M: 1000 };

function articleNumber(text: string): number {
  if (/^\d/.test(text)) return Number(text);
  const values = [...text.toUpperCase()].map((letter) => ROMAN[letter]);
  return values.reduce((sum, value, i) => sum + (value < (values[i + 1] ?? 0) ? -value : value), 0);
}

function readLabel(text: string): Label | null {
  const header = HEADER_RE.exec(text);
  if (header) return { kind: "header", number: [], length: header[0].length };
  const article = ARTICLE_RE.exec(text);
  if (article) return { kind: "article", number: [articleNumber(article[1])], length: article[0].length };
  const section = SECTION_RE.exec(text);
  // "3." is a section, "3" is a page or part of a title.
  if (section && (section[1] || /\./.test(section[0]))) {
    return { kind: "section", number: section[2].split(".").map(Number), length: section[0].length, bare: !section[1] };
  }
  const attachment = ATTACHMENT_RE.exec(text);
  return attachment && { kind: "attachment", number: [], length: attachment[0].length };
}

/** `next` can follow `last` in a table of contents. `loose` allows for numbers that the filing skips. */
function follows(last: number[], next: Label, loose: boolean): boolean {
  const [major, minor = 0] = last;
  const [nextMajor, nextMinor] = next.number;
  if (nextMinor === undefined) {
    return nextMajor === major + 1 || (loose && nextMajor > major && nextMajor <= major + 2);
  }
  if (nextMajor === major) return nextMinor === minor + 1 || (loose && nextMinor > minor);
  return (nextMajor === major + 1 || (loose && nextMajor === major + 2)) && nextMinor <= 1;
}

/** "Section 2.9 Options Section 3.3(a) Consents Section 3.4 Capital": a list of schedules, by section. */
function listsSections(line: string): boolean {
  const places = [...line.matchAll(SECTION_REFERENCES_RE)].map(
    ([, major, minor, part = ""]) => `${major.padStart(3, "0")}.${minor.padStart(3, "0")}${part}`,
  );
  return places.length > 2 && places.every((place, i) => i === 0 || place > places[i - 1]);
}

/** "SCHEDULES PAGE Schedule 1.1(a) Liens Schedule 1.1(b) Knowledge Schedule 3.1 Debt": the labels only go up. */
function listsAttachments(line: string): boolean {
  const last = new Map<string, string>();
  const places = [...line.matchAll(ATTACHMENTS_RE)];
  return places.length > 2 && places.every(([, word, place]) => {
    const before = last.get(word.toUpperCase());
    last.set(word.toUpperCase(), place);
    return before === undefined || before.localeCompare(place, "en", { numeric: true }) < 0;
  });
}

/** Splits lines into entries. It keeps the last number, because an article can continue on the next line. */
export function createTocEntrySplitter(): (line: string) => string[] {
  let last: number[] = [0];
  let lastKind: Kind = "other";

  return (line) => {
    const entries: string[] = [];
    const references = [...line.matchAll(REFERENCES_RE)];
    const opening = readLabel(line);
    const endsInReference = REFERENCE_END_RE.test(line.replace(PAGE_RE, ""));
    const isSectionList = (opening?.kind === "section" || !endsInReference) && listsSections(line);
    const isAttachmentList = (!opening || opening.kind === "attachment") && listsAttachments(line);
    // The terms are in alphabetical order, and their references are not in order.
    const first = references.length > 1 && readLabel(references[0][0].trim());
    const isIndex = first !== false && !opening && endsInReference &&
      !(first && first.kind !== "attachment" && follows(last, first, false));
    const dottedIndex = /(?:[.\u2026]\s?){3,}(?:ss?\. ?)?\d+(?:\.\d+)+\(/.test(line);
    let start = 0;
    let label = opening;
    const enter = () => {
      if (label?.kind === "article" || label?.kind === "section") last = label.number;
      if (label) lastKind = label.kind;
    };
    enter();

    const startsEntry = (at: number, end: number): Label | boolean => {
      // Inside a label, or inside a line of dots.
      if ((label && at - start < label.length) || /[.\u00b7\u2022\u2026]/.test(line[end])) return false;
      const before = line.slice(start, at);
      // Lines can hold thousands of words, so match only the end of the entry.
      const tail = before.slice(-120);
      const after = line.slice(end, end + 80);
      const next = readLabel(after);
      if (label?.kind === "header" && at - start === label.length) return next ?? true;
      const titled = !label || /[A-Za-z]/.test(before.slice(label.length));
      if (titled && LEADER_PAGE_RE.test(tail)) return next ?? true;
      if (LEADER_REFERENCE_RE.test(tail)) return next ?? true;
      if (isIndex && REFERENCE_END_RE.test(tail)) return /^["\u201c'\u2018A-Z\d]/.test(after) && (next ?? true);
      if (isSectionList && /^Section\s+\d+\.\d/i.test(after)) return !INSIDE_TITLE_RE.test(tail) && (next ?? true);
      if (isAttachmentList && after.search(ATTACHMENTS_RE) === 0) return !INSIDE_TITLE_RE.test(tail) && (next ?? true);
      if (!next) return false;
      // The page number of the entry before, at the start of a line.
      if (!label && ONLY_PAGE_RE.test(before)) return next;
      // "Closing ...... 3.2" is a reference when 3.2 is not the next entry.
      const inOrder = next.number.length === 0 || (!dottedIndex && follows(last, next, true));
      if (LEADER_RE.test(tail) && (inOrder || (label && !next.bare))) return next;

      const paged = titled && PAGE_RE.test(tail) && !OWN_NUMBER_RE.test(tail);
      if (next.kind === "header") return (paged || (label?.kind === "attachment" && !titled)) && next;
      if (next.kind === "attachment") {
        if (paged && label) return next;
        const listed = (label ? label.kind : lastKind) === "attachment" || ATTACHMENT_LIST_RE.test(before);
        return !isIndex && listed && !INSIDE_TITLE_RE.test(tail) && next;
      }
      if (paged && label && !next.bare && next.number.length > 1) return next;
      if (!titled && label?.kind === next.kind && String(label.number) === String(next.number)) return next;
      if (!follows(last, next, paged)) return false;
      if (next.bare && !paged && !label && next.number[1] !== 1) return false;
      return (paged || (!isIndex && !INSIDE_TITLE_RE.test(tail))) && next;
    };

    for (const gap of line.matchAll(/\s+/g)) {
      const found = startsEntry(gap.index, gap.index + gap[0].length);
      if (!found) continue;
      entries.push(line.slice(start, gap.index));
      start = gap.index + gap[0].length;
      label = found === true ? null : found;
      enter();
    }
    entries.push(line.slice(start));
    return entries;
  };
}
