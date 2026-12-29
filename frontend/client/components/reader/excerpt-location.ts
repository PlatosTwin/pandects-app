const attributes = {
  paragraph: "data-anchor",
  section: "data-section-uuid",
  region: "data-reader-region",
} as const;

export const regionNames: Record<string, string> = {
  frontMatter: "Front matter", tableOfContents: "Table of contents",
  body: "Agreement text", sigPages: "Signature pages", backMatter: "Back matter",
};

interface TextPoint {
  kind: keyof typeof attributes | "document";
  key: string;
  offset: number;
}

export interface ExcerptLocation {
  region: string;
  start: TextPoint;
  end: TextPoint;
}

function isPoint(value: unknown): value is TextPoint {
  if (!value || typeof value !== "object") return false;
  const { kind, key, offset } = value as Partial<TextPoint>;
  return typeof kind === "string" && (kind === "document" || Object.hasOwn(attributes, kind)) &&
    typeof key === "string" && key.length > 0 && typeof offset === "number" && Number.isSafeInteger(offset) && offset >= 0;
}

export function isExcerptLocation(value: unknown): value is ExcerptLocation {
  if (!value || typeof value !== "object") return false;
  const { region, start, end } = value as Partial<ExcerptLocation>;
  return typeof region === "string" && isPoint(start) && isPoint(end);
}

export function pointSelector({ kind, key }: TextPoint) {
  return kind === "document" ? ".xml-renderer" : `[${attributes[kind]}="${CSS.escape(key)}"]`;
}

// Section offsets use the compact margin number even when Find shows the
// printed prefix. In "§5.2Expenses", offset 4 ends the number or starts the
// caption. In "Section 5.2 Expenses" those are two different positions.
function sectionOffset(block: Element, offset: number, direction: "save" | "restore", end: boolean) {
  if (!block.hasAttribute("data-prefix-expanded")) return offset;
  const printed = block.getAttribute("data-printed-prefix");
  const compact = block.getAttribute("data-compact-prefix");
  if (!printed || !compact) return offset;
  const [from, to] = direction === "save" ? [printed, compact] : [compact, printed];
  if (offset > from.length || (offset === from.length && !end)) return offset + to.length - from.length;
  const number = compact.slice(1);
  const within = offset - from.indexOf(number);
  if (direction === "save" && end && within > number.length) return compact.length;
  return within >= 0 && within <= number.length ? to.indexOf(number) + within : offset;
}

// Find, reading options and collapsing sections all replace text nodes. Keep
// character offsets within the original paragraph instead of live DOM ranges.
function textPoint(root: Element, range: Range, end: boolean, trim: number): TextPoint {
  const node = end ? range.endContainer : range.startContainer;
  const offset = end ? range.endOffset : range.startOffset;
  const element = node instanceof Element ? node : node.parentElement;
  const block = element?.closest("[data-anchor], [data-section-uuid], [data-reader-region]") ?? root;
  const kind = (["paragraph", "section", "region"] as const).find(k => block.hasAttribute(attributes[k]));
  const prefix = document.createRange();
  prefix.selectNodeContents(block);
  prefix.setEnd(node, offset);
  const position = Math.max(0, prefix.toString().length + trim);
  return {
    kind: kind ?? "document",
    key: kind ? block.getAttribute(attributes[kind])! : "document",
    offset: kind === "section" ? sectionOffset(block, position, "save", end) : position,
  };
}

/** A backward drag may end in the trailing space of the preceding paragraph. */
export function firstSelectedText(range: Range) {
  const start = range.startContainer;
  if (!(start instanceof Text) || start === range.endContainer || start.data.slice(range.startOffset).trim()) return range;
  const walker = document.createTreeWalker(range.commonAncestorContainer, NodeFilter.SHOW_TEXT);
  walker.currentNode = start;
  for (let node = walker.nextNode(); node && range.intersectsNode(node); node = walker.nextNode()) {
    if (!node.textContent?.trim()) continue;
    const selected = range.cloneRange();
    selected.setStart(node, 0);
    return selected;
  }
  return range;
}

export function locateExcerpt(root: Element, range: Range, region: string): ExcerptLocation {
  // Match the trimmed quote even when the drag includes an adjacent space.
  const selected = range.toString();
  const start = textPoint(root, range, false, selected.length - selected.trimStart().length);
  const end = textPoint(root, range, true, selected.trimEnd().length - selected.length);
  return { region, start, end };
}

function resolvePoint(block: Element, point: TextPoint, end: boolean) {
  let offset = point.kind === "section" ? sectionOffset(block, point.offset, "restore", end) : point.offset;
  const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const length = (node as Text).length;
    if (offset < length || (end && offset === length)) {
      // Older headings used section offsets. A shorter heading must never
      // move those points into a paragraph, even if the same word occurs there.
      if (point.kind === "section" && node.parentElement?.closest("[data-anchor]")) return null;
      return { node, offset };
    }
    offset -= length;
  }
  return null;
}

// A browser selection can collapse spaces, insert block breaks, or omit a soft
// wrap. Check only the characters at the stored endpoints, never another match.
function samePassage(text: string, quote: string, spansBlocks: boolean) {
  if (text === quote) return true;
  const spaces = (value: string) => value.replaceAll("\t", " ").replaceAll("\n", " ").split(" ").filter(Boolean).join(" ");
  if (spaces(text) === spaces(quote)) return true;
  return spansBlocks && spaces(text.replaceAll("\n", "")) === spaces(quote.replaceAll("\n", ""));
}

// The printed prefix and the margin number are two renderings of the same
// heading. Only substitute the selected prefix at its exact stored position.
function sameHeadingPassage(
  block: Element, { start, end }: ExcerptLocation, text: string, quote: string, spansBlocks: boolean,
) {
  if (start.kind !== "section") return false;
  const printed = block.getAttribute("data-printed-prefix");
  const compact = block.getAttribute("data-compact-prefix");
  if (!printed || !compact || start.offset >= compact.length || (!spansBlocks && end.offset < compact.length)) return false;
  const number = compact.slice(1);
  const numberStart = printed.indexOf(number);
  const printedStart = start.offset === 0 ? 0 : numberStart + start.offset - 1;
  const numberOnly = !spansBlocks && end.offset === compact.length;
  const printedPart = printed.slice(printedStart, numberOnly ? numberStart + number.length : undefined);
  const marginPart = compact.slice(start.offset);
  const visible = block.hasAttribute("data-prefix-expanded") ? printedPart : marginPart;
  if (!text.startsWith(visible)) return false;
  const rest = text.slice(visible.length);
  // A grid column break may contribute whitespace to Selection.toString().
  return [printed.slice(printedStart), marginPart, marginPart + " "].some(prefix =>
    samePassage(prefix + rest, quote, spansBlocks)
  ) || (numberOnly && samePassage(printedPart, quote, false));
}

export function excerptRange(root: Element, block: Element, location: ExcerptLocation, quote?: string): Range | null {
  const start = resolvePoint(block, location.start, false);
  if (!start) return null;
  const endBlock = location.start.kind === location.end.kind && location.start.key === location.end.key
    ? block
    : root.querySelector(pointSelector(location.end));
  const end = endBlock && resolvePoint(endBlock, location.end, true);
  if (quote !== undefined && !end) return null;
  const range = document.createRange();
  range.selectNodeContents(block);
  range.setStart(start.node, start.offset);
  if (end) range.setEnd(end.node, end.offset);
  if (range.collapsed) return null;
  if (quote !== undefined) {
    const text = range.toString();
    const spansBlocks = block !== endBlock;
    if (!samePassage(text, quote, spansBlocks) && !sameHeadingPassage(block, location, text, quote, spansBlocks)) return null;
  }
  return range;
}

/** Old saves have no endpoints. Only a unique literal in the original section is safe. */
export function legacyLocation(root: Element, section: string | null, quote: string): ExcerptLocation | null {
  if (!section || !quote) return null;
  const scope = root.querySelector(`[data-section-uuid="${CSS.escape(section)}"]`);
  if (!scope || scope.querySelector('[data-collapse-toggle][aria-expanded="false"]')) return null;
  // A second occurrence in the heading is just as ambiguous as one in the body.
  const all = scope.textContent ?? "";
  const first = all.indexOf(quote);
  if (first < 0 || first !== all.lastIndexOf(quote)) return null;
  for (const block of scope.querySelectorAll<HTMLElement>("[data-anchor]")) {
    const offset = (block.textContent ?? "").indexOf(quote);
    if (offset < 0) continue;
    const start = { kind: "paragraph" as const, key: block.dataset.anchor!, offset };
    const region = block.closest<HTMLElement>("[data-reader-region]")?.dataset.readerRegion ?? "body";
    return { region, start, end: { ...start, offset: offset + quote.length } };
  }
  return null;
}
