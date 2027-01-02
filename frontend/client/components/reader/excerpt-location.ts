const attributes = {
  paragraph: "data-anchor",
  section: "data-section-uuid",
  region: "data-reader-region",
} as const;

export const regionNames: Record<string, string> = {
  frontMatter: "Front matter", tableOfContents: "Table of contents",
  body: "Agreement text", sigPages: "Signature pages", backMatter: "Back matter",
};

export interface TextPoint {
  kind: keyof typeof attributes | "document";
  key: string;
  offset: number;
}

export interface ExcerptLocation {
  region: string;
  start: TextPoint;
  end: TextPoint;
}

export function isTextPoint(value: unknown): value is TextPoint {
  if (!value || typeof value !== "object") return false;
  const { kind, key, offset } = value as Partial<TextPoint>;
  return typeof kind === "string" && (kind === "document" || Object.hasOwn(attributes, kind)) &&
    typeof key === "string" && key.length > 0 && typeof offset === "number" && Number.isSafeInteger(offset) && offset >= 0;
}

export function isExcerptLocation(value: unknown): value is ExcerptLocation {
  if (!value || typeof value !== "object") return false;
  const { region, start, end } = value as Partial<ExcerptLocation>;
  return typeof region === "string" && isTextPoint(start) && isTextPoint(end);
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

/** The point where `element` starts, such as a link inside a paragraph. */
export function startPoint(root: Element, element: Element): TextPoint {
  const range = document.createRange();
  range.selectNodeContents(element);
  return textPoint(root, range, false, 0);
}

const READER_UI = "button, [data-section-actions], [data-reader-ui]";

// Selection.toString() can include match announcements and copy confirmations.
// Keep the browser's spacing for ordinary selections. Across controls, use the
// same document text on save and on a later visit with different controls.
export function selectedPassage(range: Range, nativeText: string) {
  const root = range.commonAncestorContainer;
  const element = root instanceof Element ? root : root.parentElement;
  if (!element || element.closest(READER_UI)) return null;
  if (root instanceof Text) return { range, quote: nativeText.trim() };

  let crossedUI = false;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, node => {
    if (!range.intersectsNode(node)) return NodeFilter.FILTER_REJECT;
    if (node instanceof Text) return NodeFilter.FILTER_ACCEPT;
    if (node instanceof Element && node.matches(READER_UI)) {
      crossedUI = true;
      return NodeFilter.FILTER_REJECT;
    }
    return NodeFilter.FILTER_SKIP;
  });
  // Either end of a drag can land in whitespace or on a control.
  const selected = range.cloneRange();
  let started = false;
  let previous: Element | null | undefined;
  let text = "";
  for (let node = walker.nextNode(); node instanceof Text; node = walker.nextNode()) {
    const start = node === range.startContainer ? range.startOffset : 0;
    const end = node === range.endContainer ? range.endOffset : node.length;
    const part = node.data.slice(start, end);
    const block = node.parentElement!.closest("[data-anchor], h2, h3, h3 > [aria-hidden], [role=listitem]");
    if (previous !== undefined && previous !== block) text += "\n";
    previous = block;
    if (part.trim()) {
      if (!started) selected.setStart(node, start);
      started = true;
      selected.setEnd(node, end);
    }
    text += part;
  }
  if (!started) return null;
  return { range: selected, quote: (crossedUI ? text : nativeText).trim() };
}

export function locateExcerpt(root: Element, range: Range, region: string): ExcerptLocation {
  // Match the trimmed quote even when the drag includes an adjacent space.
  const selected = range.toString();
  const start = textPoint(root, range, false, selected.length - selected.trimStart().length);
  const end = textPoint(root, range, true, selected.trimEnd().length - selected.length);
  return { region, start, end };
}

export function resolvePoint(block: Element, point: TextPoint, end: boolean) {
  let offset = point.kind === "section" ? sectionOffset(block, point.offset, "restore", end) : point.offset;
  const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const length = (node as Text).length;
    if (offset < length || (end && offset === length)) {
      // A shorter heading must never move an old offset into a control or
      // paragraph, even if the same word occurs there.
      if (node.parentElement?.closest(READER_UI)) return null;
      if (point.kind === "section" && node.parentElement?.closest("[data-anchor]")) return null;
      return { node: node as Text, offset };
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
    const spansBlocks = block !== endBlock;
    const raw = range.toString();
    const text = spansBlocks ? selectedPassage(range, raw)?.quote : raw;
    if (!text) return null;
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
