import { isTextPoint, pointSelector, resolvePoint, type TextPoint } from "./excerpt-location";

/**
 * A position in the agreement that outlives a reflow, a fold, a reload, and a
 * new copy of the text: a point in a paragraph or heading, and how far down
 * the window it was. It holds offsets only, never words.
 */
export interface ReaderPlace {
  at: TextPoint;
  top: number;
}

/** What a history entry keeps, so that Back, Forward and a reload return to it. */
export interface SavedPosition {
  readerY: number;
  /** The document that saved it, by the time that document opened. */
  readerDocument?: number;
  readerPlace?: ReaderPlace;
}

const BLOCKS = "[data-anchor],[data-section-uuid],[data-reader-region]";

export function isReaderPlace(value: unknown): value is ReaderPlace {
  if (!value || typeof value !== "object") return false;
  const { at, top } = value as Partial<ReaderPlace>;
  return isTextPoint(at) && Number.isFinite(top);
}

function pointOf(block: Element): TextPoint {
  const anchor = block.getAttribute("data-anchor");
  if (anchor) return { kind: "paragraph", key: anchor, offset: 0 };
  const section = block.getAttribute("data-section-uuid");
  if (section) return { kind: "section", key: section, offset: 0 };
  return { kind: "region", key: block.getAttribute("data-reader-region")!, offset: 0 };
}

/** The section or article that has to be open for `point` to be on the page. */
export function containerOf({ kind, key }: TextPoint): string {
  return kind === "paragraph" ? key.slice(0, key.lastIndexOf("/")) : key;
}

/**
 * Where a point is now, with the link or term it falls in. Without the reader
 * index, or while Find replaces the links, the words alone give the position.
 */
export function locatePoint(root: Element, point: TextPoint) {
  const block = root.querySelector<HTMLElement>(pointSelector(point));
  if (!block) return null;
  const text = point.kind === "section" ? null : resolvePoint(block, point, false);
  const link = text?.node.parentElement?.closest<HTMLElement>("a,[data-term-id]") ?? null;
  let rect = link?.getBoundingClientRect();
  if (!rect && text) {
    const range = document.createRange();
    range.setStart(text.node, text.offset);
    range.setEnd(text.node, text.offset + 1);
    rect = range.getClientRects?.()[0];
  }
  rect ??= block.getBoundingClientRect();
  return rect.height ? { element: link ?? block, top: rect.top } : null;
}

/** The place of `point`, to return to later. */
export function placeOf(root: Element, point: TextPoint): ReaderPlace | undefined {
  const found = locatePoint(root, point);
  return found ? { at: point, top: found.top } : undefined;
}

/** The regions around the body, which the body-only view hides, and whether they come after it. */
const AFTER_BODY = new Map([
  ["frontMatter", false], ["tableOfContents", false], ["body", false], ["sigPages", true], ["backMatter", true],
]);

/**
 * Where to go from a point that the body-only view hides: the first words of the
 * body, or its last words when the point comes after it.
 */
export function edgeOfBody(root: Element, point: TextPoint) {
  const after = AFTER_BODY.get(containerOf(point));
  if (after === undefined || root.querySelector("[data-reader-region]")) return null;
  const block = [...root.querySelectorAll(BLOCKS)].at(after ? -1 : 0);
  if (!block) return null;
  const offset = after ? Math.max(0, (block.textContent?.length ?? 0) - 1) : 0;
  return locatePoint(root, { ...pointOf(block), offset });
}

/** The place at the reading line: the last block that starts above it. */
export function placeAtLine(root: Element, line: number): ReaderPlace | undefined {
  const blocks = root.querySelectorAll(BLOCKS);
  let low = 0;
  let high = blocks.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (blocks[middle].getBoundingClientRect().top <= line) low = middle + 1;
    else high = middle;
  }
  return low ? placeOf(root, pointOf(blocks[low - 1])) : undefined;
}

/**
 * The words at the reading line. `placeAtLine` holds the start of the block,
 * which can be far above the window when the paragraph is long, and then a new
 * width puts the reader in another paragraph.
 */
export function wordsAtLine(root: Element, line: number): ReaderPlace | undefined {
  const start = placeAtLine(root, line);
  if (start?.at.kind !== "paragraph") return start;
  let place = start;
  let low = 1;
  let high = root.querySelector(pointSelector(start.at))?.textContent?.length ?? 0;
  while (low < high) {
    const middle = (low + high) >> 1;
    const words = placeOf(root, { ...start.at, offset: middle });
    if (words && words.top <= line) {
      place = words;
      low = middle + 1;
    } else high = middle;
  }
  return place;
}
