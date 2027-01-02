import { useLayoutEffect, type RefObject } from "react";
import { READER_JUMP_GAP } from "@/lib/scroll";
import { locatePoint } from "./reader-place";

/**
 * The place of a visitor in the page nginx served, so that the reader opens on
 * the same words. The text of an agreement can take seconds to come, and people
 * scroll before it does.
 */
export interface ServedPlace {
  /** The person scrolled there. A link target or a saved place then has to wait. */
  byPerson: boolean;
  /** How far down the window the words were. */
  top: number;
  part: "opening" | "outline" | "about";
  text: string;
  /** Which block of its part it is. */
  index: number;
  /** How many blocks of the opening before it start with the same text, such as "WHEREAS,…". */
  repeats: number;
  /** How far down the window that block starts. */
  blockTop: number;
  /** Letters of the text before the words, without spaces. */
  letters: number;
}

/** Just below the reader's sticky header, whose bottom is at 113 to 146 px. */
const LINE = 120 + 2 * READER_JUMP_GAP;
const ABOUT = ".agreement-about :is(h2, dt, dd, li, p)";
const PARTS = { opening: ".agreement-opening p", outline: ".agreement-outline li", about: ABOUT };

/** The text of a contents row without the rows inside it. */
const ownText = (block: Element) => (block.matches(PARTS.outline) ? block.firstChild : block)?.textContent ?? "";

const squeeze = (value: string) => value.replace(/\s/g, "");
/** The served opening ends in "…" where it is cut. */
const cutText = (value: string) => squeeze(value).replace(/…$/, "");

function topAt(text: Node, offset: number): number {
  const range = document.createRange();
  range.setStart(text, offset);
  range.setEnd(text, offset + 1);
  return range.getClientRects()[0]?.top ?? Infinity;
}

export function readServedPlace(byPerson: boolean): ServedPlace | null {
  const page = document.querySelector(".agreement-page");
  const column = page?.querySelector(".agreement-main")?.getBoundingClientRect();
  if (!page || !column || window.scrollY < 1) return null;
  let place: ServedPlace | null = null;
  let last: Element | null = null;
  for (const [part, selector] of Object.entries(PARTS) as Array<[ServedPlace["part"], string]>) {
    page.querySelectorAll(selector).forEach((block, index) => {
      const { top, left, right } = block.getBoundingClientRect();
      // On a wide screen the contents stand beside the text.
      if (top > LINE || right <= column.left || left >= column.right) return;
      place = { byPerson, top, part, text: ownText(block), index, repeats: 0, blockTop: top, letters: 0 };
      last = block;
    });
  }
  const text = (last as Element | null)?.firstChild;
  const found = place as ServedPlace | null;
  if (found?.part !== "opening" || !text) return found;
  let low = 0;
  let high = found.text.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (topAt(text, middle) <= LINE) low = middle + 1;
    else high = middle;
  }
  // A line often ends in a space. The next letter is on the line below.
  let offset = Math.max(0, low - 1);
  while (offset > 0 && /\s/.test(found.text[offset])) offset -= 1;
  const start = cutText(found.text);
  const before = [...page.querySelectorAll(PARTS.opening)].slice(0, found.index);
  return {
    ...found,
    top: topAt(text, offset),
    letters: squeeze(found.text.slice(0, offset)).length,
    repeats: before.filter((block) => squeeze(ownText(block)).startsWith(start)).length,
  };
}

const words = (text: string) => text.toLowerCase().replace(/^\s*(?:section|§)/, "").match(/[\p{L}\p{N}]+/gu) ?? [];
const startsWith = (row: string[], entry: string[]) => entry.length > 0 && entry.every((word, i) => row[i] === word);

/** How far down the window the same words are in the reader, or the nearest ones that it has. */
export function findServedPlace(root: Element, { part, text, index, repeats, letters }: ServedPlace): number | undefined {
  if (part === "about") return document.querySelectorAll(ABOUT)[index]?.getBoundingClientRect().top;
  // Text that only the served page has, or that is redacted now, goes to the start of the body.
  const blocks = [...root.querySelectorAll<HTMLElement>('[data-anchor^="body/"]')];
  if (part === "outline") {
    const entry = words(text);
    // The printed contents have the same rows around it. An agreement without them has the heading.
    const rows = root.querySelectorAll('[data-reader-region="tableOfContents"] :is([role="list"] > *, [data-anchor])');
    const row = [...rows].find((element) => startsWith(words(rowText(element)), entry)) ??
      [...root.querySelectorAll("[data-section-uuid]")].find((element) =>
        startsWith(words(headingText(element)), entry)) ?? blocks[0];
    return row?.getBoundingClientRect().top;
  }
  const start = cutText(text);
  const same = blocks.filter((element) => squeeze(element.textContent ?? "").startsWith(start));
  const block = same[repeats] ?? same.at(-1);
  if (!block) return blocks[0]?.getBoundingClientRect().top;
  let offset = 0;
  const source = block.textContent ?? "";
  for (let left = letters; offset < source.length && (left > 0 || /\s/.test(source[offset])); offset += 1) {
    if (!/\s/.test(source[offset])) left -= 1;
  }
  return locatePoint(root, { kind: "paragraph", key: block.dataset.anchor!, offset })?.top;
}

/** A row of the printed contents without its page number. */
const rowText = (row: Element) => (row.matches('[role="listitem"]') ? row.firstElementChild : row)?.textContent ?? "";

/** The printed heading. The label has it whole when its number stands in the margin. */
function headingText(section: Element): string {
  const heading = section.querySelector("h2, h3");
  return heading?.getAttribute("aria-label") ?? heading?.textContent ?? "";
}

const INPUTS = ["wheel", "touchstart", "pointerdown", "keydown"];
/** No part of this document has shown the served page yet. */
let first = true;

/**
 * Keeps the place in the served page for the reader that replaces it. The
 * cleanup runs before the page leaves the document, also while it still scrolls.
 */
export function useServedPlace(placeRef: RefObject<ServedPlace | null>) {
  useLayoutEffect(() => {
    // Nothing else scrolls a page opened by a link, and people scroll before this code
    // has loaded. After a reload or Back, the browser scrolls too.
    const [load] = performance.getEntriesByType?.("navigation") as PerformanceNavigationTiming[] ?? [];
    const arrival = first;
    const opened = arrival && load?.type === "navigate";
    // The served page is short, so a reload far down the text shows its end. A person
    // who scrolls there looks for the place they had, and the reader still goes to it.
    const returns = (load?.type === "reload" || load?.type === "back_forward") &&
      window.history.state?.usr?.readerY != null;
    first = false;
    // The note that the text did not load goes above the page, and goes away on a retry.
    const place = placeRef.current;
    const block = place && document.querySelectorAll(`.agreement-page ${PARTS[place.part]}`)[place.index];
    if (block) window.scrollBy({ top: block.getBoundingClientRect().top - place.blockTop });
    let byPerson = place?.byPerson ?? false;
    let input = false;
    const onInput = () => { input = true; };
    const onScroll = () => { byPerson ||= input && !returns; };
    for (const type of INPUTS) window.addEventListener(type, onInput, { passive: true, capture: true });
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      for (const type of INPUTS) window.removeEventListener(type, onInput, { capture: true });
      window.removeEventListener("scroll", onScroll);
      // After a sign-in the page stands in for the reader for a moment. The reader has its own place then.
      placeRef.current = arrival || place || byPerson ? readServedPlace(byPerson || opened) : null;
    };
  }, [placeRef]);
}
