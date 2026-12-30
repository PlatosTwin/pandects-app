// @vitest-environment jsdom
import { act, cleanup, renderHook, type RenderHookResult } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { AgreementTextSize } from "./reader-preferences";
import { useKeepPlace } from "./use-keep-place";

/**
 * A page of paragraphs, each 1,000 letters long. A line is 20px tall, and a
 * letter is 10px wide unless the text size changes.
 */
const LETTERS = 1000;
const LINE = 20;
let width: number;
let header: number;
let contentResized: () => void;
/** Width of a letter. */
let letter: number;
/** Height of what stands above the text. */
let above: number;

const lineOf = (offset: number) => Math.floor(offset / (width / letter));
const heightOf = () => Math.ceil(LETTERS / (width / letter)) * LINE;
/** A region starts where its first paragraph does. */
const topOf = (element: Element) => {
  const block = element.matches("[data-anchor]") ? element : element.querySelector("[data-anchor]")!;
  return [...document.querySelectorAll("[data-anchor]")].indexOf(block) * heightOf() + above - window.scrollY;
};

/** The letter at the start of the line below the header, counted from the start of the text. */
const lettersRead = () => {
  const y = window.scrollY + header + 36;
  const paragraph = Math.floor(y / heightOf());
  return paragraph * LETTERS + Math.floor((y - paragraph * heightOf()) / LINE) * (width / letter);
};

function setWidth(next: number, browserScroll?: number) {
  width = next;
  if (browserScroll !== undefined) window.scrollY = browserScroll;
  window.dispatchEvent(new Event("resize"));
  window.dispatchEvent(new Event("scroll"));
}
function scrollBy(y: number) {
  window.scrollY = y;
  window.dispatchEvent(new Event("scroll"));
  vi.advanceTimersByTime(150);
}

function paragraphs(parent: Element, container: string, count: number) {
  for (let i = 0; i < count; i++) {
    const block = document.createElement("div");
    block.setAttribute("data-anchor", `${container}/${i}`);
    block.textContent = "a".repeat(LETTERS);
    parent.append(block);
  }
}

let view: RenderHookResult<() => void, { showBodyOnly: boolean; textSize: AgreementTextSize }>;
let root: HTMLElement;

beforeEach(() => {
  vi.useFakeTimers();
  width = 400;
  header = 100;
  above = 0;
  letter = 10;
  root = document.createElement("div");
  paragraphs(root, "s1", 40);
  document.body.append(root);
  vi.stubGlobal("scrollY", 0);
  vi.stubGlobal("scrollTo", vi.fn(({ top }: ScrollToOptions) => {
    window.scrollY = top!;
    window.dispatchEvent(new Event("scroll"));
  }));
  vi.stubGlobal("ResizeObserver", class {
    constructor(run: () => void) { contentResized = run; }
    observe() {}
    disconnect() {}
  });
  vi.spyOn(document.documentElement, "clientWidth", "get").mockImplementation(() => width);
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    return new DOMRect(0, topOf(this), width, heightOf());
  });
  vi.spyOn(document, "createRange").mockImplementation(() => {
    const range = new Range();
    range.getClientRects = () => {
      const block = range.startContainer.parentElement!;
      return Object.assign([new DOMRect(0, topOf(block) + lineOf(range.startOffset) * LINE, 10, LINE)], { item: () => null });
    };
    return range;
  });
  const contentRef = { current: root };
  const servedPlaceRef = { current: null };
  const measureBottom = () => header;
  view = renderHook((options) => useKeepPlace({ contentRef, measureBottom, docReady: true, servedPlaceRef, ...options }), {
    initialProps: { showBodyOnly: false as boolean, textSize: "medium" as AgreementTextSize },
  });
});

afterEach(() => {
  cleanup();
  document.body.replaceChildren();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("useKeepPlace", () => {
  it("keeps the words when a phone turns and the browser goes to the top", () => {
    scrollBy(10_000);
    const words = lettersRead();
    expect(words).toBeGreaterThan(19_000);
    header = 48;
    setWidth(800, 0);
    expect(Math.abs(lettersRead() - words)).toBeLessThanOrEqual(80);
    vi.advanceTimersByTime(600);
    header = 100;
    setWidth(400, 0);
    expect(window.scrollY).toBe(10_000);
  });

  it("holds the words while the new width renders in steps", () => {
    scrollBy(10_000);
    const words = lettersRead();
    setWidth(800, 0);
    vi.advanceTimersByTime(300);
    // The phone layout gives way to the layout for wide screens.
    header = 160;
    act(() => contentResized());
    expect(Math.abs(lettersRead() - words)).toBeLessThanOrEqual(80);
  });

  it("holds the words when the contents panel goes after the resize event", () => {
    scrollBy(10_000);
    const words = lettersRead();
    // The panel stands above the text until React removes it. The text keeps its size.
    above = 22_000;
    setWidth(390, 10_000);
    above = 0;
    vi.advanceTimersByTime(20);
    expect(Math.abs(lettersRead() - words)).toBeLessThanOrEqual(40);
  });

  it("gives way to the reader", () => {
    scrollBy(10_000);
    setWidth(800, 0);
    window.dispatchEvent(new Event("touchstart"));
    scrollBy(2_000);
    contentResized();
    expect(window.scrollY).toBe(2_000);
    const words = lettersRead();
    vi.advanceTimersByTime(200);
    setWidth(400);
    expect(Math.abs(lettersRead() - words)).toBeLessThanOrEqual(80);
  });

  it("goes on reading the place after the window gets another width under an open dialog", () => {
    scrollBy(10_000);
    // The dialog hides the scroll bar, so the page is wider while it is open. That sends no event.
    width = 420;
    setWidth(410);
    vi.advanceTimersByTime(600);
    width = 390;
    scrollBy(20_000);
    vi.advanceTimersByTime(300);
    const words = lettersRead();
    setWidth(370);
    expect(Math.abs(lettersRead() - words)).toBeLessThanOrEqual(80);
  });

  it("does not move the page for a keyboard or a panel", () => {
    scrollBy(10_000);
    vi.mocked(window.scrollTo).mockClear();
    window.dispatchEvent(new Event("resize"));
    contentResized();
    vi.advanceTimersByTime(1000);
    expect(window.scrollTo).not.toHaveBeenCalled();
  });

  it("leaves the top of the page alone", () => {
    width = 400;
    window.dispatchEvent(new Event("scroll"));
    vi.mocked(window.scrollTo).mockClear();
    setWidth(800, 0);
    expect(window.scrollY).toBe(0);
  });
});

describe("useKeepPlace with Show body only", () => {
  /** 10 paragraphs of front matter, 30 of the body and 10 signature pages. */
  function render(showBodyOnly: boolean) {
    root.replaceChildren();
    for (const [region, count] of [["frontMatter", 10], ["body", 30], ["sigPages", 10]] as const) {
      if (region !== "body" && showBodyOnly) continue;
      const parent = showBodyOnly ? root : root.appendChild(document.createElement("section"));
      if (!showBodyOnly) parent.setAttribute("data-reader-region", region);
      paragraphs(parent, region, count);
    }
  }
  const option = (showBodyOnly: boolean, textSize: AgreementTextSize = "medium") => {
    view.result.current();
    render(showBodyOnly);
    letter = textSize === "large" ? 12.5 : 10;
    view.rerender({ showBodyOnly, textSize });
  };
  /** The paragraph at the reading line, and how far into it the line is. */
  const placeRead = () => {
    const y = window.scrollY + header + 36;
    const block = document.querySelectorAll("[data-anchor]")[Math.floor(y / heightOf())];
    return `${block.getAttribute("data-anchor")} ${y % heightOf()}`;
  };

  beforeEach(() => render(false));

  it("keeps the words when the option goes on and off", () => {
    scrollBy(12_340);
    const place = placeRead();
    expect(place).toMatch(/^body/);
    option(true);
    expect(placeRead()).toBe(place);
    vi.advanceTimersByTime(600);
    option(false);
    expect(window.scrollY).toBe(12_340);
  });

  it.each([
    ["front matter", 3_000, "body/0 "],
    ["signature pages", 22_000, "body/29 "],
  ])("goes from the %s to the nearest words of the body, and back", (_, y, words) => {
    scrollBy(y);
    option(true);
    expect(placeRead().startsWith(words)).toBe(true);
    vi.advanceTimersByTime(600);
    option(false);
    expect(window.scrollY).toBe(y);
  });

  it.each([["front matter", 3_000], ["body", 12_000]])("goes back to the words of the %s after another text size", (_, y) => {
    scrollBy(y);
    const [paragraph] = placeRead().split(" ");
    option(true);
    vi.advanceTimersByTime(600);
    option(true, "large");
    act(() => contentResized());
    vi.advanceTimersByTime(600);
    option(false, "large");
    expect(placeRead().split(" ")[0]).toBe(paragraph);
    vi.advanceTimersByTime(600);
    option(false);
    expect(window.scrollY).toBe(y);
  });

  it("keeps the new place when the person reads on before the option goes off", () => {
    scrollBy(3_000);
    option(true);
    vi.advanceTimersByTime(600);
    scrollBy(5_000);
    const place = placeRead();
    option(false);
    expect(placeRead()).toBe(place);
  });

  it("does not move the text when a jump leaves the body-only view", () => {
    scrollBy(3_000);
    option(true);
    vi.mocked(window.scrollTo).mockClear();
    render(false);
    view.rerender({ showBodyOnly: false, textSize: "medium" });
    act(() => contentResized());
    vi.advanceTimersByTime(1000);
    expect(window.scrollTo).not.toHaveBeenCalled();
  });
});
