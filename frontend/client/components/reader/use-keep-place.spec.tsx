// @vitest-environment jsdom
import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useKeepPlace } from "./use-keep-place";

/**
 * A page of paragraphs, each 1,000 letters long. A line is 20px tall and holds
 * a letter for each 10px of the page's width.
 */
const LETTERS = 1000;
const LINE = 20;
let width: number;
let header: number;
let contentResized: () => void;

const lineOf = (offset: number) => Math.floor(offset / (width / 10));
const heightOf = () => Math.ceil(LETTERS / (width / 10)) * LINE;
const indexOf = (block: Element) => Number(block.getAttribute("data-anchor")!.split("/")[1]);
const topOf = (block: Element) => indexOf(block) * heightOf() - window.scrollY;

/** The letter at the start of the line below the header, counted from the start of the text. */
const lettersRead = () => {
  const y = window.scrollY + header + 36;
  const paragraph = Math.floor(y / heightOf());
  return paragraph * LETTERS + Math.floor((y - paragraph * heightOf()) / LINE) * (width / 10);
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

beforeEach(() => {
  vi.useFakeTimers();
  width = 400;
  header = 100;
  const root = document.createElement("div");
  for (let i = 0; i < 40; i++) {
    const block = document.createElement("div");
    block.setAttribute("data-anchor", `s1/${i}`);
    block.textContent = "a".repeat(LETTERS);
    root.append(block);
  }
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
  const measureBottom = () => header;
  renderHook(() => useKeepPlace({ contentRef, measureBottom, docReady: true }));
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

  it("does not move the page for a keyboard, a panel, or another text size", () => {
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
