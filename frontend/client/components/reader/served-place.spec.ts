// @vitest-environment jsdom
import { renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { findServedPlace, readServedPlace, useServedPlace } from "./served-place";

/** `data-y` is how far down the page an element is. Each letter of a paragraph is 1px below the one before. */
const yOf = (element: Element) => Number(element.closest("[data-y]")?.getAttribute("data-y") ?? 0) - window.scrollY;

const SERVED = `<div class="agreement-page"><div class="agreement-main"><div class="agreement-opening">
<p data-y="200">First words.</p><p data-y="260">By and among Acme, Inc. and Bolt Corp., whic…</p></div></div>
<section class="agreement-outline"><ol><li data-y="500">ARTICLE I THE MERGER<ol><li data-y="530">1.1. Closing.</li><li data-y="560">1.10. Taxes.</li></ol></li></ol></section>
<div class="agreement-main"><section class="agreement-about"><h2 data-y="700">About this agreement</h2><dl><dt data-y="730">Counsel</dt><dd data-y="760">Firm A</dd></dl></section></div></div>`;
const root = document.createElement("div");
const show = (html: string) => { root.innerHTML = html; };
/** Reads the place after a scroll, and says where the reader has it. */
function handOver(y: number, reader: string) {
  show(SERVED);
  window.scrollY = y;
  const place = readServedPlace(true)!;
  show(reader);
  window.scrollY = 0;
  return { place, top: findServedPlace(root, place) };
}

beforeEach(() => {
  document.body.append(root);
  vi.stubGlobal("scrollY", 0);
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    return new DOMRect(0, yOf(this), 100, 10);
  });
  vi.spyOn(document, "createRange").mockImplementation(() => {
    const range = new Range();
    range.getClientRects = () => Object.assign(
      [new DOMRect(0, yOf(range.startContainer.parentElement!) + range.startOffset, 5, 10)], { item: () => null });
    return range;
  });
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("finds the same letter of a paragraph with other spaces and more text", () => {
  const { place, top } = handOver(114, `<p data-anchor="body/0" data-y="1000">First words.</p>
<p data-anchor="body/1" data-y="1100">By  and\n among Acme, Inc. and Bolt Corp., which agree.</p>`);
  expect(place.part).toBe("opening");
  const offset = place.top + 114 - 260;
  expect(offset).toBeGreaterThan(10);
  // Two more spaces stand before the words.
  expect(top).toBe(1100 + offset + 2);
});

it("never takes the space at the end of a line, because the next letter is on the line below", () => {
  show(SERVED);
  const seen = new Set<number>();
  for (let y = 1; y < 100; y += 1) {
    window.scrollY = y;
    const place = readServedPlace(true);
    if (!place) continue;
    const offset = place.top + y - [200, 260][place.index];
    expect(place.text[offset]).toMatch(/\S/);
    if (place.index === 0) seen.add(offset);
  }
  // The space is at 5.
  expect([...seen].slice(0, 6)).toEqual([0, 1, 2, 3, 4, 6]);
});

it("finds a contents row in the printed contents without its page number, or else its heading", () => {
  const rows = `<div data-reader-region="tableOfContents"><div role="list">
<div role="listitem" data-y="50"><span>1.10. Taxes</span><span>9</span></div>
<div role="listitem" data-y="80"><span>1.1. Closing</span><span>10</span></div></div></div>`;
  const body = `<p data-anchor="body/0" data-y="400">First words.</p><div data-section-uuid="a" data-y="900"><h3 aria-label="Section 1.1. Closing.">Closing.</h3></div>`;
  const y = 530 - 170;
  expect(handOver(y, rows + body)).toMatchObject({ place: { part: "outline", text: "1.1. Closing." }, top: 80 });
  expect(handOver(y, body).top).toBe(900);
  expect(handOver(y, '<p data-anchor="body/0" data-y="400">First words.</p>').top).toBe(400);
});

it("finds the same fact below the text", () => {
  const about = SERVED.slice(SERVED.indexOf('<section class="agreement-about">')).replace('data-y="760"', 'data-y="9000"');
  expect(handOver(620, about)).toMatchObject({ place: { part: "about", text: "Firm A" }, top: 9000 });
});

it("keeps the place when a note goes above the page, and that the person scrolled there", () => {
  const scrollBy = vi.fn();
  vi.stubGlobal("scrollBy", scrollBy);
  const placeRef = { current: null };
  show(SERVED);
  const loading = renderHook(() => useServedPlace(placeRef));
  window.dispatchEvent(new Event("wheel"));
  window.scrollY = 114;
  window.dispatchEvent(new Event("scroll"));
  loading.unmount();
  expect(placeRef.current).toMatchObject({ byPerson: true, part: "opening", index: 1 });

  show(SERVED.replace('data-y="260"', 'data-y="308"'));
  const failed = renderHook(() => useServedPlace(placeRef));
  expect(scrollBy).toHaveBeenCalledExactlyOnceWith({ top: 48 });
  failed.unmount();
  expect(placeRef.current).toMatchObject({ byPerson: true });
});

it("finds the cut paragraph among others that start the same", () => {
  show(SERVED.replace("First words.", "WHEREAS, one;").replace("By and among Acme, Inc. and Bolt Corp., whic…", "WHEREAS,…"));
  window.scrollY = 114;
  const place = readServedPlace(true)!;
  expect(place).toMatchObject({ index: 1, repeats: 1 });
  show('<p data-anchor="body/0" data-y="1000">WHEREAS, one;</p><p data-anchor="body/1" data-y="1100">WHEREAS, two;</p>');
  window.scrollY = 0;
  expect(findServedPlace(root, place)).toBeGreaterThanOrEqual(1100);
});

it("leaves the saved place of a reload in charge after a scroll", () => {
  vi.spyOn(performance, "getEntriesByType").mockReturnValue([{ type: "reload" } as PerformanceNavigationTiming]);
  window.history.replaceState({ usr: { readerY: 15_000 } }, "");
  const placeRef = { current: null as ReturnType<typeof readServedPlace> };
  show(SERVED);
  const page = renderHook(() => useServedPlace(placeRef));
  window.dispatchEvent(new Event("wheel"));
  window.scrollY = 114;
  window.dispatchEvent(new Event("scroll"));
  page.unmount();
  window.history.replaceState(null, "");
  expect(placeRef.current?.byPerson).not.toBe(true);
});

it("has no place at the top of the page", () => {
  show(SERVED);
  expect(readServedPlace(true)).toBeNull();
});
