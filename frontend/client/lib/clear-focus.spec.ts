// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";

import { keepFocusClearOfBars, scrollClearOfBars } from "./clear-focus";

const HEIGHT = 900;
type Box = { top: number; height: number; left?: number; width?: number };
let boxes: Map<Element, () => DOMRect>;
let frames: FrameRequestCallback[];

/** Put `box` on the page, or in the viewport when `pinned`. The last box is on top. */
function place(tag: string, box: Box, { pinned = false, style = "", parent = document.body as Element } = {}) {
  const node = document.createElement(tag);
  node.setAttribute("style", style);
  parent.append(node);
  const rect = () => new DOMRect(box.left ?? 0, box.top - (pinned ? 0 : window.scrollY), box.width ?? 1000, box.height);
  node.getBoundingClientRect = rect;
  boxes.set(node, rect);
  return node;
}

const control = (top: number, height = 20, left = 100, width = 200) => place("button", { top, height, left, width });
const topBar = (top: number, height: number) => place("header", { top, height }, { pinned: true, style: `position: sticky; top: ${top}px` });
const bottomBar = (top: number, height: number, left = 0, width = 1000) =>
  place("div", { top, height, left, width }, { pinned: true, style: "position: sticky; bottom: 16px" });
const topOf = (node: Element) => node.getBoundingClientRect().top;

function tabTo(node: HTMLElement) {
  window.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab" }));
  node.focus({ preventScroll: true });
}

function runFrame() {
  for (const run of frames.splice(0)) run(performance.now());
}

beforeAll(() => {
  vi.stubGlobal("innerHeight", HEIGHT);
  keepFocusClearOfBars();
});

beforeEach(() => {
  boxes = new Map();
  frames = [];
  vi.stubGlobal("requestAnimationFrame", (run: FrameRequestCallback) => frames.push(run));
  vi.stubGlobal("cancelAnimationFrame", () => frames.splice(0));
  window.scrollY = 1000;
  window.scrollBy = vi.fn((options?: ScrollToOptions | number) => {
    if (typeof options === "object") window.scrollY = Math.max(0, window.scrollY + (options.top ?? 0));
  });
  document.elementFromPoint = (x, y) =>
    [...boxes].reverse().find(([, rect]) => {
      const box = rect();
      return x >= box.left && x < box.right && y >= box.top && y < box.bottom;
    })?.[0] ?? null;
});

afterEach(() => document.body.replaceChildren());

it("scrolls a control out from under stacked bars at the top, with room for its ring", () => {
  const button = control(1020);
  topBar(0, 66);
  topBar(66, 100);
  scrollClearOfBars(button);
  expect(topOf(button)).toBe(174);
});

it("scrolls a control out from under a floating bar at the bottom, and only if the bar covers it", () => {
  const covered = control(1790, 76, 0, 600);
  const beside = control(1800, 20, 0, 100);
  bottomBar(HEIGHT - 66, 50, 300, 400);
  scrollClearOfBars(beside);
  expect(window.scrollBy).not.toHaveBeenCalled();
  scrollClearOfBars(covered);
  expect(covered.getBoundingClientRect().bottom).toBe(HEIGHT - 66 - 8);
});

it("leaves a control alone when no bar covers it or the page cannot help", () => {
  topBar(0, 66);
  const inSight = control(1066);
  const tall = control(1010, HEIGHT);
  scrollClearOfBars(inSight);
  scrollClearOfBars(tall);

  const bar = topBar(0, 66);
  scrollClearOfBars(place("a", { top: 10, height: 20 }, { pinned: true, parent: bar }));
  const layer = place("div", { top: 0, height: HEIGHT }, { pinned: true, style: "position: fixed; overflow-y: auto" });
  const underBar = place("button", { top: 10, height: 20 }, { pinned: true, parent: layer });
  place("div", { top: 0, height: 60 }, { pinned: true, style: "position: sticky; top: 0px", parent: layer });
  scrollClearOfBars(underBar);
  expect(window.scrollBy).not.toHaveBeenCalled();
});

it("leaves the page where it is when a toast covers a control in a pinned bar", () => {
  const bar = bottomBar(HEIGHT - 80, 60);
  const button = place("button", { top: HEIGHT - 70, height: 30, left: 700, width: 100 }, { pinned: true, parent: bar });
  place("li", { top: HEIGHT - 90, height: 80, left: 600, width: 400 }, { pinned: true, style: "position: fixed" });
  tabTo(button);
  for (let frame = 0; frame < 5; frame += 1) runFrame();
  expect(window.scrollY).toBe(1000);
  expect(vi.mocked(window.scrollBy).mock.calls.length).toBeLessThanOrEqual(2);
});

it("does not move back and forth between two bars that leave too little room", () => {
  const button = control(1100, 500);
  topBar(0, 300);
  bottomBar(600, 300);
  let direction: number | null = 0;
  const places = Array.from({ length: 6 }, () => {
    direction = scrollClearOfBars(button, direction ?? 0);
    return window.scrollY;
  });
  expect(new Set(places).size).toBe(1);
});

it("acts on Tab, and never on a click or on focus that page code moves", () => {
  const button = control(1020);
  topBar(0, 66);

  window.dispatchEvent(new Event("pointerdown"));
  button.focus({ preventScroll: true });
  runFrame();
  button.blur();
  window.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
  button.focus({ preventScroll: true });
  runFrame();
  expect(window.scrollY).toBe(1000);
  button.blur();

  tabTo(button);
  runFrame();
  expect(topOf(button)).toBe(74);
});

it("follows a bar that slides back over the control, until the person scrolls", () => {
  const button = control(1020);
  tabTo(button);
  runFrame();
  expect(window.scrollY).toBe(1000);

  topBar(0, 40);
  runFrame();
  expect(topOf(button)).toBe(48);

  window.dispatchEvent(new Event("wheel"));
  window.scrollY = 1000;
  runFrame();
  expect(window.scrollY).toBe(1000);
});
