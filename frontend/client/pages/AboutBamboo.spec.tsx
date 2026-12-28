// @vitest-environment jsdom
import { StrictMode } from "react";
import { renderToString } from "react-dom/server";
import { act, cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AboutBamboo } from "./AboutBamboo";

function setDesktop(matches: boolean) {
  vi.stubGlobal("matchMedia", () => ({
    matches,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
}

function visit() {
  const page = render(<StrictMode><AboutBamboo /></StrictMode>);
  act(() => vi.advanceTimersToNextFrame());
  return page;
}

beforeEach(() => {
  vi.useFakeTimers();
  setDesktop(true);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("About bamboo", () => {
  it("draws once per browser, including across route remounts", () => {
    const first = visit();
    expect(first.container.querySelector('[aria-hidden="true"] svg')).toBeTruthy();
    first.unmount();
    expect(visit().container.childElementCount).toBe(0);
    localStorage.clear();
    expect(visit().container.querySelector("svg")).toBeTruthy();
  });

  it("keeps the same sketch through a temporary change in desktop eligibility", () => {
    const page = visit();
    const sketch = page.container.querySelector("svg");
    expect(sketch).toBeTruthy();
    setDesktop(false);
    page.rerender(<StrictMode><AboutBamboo /></StrictMode>);
    expect(page.container.firstElementChild?.classList.contains("invisible")).toBe(true);
    setDesktop(true);
    page.rerender(<StrictMode><AboutBamboo /></StrictMode>);
    expect(page.container.firstElementChild?.classList.contains("invisible")).toBe(false);
    expect(page.container.querySelector("svg")).toBe(sketch);
  });

  it("finishes the pencil outline before adding any color", () => {
    const { container } = visit();
    let pencilEnd = 0;
    let paintStart = Infinity;
    for (const path of container.querySelectorAll<SVGPathElement>(".trace")) {
      const start = parseFloat(path.style.getPropertyValue("--start"));
      const duration = parseFloat(path.style.getPropertyValue("--duration"));
      if (path.closest(".pencil")) {
        // A dash starts afresh at every move, drawing disconnected tips at once.
        expect(path.getAttribute("d")?.match(/m/gi)).toHaveLength(1);
        pencilEnd = Math.max(pencilEnd, start + duration);
      } else {
        paintStart = Math.min(paintStart, start);
      }
    }
    expect(pencilEnd).toBeGreaterThan(0);
    expect(paintStart).toBeGreaterThan(pencilEnd);
    expect(Number.isFinite(paintStart)).toBe(true);
  });

  it("leaves the first visit available after prerender, mobile, and a canceled mount", () => {
    expect(renderToString(<AboutBamboo />)).toBe("");
    setDesktop(false);
    const mobile = visit();
    expect(mobile.container.childElementCount).toBe(0);
    mobile.unmount();
    setDesktop(true);
    render(<AboutBamboo />).unmount();
    expect(visit().container.querySelector("svg")).toBeTruthy();
  });

  it("checks storage again after waiting for another tab", () => {
    const callbacks: Array<() => void> = [];
    vi.stubGlobal("navigator", {
      locks: {
        request: async (_key: string, callback: () => void) => { callbacks.push(callback); },
      },
    });
    const first = visit();
    const second = visit();
    expect(callbacks).toHaveLength(2);
    act(() => callbacks.forEach((callback) => callback()));
    expect(first.container.querySelector("svg")).toBeTruthy();
    expect(second.container.childElementCount).toBe(0);
  });

  it("skips the animation when storage is blocked", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("denied", "SecurityError");
    });
    expect(visit().container.childElementCount).toBe(0);
  });
});
